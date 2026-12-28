
"""Entrenador mejorado de emociones faciales para GISAM."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import random
from math import isfinite
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

from core.checkpoint_selection import is_better_checkpoint
from core.focal_loss import FocalLoss
from core.runtime.device import detect_device
from core.runtime.torch_precision import (
    TorchRuntimeConfig,
    autocast_context,
    create_grad_scaler,
    resolve_precision,
)


LABELS = (
    "angry", "disgust", "fear", "happy",
    "sad", "surprise", "neutral",
)
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}

DEFAULT_DATASET = (
    Path.home() / ".cache" / "kagglehub" / "datasets"
    / "msambare" / "fer2013" / "versions" / "1"
)


class EmotionCNN(nn.Module):
    """Entrada [N, 1, 48, 48]; salida de siete logits."""

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.45),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class RemappedImageFolder(Dataset):
    """Mantiene el orden de etiquetas requerido por GISAM."""

    def __init__(
        self,
        root: Path,
        transform: transforms.Compose,
    ) -> None:
        self.base = datasets.ImageFolder(str(root))
        self.transform = transform

        if set(self.base.classes) != set(LABELS):
            raise ValueError(
                f"Clases incorrectas en {root}: {self.base.classes}"
            )

        self.samples = self.base.samples
        self.targets = [
            LABEL_TO_INDEX[self.base.classes[target]]
            for _, target in self.samples
        ]
        self.classes = list(LABELS)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, _ = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("L")
            tensor = self.transform(image)

        return tensor, self.targets[index]


def set_seed(seed: int) -> None:
    """Fija semillas para mejorar la reproducibilidad del experimento."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibilidad razonable; puede reducir algo el rendimiento.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(requested: str = "auto") -> torch.device:
    """Use the shared hardware-aware runtime selector."""
    return detect_device(requested)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int = 2,
    sampler: Any | None = None,
) -> DataLoader:
    options: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle if sampler is None else False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if sampler is not None:
        options["sampler"] = sampler
    if num_workers > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2
    return DataLoader(dataset, **options)


def stratified_limit(
    indices: np.ndarray,
    targets: np.ndarray,
    limit: int,
    seed: int,
) -> np.ndarray:
    """Reduce un subconjunto conservando, cuando es posible, las clases."""
    if limit <= 0 or limit >= len(indices):
        return indices

    if limit < len(LABELS):
        raise ValueError(
            f"El límite {limit} es demasiado pequeño para "
            f"representar las {len(LABELS)} clases."
        )

    selected, _ = train_test_split(
        indices,
        train_size=limit,
        random_state=seed,
        stratify=targets[indices],
    )
    return np.asarray(selected)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any | None = None,
    use_amp: bool = False,
    precision_config: TorchRuntimeConfig | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_items = 0
    correct = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        if training:
            optimizer.zero_grad(set_to_none=True)

        amp_context = (
            autocast_context(precision_config)
            if precision_config is not None
            else torch.autocast("cuda", dtype=torch.float16)
            if use_amp else nullcontext()
        )
        with torch.set_grad_enabled(training):
            with amp_context:
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=1.0
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=1.0
                    )
                    optimizer.step()

        count = labels.size(0)
        total_loss += loss.item() * count
        total_items += count
        correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_items == 0:
        return 0.0, 0.0

    return total_loss / total_items, correct / total_items


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
    precision_config: TorchRuntimeConfig | None = None,
) -> tuple[list[int], list[int]]:
    model.eval()
    expected: list[int] = []
    predicted: list[int] = []

    for images, labels in loader:
        amp_context = (
            autocast_context(precision_config)
            if precision_config is not None
            else torch.autocast("cuda", dtype=torch.float16)
            if use_amp else nullcontext()
        )
        with amp_context:
            logits = model(images.to(device, non_blocking=device.type == "cuda"))
        predicted.extend(logits.argmax(dim=1).cpu().tolist())
        expected.extend(labels.tolist())

    return expected, predicted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa la CNN facial de GISAM."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=Path("models_mejorado"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--precision",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="Política de precisión; auto usa float16 en CUDA y float32 en CPU/MPS.",
    )
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-eval", type=int, default=0)
    parser.add_argument(
        "--selection-metric", choices=("macro_f1", "val_loss"), default="macro_f1",
        help="Métrica de validación para seleccionar el mejor checkpoint."
    )
    parser.add_argument(
        "--imbalance-strategy",
        choices=("class_weighted", "focal_loss", "weighted_sampler", "none"),
        default="class_weighted",
        help="Estrategia de tratamiento del desbalance para comparar experimentos."
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--overwrite-output", action="store_true",
        help="Permite reemplazar artefactos existentes en la carpeta de salida."
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Épocas y batch size deben ser mayores que cero.")
    if args.num_workers < 0:
        raise ValueError("num-workers no puede ser negativo.")
    if not isfinite(args.lr) or args.lr <= 0 or args.patience < 1:
        raise ValueError("La tasa de aprendizaje y patience no son válidos.")
    if args.max_train < 0 or args.max_eval < 0:
        raise ValueError("Los límites max-train y max-eval no pueden ser negativos.")
    if not isfinite(args.focal_gamma) or args.focal_gamma < 0:
        raise ValueError("focal-gamma debe ser un número finito mayor o igual que cero.")

    train_dir = args.dataset / "train"
    test_dir = args.dataset / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"No encuentro train/ y test/ en {args.dataset}"
        )

    set_seed(args.seed)

    device = choose_device(args.device)
    precision_config = resolve_precision(device, args.precision)
    print(f"Dataset: {args.dataset}")
    print(f"Dispositivo: {device}")
    print(
        f"Precisión: {precision_config.precision} "
        f"(autocast={precision_config.autocast_enabled}, "
        f"GradScaler={precision_config.grad_scaler_enabled})"
    )

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif device.type == "mps":
        print("Acelerador Apple MPS.")
    else:
        print("Entrenamiento en CPU.")

    # Solo entrenamiento recibe aumentos aleatorios.
    train_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.04, 0.04),
            scale=(0.95, 1.05),
        ),
        transforms.ToTensor(),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
    ])

    train_aug = RemappedImageFolder(train_dir, train_transform)
    train_eval = RemappedImageFolder(train_dir, eval_transform)
    test_data = RemappedImageFolder(test_dir, eval_transform)

    targets = np.asarray(train_eval.targets)
    indices = np.arange(len(train_eval))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.15,
        random_state=args.seed,
        stratify=targets,
    )

    # Los límites se aplican después de dividir y conservan la estratificación.
    train_indices = stratified_limit(
        train_indices, targets, args.max_train, args.seed
    )
    val_indices = stratified_limit(
        val_indices, targets, args.max_eval, args.seed
    )

    if not len(train_indices) or not len(val_indices) or not len(test_data):
        raise ValueError("Uno de los conjuntos está vacío.")

    print("\nClases y cantidades:")
    for i, label in enumerate(LABELS):
        train_count = int(np.sum(targets[train_indices] == i))
        test_count = int(np.sum(np.asarray(test_data.targets) == i))
        print(
            f"  {label:8s} train={train_count:5d} | test={test_count:5d}"
        )

    train_subset = Subset(train_aug, train_indices.tolist())
    val_loader = make_loader(
        Subset(train_eval, val_indices.tolist()),
        args.batch_size, False, device, args.num_workers,
    )
    test_loader = make_loader(
        test_data, args.batch_size, False, device, args.num_workers
    )

    # Pesos inversamente proporcionales a la raíz de la frecuencia.
    # Es una corrección moderada del desequilibrio, no una garantía.
    counts = np.bincount(
        targets[train_indices], minlength=len(LABELS)
    ).astype(np.float64)

    if np.any(counts == 0):
        raise ValueError("Alguna clase no está representada en entrenamiento.")

    class_weights = 1.0 / np.sqrt(counts)
    class_weights /= class_weights.mean()
    weights_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device)
        if args.imbalance_strategy in {"class_weighted", "focal_loss"}
        else None
    )

    print(f"\nEstrategia de desbalance: {args.imbalance_strategy}")
    if weights_tensor is not None:
        for label, weight in zip(LABELS, class_weights):
            print(f"  {label:8s} alpha={weight:.3f}")

    train_sampler = None
    if args.imbalance_strategy == "weighted_sampler":
        sample_weights = 1.0 / counts[targets[train_indices]]
        train_sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
    train_loader = make_loader(
        train_subset, args.batch_size, True, device, args.num_workers,
        sampler=train_sampler,
    )

    model = EmotionCNN().to(device)
    if args.imbalance_strategy == "class_weighted":
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    elif args.imbalance_strategy == "focal_loss":
        criterion = FocalLoss(gamma=args.focal_gamma, alpha=weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.001,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    use_amp = precision_config.autocast_enabled
    scaler = create_grad_scaler(precision_config)

    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / "face_emotion_best.pth"
    final_path = args.output / "face_emotion_final.pth"
    onnx_path = args.output / "face_emotion.onnx"
    report_path = args.output / "training_report.json"

    existing_artifacts = [best_path, final_path, onnx_path, report_path]
    collisions = [path for path in existing_artifacts if path.exists()]
    if collisions and not args.overwrite_output:
        names = ", ".join(path.name for path in collisions)
        raise FileExistsError(
            f"Ya existen artefactos en {args.output}: {names}. "
            "Usa otra carpeta con --output o confirma el reemplazo con --overwrite-output."
        )
    if collisions and args.overwrite_output:
        for artifact in collisions:
            artifact.unlink()

    best_val_loss = float("inf")
    best_val_macro_f1 = float("-inf")
    best_selection_value = (
        float("-inf") if args.selection_metric == "macro_f1" else float("inf")
    )
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, use_amp,
            precision_config=precision_config,
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device, use_amp=use_amp,
            precision_config=precision_config,
        )
        val_expected, val_predicted = collect_predictions(
            model, val_loader, device, use_amp=use_amp,
            precision_config=precision_config,
        )
        val_macro_f1 = float(f1_score(
            val_expected,
            val_predicted,
            labels=list(range(len(LABELS))),
            average="macro",
            zero_division=0,
        ))

        scheduler.step(val_loss)

        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "val_macro_f1": round(val_macro_f1, 6),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Época {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.3f} "
            f"macro_f1={val_macro_f1:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6f}"
        )

        selection_value = (
            val_macro_f1 if args.selection_metric == "macro_f1" else val_loss
        )
        selection_mode = "max" if args.selection_metric == "macro_f1" else "min"
        tie_value = val_loss if selection_mode == "max" else val_macro_f1
        best_tie_value = best_val_loss if selection_mode == "max" else best_val_macro_f1

        if is_better_checkpoint(
            selection_value,
            best_selection_value,
            tie_value,
            best_tie_value,
            primary_mode=selection_mode,
            secondary_mode="min" if selection_mode == "max" else "max",
        ):
            best_selection_value = selection_value
            best_val_loss = val_loss
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            stale_epochs = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "labels": list(LABELS),
                "epoch": epoch,
                "val_loss": best_val_loss,
                "val_macro_f1": best_val_macro_f1,
                "selection_metric": args.selection_metric,
                "selection_value": best_selection_value,
                "seed": args.seed,
                "config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "patience": args.patience,
                    "selection_metric": args.selection_metric,
                    "imbalance_strategy": args.imbalance_strategy,
                    "focal_gamma": args.focal_gamma,
                    "dataset": str(args.dataset),
                    "precision": precision_config.precision,
                },
                "history": history,
            }, best_path)
        else:
            stale_epochs += 1

            if stale_epochs >= args.patience:
                print("Parada temprana: la validación dejó de mejorar.")
                break

    # El checkpoint lo genera este mismo script y contiene metadatos Python.
    try:
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    except TypeError:  # Compatibilidad con versiones antiguas de PyTorch.
        checkpoint = torch.load(best_path, map_location=device)

    if tuple(checkpoint["labels"]) != LABELS:
        raise ValueError("El checkpoint contiene etiquetas incompatibles.")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # El conjunto de prueba se evalúa solo al finalizar.
    test_expected, test_predicted = collect_predictions(
        model, test_loader, device, use_amp=use_amp,
        precision_config=precision_config,
    )

    test_accuracy = accuracy_score(test_expected, test_predicted)
    macro_f1 = f1_score(
        test_expected, test_predicted,
        labels=list(range(len(LABELS))),
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        test_expected,
        test_predicted,
        labels=list(range(len(LABELS))),
        target_names=list(LABELS),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        test_expected, test_predicted,
        labels=list(range(len(LABELS))),
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "labels": list(LABELS),
        "test_accuracy": float(test_accuracy),
        "macro_f1": float(macro_f1),
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),
        "best_validation_macro_f1": float(best_val_macro_f1),
        "selection_metric": args.selection_metric,
        "selection_value": float(best_selection_value),
        "imbalance_strategy": args.imbalance_strategy,
        "focal_gamma": args.focal_gamma,
    }, final_path)

    # Exportación a opset 18: evita la conversión fallida a opset 12.
    dummy_input = torch.zeros(
        1, 1, 48, 48, dtype=torch.float32, device=device
    )
    try:
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )

        # Validación estructural y prueba real de inferencia ONNX Runtime.
        import onnx
        import onnxruntime as ort

        exported = onnx.load(str(onnx_path))
        onnx.checker.check_model(exported)
        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name
        sample = np.zeros((1, 1, 48, 48), dtype=np.float32)
        onnx_logits = session.run(None, {input_name: sample})[0]
        with torch.inference_mode():
            torch_logits = model(torch.from_numpy(sample).to(device)).cpu().numpy()
        if onnx_logits.shape != (1, len(LABELS)):
            raise RuntimeError(f"Salida ONNX inesperada: {onnx_logits.shape}")
        np.testing.assert_allclose(
            onnx_logits, torch_logits, rtol=5e-3, atol=5e-4
        )
    except Exception as exc:
        raise RuntimeError(
            "El entrenamiento/evaluación terminó, pero falló la exportación o "
            f"validación ONNX. Revisa onnx y onnxruntime. Detalle: {exc}"
        ) from exc

    summary = {
        "dataset": str(args.dataset),
        "labels": list(LABELS),
        "input_shape": ["N", 1, 48, 48],
        "input_dtype": "float32",
        "input_range": [0.0, 1.0],
        "preprocessing": "escala de grises, Resize(48,48), ToTensor; sin normalización adicional",
        "output": "7 logits en el orden de labels; aplicar softmax para probabilidades",
        "onnx_validation": {
            "onnx_checker": "passed",
            "onnxruntime_inference": "passed",
            "pytorch_parity": "passed",
        },
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),
        "best_validation_macro_f1": float(best_val_macro_f1),
        "checkpoint_selection_metric": args.selection_metric,
        "checkpoint_selection_value": float(best_selection_value),
        "imbalance_strategy": args.imbalance_strategy,
        "focal_gamma": args.focal_gamma,
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(macro_f1),
        "test_classification_report": report,
        "test_confusion_matrix": matrix.tolist(),
        "test_class_support": {
            label: int(np.sum(np.asarray(test_expected) == i))
            for i, label in enumerate(LABELS)
        },
        "class_weights": (
            {label: float(weight) for label, weight in zip(LABELS, class_weights)}
            if weights_tensor is not None else {}
        ),
        "train_class_support": {
            label: int(counts[index]) for index, label in enumerate(LABELS)
        },
        "sampler": "WeightedRandomSampler(replacement=True, inverse_frequency)"
        if args.imbalance_strategy == "weighted_sampler" else None,
        "history": history,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "device": str(device),
        "mixed_precision": use_amp,
        "precision": precision_config.precision,
        "grad_scaler_enabled": precision_config.grad_scaler_enabled,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "epochs_requested": args.epochs,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "limitations": [
            "Las expresiones faciales no son diagnósticos clínicos.",
            "Los resultados dependen de la calidad, diversidad y licencia del dataset.",
            "La exactitud del conjunto de prueba no garantiza generalización a usuarios reales."
        ],
    }

    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Registrar el experimento sin interrumpir un entrenamiento ya finalizado.
    try:
        from core.experiment_tracker import ExperimentTracker

        project_root = Path(__file__).resolve().parents[2]
        experiment = ExperimentTracker(
            project_root / "runs" / "experiments.jsonl"
        ).registrar(
            tarea="clasificacion_emociones",
            modelo="EmotionCNN",
            dataset=str(args.dataset),
            metricas={
                "test_accuracy": float(test_accuracy),
                "test_macro_f1": float(macro_f1),
                "best_validation_loss": float(best_val_loss),
            },
            parametros={
                "epochs_requested": args.epochs,
                "batch_size": args.batch_size,
                "num_workers": args.num_workers,
                "learning_rate": args.lr,
                "patience": args.patience,
                "selection_metric": args.selection_metric,
                "imbalance_strategy": args.imbalance_strategy,
                "focal_gamma": args.focal_gamma,
                "device": str(device),
                "mixed_precision": use_amp,
                "precision": precision_config.precision,
                "seed": args.seed,
            },
            artefactos={
                "onnx": onnx_path.resolve(),
                "checkpoint": best_path.resolve(),
                "weights": final_path.resolve(),
                "report": report_path.resolve(),
            },
            notas="ONNX Checker, ONNX Runtime y paridad PyTorch validados.",
        )
        summary["experiment_id"] = experiment["id"]
        report_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Experimento registrado: {experiment['id']}")
    except Exception as tracking_error:
        print(f"Advertencia: no se pudo registrar el experimento: {tracking_error}")

    print("\n=== RESULTADO FINAL ===")
    print(f"Mejor época: {best_epoch}")
    print(f"Exactitud en test: {test_accuracy:.2%}")
    print(f"Macro-F1 en test: {macro_f1:.4f}")
    print("\nReporte por emoción:")
    print(classification_report(
        test_expected, test_predicted,
        labels=list(range(len(LABELS))),
        target_names=list(LABELS),
        zero_division=0,
    ))
    print("\nMatriz de confusión (filas=reales, columnas=predichas):")
    print(matrix)
    print("\nArchivos creados:")
    print(f"  ONNX:   {onnx_path.resolve()}")
    print(f"  Pesos:  {final_path.resolve()}")
    print(f"  Mejor:  {best_path.resolve()}")
    print(f"  Informe:{report_path.resolve()}")
    print("\nRevisa la compatibilidad de ONNX antes de sustituir el modelo de GISAM.")


if __name__ == "__main__":
    main()
