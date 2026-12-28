"""Finaliza y valida artefactos FER-2013 existentes sin volver a entrenar."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torchvision import transforms

from core.experiment_tracker import ExperimentTracker
from core.trainers.train_facial_emotion_gisam import (
    DEFAULT_DATASET,
    LABELS,
    EmotionCNN,
    RemappedImageFolder,
    choose_device,
    collect_predictions,
    make_loader,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa y valida un checkpoint FER-2013 ya entrenado."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=Path("models_mejorado"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size debe ser positivo y num-workers no puede ser negativo.")

    started = time.time()
    best_path = args.output / "face_emotion_best.pth"
    final_path = args.output / "face_emotion_final.pth"
    onnx_path = args.output / "face_emotion.onnx"
    report_path = args.output / "training_report.json"

    if not best_path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {best_path}")
    if not (args.dataset / "test").is_dir():
        raise FileNotFoundError(f"No existe el conjunto test en {args.dataset}")

    device = choose_device(args.device)
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    if tuple(checkpoint.get("labels", ())) != LABELS:
        raise ValueError("El checkpoint no usa el orden de etiquetas esperado por GISAM.")

    model = EmotionCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    eval_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
    ])
    test_data = RemappedImageFolder(args.dataset / "test", eval_transform)
    test_loader = make_loader(
        test_data, args.batch_size, False, device, args.num_workers
    )
    use_amp = device.type == "cuda"
    expected, predicted = collect_predictions(
        model, test_loader, device, use_amp=use_amp
    )

    test_accuracy = float(accuracy_score(expected, predicted))
    macro_f1 = float(f1_score(
        expected, predicted,
        labels=list(range(len(LABELS))),
        average="macro",
        zero_division=0,
    ))
    report = classification_report(
        expected, predicted,
        labels=list(range(len(LABELS))),
        target_names=list(LABELS),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        expected, predicted, labels=list(range(len(LABELS)))
    )

    if not onnx_path.is_file():
        sample = torch.zeros((1, 1, 48, 48), dtype=torch.float32, device=device)
        torch.onnx.export(
            model, sample, str(onnx_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=18, do_constant_folding=True, dynamo=False,
        )

    exported = onnx.load(str(onnx_path))
    onnx.checker.check_model(exported)
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    sample_np = np.zeros((1, 1, 48, 48), dtype=np.float32)
    onnx_logits = session.run(None, {input_name: sample_np})[0]
    with torch.inference_mode():
        torch_logits = model(torch.from_numpy(sample_np).to(device)).cpu().numpy()
    if onnx_logits.shape != (1, len(LABELS)):
        raise RuntimeError(f"Forma de salida ONNX inesperada: {onnx_logits.shape}")
    np.testing.assert_allclose(
        onnx_logits, torch_logits, rtol=5e-3, atol=5e-4
    )

    config = checkpoint.get("config", {})
    best_epoch = int(checkpoint.get("epoch", 0))
    best_val_loss = float(checkpoint.get("val_loss", 0.0))
    torch.save({
        "model_state_dict": model.state_dict(),
        "labels": list(LABELS),
        "test_accuracy": test_accuracy,
        "macro_f1": macro_f1,
        "best_epoch": best_epoch,
    }, final_path)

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
            "rtol": 5e-3,
            "atol": 5e-4,
        },
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "test_accuracy": test_accuracy,
        "test_macro_f1": macro_f1,
        "test_classification_report": report,
        "test_confusion_matrix": matrix.tolist(),
        "test_class_support": {
            label: int(np.sum(np.asarray(expected) == i))
            for i, label in enumerate(LABELS)
        },
        "history": checkpoint.get("history", []),
        "device": str(device),
        "mixed_precision": use_amp,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "epochs_requested": config.get("epochs"),
        "seed": checkpoint.get("seed"),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "finalized_without_retraining": True,
        "elapsed_seconds": round(time.time() - started, 2),
        "limitations": [
            "Las expresiones faciales no son diagnósticos clínicos.",
            "Los resultados dependen de la calidad, diversidad y licencia del dataset.",
            "La exactitud del conjunto de prueba no garantiza generalización a usuarios reales.",
        ],
    }
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    root = Path(__file__).resolve().parent
    experiment = ExperimentTracker(root / "runs" / "experiments.jsonl").registrar(
        tarea="clasificacion_emociones",
        modelo="EmotionCNN",
        dataset=str(args.dataset),
        metricas={
            "test_accuracy": test_accuracy,
            "test_macro_f1": macro_f1,
            "best_validation_loss": best_val_loss,
        },
        parametros={
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "device": str(device),
            "mixed_precision": use_amp,
            "source_config": config,
        },
        artefactos={
            "onnx": onnx_path.resolve(),
            "checkpoint": best_path.resolve(),
            "weights": final_path.resolve(),
            "report": report_path.resolve(),
        },
        notas="Artefactos finalizados sin repetir entrenamiento; ONNX Checker, ONNX Runtime y paridad PyTorch aprobados.",
    )
    summary["experiment_id"] = experiment["id"]
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("FINALIZACIÓN CORRECTA")
    print(f"Mejor época: {best_epoch}")
    print(f"Accuracy test: {test_accuracy:.2%}")
    print(f"Macro-F1 test: {macro_f1:.4f}")
    print(f"ONNX: {onnx_path.resolve()}")
    print(f"Reporte: {report_path.resolve()}")
    print(f"Experimento: {experiment['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
