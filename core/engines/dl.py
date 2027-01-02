"""PyTorch image-classification engine with shared device and precision policy.

Input format: one directory per class, containing image files. The adapter
loads images lazily and writes a self-describing checkpoint without replacing
existing artifacts by default.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

from core.planning.training_estimator import TrainingRequest as ForecastRequest, estimate_training
from core.datasets.provenance import build_dataset_manifest, save_dataset_manifest
from core.runtime.reproducibility import apply_reproducibility, environment_fingerprint
from core.planning.calibration import CalibrationRecord, CalibrationSignature, CalibrationStore
from core.planning.resource_analyzer import analyze_resource_usage
from core.telemetry.resources import ResourceMonitor
from core.telemetry.experiment_store import ExperimentTelemetryStore

from core.engines.contracts import TrainingRequest, TrainingResult
from core.engines.dl_architecture import (
    build_cnn,
    estimate_cnn_parameters,
    normalize_architecture_config,
)
from core.runtime.device import detect_device
from core.runtime.torch_precision import (
    autocast_context,
    create_grad_scaler,
    cuda_memory_snapshot,
    resolve_precision,
)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class _ImageFolderDataset:
    """Small PIL-backed dataset to avoid a hard torchvision dependency."""

    def __init__(self, samples, image_size: int):
        self.samples = samples
        self.image_size = image_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import numpy as np
        import torch
        from PIL import Image

        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor, label


def _collect_samples(dataset_dir: Path):
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de imágenes: {dataset_dir}")
    class_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError("Se requieren al menos dos carpetas de clase.")
    classes = [path.name for path in class_dirs]
    samples = []
    for label, class_dir in enumerate(class_dirs):
        files = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        if len(files) < 2:
            raise ValueError(
                f"La clase {class_dir.name!r} necesita al menos dos imágenes."
            )
        samples.extend((path, label) for path in files)
    if len(samples) < 10:
        raise ValueError("Se requieren al menos 10 imágenes en total.")
    return samples, classes


def _split_samples(samples, class_names, validation_split: float, seed: int):
    rng = random.Random(seed)
    train, validation = [], []
    for label in range(len(class_names)):
        class_samples = [sample for sample in samples if sample[1] == label]
        rng.shuffle(class_samples)
        count = max(1, math.ceil(len(class_samples) * validation_split))
        if count >= len(class_samples):
            count = len(class_samples) - 1
        validation.extend(class_samples[:count])
        train.extend(class_samples[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation



def _parameter_count(num_classes: int, config) -> int:
    """Estimate parameters for the selected CNN before allocating the model."""
    return estimate_cnn_parameters(num_classes, normalize_architecture_config(config))


def _resource_preflight(artifact_path: Path, samples, config, signature: CalibrationSignature, calibration_store: CalibrationStore):
    """Build a conservative storage forecast without guessing RAM or VRAM."""
    dataset_bytes = sum(path.stat().st_size for path, _ in samples)
    validation_split = float(config.get("validation_split", 0.2))
    samples_per_class = {}
    for _, label in samples:
        samples_per_class[label] = samples_per_class.get(label, 0) + 1
    training_samples = sum(
        count - min(count - 1, max(1, math.ceil(count * validation_split)))
        for count in samples_per_class.values()
    )
    epochs = int(config.get("epochs", 5))
    batch_size = int(config.get("batch_size", 16))
    parameter_bytes = _parameter_count(len({label for _, label in samples}), config) * 4
    checkpoint_bytes = parameter_bytes + 1024 * 1024
    measured_throughput, calibration_count = calibration_store.median_throughput(signature)
    forecast = estimate_training(
        ForecastRequest(
            samples=training_samples,
            epochs=epochs,
            batch_size=batch_size,
            dataset_bytes=dataset_bytes,
            checkpoint_bytes=checkpoint_bytes,
            checkpoint_count=1,
            measured_steps_per_second=measured_throughput,
            calibration_samples=calibration_count,
            safety_factor=1.25,
        )
    )
    storage_parent = artifact_path.parent
    while not storage_parent.exists() and storage_parent != storage_parent.parent:
        storage_parent = storage_parent.parent
    if not storage_parent.exists() or not storage_parent.is_dir():
        raise FileNotFoundError(f"No existe una ruta de almacenamiento válida: {artifact_path.parent}")
    disk = shutil.disk_usage(storage_parent)
    required_bytes = int(checkpoint_bytes * 1.25)
    if required_bytes > disk.free:
        raise OSError(
            f"Espacio insuficiente para el checkpoint: se estiman {required_bytes} bytes "
            f"y solo hay {disk.free} bytes disponibles."
        )
    return {
        "dataset_samples": len(samples),
        "training_samples": training_samples,
        "steps_per_epoch": forecast.steps_per_epoch,
        "total_steps": forecast.total_steps,
        "dataset_bytes": dataset_bytes,
        "estimated_checkpoint_bytes": checkpoint_bytes,
        "required_free_bytes_with_margin": required_bytes,
        "available_free_bytes_at_preflight": disk.free,
        "estimated_duration_seconds": forecast.estimated_seconds,
        "optimistic_duration_seconds": forecast.optimistic_seconds,
        "conservative_duration_seconds": forecast.conservative_seconds,
        "duration_calibrated": forecast.time_calibrated,
        "calibration_samples": calibration_count,
        "calibration_confidence": forecast.confidence,
        "predicted_peak_ram_bytes": None,
        "predicted_peak_vram_bytes": None,
        "assumptions": list(forecast.assumptions) + [
            "El tamaño del checkpoint es una aproximación basada en parámetros float32 más 1 MiB de metadatos.",
            "RAM y VRAM no se predicen hasta disponer de un piloto representativo.",
            "El espacio libre es una captura puntual y puede cambiar antes de guardar.",
        ],
    }

def _build_model(num_classes: int, config):
    """Compatibility wrapper around the configurable CNN factory."""
    return build_cnn(num_classes, normalize_architecture_config(config))


class PyTorchDLEngine:
    """Train a baseline CNN for supervised image classification."""

    family = "dl"

    def validate(self, request: TrainingRequest) -> None:
        config = request.config
        if request.target.mode != "local":
            raise NotImplementedError(
                "PyTorchDLEngine solo admite ejecución local; el runner remoto aún no está implementado."
            )
        if config.get("task", "image_classification") != "image_classification":
            raise ValueError("Esta versión DL admite image_classification.")
        architecture_config = normalize_architecture_config(config)
        dataset_dir = config.get("dataset_dir")
        artifact_dir = config.get("artifact_dir")
        neural_field_enabled = config.get("neural_field_enabled", False)
        capture_activations = config.get("neural_field_capture_activations", False)
        if not isinstance(neural_field_enabled, bool) or not isinstance(capture_activations, bool):
            raise TypeError("neural_field_enabled y neural_field_capture_activations deben ser booleanos.")
        if capture_activations and not neural_field_enabled:
            raise ValueError("neural_field_capture_activations requiere neural_field_enabled=true.")
        capture_interval = config.get("neural_field_capture_interval", 1)
        if isinstance(capture_interval, bool) or not isinstance(capture_interval, int) or capture_interval < 1:
            raise ValueError("neural_field_capture_interval debe ser un entero positivo.")
        if not isinstance(dataset_dir, (str, Path)) or not str(dataset_dir).strip():
            raise ValueError("Debes indicar dataset_dir explícitamente.")
        if not isinstance(artifact_dir, (str, Path)) or not str(artifact_dir).strip():
            raise ValueError("Debes indicar artifact_dir explícitamente.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", request.experiment_id):
            raise ValueError("experiment_id contiene caracteres no permitidos.")

        dataset_path = Path(dataset_dir).expanduser()
        samples, _ = _collect_samples(dataset_path)
        artifact_path = Path(artifact_dir).expanduser() / f"{request.experiment_id}.pt"
        overwrite_artifact = bool(config.get("overwrite_artifact", False))
        architecture_report_path = artifact_path.with_name(
            f"{artifact_path.stem}.architecture.json"
        )
        if not overwrite_artifact and (artifact_path.exists() or architecture_report_path.exists()):
            raise FileExistsError(
                f"El checkpoint o su reporte ya existe para {request.experiment_id}; "
                "usa otro experiment_id o autoriza overwrite_artifact."
            )

        for name, default, minimum, maximum in (
            ("epochs", 5, 1, 500),
            ("batch_size", 16, 1, 512),
            ("image_size", 64, 16, 512),
            ("num_workers", 0, 0, 16),
        ):
            value = config.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} debe ser entero.")
            if not minimum <= value <= maximum:
                raise ValueError(f"{name} debe estar entre {minimum} y {maximum}.")

        image_size_config = config.get("image_size", 64)
        if (
            architecture_config["name"] == "compact_cnn_v2"
            and image_size_config < 2 ** len(architecture_config["channels"])
        ):
            raise ValueError(
                "image_size es demasiado pequeño para la profundidad de compact_cnn_v2."
            )

        learning_rate = config.get("learning_rate", 0.001)
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
            raise TypeError("learning_rate debe ser numérico.")
        if not math.isfinite(float(learning_rate)) or not 0 < float(learning_rate) <= 1:
            raise ValueError("learning_rate debe estar en el intervalo (0, 1].")

        validation_split = config.get("validation_split", 0.2)
        if isinstance(validation_split, bool) or not isinstance(validation_split, (int, float)):
            raise TypeError("validation_split debe ser numérico.")
        if not 0.05 <= float(validation_split) <= 0.5:
            raise ValueError("validation_split debe estar entre 0.05 y 0.5.")

        device = detect_device(request.target.device)
        runtime = resolve_precision(device, config.get("precision", "auto"))
        signature = CalibrationSignature(
            family="dl",
            architecture=architecture_config["name"],
            device=str(device),
            precision=runtime.precision,
            image_size=int(config.get("image_size", 64)),
            batch_size=int(config.get("batch_size", 16)),
            num_workers=int(config.get("num_workers", 0)),
        )
        calibration_path = Path(str(config.get(
            "calibration_path", Path(artifact_dir).expanduser() / "telemetry" / "dl_calibration.jsonl"
        ))).expanduser()
        _resource_preflight(
            artifact_path, samples, config, signature, CalibrationStore(calibration_path)
        )

    def train(self, request: TrainingRequest) -> TrainingResult:
        import torch
        from sklearn.metrics import accuracy_score, f1_score
        from torch import nn
        from torch.utils.data import DataLoader

        started_at = time.perf_counter()
        config = request.config
        architecture_config = normalize_architecture_config(config)
        dataset_dir = Path(str(config["dataset_dir"])).expanduser()
        artifact_dir = Path(str(config["artifact_dir"])).expanduser()
        artifact_path = artifact_dir / f"{request.experiment_id}.pt"
        architecture_report_path = artifact_path.with_name(
            f"{artifact_path.stem}.architecture.json"
        )
        if not bool(config.get("overwrite_artifact", False)) and (
            artifact_path.exists() or architecture_report_path.exists()
        ):
            raise FileExistsError(
                f"El checkpoint o su reporte ya existe para {request.experiment_id}."
            )

        samples, class_names = _collect_samples(dataset_dir)
        seed = int(config.get("seed", 42))
        reproducibility = apply_reproducibility(
            seed, deterministic_algorithms=bool(config.get("deterministic_algorithms", False))
        )
        environment = environment_fingerprint()
        dataset_provenance = None
        if bool(config.get("record_dataset_manifest", False)) or config.get("dataset_manifest_path"):
            manifest = build_dataset_manifest(dataset_dir)
            manifest_path = config.get("dataset_manifest_path")
            if manifest_path:
                saved_manifest = save_dataset_manifest(
                    manifest, manifest_path,
                    overwrite=bool(config.get("overwrite_dataset_manifest", False)),
                )
            else:
                saved_manifest = None
            dataset_provenance = {
                "dataset_id": manifest["dataset_id"],
                "file_count": manifest["file_count"],
                "total_bytes": manifest["total_bytes"],
                "manifest_path": str(saved_manifest) if saved_manifest else None,
            }

        train_samples, validation_samples = _split_samples(
            samples, class_names, float(config.get("validation_split", 0.2)), seed
        )
        image_size = int(config.get("image_size", 64))
        batch_size = int(config.get("batch_size", 16))
        workers = int(config.get("num_workers", 0))
        train_loader = DataLoader(
            _ImageFolderDataset(train_samples, image_size),
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=False,
        )
        validation_loader = DataLoader(
            _ImageFolderDataset(validation_samples, image_size),
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=False,
        )

        device = detect_device(request.target.device)
        runtime = resolve_precision(device, config.get("precision", "auto"))
        signature = CalibrationSignature(
            family="dl",
            architecture=architecture_config["name"],
            device=str(device),
            precision=runtime.precision,
            image_size=image_size,
            batch_size=batch_size,
            num_workers=workers,
        )
        calibration_path = Path(str(config.get(
            "calibration_path", artifact_dir / "telemetry" / "dl_calibration.jsonl"
        ))).expanduser()
        calibration_store = CalibrationStore(calibration_path)
        preflight = _resource_preflight(
            artifact_path, samples, config, signature, calibration_store
        )
        model = _build_model(len(class_names), config).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(config.get("learning_rate", 0.001))
        )
        criterion = nn.CrossEntropyLoss()
        scaler = create_grad_scaler(runtime)
        neural_field_timeline = None
        neural_field_adapter = None
        neural_field_path = None
        neural_field_warnings = []
        if bool(config.get("neural_field_enabled", False)):
            from core.visualization.neural_field import SnapshotTimeline, TorchModelAdapter

            neural_field_path = Path(str(config.get(
                "neural_field_path", artifact_dir / "telemetry" / "neural_field.jsonl"
            ))).expanduser()
            neural_field_timeline = SnapshotTimeline(neural_field_path)
            neural_field_adapter = TorchModelAdapter(
                max_nodes_per_layer=int(config.get("neural_field_max_nodes", 64)),
                max_edges=int(config.get("neural_field_max_edges", 5000)),
            )
        epochs = int(config.get("epochs", 5))
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        best_actual = []
        best_predicted = []

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        resource_monitor = ResourceMonitor(storage_path=artifact_dir, interval_seconds=float(config.get("telemetry_interval_seconds", 1.0)))
        training_started_at = time.perf_counter()
        resource_monitor.start()
        try:
            for epoch in range(1, epochs + 1):
                model.train()
                for images, labels in train_loader:
                    images = images.to(device, non_blocking=device.type == "cuda")
                    labels = labels.to(device, non_blocking=device.type == "cuda")
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_context(runtime):
                        logits = model(images)
                        loss = criterion(logits, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                model.eval()
                losses, actual, predicted = [], [], []
                visualization_sample = None
                with torch.no_grad():
                    for images, labels in validation_loader:
                        images = images.to(device, non_blocking=device.type == "cuda")
                        labels = labels.to(device, non_blocking=device.type == "cuda")
                        if bool(config.get("neural_field_capture_activations", False)) and visualization_sample is None:
                            visualization_sample = images[:1].detach()
                        with autocast_context(runtime):
                            logits = model(images)
                            loss = criterion(logits, labels)
                        losses.append(float(loss.detach().float().cpu()))
                        predicted.extend(logits.argmax(dim=1).cpu().tolist())
                        actual.extend(labels.cpu().tolist())

                validation_loss = sum(losses) / max(1, len(losses))
                if neural_field_timeline is not None and epoch % int(config.get("neural_field_capture_interval", 1)) == 0:
                    try:
                        snapshot = neural_field_adapter.capture(
                            model,
                            sample_input=visualization_sample,
                            training_step=epoch,
                            metrics={"val_loss": validation_loss},
                        )
                        neural_field_timeline.append(snapshot)
                    except (OSError, TypeError, ValueError, RuntimeError) as error:
                        neural_field_warnings.append(f"Neural-field snapshot at epoch {epoch} failed: {error}")
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    best_actual = list(actual)
                    best_predicted = list(predicted)


        finally:
            try:
                resource_summary = resource_monitor.stop()
            except Exception as error:
                resource_summary = {"sample_count": 0, "monitor_warning": str(error)}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        training_elapsed = time.perf_counter() - training_started_at
        measured_steps_per_second = (
            (len(train_loader) * epochs) / training_elapsed
            if training_elapsed > 0 else None
        )

        if best_state is None:
            raise RuntimeError("El entrenamiento no produjo un checkpoint válido.")

        metrics = {
            "val_loss": float(best_loss),
            "accuracy": float(accuracy_score(best_actual, best_predicted)),
            "f1_macro": float(f1_score(best_actual, best_predicted, average="macro", zero_division=0)),
        }
        artifact_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = artifact_path.with_name(artifact_path.name + ".tmp")
        architecture_report_warning = None
        try:
            torch.save(
                {
                    "state_dict": best_state,
                    "architecture": architecture_config["name"],
                    "architecture_config": architecture_config,
                    "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                    "class_names": class_names,
                    "image_size": image_size,
                    "experiment_id": request.experiment_id,
                    "metrics": metrics,
                    "best_epoch": best_epoch,
                    "reproducibility": reproducibility,
                    "environment": environment,
                    "dataset_provenance": dataset_provenance,
                },
                temporary_path,
            )
            if artifact_path.exists() and not bool(config.get("overwrite_artifact", False)):
                raise FileExistsError(f"El artefacto ya existe: {artifact_path}.")
            os.replace(temporary_path, artifact_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        architecture_payload = {
            "schema_version": 1,
            "family": "dl",
            "task": "image_classification",
            "architecture": architecture_config,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "class_names": class_names,
            "image_size": image_size,
            "experiment_id": request.experiment_id,
            "best_epoch": best_epoch,
            "metrics": metrics,
            "device": str(device),
            "precision": runtime.precision,
        }
        report_temporary_path = architecture_report_path.with_name(
            architecture_report_path.name + ".tmp"
        )
        try:
            report_temporary_path.write_text(
                json.dumps(architecture_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(report_temporary_path, architecture_report_path)
        except OSError as error:
            architecture_report_warning = f"No se pudo guardar el reporte de arquitectura: {error}"
        finally:
            if report_temporary_path.exists():
                report_temporary_path.unlink()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        memory = cuda_memory_snapshot(device)
        peak_memory = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda" else None
        )
        telemetry_warnings = []
        telemetry_analysis = analyze_resource_usage(preflight, resource_summary)
        resource_history_path = Path(str(config.get("resource_telemetry_path", artifact_dir / "telemetry" / "resource_runs.jsonl"))).expanduser()
        try:
            ExperimentTelemetryStore(resource_history_path).append(
                experiment_id=request.experiment_id,
                model_family="dl",
                summary={**resource_summary, "training_elapsed_seconds": training_elapsed, "steps_per_second": measured_steps_per_second, "storage_consumption_delta_bytes": telemetry_analysis.get("storage_consumption_delta_bytes"), "analysis": telemetry_analysis},
            )
        except (OSError, ValueError, TypeError) as error:
            telemetry_warnings.append(f"No se pudo guardar la telemetría de recursos: {error}")
        try:
            calibration_store.append(CalibrationRecord.create(
                signature=signature,
                experiment_id=request.experiment_id,
                steps=len(train_loader) * epochs,
                elapsed_seconds=training_elapsed,
                peak_vram_bytes=peak_memory,
            ))
        except (OSError, ValueError, TypeError) as error:
            telemetry_warnings.append(f"No se pudo guardar la calibración local: {error}")
        telemetry_warning = "; ".join(telemetry_warnings) or None
        return TrainingResult(
            experiment_id=request.experiment_id,
            model_family="dl",
            status="completed",
            metrics=metrics,
            artifacts=(str(artifact_path.resolve()),),
            metadata={
                "task": "image_classification",
                "framework": "pytorch",
                "architecture": architecture_config["name"],
                "architecture_config": architecture_config,
                "architecture_report_path": str(architecture_report_path) if not architecture_report_warning and architecture_report_path.is_file() else None,
                "architecture_report_warning": architecture_report_warning,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "device": str(device),
                "precision": runtime.precision,
                "epochs_requested": epochs,
                "best_epoch": best_epoch,
                "train_samples": len(train_samples),
                "validation_samples": len(validation_samples),
                "class_names": class_names,
                "reproducibility": reproducibility,
                "environment": environment,
                "dataset_provenance": dataset_provenance,
                "cuda_memory": memory,
                "cuda_peak_allocated_bytes": peak_memory,
                "resource_preflight": preflight,
                "training_duration_seconds": round(time.perf_counter() - started_at, 6),
                "training_elapsed_seconds": round(training_elapsed, 6),
                "measured_steps_per_second": measured_steps_per_second,
                "measured_cuda_peak_allocated_bytes": peak_memory,
                "calibration_history_path": str(calibration_path),
                "telemetry_warning": telemetry_warning,
                "resource_telemetry": resource_summary,
                "resource_analysis": telemetry_analysis,
                "resource_telemetry_history_path": str(resource_history_path),
                "neural_field_enabled": neural_field_timeline is not None,
                "neural_field_timeline_path": str(neural_field_path) if neural_field_path else None,
                "neural_field_warning": "; ".join(neural_field_warnings) or None,
            },
        )
