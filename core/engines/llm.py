"""Supervised local LoRA fine-tuning engine for causal language models."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from core.engines.contracts import TrainingRequest, TrainingResult
from core.llm.architecture import describe_transformer_architecture
from core.llm.adapters import attach_lora_adapter
from core.llm.compatibility import save_model_fingerprint, validate_model_tokenizer_compatibility
from core.llm.budget import enforce_llm_resource_limits
from core.llm.local_model import load_local_tokenizer
from core.llm.model_loader import load_local_causal_lm
from core.llm.resource_planner import build_llm_resource_plan
from core.llm.sft_dataset import build_sft_examples, make_causal_lm_collator
from core.llm.sft_report import summarize_sft_examples
from core.planning.resource_analyzer import analyze_resource_usage
from core.telemetry.experiment_store import ExperimentTelemetryStore
from core.telemetry.resources import ResourceMonitor


class LocalLLMSFTEngine:
    """Train a local decoder-only LM with PEFT LoRA using Transformers Trainer."""

    family = "llm"

    def validate(self, request: TrainingRequest) -> None:
        config = request.config
        if request.target.mode != "local":
            raise NotImplementedError("El motor LLM inicial solo admite ejecución local.")
        if request.target.device == "mps":
            raise NotImplementedError("El motor LLM inicial admite CPU y CUDA, no MPS.")
        required = ("model_dir", "dataset_path", "artifact_dir", "target_modules")
        missing = [key for key in required if not config.get(key)]
        if missing:
            raise ValueError(f"Faltan parámetros obligatorios: {', '.join(missing)}.")
        for key, default in (("epochs", 1), ("batch_size", 1), ("gradient_accumulation_steps", 1), ("max_length", 1024)):
            value = config.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} debe ser un entero positivo.")
        learning_rate = config.get("learning_rate", 2e-4)
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(float(learning_rate)) or learning_rate <= 0:
            raise ValueError("learning_rate debe ser positivo.")
        model_dir = Path(str(config["model_dir"])).expanduser().resolve(strict=True)
        if not model_dir.is_dir():
            raise ValueError("model_dir debe ser un directorio.")
        dataset = Path(str(config["dataset_path"])).expanduser().resolve(strict=True)
        if not dataset.is_file():
            raise ValueError("dataset_path debe ser un archivo.")
        destination = Path(str(config["artifact_dir"])).expanduser().resolve()
        if destination.exists():
            raise FileExistsError(f"El destino ya existe y no se sobrescribirá: {destination}")
        if not isinstance(config["target_modules"], (list, tuple)) or not config["target_modules"]:
            raise ValueError("target_modules debe ser una lista explícita no vacía.")
        if config.get("device", "auto") not in {"auto", "cpu", "cuda"}:
            raise ValueError("device debe ser auto, cpu o cuda.")
        if request.target.device in {"cpu", "cuda"} and config.get("device", "auto") in {"cpu", "cuda"} and request.target.device != config.get("device"):
            raise ValueError("config.device no puede contradecir el dispositivo explícito de TrainingRequest.target.")
        interval = config.get("telemetry_interval_seconds", 1.0)
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(float(interval)) or interval <= 0:
            raise ValueError("telemetry_interval_seconds debe ser positivo.")

    def plan(self, request: TrainingRequest) -> dict[str, Any]:
        """Return a resource estimate without loading weights or starting work."""
        self.validate(request)
        import torch

        config = request.config
        device = request.target.device if request.target.device != "auto" else config.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return build_llm_resource_plan(
            config["model_dir"],
            dict(config),
            device=device,
            memory_reserve_fraction=float(config.get("memory_reserve_fraction", 0.20)),
            storage_reserve_bytes=int(config.get("storage_reserve_bytes", 1024 ** 3)),
        )

    def train(self, request: TrainingRequest) -> TrainingResult:
        request.require_authorization()
        self.validate(request)
        try:
            import torch
            from transformers import Trainer, TrainingArguments
        except ImportError as error:
            raise RuntimeError(
                "Instala torch, transformers y accelerate para entrenar LLM."
            ) from error

        config = request.config
        model_dir = Path(str(config["model_dir"])).expanduser().resolve()
        dataset_path = Path(str(config["dataset_path"])).expanduser().resolve()
        destination = Path(str(config["artifact_dir"])).expanduser().resolve()
        requested_device = request.target.device if request.target.device != "auto" else config.get("device", "auto")
        device = requested_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta una GPU utilizable.")

        preflight = build_llm_resource_plan(
            model_dir, dict(config), device=device,
            memory_reserve_fraction=float(config.get("memory_reserve_fraction", 0.20)),
            storage_reserve_bytes=int(config.get("storage_reserve_bytes", 1024 ** 3)),
        )
        enforce_llm_resource_limits(preflight, request.target.limits, device=device)
        if preflight["status"] == "review_required" and not config.get("allow_unverified_preflight", False):
            raise RuntimeError(
                "Preflight LLM requiere revisión: " + "; ".join(preflight.get("reasons", [preflight.get("reason", "metadatos insuficientes")]))
                + ". Para continuar bajo responsabilidad explícita, configura allow_unverified_preflight=True."
            )
        if preflight["status"] == "blocked":
            raise MemoryError("; ".join(preflight.get("reasons", ["Recursos insuficientes."])))

        destination.parent.mkdir(parents=True, exist_ok=True)
        tokenizer = load_local_tokenizer(model_dir)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("El tokenizador necesita pad_token_id o eos_token_id.")
            tokenizer.pad_token = tokenizer.eos_token
        examples = build_sft_examples(
            dataset_path, tokenizer, max_length=int(config.get("max_length", 1024))
        )
        dataset_summary = summarize_sft_examples(examples)
        model, _ = load_local_causal_lm(model_dir, device=device)
        compatibility = validate_model_tokenizer_compatibility(model, tokenizer)
        model.config.pad_token_id = tokenizer.pad_token_id
        if bool(config.get("gradient_checkpointing", False)):
            model.config.use_cache = False
        model = attach_lora_adapter(
            model, target_modules=config["target_modules"],
            rank=int(config.get("lora_rank", 8)),
            alpha=int(config.get("lora_alpha", 16)),
            dropout=float(config.get("lora_dropout", 0.05)),
        )
        architecture_report = describe_transformer_architecture(model)
        architecture_report["weights_source"] = "local_model_dir"
        architecture_report["fine_tuning"] = {
            "method": "LoRA",
            "target_modules": list(config["target_modules"]),
            "rank": int(config.get("lora_rank", 8)),
            "alpha": int(config.get("lora_alpha", 16)),
            "dropout": float(config.get("lora_dropout", 0.05)),
            "gradient_checkpointing": bool(config.get("gradient_checkpointing", False)),
        }
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
        observed: dict[str, Any] = {}
        telemetry_warning = None
        try:
            args = TrainingArguments(
                output_dir=str(staging / "trainer"),
                num_train_epochs=int(config.get("epochs", 1)),
                per_device_train_batch_size=int(config.get("batch_size", 1)),
                gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
                learning_rate=float(config.get("learning_rate", 2e-4)),
                logging_strategy="steps",
                logging_steps=max(1, int(config.get("logging_steps", 10))),
                save_strategy="no",
                report_to=[],
                remove_unused_columns=False,
                fp16=(device == "cuda" and bool(config.get("fp16", True))),
                gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
            )
            trainer = Trainer(
                model=model, args=args, train_dataset=examples,
                data_collator=make_causal_lm_collator(tokenizer),
            )
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            monitor = ResourceMonitor(
                storage_path=destination.parent,
                interval_seconds=float(config.get("telemetry_interval_seconds", 1.0)),
            )
            monitor.start()
            try:
                train_output = trainer.train()
            finally:
                try:
                    observed = monitor.stop()
                except Exception as error:
                    telemetry_warning = f"No se pudo cerrar el monitor de recursos: {type(error).__name__}"

            final_dir = staging / "adapter"
            trainer.model.save_pretrained(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
            (final_dir / "architecture.json").write_text(
                json.dumps(architecture_report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            base_fingerprint = save_model_fingerprint(
                model_dir, final_dir / "base_model_fingerprint.json"
            )
            if destination.exists():
                raise FileExistsError(f"El destino apareció durante el entrenamiento: {destination}")
            os.replace(final_dir, destination)

            analysis_preflight = {
                "predicted_peak_ram_bytes": preflight["estimated_peak_memory_bytes"] if device == "cpu" else None,
                "predicted_peak_vram_bytes": preflight["estimated_peak_memory_bytes"] if device == "cuda" else None,
            }
            resource_analysis = analyze_resource_usage(analysis_preflight, observed) if observed else {
                "comparisons": {"ram": {"status": "unknown"}, "vram": {"status": "unknown"}},
                "anomalies": [], "recommendations": ["No se obtuvo telemetría de recursos."],
                "automated_changes": False, "storage_consumption_delta_bytes": None,
            }
            telemetry_path = config.get(
                "resource_telemetry_path",
                str(destination.parent / "telemetry" / "llm_resource_runs.jsonl"),
            )
            try:
                ExperimentTelemetryStore(telemetry_path).append(
                    request.experiment_id, "llm",
                    {"preflight": preflight, "observed": observed, "analysis": resource_analysis},
                )
            except (OSError, ValueError, TypeError) as error:
                telemetry_warning = f"No se pudo persistir telemetría: {type(error).__name__}"

            metrics = {
                key: float(value) for key, value in train_output.metrics.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            metadata = {
                "method": "lora_sft", "base_model_dir_name": model_dir.name,
                "architecture": architecture_report,
                "dataset_file_name": dataset_path.name, "training_examples": len(examples),
                "dataset_summary": dataset_summary,
                "device": device, "remote_code_execution": False,
                "network_downloads": False,
                "loss_masking": "assistant_tokens_only",
                "model_tokenizer_compatibility": compatibility,
                "base_model_fingerprint": base_fingerprint["fingerprint"],
                "assistant_loss_mask_required": True,
                "human_review_required": True,
                "resource_preflight": preflight,
                "resource_observed": observed,
                "resource_analysis": resource_analysis,
            }
            if telemetry_warning:
                metadata["telemetry_warning"] = telemetry_warning
            return TrainingResult(
                experiment_id=request.experiment_id, model_family="llm",
                status="completed", metrics=metrics, artifacts=(str(destination),),
                metadata=metadata,
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)
