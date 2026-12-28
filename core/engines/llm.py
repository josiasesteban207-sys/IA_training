"""Supervised local LoRA fine-tuning engine for causal language models."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from core.engines.contracts import TrainingRequest, TrainingResult
from core.llm.adapters import attach_lora_adapter
from core.llm.local_model import load_local_tokenizer
from core.llm.model_loader import load_local_causal_lm
from core.llm.sft_dataset import build_sft_examples, make_causal_lm_collator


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
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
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
        destination.parent.mkdir(parents=True, exist_ok=True)
        tokenizer = load_local_tokenizer(model_dir)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("El tokenizador necesita pad_token_id o eos_token_id.")
            tokenizer.pad_token = tokenizer.eos_token
        examples = build_sft_examples(
            dataset_path, tokenizer, max_length=int(config.get("max_length", 1024))
        )
        requested_device = config.get("device", request.target.device)
        device = requested_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_local_causal_lm(model_dir, device=device)
        model.config.pad_token_id = tokenizer.pad_token_id
        if bool(config.get("gradient_checkpointing", False)):
            model.config.use_cache = False
        model = attach_lora_adapter(
            model, target_modules=config["target_modules"],
            rank=int(config.get("lora_rank", 8)),
            alpha=int(config.get("lora_alpha", 16)),
            dropout=float(config.get("lora_dropout", 0.05)),
        )
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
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
            train_output = trainer.train()
            final_dir = staging / "adapter"
            trainer.model.save_pretrained(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
            if destination.exists():
                raise FileExistsError(f"El destino apareció durante el entrenamiento: {destination}")
            os.replace(final_dir, destination)
            metrics = {
                key: float(value) for key, value in train_output.metrics.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            return TrainingResult(
                experiment_id=request.experiment_id, model_family="llm",
                status="completed", metrics=metrics, artifacts=(str(destination),),
                metadata={
                    "method": "lora_sft", "base_model_dir_name": model_dir.name,
                    "dataset_file_name": dataset_path.name, "training_examples": len(examples),
                    "device": device, "remote_code_execution": False,
                    "network_downloads": False,
                    "loss_masking": "padding_only_full_conversation_loss",
                    "human_review_required": True,
                },
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)
