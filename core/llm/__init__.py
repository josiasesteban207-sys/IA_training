"""Local-first LLM data, model and evaluation utilities."""
from core.llm.chat_dataset import inspect_chat_jsonl
from core.llm.local_model import inspect_local_model
from core.llm.memory_estimator import estimate_lora_memory
from core.llm.model_loader import load_local_causal_lm
from core.llm.sft_dataset import build_sft_examples, make_causal_lm_collator
from core.llm.adapters import attach_lora_adapter

__all__ = [
    "inspect_chat_jsonl", "inspect_local_model", "estimate_lora_memory",
    "load_local_causal_lm", "build_sft_examples",
    "make_causal_lm_collator", "attach_lora_adapter",
]
