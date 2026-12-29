"""Local-first LLM data, model and evaluation utilities."""
from core.llm.chat_dataset import inspect_chat_jsonl
from core.llm.local_model import inspect_local_model
from core.llm.memory_estimator import estimate_lora_memory
from core.llm.model_loader import load_local_causal_lm
from core.llm.sft_dataset import build_sft_examples, make_causal_lm_collator
from core.llm.sft_report import summarize_sft_examples
from core.llm.adapters import attach_lora_adapter
from core.llm.resource_planner import build_llm_resource_plan
from core.llm.budget import enforce_llm_resource_limits
from core.llm.benchmark import (
    bootstrap_paired_delta, compare_benchmark_outputs,
    compare_benchmark_outputs_with_confidence,
)
from core.llm.benchmark_dataset import inspect_benchmark_jsonl
from core.llm.benchmark_report import save_benchmark_report
from core.llm.evaluation import tokenize_text
from core.llm.evaluation_history import (
    EvaluationHistoryStore, build_evaluation_quality_snapshot,
    build_evaluation_reproducibility_fingerprint, summarize_evaluation_trends,
)
from core.llm.evaluation_intelligence import (
    analyze_evaluation_regressions, derive_evaluation_thresholds,
)
from core.llm.evaluation_slices import analyze_evaluation_slices
from core.llm.evaluation_slice_monitor import (
    build_evaluation_slice_snapshot, monitor_evaluation_slice_trends,
)
from core.llm.evaluation_robustness import analyze_evaluation_robustness
from core.llm.evaluation_calibration import (
    analyze_score_calibration, build_calibration_report, build_reliability_curve,
    detect_confidence_miscalibration,
)
from core.llm.evaluation_drift import (
    analyze_temporal_score_drift, build_evaluation_drift_report,
    build_score_distribution_profile, compare_score_distributions,
)
from core.llm.semantic_evaluation import (
    EvaluationCase, EvaluationResult, Evaluator, EvidenceAuditEntry,
    build_evidence_audit, compare_evaluation_reports, run_evaluation,
    summarize_run_consistency,
)
from core.llm.evaluation_governance import (
    AdversarialCaseResult, build_governance_record, calibrate_evaluator,
    detect_group_bias, summarize_adversarial_audit, verify_governance_record,
)
from core.llm.compatibility import (
    build_model_fingerprint, inspect_lora_adapter, save_model_fingerprint, validate_adapter_base_compatibility,
    validate_model_tokenizer_compatibility,
)

__all__ = [
    "inspect_chat_jsonl", "inspect_local_model", "estimate_lora_memory",
    "load_local_causal_lm", "build_sft_examples",
    "make_causal_lm_collator", "summarize_sft_examples", "attach_lora_adapter",
    "build_llm_resource_plan", "enforce_llm_resource_limits",
    "build_model_fingerprint", "inspect_lora_adapter", "save_model_fingerprint",
    "validate_adapter_base_compatibility",
    "validate_model_tokenizer_compatibility",
    "inspect_benchmark_jsonl", "compare_benchmark_outputs",
    "bootstrap_paired_delta", "compare_benchmark_outputs_with_confidence",
    "save_benchmark_report", "tokenize_text",
    "EvaluationCase", "EvaluationResult", "Evaluator", "EvidenceAuditEntry",
    "build_evidence_audit", "compare_evaluation_reports", "run_evaluation",
    "summarize_run_consistency",
    "AdversarialCaseResult", "build_governance_record",
    "calibrate_evaluator", "detect_group_bias", "summarize_adversarial_audit",
    "verify_governance_record", "EvaluationHistoryStore",
    "build_evaluation_quality_snapshot",
    "build_evaluation_reproducibility_fingerprint", "summarize_evaluation_trends",
    "analyze_evaluation_regressions", "derive_evaluation_thresholds",
    "analyze_evaluation_slices", "build_evaluation_slice_snapshot",
    "monitor_evaluation_slice_trends", "analyze_evaluation_robustness",
    "analyze_score_calibration", "build_reliability_curve",
    "detect_confidence_miscalibration", "build_calibration_report",
    "build_score_distribution_profile", "compare_score_distributions",
    "analyze_temporal_score_drift", "build_evaluation_drift_report",
]
