import json

import pytest

from core.llm.chat_dataset import inspect_chat_jsonl
from core.llm.evaluation import evaluate_text_pairs
from core.llm.local_model import inspect_local_model
from core.llm.memory_estimator import estimate_lora_memory


def test_chat_jsonl_inspection_counts_without_retaining_content(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"messages": [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]},
        {"messages": [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    result = inspect_chat_jsonl(path)
    assert result["conversations"] == 2
    assert result["messages"] == 5
    assert result["content_retained"] is False
    assert "Hello" not in json.dumps(result)


def test_chat_jsonl_rejects_invalid_roles_and_order(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"messages": [
        {"role": "user", "content": "Hi"},
        {"role": "tool", "content": "bad"},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Rol no permitido"):
        inspect_chat_jsonl(path)


def test_local_model_inspection_does_not_deserialize_weights(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "tiny-test", "hidden_size": 32,
        "num_hidden_layers": 2, "vocab_size": 128,
    }), encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"placeholder")
    result = inspect_local_model(model)
    assert result["model_type"] == "tiny-test"
    assert result["weights_deserialized"] is False
    assert result["remote_code_execution"] is False
    assert result["weight_bytes"] == len(b"placeholder")


def test_local_model_inspection_requires_weights(tmp_path):
    model = tmp_path / "empty"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="pesos"):
        inspect_local_model(model)


def test_lora_memory_estimator_reports_assumptions_and_scales():
    base = estimate_lora_memory(
        num_parameters=1_000_000_000, hidden_size=2048, num_layers=16,
        sequence_length=512, batch_size=1,
    )
    qlora = estimate_lora_memory(
        num_parameters=1_000_000_000, hidden_size=2048, num_layers=16,
        sequence_length=512, batch_size=1, quantization="4bit",
    )
    assert qlora["recommended_memory_bytes"] < base["recommended_memory_bytes"]
    assert qlora["estimate_quality"] == "rough_planning_only"
    assert qlora["effective_batch_size"] == 1


def test_lora_memory_estimator_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        estimate_lora_memory(
            num_parameters=0, hidden_size=32, num_layers=2,
            sequence_length=128, batch_size=1,
        )


def test_text_evaluation_is_deterministic_and_not_semantic():
    result = evaluate_text_pairs(
        ["The cat sits.", "blue sky"],
        ["the cat sits", "blue sea"],
    )
    assert result["sample_count"] == 2
    assert result["exact_match"] == 0.5
    assert result["token_f1_micro"] > 0
    assert result["semantic_quality_assessed"] is False
    assert result["human_review_required"] is True


def test_text_evaluation_requires_aligned_nonempty_pairs():
    with pytest.raises(ValueError):
        evaluate_text_pairs(["only prediction"], [])
