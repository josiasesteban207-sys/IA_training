import json

import pytest

from core.llm.compatibility import (
    build_model_fingerprint, inspect_lora_adapter, save_model_fingerprint,
    validate_adapter_base_compatibility,
    validate_model_tokenizer_compatibility,
)


class Embeddings:
    def __init__(self, rows):
        self.weight = type("Weight", (), {"shape": (rows, 8)})()


class Model:
    config = type("Config", (), {"vocab_size": 10, "model_type": "test", "architectures": ["TestForCausalLM"]})()

    def get_input_embeddings(self):
        return Embeddings(10)


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = None

    def __len__(self):
        return 9


def test_model_tokenizer_compatibility_accepts_valid_vocab():
    report = validate_model_tokenizer_compatibility(Model(), Tokenizer())
    assert report["compatible"] is True
    assert report["tokenizer_length"] == 9
    assert report["model_embedding_rows"] == 10


def test_model_tokenizer_compatibility_rejects_oversized_tokenizer():
    class Oversized(Tokenizer):
        def __len__(self):
            return 11

    with pytest.raises(ValueError, match="filas"):
        validate_model_tokenizer_compatibility(Model(), Oversized())


def test_model_tokenizer_compatibility_rejects_invalid_special_token():
    class Invalid(Tokenizer):
        eos_token_id = 10

    with pytest.raises(ValueError, match="eos_token_id"):
        validate_model_tokenizer_compatibility(Model(), Invalid())


def _adapter(path, **overrides):
    data = {
        "task_type": "CAUSAL_LM",
        "peft_type": "LORA",
        "target_modules": ["q_proj", "v_proj"],
        "base_model_name_or_path": "C:/models/base",
        "r": 8,
    }
    data.update(overrides)
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps(data), encoding="utf-8")
    return path


def test_inspect_lora_adapter_reads_metadata_without_loading_weights(tmp_path):
    info = inspect_lora_adapter(_adapter(tmp_path / "adapter"))
    assert info["peft_type"] == "LORA"
    assert info["task_type"] == "CAUSAL_LM"
    assert info["metadata_only"] is True


@pytest.mark.parametrize("overrides, message", [
    ({"task_type": "SEQ_CLS"}, "CAUSAL_LM"),
    ({"peft_type": "IA3"}, "LORA"),
    ({"target_modules": []}, "target_modules"),
    ({"base_model_name_or_path": ""}, "modelo base"),
])
def test_inspect_lora_adapter_rejects_incompatible_metadata(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        inspect_lora_adapter(_adapter(tmp_path / "adapter", **overrides))


def test_adapter_architecture_mismatch_is_rejected():
    info = {"base_model_name_or_path": "local", "base_model_type": "other"}
    with pytest.raises(ValueError, match="model_type"):
        validate_adapter_base_compatibility(info, Model.config)



def test_model_fingerprint_is_deterministic_and_detects_weight_changes(tmp_path):
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"weights-v1")

    first = build_model_fingerprint(model_dir)
    second = build_model_fingerprint(model_dir)
    assert first["fingerprint"] == second["fingerprint"]
    assert first["file_count"] == 2

    (model_dir / "model.safetensors").write_bytes(b"weights-v2")
    third = build_model_fingerprint(model_dir)
    assert third["fingerprint"] != first["fingerprint"]


def test_model_fingerprint_skips_symlinks_and_requires_weights(tmp_path):
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="pesos"):
        build_model_fingerprint(model_dir)

    (model_dir / "model.bin").write_bytes(b"weights")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    try:
        (model_dir / "external.bin").symlink_to(outside)
    except OSError:
        pass
    report = build_model_fingerprint(model_dir)
    assert all(item["path"] != "external.bin" for item in report["files"])


def test_save_and_verify_adapter_base_fingerprint(tmp_path):
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "pytorch_model.bin").write_bytes(b"base-weights")
    adapter_dir = _adapter(tmp_path / "adapter")
    fingerprint = save_model_fingerprint(
        model_dir, adapter_dir / "base_model_fingerprint.json"
    )
    info = inspect_lora_adapter(adapter_dir)
    assert info["base_model_fingerprint"]["fingerprint"] == fingerprint["fingerprint"]
    result = validate_adapter_base_compatibility(info, Model.config, model_dir)
    assert result["fingerprint_status"] == "matched"

    (model_dir / "pytorch_model.bin").write_bytes(b"changed-weights")
    with pytest.raises(ValueError, match="SHA-256"):
        validate_adapter_base_compatibility(info, Model.config, model_dir)


def test_adapter_with_missing_fingerprint_cannot_claim_verified_base(tmp_path):
    adapter_dir = _adapter(tmp_path / "adapter")
    info = inspect_lora_adapter(adapter_dir)
    with pytest.raises(ValueError, match="huella"):
        validate_adapter_base_compatibility(info, Model.config, tmp_path)
