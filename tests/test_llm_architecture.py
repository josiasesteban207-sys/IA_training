from types import SimpleNamespace

from core.llm.architecture import describe_transformer_architecture


class _Parameter:
    def __init__(self, count, trainable):
        self._count = count
        self.requires_grad = trainable

    def numel(self):
        return self._count


class _FakeModel:
    config = SimpleNamespace(
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=11008,
        max_position_embeddings=8192,
        vocab_size=32000,
    )

    def parameters(self):
        return iter((_Parameter(1000, False), _Parameter(100, True)))


def test_transformer_architecture_report_captures_structure_and_trainability():
    report = describe_transformer_architecture(_FakeModel())
    assert report["family"] == "decoder_transformer"
    assert report["model_type"] == "llama"
    assert report["hidden_size"] == 4096
    assert report["num_hidden_layers"] == 32
    assert report["num_attention_heads"] == 32
    assert report["num_key_value_heads"] == 8
    assert report["total_parameters"] == 1100
    assert report["trainable_parameters"] == 100
    assert report["frozen_parameters"] == 1000
    assert report["topology_modified"] is False
    assert "weights_loaded_from_local_storage" not in report


def test_transformer_architecture_requires_model_config():
    class ModelWithoutConfig:
        def parameters(self):
            return iter(())

    import pytest

    with pytest.raises(ValueError, match="model.config"):
        describe_transformer_architecture(ModelWithoutConfig())
