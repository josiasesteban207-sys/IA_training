import json

import pytest

from core.llm.sft_dataset import build_sft_examples, make_causal_lm_collator


class FakeTokenizer:
    chat_template = "fake-template"
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self, *, masks=True):
        self.masks = masks

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt,
        return_dict, return_assistant_tokens_mask,
    ):
        assert tokenize is True
        assert add_generation_prompt is False
        assert return_dict is True
        assert return_assistant_tokens_mask is True
        result = {"input_ids": [1, 2, 3, 4]}
        if self.masks:
            result["assistant_masks"] = [0, 0, 1, 1]
        return result


def _dataset(path):
    path.write_text(json.dumps({"messages": [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Buenas"},
    ]}) + "\n", encoding="utf-8")
    return path


def test_sft_dataset_renders_chat_and_assistant_loss_mask(tmp_path):
    examples = build_sft_examples(_dataset(tmp_path / "chat.jsonl"), FakeTokenizer(), max_length=16)
    assert examples == [{
        "input_ids": [1, 2, 3, 4],
        "attention_mask": [1, 1, 1, 1],
        "assistant_mask": [0, 0, 1, 1],
        "was_truncated": False,
    }]


def test_sft_dataset_rejects_template_without_assistant_masks(tmp_path):
    with pytest.raises(ValueError, match="assistant_masks"):
        build_sft_examples(_dataset(tmp_path / "chat.jsonl"), FakeTokenizer(masks=False))


def test_sft_dataset_rejects_template_without_assistant_tokens(tmp_path):
    tokenizer = FakeTokenizer()
    tokenizer.apply_chat_template = lambda *args, **kwargs: {
        "input_ids": [1, 2, 3], "assistant_masks": [0, 0, 0]
    }
    with pytest.raises(ValueError, match="no marcó tokens"):
        build_sft_examples(_dataset(tmp_path / "chat.jsonl"), tokenizer)


def test_sft_dataset_truncates_ids_and_mask_together(tmp_path):
    tokenizer = FakeTokenizer()
    tokenizer.apply_chat_template = lambda *args, **kwargs: {
        "input_ids": [1, 2, 3, 4, 5],
        "assistant_masks": [0, 0, 1, 1, 1],
    }
    examples = build_sft_examples(_dataset(tmp_path / "chat.jsonl"), tokenizer, max_length=4)
    assert examples[0]["input_ids"] == [1, 2, 3, 4]
    assert examples[0]["assistant_mask"] == [0, 0, 1, 1]
    assert examples[0]["was_truncated"] is True


def test_sft_dataset_requires_chat_template(tmp_path):
    with pytest.raises(ValueError, match="chat_template"):
        build_sft_examples(_dataset(tmp_path / "chat.jsonl"), object())


def test_causal_lm_collator_masks_user_and_padding_tokens():
    pytest.importorskip("torch")
    batch = make_causal_lm_collator(FakeTokenizer())([
        {"input_ids": [1, 2, 3, 4], "attention_mask": [1, 1, 1, 1], "assistant_mask": [0, 0, 1, 1]},
        {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "assistant_mask": [0, 1, 1]},
    ])
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 0]]
    assert batch["labels"].tolist() == [[-100, -100, 3, 4], [-100, 6, 7, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]


def test_causal_lm_collator_rejects_missing_mask():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="assistant_mask"):
        make_causal_lm_collator(FakeTokenizer())([{"input_ids": [1, 2]}])



def test_sft_report_summarizes_mask_coverage_without_text():
    from core.llm.sft_report import summarize_sft_examples

    summary = summarize_sft_examples([
        {
            "input_ids": [1, 2, 3, 4],
            "assistant_mask": [0, 0, 1, 1],
            "was_truncated": True,
        },
        {
            "input_ids": [5, 6],
            "assistant_mask": [0, 1],
            "was_truncated": False,
        },
    ])
    assert summary["sample_count"] == 2
    assert summary["total_tokens"] == 6
    assert summary["assistant_tokens"] == 3
    assert summary["non_assistant_tokens"] == 3
    assert summary["assistant_token_fraction"] == 0.5
    assert summary["truncated_examples"] == 1
    assert summary["text_content_retained"] is False


def test_sft_report_rejects_misaligned_masks():
    from core.llm.sft_report import summarize_sft_examples

    with pytest.raises(ValueError, match="desalineada"):
        summarize_sft_examples([{"input_ids": [1, 2], "assistant_mask": [1]}])
