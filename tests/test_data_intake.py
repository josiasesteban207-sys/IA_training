import json

import pytest

from core.datasets.intake import DataIntakeService


def test_numeric_csv_is_identified_as_ml_candidate(tmp_path):
    source = tmp_path / "train.csv"
    source.write_text("feature,target\n1,0\n2,1\n", encoding="utf-8")

    report = DataIntakeService().inspect(source)

    assert report.detected_format == "tabular_csv"
    assert report.candidate_families == ("ml",)
    assert report.valid_files == 1
    assert report.rejected_files == 0
    assert len(report.dataset_sha256) == 64
    assert report.files[0].sha256


def test_chat_jsonl_is_identified_as_llm_candidate_but_schema_still_needs_validation(tmp_path):
    source = tmp_path / "chat.jsonl"
    source.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Hi"}]}) + "\n",
        encoding="utf-8",
    )

    report = DataIntakeService().inspect(source)

    assert report.detected_format == "chat_jsonl"
    assert report.candidate_families == ("llm",)
    assert any("chat_template" in warning for warning in report.warnings)


def test_imagefolder_requires_class_subdirectories(tmp_path):
    from PIL import Image

    for class_name in ("cats", "dogs"):
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for index in range(2):
            Image.new("RGB", (8, 8)).save(class_dir / f"{index}.png")

    report = DataIntakeService().inspect(tmp_path)

    assert report.detected_format == "image_folder"
    assert report.candidate_families == ("dl",)
    assert report.valid_files == 4


def test_single_image_is_not_mistaken_for_a_labeled_dataset(tmp_path):
    from PIL import Image

    source = tmp_path / "photo.png"
    Image.new("RGB", (8, 8)).save(source)

    report = DataIntakeService().inspect(source)

    assert report.detected_format == "image_files"
    assert report.candidate_families == ()
    assert any("aislada" in warning for warning in report.warnings)


def test_unsupported_file_is_rejected_without_execution_or_extraction(tmp_path):
    source = tmp_path / "payload.exe"
    source.write_bytes(b"not executable content")

    report = DataIntakeService().inspect(source)

    assert report.detected_format == "unknown"
    assert report.rejected_files == 1
    assert report.files[0].sha256 is None
    assert "no se ejecutar" in report.files[0].error.lower()


def test_mixed_formats_are_not_assigned_automatically(tmp_path):
    (tmp_path / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("notes", encoding="utf-8")

    report = DataIntakeService().inspect(tmp_path)

    assert report.detected_format == "mixed_or_invalid"
    assert report.candidate_families == ()


def test_corrupt_jsonl_is_rejected(tmp_path):
    source = tmp_path / "broken.jsonl"
    source.write_text('{"messages": []}\n{broken}\n', encoding="utf-8")

    report = DataIntakeService().inspect(source)

    assert report.rejected_files == 1
    assert report.candidate_families == ()


def test_file_size_limits_are_enforced(tmp_path):
    source = tmp_path / "large.txt"
    source.write_text("0123456789", encoding="utf-8")

    report = DataIntakeService(max_file_bytes=5).inspect(source)

    assert report.rejected_files == 1
    assert "límite de tamaño" in report.files[0].error


def test_symbolic_link_source_is_rejected(tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("content", encoding="utf-8")
    link = tmp_path / "linked.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("El entorno no permite crear enlaces simbólicos.")

    with pytest.raises(ValueError, match="simbólicas"):
        DataIntakeService().inspect(link)


def test_directory_manifest_is_deterministic(tmp_path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")

    first = DataIntakeService().inspect(tmp_path)
    second = DataIntakeService().inspect(tmp_path)

    assert first.dataset_sha256 == second.dataset_sha256
    assert [item.relative_path for item in first.files] == ["a.txt", "b.txt"]
