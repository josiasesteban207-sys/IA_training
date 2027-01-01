"""Smoke tests for integrated Desktop sections and core adapters."""
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from desktop.ui.main_window import MainWindow
from desktop.ui.pages.datasets import DatasetsPage
from desktop.ui.pages.evaluation import EvaluationPage
from desktop.ui.pages.experiments import ExperimentsPage
from desktop.ui.pages.model_studio import ModelStudioPage
from desktop.ui.pages.neural_visualizer import NeuralVisualizerPage
from desktop.ui.pages.research_lab import ResearchLabPage
from desktop.ui.pages.settings import SettingsPage
from desktop.ui.pages.training_center import TrainingCenterPage


@pytest.fixture
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def test_desktop_connects_all_nine_sections(qt_app):
    window = MainWindow()
    try:
        assert window.stack.count() == 9
        assert isinstance(window.stack.widget(1), ModelStudioPage)
        assert isinstance(window.stack.widget(2), TrainingCenterPage)
        assert isinstance(window.stack.widget(3), DatasetsPage)
        assert isinstance(window.stack.widget(4), EvaluationPage)
        assert isinstance(window.stack.widget(5), NeuralVisualizerPage)
        assert isinstance(window.stack.widget(6), ExperimentsPage)
        assert isinstance(window.stack.widget(7), ResearchLabPage)
        assert isinstance(window.stack.widget(8), SettingsPage)
        for index in range(9):
            window.navigate(index)
            assert window.stack.currentIndex() == index
            assert window.section_label.text() == window.page_names[index]
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_training_page_requires_explicit_approval_and_does_not_autostart(qt_app):
    page = TrainingCenterPage()
    try:
        assert page.worker is None
        assert not page.approval.isChecked()
        assert page.run_button.isEnabled() is False
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_model_studio_exposes_bounded_architecture_advisor(qt_app):
    page = ModelStudioPage()
    try:
        assert page.recommendation_output.toPlainText() == ""
        page.recommend_button.click()
        output = page.recommendation_output.toPlainText()
        assert page.metric_architecture.value_label.text() == "tabular_mlp"
        assert page.metric_layers.value_label.text().isdigit()
        assert page.metric_parameters.value_label.text().replace(",", "").isdigit()
        assert "Topología propuesta" in output
        assert "CRITERIOS" in output
        assert page.export_proposal_button.isEnabled() is True
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_training_center_recommends_mlp_layers_from_selected_csv(qt_app, tmp_path):
    source = tmp_path / "mlp-training.csv"
    rows = ["feature,label"] + [
        f"{index},{'positive' if index % 2 else 'negative'}"
        for index in range(100)
    ]
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    page = TrainingCenterPage()
    try:
        page.dataset_path = source
        page.target_column.addItems(["feature", "label"])
        page.target_column.setCurrentText("label")
        page.estimator.setCurrentText("mlp")
        assert page._architecture_recommendation_valid is True
        assert page.hidden_layers.text()
        assert "Propuesta:" in page.architecture_status.text()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_evaluation_page_does_not_run_without_selected_data(qt_app):
    page = EvaluationPage()
    try:
        assert page.csv_path is None
        assert page.evaluate_button.isEnabled() is False
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_research_lab_starts_offline_and_does_not_search_on_open(qt_app):
    page = ResearchLabPage()
    try:
        assert page.worker is None
        assert page.results.toPlainText() == ""
        assert page.source_mode.currentData() == "offline"
        assert page.search_button.isEnabled() is False
        assert "no se realizarán solicitudes de red" in page.status.text().lower()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_research_lab_requires_explicit_web_opt_in(qt_app):
    page = ResearchLabPage()
    try:
        page.source_mode.setCurrentIndex(1)
        assert page.source_mode.currentData() == "duckduckgo"
        assert page.search_button.isEnabled() is True
        page.source_mode.setCurrentIndex(0)
        assert page.search_button.isEnabled() is False
        assert page.worker is None
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_dataset_page_profiles_without_modifying_files(qt_app, tmp_path):
    (tmp_path / "sample.json").write_text('{"ok": true}', encoding="utf-8")
    page = DatasetsPage()
    try:
        page.dataset_path = str(tmp_path)
        page.profile_dataset()
        output = page.output.toPlainText()
        assert "Archivos: 1" in output
        assert "Válidos: 1" in output
        assert "Preflight de ingesta: structured_json" in output
        assert (tmp_path / "sample.json").read_text(encoding="utf-8") == '{"ok": true}'
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_dataset_folder_preflight_detects_imagefolder_for_dl(qt_app, tmp_path):
    from PIL import Image

    for class_name in ("apples", "oranges"):
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for index in range(2):
            Image.new("RGB", (8, 8)).save(class_dir / f"{index}.png")
    page = DatasetsPage()
    try:
        page.dataset_path = str(tmp_path)
        page.profile_dataset()
        output = page.output.toPlainText()
        assert "Preflight de ingesta: image_folder" in output
        assert "Familias candidatas: dl" in output
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_dataset_page_inspects_a_local_file_without_modifying_it(qt_app, tmp_path):
    source = tmp_path / "sample.csv"
    original = "feature,target\n1,0\n2,1\n"
    source.write_text(original, encoding="utf-8")
    page = DatasetsPage()
    try:
        page.inspect_file(str(source))
        output = page.output.toPlainText()
        assert "Formato detectado: tabular_csv" in output
        assert "Familias candidatas: ml" in output
        assert "SHA-256 del conjunto:" in output
        assert source.read_text(encoding="utf-8") == original
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_neural_visualizer_resolves_existing_viewer():
    viewer = Path(__file__).resolve().parents[1] / "core" / "visualization" / "neural_field" / "viewer.html"
    assert viewer.is_file()
