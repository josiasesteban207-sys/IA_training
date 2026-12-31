"""Smoke tests for the integrated Desktop pages."""
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from desktop.ui.main_window import MainWindow
from desktop.ui.pages.datasets import DatasetsPage
from desktop.ui.pages.model_studio import ModelStudioPage
from desktop.ui.pages.neural_visualizer import NeuralVisualizerPage


@pytest.fixture
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def test_desktop_connects_core_backed_pages(qt_app):
    window = MainWindow()
    try:
        assert window.stack.count() == 7
        assert isinstance(window.stack.widget(1), ModelStudioPage)
        assert isinstance(window.stack.widget(3), DatasetsPage)
        assert isinstance(window.stack.widget(5), NeuralVisualizerPage)
        window.navigate(1)
        assert window.stack.currentIndex() == 1
    finally:
        window.close()
        window.deleteLater()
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
        assert (tmp_path / "sample.json").read_text(encoding="utf-8") == '{"ok": true}'
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_neural_visualizer_resolves_existing_viewer():
    page = NeuralVisualizerPage()
    try:
        viewer = Path(__file__).resolve().parents[1] / "core" / "visualization" / "neural_field" / "viewer.html"
        assert viewer.is_file()
    finally:
        page.close()
        page.deleteLater()
