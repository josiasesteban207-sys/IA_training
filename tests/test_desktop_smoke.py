"""Smoke tests for the AI_TRAINER Desktop 2.0 preview shell."""
from types import SimpleNamespace

import pytest

from desktop.core import hardware_service


def test_read_hardware_snapshot_reports_host_metrics(monkeypatch):
    memory = SimpleNamespace(percent=42.5, used=4 * 1024**3, total=16 * 1024**3)
    monkeypatch.setattr(hardware_service.psutil, "virtual_memory", lambda: memory)
    monkeypatch.setattr(hardware_service.psutil, "cpu_percent", lambda interval=None: 17.0)
    monkeypatch.setattr(
        hardware_service.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )
    snapshot = hardware_service.read_hardware_snapshot()
    assert snapshot.cpu_percent == 17.0
    assert snapshot.memory_percent == 42.5
    assert snapshot.memory_used_gb == 4.0
    assert snapshot.memory_total_gb == 16.0
    assert snapshot.torch_installed is True


@pytest.fixture
def qt_app():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def test_main_window_builds_all_navigation_pages(qt_app):
    from PySide6.QtWidgets import QLabel
    from desktop.ui.main_window import MainWindow
    window = MainWindow()
    try:
        assert window.windowTitle() == "AI_TRAINER 2.0"
        assert window.stack.count() == 9
        assert len(window.nav_buttons) == 9
        assert window.stack.currentIndex() == 0
        assert window.nav_buttons[0].isChecked()
        assert window.section_label.text() == "Overview"
        footer_labels = [
            label.text() for label in window.findChildren(QLabel)
            if label.text().startswith("LOCAL-FIRST")
        ]
        assert footer_labels == ["LOCAL-FIRST\nAI_TRAINER 2.0"]
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_navigation_changes_page_and_section_context(qt_app):
    from desktop.ui.main_window import MainWindow
    window = MainWindow()
    try:
        window.nav_buttons[2].click()
        assert window.stack.currentIndex() == 2
        assert window.nav_buttons[2].isChecked()
        assert not window.nav_buttons[0].isChecked()
        assert window.section_label.text() == "Training Center"
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_navigation_rejects_invalid_page_index(qt_app):
    from desktop.ui.main_window import MainWindow
    window = MainWindow()
    try:
        with pytest.raises(IndexError):
            window.navigate(99)
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()



def test_model_studio_advisor_generates_a_bounded_proposal(qt_app):
    from desktop.ui.pages.model_studio import ModelStudioPage

    page = ModelStudioPage()
    try:
        page.recommend_architecture()
        assert page.last_recommendation is not None
        assert page.advisor_status.text() == "PROPUESTA LISTA"
        assert page.export_proposal_button.isEnabled()
        assert page.metric_architecture.value_label.text() == "tabular_mlp"
        assert page.metric_parameters.value_label.text().replace(",", "").isdigit()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_all_pages_share_the_canonical_heading_system(qt_app):
    from desktop.ui.main_window import MainWindow

    window = MainWindow()
    try:
        for page in window.pages:
            assert page.findChildren(__import__("PySide6.QtWidgets", fromlist=["QLabel"]).QLabel, "PageEyebrow")
            assert page.findChildren(__import__("PySide6.QtWidgets", fromlist=["QLabel"]).QLabel, "PageTitle")
            assert page.findChildren(__import__("PySide6.QtWidgets", fromlist=["QLabel"]).QLabel, "PageDescription")
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()
