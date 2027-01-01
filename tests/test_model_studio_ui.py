"""Regression tests for the redesigned Model Studio interface."""
import pytest


@pytest.fixture
def qt_app():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def test_model_studio_builds_advisor_and_onnx_inspector(qt_app):
    from desktop.ui.pages.model_studio import ModelStudioPage

    page = ModelStudioPage()
    try:
        assert page.samples_input.value() == 10_000
        assert page.features_input.value() == 32
        assert page.outputs_input.value() == 2
        assert page.parameter_budget.value() == 2_000_000
        assert page.export_proposal_button.isEnabled() is False
        assert page.inspect_button.isEnabled() is False
        assert page.output.isReadOnly()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_model_studio_recommendation_updates_summary(qt_app):
    from desktop.ui.pages.model_studio import ModelStudioPage

    page = ModelStudioPage()
    try:
        page.recommend_architecture()
        assert page.last_recommendation is not None
        assert page.export_proposal_button.isEnabled() is True
        assert page.advisor_status.text() == "PROPUESTA LISTA"
        assert page.metric_architecture.value_label.text() == "tabular_mlp"
        assert page.metric_parameters.value_label.text().replace(",", "").isdigit()
        assert "CRITERIOS" in page.recommendation_output.toPlainText()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()
