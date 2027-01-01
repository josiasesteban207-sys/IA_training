"""ONNX model inspection and supervised architecture recommendations."""
from pathlib import Path

from desktop.ui.components import create_page_layout
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)

from core.model_registry import ModelRegistry
from core.planning.architecture_recommender import recommend_tabular_mlp
from core.visualization.neural_field import OnnxModelAdapter, build_mlp_proposal_snapshot


class ModelStudioPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.snapshot = None
        self.model_path: Path | None = None
        self.last_recommendation = None
        root = create_page_layout(self)
        title = QLabel("Model Studio")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Diseña una arquitectura inicial con límites explícitos e inspecciona "
            "modelos ONNX existentes. Las recomendaciones no inician entrenamientos."
        )
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)
        root.addSpacing(12)

        advisor = QFrame()
        advisor.setObjectName("Panel")
        advisor_layout = QVBoxLayout(advisor)
        advisor_title = QLabel("Architecture Advisor · MLP tabular")
        advisor_title.setObjectName("Accent")
        advisor_layout.addWidget(advisor_title)
        advisor_form = QFormLayout()
        self.samples_input = self._number_input(1, 1_000_000_000, 10_000)
        self.features_input = self._number_input(1, 1_000_000, 32)
        self.outputs_input = self._number_input(1, 100_000, 2)
        self.parameter_budget = self._number_input(100, 100_000_000, 2_000_000)
        self.task_input = QComboBox()
        self.task_input.addItem("Clasificación", "classification")
        self.task_input.addItem("Regresión", "regression")
        advisor_form.addRow("Muestras", self.samples_input)
        advisor_form.addRow("Características de entrada", self.features_input)
        advisor_form.addRow("Unidades de salida", self.outputs_input)
        advisor_form.addRow("Tarea", self.task_input)
        advisor_form.addRow("Presupuesto máximo de parámetros", self.parameter_budget)
        advisor_layout.addLayout(advisor_form)
        self.recommend_button = QPushButton("Calcular arquitectura recomendada")
        self.export_proposal_button = QPushButton("Exportar propuesta para Neural Visualizer")
        self.export_proposal_button.setEnabled(False)
        advisor_layout.addWidget(self.recommend_button)
        advisor_layout.addWidget(self.export_proposal_button)
        self.recommendation_output = QTextEdit()
        self.recommendation_output.setReadOnly(True)
        self.recommendation_output.setMaximumHeight(150)
        self.recommendation_output.setPlaceholderText(
            "La propuesta de capas ocultas, parámetros y advertencias aparecerá aquí."
        )
        advisor_layout.addWidget(self.recommendation_output)
        advisor_note = QLabel(
            "Heurística orientativa para MLP tabular. No estima precisión, no crea pesos "
            "y no modifica el motor de entrenamiento."
        )
        advisor_note.setObjectName("Muted")
        advisor_note.setWordWrap(True)
        advisor_layout.addWidget(advisor_note)
        root.addWidget(advisor)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        section_title = QLabel("ONNX Model Inspector")
        section_title.setObjectName("Accent")
        layout.addWidget(section_title)
        actions = QHBoxLayout()
        self.open_button = QPushButton("Abrir modelo ONNX")
        self.inspect_button = QPushButton("Inspeccionar modelo")
        self.inspect_button.setEnabled(False)
        self.export_button = QPushButton("Exportar snapshot JSON")
        self.export_button.setEnabled(False)
        self.register_button = QPushButton("Registrar modelo")
        self.register_button.setEnabled(False)
        for button in (self.open_button, self.inspect_button, self.export_button, self.register_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.path_label = QLabel("Ningún modelo seleccionado")
        self.path_label.setObjectName("Muted")
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("La inspección del grafo y sus dimensiones aparecerá aquí.")
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)

        self.recommend_button.clicked.connect(self.recommend_architecture)
        self.export_proposal_button.clicked.connect(self.export_proposal_snapshot)
        self.open_button.clicked.connect(self.choose_model)
        self.inspect_button.clicked.connect(self.inspect_model)
        self.export_button.clicked.connect(self.export_snapshot)
        self.register_button.clicked.connect(self.register_model)

    @staticmethod
    def _number_input(minimum: int, maximum: int, value: int) -> QSpinBox:
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(value)
        return control

    def recommend_architecture(self) -> None:
        try:
            recommendation = recommend_tabular_mlp(
                samples=self.samples_input.value(),
                features=self.features_input.value(),
                outputs=self.outputs_input.value(),
                task=self.task_input.currentData(),
                max_parameters=self.parameter_budget.value(),
            )
        except (TypeError, ValueError) as error:
            QMessageBox.warning(self, "No se pudo recomendar", str(error))
            return

        self.last_recommendation = recommendation
        self.export_proposal_button.setEnabled(True)
        hidden = " → ".join(str(width) for width in recommendation.hidden_layers) or "sin capas ocultas"
        lines = [
            f"Arquitectura: {recommendation.architecture}",
            f"Capas ocultas: {hidden}",
            f"Unidades de salida: {recommendation.output_units}",
            f"Parámetros estimados: {recommendation.estimated_parameters:,}",
            f"Confianza heurística: {recommendation.confidence}",
            "",
            "Criterios:",
            *[f"• {item}" for item in recommendation.rationale],
        ]
        if recommendation.warnings:
            lines.extend(["", "Advertencias:", *[f"• {item}" for item in recommendation.warnings]])
        self.recommendation_output.setPlainText("\n".join(lines))

    def export_proposal_snapshot(self) -> None:
        if self.last_recommendation is None:
            return
        snapshot = build_mlp_proposal_snapshot(
            self.features_input.value(), self.last_recommendation
        )
        filename, _ = QFileDialog.getSaveFileName(
            self, "Exportar arquitectura propuesta", "mlp_architecture_proposal.json",
            "JSON (*.json)",
        )
        if not filename:
            return
        try:
            Path(filename).write_text(snapshot.to_json(), encoding="utf-8")
        except OSError as error:
            QMessageBox.critical(self, "Error al exportar", str(error))
            return
        QMessageBox.information(
            self, "Propuesta exportada",
            "Snapshot de topología exportado. No contiene pesos entrenados ni activaciones capturadas. "
            "Cárgalo en Neural Visualizer para inspeccionar la arquitectura propuesta.",
        )

    def choose_model(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar modelo ONNX", "", "Modelos ONNX (*.onnx)"
        )
        if not filename:
            return
        self.model_path = Path(filename)
        self.path_label.setText(str(self.model_path))
        self.inspect_button.setEnabled(True)
        self.output.clear()
        self.snapshot = None
        self.export_button.setEnabled(False)
        self.register_button.setEnabled(False)

    def inspect_model(self) -> None:
        if self.model_path is None:
            return
        try:
            self.snapshot = OnnxModelAdapter(max_nodes_per_layer=64, max_edges=5000).capture(self.model_path)
        except Exception as error:
            QMessageBox.critical(self, "No se pudo inspeccionar", str(error))
            return
        snapshot = self.snapshot
        self.output.setPlainText(
            f"Framework: ONNX\nArquitectura: {snapshot.architecture}\n"
            f"Capas: {len(snapshot.layers)}\nNodos: {len(snapshot.nodes)}\n"
            f"Conexiones: {len(snapshot.edges)}\n"
            f"Parámetros representados: {sum(1 for edge in snapshot.edges if edge.get('weight_status') == 'captured')}\n"
            f"SHA-256: {snapshot.provenance.get('model_sha256', 'no disponible')}\n\n"
            "Las activaciones no se inventan ni se ejecutan en esta inspección. "
            "Los pesos representados proceden de parámetros almacenados en el grafo."
        )
        self.export_button.setEnabled(True)
        self.register_button.setEnabled(True)

    def export_snapshot(self) -> None:
        if self.snapshot is None:
            return
        default_name = f"{self.model_path.stem if self.model_path else 'model'}_snapshot.json"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Exportar snapshot", default_name, "JSON (*.json)"
        )
        if not filename:
            return
        try:
            Path(filename).write_text(self.snapshot.to_json(), encoding="utf-8")
        except OSError as error:
            QMessageBox.critical(self, "Error al exportar", str(error))
            return
        QMessageBox.information(self, "Snapshot exportado", f"Archivo guardado en:\n{filename}")

    def register_model(self) -> None:
        if self.snapshot is None or self.model_path is None:
            return
        try:
            registry = ModelRegistry("models")
            record = registry.registrar(
                nombre=self.model_path.stem,
                framework="ONNX",
                arquitectura=self.snapshot.architecture,
                dataset="no asignado",
                version="1.0",
                metricas={},
                ruta_modelo=str(self.model_path.resolve()),
            )
        except Exception as error:
            QMessageBox.critical(self, "No se pudo registrar", str(error))
            return
        QMessageBox.information(self, "Modelo registrado", f"Modelo #{record.id} guardado en el catálogo local.")
