"""Model Studio: architecture advisory and ONNX inspection."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QScrollArea, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)

from desktop.ui.components import add_page_header, create_page_layout
from core.model_registry import ModelRegistry
from core.planning.architecture_recommender import recommend_tabular_mlp
from core.visualization.neural_field import OnnxModelAdapter, build_mlp_proposal_snapshot


class ModelStudioPage(QWidget):
    """Design a bounded MLP proposal and inspect existing ONNX models."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshot = None
        self.model_path: Path | None = None
        self.last_recommendation = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        root = create_page_layout(content)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        add_page_header(
            root,
            eyebrow="MODEL DEVELOPMENT",
            title="Model Studio",
            description=(
                "Diseña propuestas de arquitectura con límites explícitos e inspecciona "
                "modelos ONNX existentes. Esta pantalla no inicia entrenamientos."
            ),
        )

        self._build_advisor(root)
        self._build_onnx_inspector(root)

    def _build_advisor(self, root: QVBoxLayout) -> None:
        panel = QFrame()
        panel.setObjectName("AdvisorPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)

        heading_row = QHBoxLayout()
        heading_group = QVBoxLayout()
        heading_group.setSpacing(4)
        eyebrow = QLabel("ARCHITECTURE ADVISOR")
        eyebrow.setObjectName("SectionEyebrow")
        title = QLabel("MLP para datos tabulares")
        title.setObjectName("SectionTitle")
        description = QLabel(
            "Define el tamaño del conjunto de datos y recibe una propuesta inicial "
            "ajustada a tu presupuesto."
        )
        description.setObjectName("Muted")
        description.setWordWrap(True)
        heading_group.addWidget(eyebrow)
        heading_group.addWidget(title)
        heading_group.addWidget(description)
        heading_row.addLayout(heading_group, 1)

        self.advisor_status = QLabel("SIN CALCULAR")
        self.advisor_status.setObjectName("StatusPill")
        self.advisor_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading_row.addWidget(self.advisor_status, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(heading_row)

        fields = QGridLayout()
        fields.setHorizontalSpacing(14)
        fields.setVerticalSpacing(12)

        self.samples_input = self._number_input(1, 1_000_000_000, 10_000)
        self.features_input = self._number_input(1, 1_000_000, 32)
        self.outputs_input = self._number_input(1, 100_000, 2)
        self.task_input = QComboBox()
        self.task_input.addItem("Clasificación", "classification")
        self.task_input.addItem("Regresión", "regression")
        self.task_input.setObjectName("AdvisorInput")
        self.task_input.setMinimumHeight(40)
        self.parameter_budget = self._number_input(100, 100_000_000, 2_000_000)

        fields.addWidget(self._field("MUESTRAS", "Filas disponibles en el dataset", self.samples_input), 0, 0)
        fields.addWidget(self._field("CARACTERÍSTICAS", "Variables de entrada", self.features_input), 0, 1)
        fields.addWidget(self._field("UNIDADES DE SALIDA", "Clases o valores objetivo", self.outputs_input), 0, 2)
        fields.addWidget(self._field("TIPO DE TAREA", "Objetivo del modelo", self.task_input), 1, 0)
        fields.addWidget(self._field("PRESUPUESTO DE PARÁMETROS", "Límite máximo permitido", self.parameter_budget), 1, 1, 1, 2)
        layout.addLayout(fields)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.recommend_button = QPushButton("Calcular arquitectura")
        self.recommend_button.setObjectName("PrimaryAction")
        self.recommend_button.setMinimumHeight(42)
        self.export_proposal_button = QPushButton("Exportar a Neural Visualizer")
        self.export_proposal_button.setObjectName("SecondaryAction")
        self.export_proposal_button.setMinimumHeight(42)
        self.export_proposal_button.setEnabled(False)
        actions.addWidget(self.recommend_button, 1)
        actions.addWidget(self.export_proposal_button, 1)
        layout.addLayout(actions)

        result_panel = QFrame()
        result_panel.setObjectName("ResultPanel")
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(16, 14, 16, 14)
        result_layout.setSpacing(12)

        result_heading = QHBoxLayout()
        result_title = QLabel("Resultado de la recomendación")
        result_title.setObjectName("PanelTitle")
        self.result_hint = QLabel("Esperando datos")
        self.result_hint.setObjectName("Muted")
        result_heading.addWidget(result_title)
        result_heading.addStretch(1)
        result_heading.addWidget(self.result_hint)
        result_layout.addLayout(result_heading)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(10)
        metrics.setVerticalSpacing(10)
        self.metric_architecture = self._metric("ARQUITECTURA", "Pendiente")
        self.metric_layers = self._metric("CAPAS OCULTAS", "—")
        self.metric_parameters = self._metric("PARÁMETROS ESTIMADOS", "—")
        self.metric_confidence = self._metric("CONFIANZA HEURÍSTICA", "—")
        metrics.addWidget(self.metric_architecture, 0, 0)
        metrics.addWidget(self.metric_layers, 0, 1)
        metrics.addWidget(self.metric_parameters, 0, 2)
        metrics.addWidget(self.metric_confidence, 0, 3)
        result_layout.addLayout(metrics)

        self.recommendation_output = QTextEdit()
        self.recommendation_output.setObjectName("TechnicalOutput")
        self.recommendation_output.setReadOnly(True)
        self.recommendation_output.setMinimumHeight(112)
        self.recommendation_output.setMaximumHeight(150)
        self.recommendation_output.setPlaceholderText(
            "Aquí aparecerán los criterios utilizados y las advertencias de la propuesta."
        )
        result_layout.addWidget(self.recommendation_output)
        layout.addWidget(result_panel)

        note = QLabel(
            "NOTA TÉCNICA  ·  Heurística orientativa. No predice precisión, no crea pesos "
            "y no modifica el motor de entrenamiento."
        )
        note.setObjectName("AdvisorFootnote")
        note.setWordWrap(True)
        layout.addWidget(note)
        root.addWidget(panel)

        self.recommend_button.clicked.connect(self.recommend_architecture)
        self.export_proposal_button.clicked.connect(self.export_proposal_snapshot)

    def _build_onnx_inspector(self, root: QVBoxLayout) -> None:
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 18, 22, 20)
        layout.setSpacing(12)

        heading = QHBoxLayout()
        title_group = QVBoxLayout()
        title_group.setSpacing(3)
        eyebrow = QLabel("MODEL INSPECTION")
        eyebrow.setObjectName("SectionEyebrow")
        title = QLabel("ONNX Model Inspector")
        title.setObjectName("SectionTitle")
        title_group.addWidget(eyebrow)
        title_group.addWidget(title)
        heading.addLayout(title_group, 1)

        self.onnx_status = QLabel("NINGÚN MODELO")
        self.onnx_status.setObjectName("StatusPill")
        heading.addWidget(self.onnx_status, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(heading)

        self.path_label = QLabel("Selecciona un archivo .onnx para comenzar.")
        self.path_label.setObjectName("Muted")
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.open_button = QPushButton("Abrir modelo")
        self.open_button.setObjectName("PrimaryAction")
        self.inspect_button = QPushButton("Inspeccionar")
        self.export_button = QPushButton("Exportar snapshot JSON")
        self.register_button = QPushButton("Registrar modelo")
        self.inspect_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.register_button.setEnabled(False)
        for button in (self.open_button, self.inspect_button, self.export_button, self.register_button):
            actions.addWidget(button)
        layout.addLayout(actions)

        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(120)
        self.output.setPlaceholderText(
            "La estructura del grafo, las dimensiones y la procedencia aparecerán aquí."
        )
        layout.addWidget(self.output)
        root.addWidget(panel, 1)

        self.open_button.clicked.connect(self.choose_model)
        self.inspect_button.clicked.connect(self.inspect_model)
        self.export_button.clicked.connect(self.export_snapshot)
        self.register_button.clicked.connect(self.register_model)

    @staticmethod
    def _field(label: str, hint: str, control: QWidget) -> QFrame:
        container = QFrame()
        container.setObjectName("FieldBlock")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        caption = QLabel(label)
        caption.setObjectName("FieldLabel")
        helper = QLabel(hint)
        helper.setObjectName("FieldHint")
        layout.addWidget(caption)
        layout.addWidget(control)
        layout.addWidget(helper)
        return container

    @staticmethod
    def _metric(label: str, value: str) -> QFrame:
        card = QFrame()
        card.setObjectName("AdvisorMetric")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(5)
        caption = QLabel(label)
        caption.setObjectName("MetricCaption")
        value_label = QLabel(value)
        value_label.setObjectName("AdvisorMetricValue")
        value_label.setWordWrap(True)
        layout.addWidget(caption)
        layout.addWidget(value_label)
        card.value_label = value_label
        return card

    @staticmethod
    def _number_input(minimum: int, maximum: int, value: int) -> QSpinBox:
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(value)
        control.setMinimumHeight(40)
        control.setObjectName("AdvisorInput")
        control.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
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
            self.advisor_status.setText("REVISAR DATOS")
            return

        self.last_recommendation = recommendation
        self.export_proposal_button.setEnabled(True)
        hidden = " → ".join(str(width) for width in recommendation.hidden_layers) or "Sin capas ocultas"
        self.metric_architecture.value_label.setText(recommendation.architecture)
        self.metric_layers.value_label.setText(str(len(recommendation.hidden_layers)))
        self.metric_parameters.value_label.setText(f"{recommendation.estimated_parameters:,}")
        self.metric_confidence.value_label.setText(recommendation.confidence.upper())
        self.advisor_status.setText("PROPUESTA LISTA")
        self.result_hint.setText("Cálculo completado")

        lines = [
            f"Topología propuesta     {hidden}",
            f"Unidades de salida      {recommendation.output_units}",
            "",
            "CRITERIOS",
            *[f"• {item}" for item in recommendation.rationale],
        ]
        if recommendation.warnings:
            lines.extend(["", "ADVERTENCIAS", *[f"• {item}" for item in recommendation.warnings]])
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
        self.onnx_status.setText("MODELO SELECCIONADO")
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
        self.onnx_status.setText("INSPECCIÓN COMPLETA")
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
        QMessageBox.information(
            self, "Modelo registrado",
            f"Modelo #{record.id} guardado en el catálogo local.",
        )
