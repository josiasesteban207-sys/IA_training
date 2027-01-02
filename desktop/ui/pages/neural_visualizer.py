"""Inspect architecture reports and launch the evidence-backed Neural Field viewer."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QTextEdit, QVBoxLayout, QWidget,
)

from desktop.ui.components import add_page_header_widgets, create_page_layout


class NeuralVisualizerPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.snapshot_path: Path | None = None
        self.architecture_path: Path | None = None
        root = create_page_layout(self)
        title = QLabel("Neural Visualizer")
        subtitle = QLabel(
            "Inspecciona reportes de arquitectura Transformer, revisa topologías CNN "
            "y abre el visor Neural Field para snapshots con datos de estructura o activación."
        )
        add_page_header_widgets(root, "MODEL VISUALIZATION", title, subtitle)

        viewer_panel = QFrame()
        viewer_panel.setObjectName("Panel")
        viewer_layout = QVBoxLayout(viewer_panel)
        viewer_layout.setContentsMargins(22, 18, 22, 20)
        viewer_layout.setSpacing(12)
        eyebrow = QLabel("NEURAL FIELD VIEWER")
        eyebrow.setObjectName("SectionEyebrow")
        heading = QLabel("Abrir una visualización")
        heading.setObjectName("SectionTitle")
        description = QLabel(
            "Selecciona un snapshot JSON válido. El visor representa los datos "
            "disponibles y no inventa pesos ni activaciones ausentes."
        )
        description.setObjectName("PanelDescription")
        description.setWordWrap(True)
        viewer_layout.addWidget(eyebrow)
        viewer_layout.addWidget(heading)
        viewer_layout.addWidget(description)
        self.path_label = QLabel("Ningún snapshot seleccionado")
        self.path_label.setObjectName("StatusPill")
        self.path_label.setWordWrap(True)
        viewer_layout.addWidget(self.path_label)
        viewer_actions = QHBoxLayout()
        self.choose_button = QPushButton("Seleccionar snapshot JSON")
        self.choose_button.setObjectName("SecondaryAction")
        self.viewer_button = QPushButton("Abrir Neural Field Viewer")
        self.viewer_button.setObjectName("PrimaryAction")
        self.viewer_button.setEnabled(False)
        viewer_actions.addWidget(self.choose_button)
        viewer_actions.addWidget(self.viewer_button)
        viewer_actions.addStretch(1)
        viewer_layout.addLayout(viewer_actions)
        root.addWidget(viewer_panel)

        inspector_panel = QFrame()
        inspector_panel.setObjectName("Panel")
        inspector_layout = QVBoxLayout(inspector_panel)
        inspector_layout.setContentsMargins(22, 18, 22, 20)
        inspector_layout.setSpacing(12)
        inspector_eyebrow = QLabel("ARCHITECTURE INSPECTOR")
        inspector_eyebrow.setObjectName("SectionEyebrow")
        inspector_title = QLabel("Inspección de arquitectura")
        inspector_title.setObjectName("SectionTitle")
        inspector_description = QLabel(
            "Abre el architecture.json generado por el entrenamiento LLM para revisar "
            "dimensiones Transformer, parámetros y configuración LoRA. La lectura es local."
        )
        inspector_description.setObjectName("PanelDescription")
        inspector_description.setWordWrap(True)
        inspector_layout.addWidget(inspector_eyebrow)
        inspector_layout.addWidget(inspector_title)
        inspector_layout.addWidget(inspector_description)
        self.architecture_label = QLabel("Ningún reporte seleccionado")
        self.architecture_label.setObjectName("StatusPill")
        self.architecture_label.setWordWrap(True)
        inspector_layout.addWidget(self.architecture_label)
        inspector_actions = QHBoxLayout()
        self.choose_architecture_button = QPushButton("Abrir architecture.json")
        self.choose_architecture_button.setObjectName("SecondaryAction")
        inspector_actions.addWidget(self.choose_architecture_button)
        inspector_actions.addStretch(1)
        inspector_layout.addLayout(inspector_actions)
        self.architecture_output = QTextEdit()
        self.architecture_output.setObjectName("TechnicalOutput")
        self.architecture_output.setReadOnly(True)
        self.architecture_output.setMinimumHeight(170)
        self.architecture_output.setPlaceholderText("El resumen de la arquitectura aparecerá aquí.")
        inspector_layout.addWidget(self.architecture_output)
        root.addWidget(inspector_panel, 1)

        self.choose_button.clicked.connect(self.choose_snapshot)
        self.viewer_button.clicked.connect(self.open_viewer)
        self.choose_architecture_button.clicked.connect(self.choose_architecture_report)

    def choose_snapshot(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar snapshot", "", "JSON (*.json)"
        )
        if not filename:
            return
        self.snapshot_path = Path(filename)
        self.path_label.setText(str(self.snapshot_path))
        self.viewer_button.setEnabled(True)

    def open_viewer(self) -> None:
        viewer = (
            Path(__file__).resolve().parents[3]
            / "core" / "visualization" / "neural_field" / "viewer.html"
        )
        if not viewer.is_file():
            QMessageBox.critical(
                self, "Visor no encontrado",
                f"No existe el visor esperado:\n{viewer}",
            )
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(viewer))):
            QMessageBox.warning(
                self, "No se pudo abrir",
                "El sistema no pudo abrir el visor en el navegador predeterminado.",
            )

    def choose_architecture_report(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Abrir reporte de arquitectura", "", "JSON (*.json)"
        )
        if not filename:
            return
        path = Path(filename)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("El reporte debe contener un objeto JSON.")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            QMessageBox.critical(self, "Reporte no válido", str(error))
            return
        self.architecture_path = path
        self.architecture_label.setText(str(path))
        self.architecture_output.setPlainText(self._format_architecture(payload))

    @staticmethod
    def _format_architecture(payload: dict) -> str:
        if payload.get("family") == "dl":
            architecture = payload.get("architecture", {})
            if not isinstance(architecture, dict):
                architecture = {}
            return "\\n".join((
                "CONVOLUTIONAL NETWORK REPORT",
                f"Architecture: {architecture.get('name', 'not reported')}",
                f"Channels: {architecture.get('channels', 'not reported')}",
                f"Batch normalization: {architecture.get('batch_norm', 'not reported')}",
                f"Dropout: {architecture.get('dropout', 'not reported')}",
                f"Input resolution: {payload.get('image_size', 'not reported')}",
                f"Classes: {payload.get('class_names', 'not reported')}",
                f"Parameters: {payload.get('parameter_count', 'not reported'):,}" if isinstance(payload.get("parameter_count"), int) else f"Parameters: {payload.get('parameter_count', 'not reported')}",
                f"Best epoch: {payload.get('best_epoch', 'not reported')}",
                f"Metrics: {payload.get('metrics', 'not reported')}",
                f"Device: {payload.get('device', 'not reported')} · Precision: {payload.get('precision', 'not reported')}",
            ))
        lines = [
            "TRANSFORMER ARCHITECTURE REPORT",
            f"Family: {payload.get('family', 'unknown')}",
            f"Model type: {payload.get('model_type', 'not reported')}",
            f"Architecture: {payload.get('architectures', 'not reported')}",
            f"Hidden size: {payload.get('hidden_size', payload.get('n_embd', 'not reported'))}",
            f"Layers: {payload.get('num_hidden_layers', payload.get('n_layer', 'not reported'))}",
            f"Attention heads: {payload.get('num_attention_heads', payload.get('n_head', 'not reported'))}",
            f"KV heads: {payload.get('num_key_value_heads', 'not reported')}",
            f"Intermediate size: {payload.get('intermediate_size', payload.get('n_inner', 'not reported'))}",
            f"Context capacity: {payload.get('max_position_embeddings', payload.get('n_positions', 'not reported'))}",
            f"Vocabulary: {payload.get('vocab_size', 'not reported')}",
            "",
            "PARAMETERS",
            f"Total: {payload.get('total_parameters', 'not reported'):,}" if isinstance(payload.get("total_parameters"), int) else f"Total: {payload.get('total_parameters', 'not reported')}",
            f"Trainable: {payload.get('trainable_parameters', 'not reported'):,}" if isinstance(payload.get("trainable_parameters"), int) else f"Trainable: {payload.get('trainable_parameters', 'not reported')}",
            f"Frozen: {payload.get('frozen_parameters', 'not reported'):,}" if isinstance(payload.get("frozen_parameters"), int) else f"Frozen: {payload.get('frozen_parameters', 'not reported')}",
            "",
            "FINE-TUNING",
        ]
        fine_tuning = payload.get("fine_tuning")
        if isinstance(fine_tuning, dict):
            lines.extend(f"{key}: {value}" for key, value in fine_tuning.items())
        else:
            lines.append("No fine-tuning metadata in this report.")
        lines.extend(("", "PROVENANCE", f"Weights source: {payload.get('weights_source', 'not reported')}"))
        return "\n".join(lines)
