"""Experiment history backed by the existing JSONL ExperimentTracker."""
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from core.experiment_tracker import ExperimentTracker
from desktop.ui.components import add_page_header_widgets, create_page_layout


class ExperimentsPage(QWidget):
    def __init__(self):
        super().__init__()
        root = create_page_layout(self)
        title = QLabel("Experiment Manager")
        subtitle = QLabel(
            "Consulta ejecuciones registradas, métricas, parámetros y artefactos "
            "en el historial local."
        )
        add_page_header_widgets(root, "EXPERIMENT TRACKING", title, subtitle)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(12)

        toolbar = QHBoxLayout()
        heading_group = QVBoxLayout()
        heading_group.setSpacing(3)
        heading = QLabel("Registro de experimentos")
        heading.setObjectName("PanelTitle")
        description = QLabel("Últimas 200 ejecuciones disponibles en el tracker local.")
        description.setObjectName("PanelDescription")
        heading_group.addWidget(heading)
        heading_group.addWidget(description)
        toolbar.addLayout(heading_group)
        toolbar.addStretch(1)

        self.refresh_button = QPushButton("Actualizar historial")
        self.refresh_button.setObjectName("SecondaryAction")
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)

        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "Los experimentos registrados aparecerán en esta área."
        )
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)

        self.refresh_button.clicked.connect(self.refresh)
        self.refresh()

    def refresh(self):
        try:
            records = ExperimentTracker().listar(limit=200)
        except Exception as error:
            self.output.setPlainText(f"No se pudo leer el historial: {error}")
            return
        if not records:
            self.output.setPlainText(
                "Todavía no hay experimentos registrados. Las nuevas ejecuciones "
                "de Training Center aparecerán aquí."
            )
            return
        lines = []
        for item in records:
            lines.append(
                f"ID: {item.get('id')}\nFecha: {item.get('created_at')}\n"
                f"Estado: {item.get('estado')}\nTarea/modelo: "
                f"{item.get('tarea')} / {item.get('modelo')}\n"
                f"Dataset: {item.get('dataset')}\nMétricas: {item.get('metricas')}\n"
                f"Artefactos: {item.get('artefactos')}\n{'-' * 72}"
            )
        self.output.setPlainText("\n".join(lines))
