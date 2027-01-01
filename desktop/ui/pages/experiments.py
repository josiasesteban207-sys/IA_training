"""Experiment history backed by the existing JSONL ExperimentTracker."""
from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget
from core.experiment_tracker import ExperimentTracker


class ExperimentsPage(QWidget):
    def __init__(self):
        super().__init__()
        root = create_page_layout(self)
        title = QLabel("Experiment Manager")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Historial local de ejecuciones, métricas, parámetros y artefactos.")
        subtitle.setObjectName("Muted")
        add_page_header_widgets(root, "EXPERIMENT TRACKING", title, subtitle)
        self.refresh_button = QPushButton("Actualizar historial")
        self.refresh_button.setObjectName("PrimaryAction")
        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        root.addWidget(self.refresh_button)
        root.addWidget(self.output, 1)
        self.refresh_button.clicked.connect(self.refresh)
        self.refresh()

    def refresh(self):
        try:
            records = ExperimentTracker().listar(limit=200)
        except Exception as error:
            self.output.setPlainText(f"No se pudo leer el historial: {error}")
            return
        if not records:
            self.output.setPlainText("Todavía no hay experimentos registrados. Las nuevas ejecuciones de Training Center aparecerán aquí.")
            return
        lines = []
        for item in records:
            lines.append(
                f"ID: {item.get('id')}\nFecha: {item.get('created_at')}\n"
                f"Estado: {item.get('estado')}\nTarea/modelo: {item.get('tarea')} / {item.get('modelo')}\n"
                f"Dataset: {item.get('dataset')}\nMétricas: {item.get('metricas')}\n"
                f"Artefactos: {item.get('artefactos')}\n{'-' * 72}"
            )
        self.output.setPlainText("\n".join(lines))
