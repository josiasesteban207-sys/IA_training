"""Honest placeholder for modules awaiting engine integration."""
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

class PlaceholderPage(QWidget):
    def __init__(self, title: str, description: str) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 26, 28, 28)
        heading = QLabel(title); heading.setObjectName("PageTitle")
        detail = QLabel(description); detail.setObjectName("Muted"); detail.setWordWrap(True)
        panel = QFrame(); panel.setObjectName("Panel")
        inner = QVBoxLayout(panel); inner.setContentsMargins(22, 20, 22, 20)
        status = QLabel("Módulo preparado · integración pendiente"); status.setObjectName("Accent")
        note = QLabel("Esta pantalla aún no ejecuta operaciones. Se conectará al motor existente mediante servicios y workers, sin duplicar su lógica.")
        note.setObjectName("Muted"); note.setWordWrap(True)
        inner.addWidget(status); inner.addWidget(note); inner.addStretch(1)
        layout.addWidget(heading); layout.addWidget(detail); layout.addSpacing(18); layout.addWidget(panel, 1)
