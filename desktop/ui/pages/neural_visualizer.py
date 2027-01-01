"""Launch the existing evidence-backed Neural Field browser viewer."""
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QVBoxLayout, QWidget,
)

from desktop.ui.components import add_page_header_widgets, create_page_layout


class NeuralVisualizerPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.snapshot_path: Path | None = None
        root = create_page_layout(self)
        title = QLabel("Neural Visualizer")
        subtitle = QLabel(
            "Explora snapshots de arquitectura exportados desde Model Studio "
            "o desde adaptadores de entrenamiento. El visor representa los datos "
            "disponibles, no genera pesos ni activaciones ausentes."
        )
        add_page_header_widgets(root, "MODEL VISUALIZATION", title, subtitle)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)

        eyebrow = QLabel("NEURAL FIELD VIEWER")
        eyebrow.setObjectName("SectionEyebrow")
        heading = QLabel("Abrir una visualización")
        heading.setObjectName("SectionTitle")
        description = QLabel(
            "Selecciona un snapshot JSON válido. Después podrás abrir el visor "
            "local en el navegador y cargar allí el mismo archivo."
        )
        description.setObjectName("PanelDescription")
        description.setWordWrap(True)
        layout.addWidget(eyebrow)
        layout.addWidget(heading)
        layout.addWidget(description)

        self.path_label = QLabel("Ningún snapshot seleccionado")
        self.path_label.setObjectName("StatusPill")
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.choose_button = QPushButton("Seleccionar snapshot JSON")
        self.choose_button.setObjectName("SecondaryAction")
        self.viewer_button = QPushButton("Abrir Neural Field Viewer")
        self.viewer_button.setObjectName("PrimaryAction")
        self.viewer_button.setEnabled(False)
        actions.addWidget(self.choose_button)
        actions.addWidget(self.viewer_button)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.help_label = QLabel(
            "El visor no entrena modelos y solo representa la información contenida "
            "en el snapshot seleccionado."
        )
        self.help_label.setObjectName("Muted")
        self.help_label.setWordWrap(True)
        layout.addWidget(self.help_label)
        root.addWidget(panel)
        root.addStretch(1)

        self.choose_button.clicked.connect(self.choose_snapshot)
        self.viewer_button.clicked.connect(self.open_viewer)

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
