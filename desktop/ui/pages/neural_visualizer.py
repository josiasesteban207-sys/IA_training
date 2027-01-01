"""Launch the existing evidence-backed Neural Field browser viewer."""
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget


class NeuralVisualizerPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.snapshot_path: Path | None = None
        root = create_page_layout(self)
        title = QLabel("Neural Visualizer")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Visor 3D/4D existente. Importa snapshots JSON exportados desde Model Studio o desde los adaptadores de entrenamiento.")
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        self.path_label = QLabel("Ningún snapshot seleccionado")
        self.path_label.setObjectName("Muted")
        self.path_label.setWordWrap(True)
        self.choose_button = QPushButton("Seleccionar snapshot JSON")
        self.choose_button.setObjectName("SecondaryAction")
        self.viewer_button = QPushButton("Abrir Neural Field Viewer")
        self.viewer_button.setObjectName("PrimaryAction")
        self.viewer_button.setEnabled(False)
        self.help_label = QLabel(
            "Al abrir el visor en el navegador, carga el mismo archivo JSON desde el selector del visor. "
            "El visor no entrena modelos y solo representa los datos contenidos en el snapshot."
        )
        self.help_label.setObjectName("Muted")
        self.help_label.setWordWrap(True)
        add_page_header_widgets(root, "MODEL VISUALIZATION", title, subtitle)
        root.addSpacing(14)
        root.addWidget(self.choose_button)
        root.addWidget(self.path_label)
        root.addWidget(self.viewer_button)
        root.addWidget(self.help_label)
        root.addStretch(1)
        self.choose_button.clicked.connect(self.choose_snapshot)
        self.viewer_button.clicked.connect(self.open_viewer)

    def choose_snapshot(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Seleccionar snapshot", "", "JSON (*.json)")
        if not filename:
            return
        self.snapshot_path = Path(filename)
        self.path_label.setText(str(self.snapshot_path))
        self.viewer_button.setEnabled(True)

    def open_viewer(self) -> None:
        viewer = Path(__file__).resolve().parents[3] / "core" / "visualization" / "neural_field" / "viewer.html"
        if not viewer.is_file():
            QMessageBox.critical(self, "Visor no encontrado", f"No existe el visor esperado:\n{viewer}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(viewer))):
            QMessageBox.warning(self, "No se pudo abrir", "El sistema no pudo abrir el visor en el navegador predeterminado.")
