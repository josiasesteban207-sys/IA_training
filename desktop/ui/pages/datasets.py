"""Read-only dataset profiling UI backed by the existing core profiler."""
from PySide6.QtWidgets import QFileDialog, QFrame, QLabel, QMessageBox, QPushButton, QTextEdit, QVBoxLayout, QWidget
from core.dataset_profiler import DatasetProfiler


class DatasetsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.dataset_path = None
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 26, 28, 28)
        title = QLabel("Dataset Manager")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Perfilado local, validación de archivos y detección de duplicados. No modifica el dataset.")
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        self.choose_button = QPushButton("Seleccionar carpeta de dataset")
        self.profile_button = QPushButton("Analizar dataset")
        self.profile_button.setEnabled(False)
        self.path_label = QLabel("Ningún dataset seleccionado")
        self.path_label.setObjectName("Muted")
        self.path_label.setWordWrap(True)
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("El resumen del dataset aparecerá aquí.")
        layout.addWidget(self.choose_button)
        layout.addWidget(self.path_label)
        layout.addWidget(self.profile_button)
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)
        self.choose_button.clicked.connect(self.choose_dataset)
        self.profile_button.clicked.connect(self.profile_dataset)

    def choose_dataset(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Seleccionar dataset")
        if not path:
            return
        self.dataset_path = path
        self.path_label.setText(path)
        self.profile_button.setEnabled(True)

    def profile_dataset(self) -> None:
        if not self.dataset_path:
            return
        try:
            profile = DatasetProfiler().analizar(self.dataset_path)
        except Exception as error:
            QMessageBox.critical(self, "No se pudo analizar", str(error))
            return
        self.output.setPlainText(
            f"Tipo detectado: {profile.tipo}\nArchivos: {profile.total_archivos}\n"
            f"Válidos: {profile.archivos_validos}\nCorruptos: {profile.archivos_corruptos}\n"
            f"Duplicados: {profile.duplicados}\nTamaño validado: {profile.tamano_bytes:,} bytes\n"
            f"Extensiones: {profile.extensiones}\nClases: {profile.clases}\n\n"
            "El análisis es de solo lectura. No elimina duplicados ni archivos corruptos."
        )
