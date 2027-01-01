"""Read-only dataset profiling and safe single-file intake UI."""
from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QTextEdit, QVBoxLayout, QWidget,
)

from core.dataset_profiler import DatasetProfiler
from core.datasets.intake import DataIntakeService


class DatasetsPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.dataset_path = None
        self.intake_path = None
        root = create_page_layout(self)
        title = QLabel("Dataset Manager")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Perfilado local y preflight de compatibilidad. Los archivos originales "
            "se mantienen intactos; no se ejecutan, extraen ni suben automáticamente."
        )
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        add_page_header_widgets(root, "DATA MANAGEMENT", title, subtitle)
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(13)
        section = QLabel("INGESTA Y PERFILADO")
        section.setObjectName("SectionEyebrow")
        layout.addWidget(section)
        actions = QHBoxLayout()
        actions.setSpacing(9)
        self.choose_button = QPushButton("Seleccionar carpeta de dataset")
        self.choose_button.setObjectName("SecondaryAction")
        self.profile_button = QPushButton("Analizar carpeta")
        self.profile_button.setObjectName("PrimaryAction")
        self.profile_button.setEnabled(False)
        self.intake_button = QPushButton("Inspeccionar archivo local")
        self.intake_button.setObjectName("SecondaryAction")
        actions.addWidget(self.choose_button)
        actions.addWidget(self.profile_button)
        actions.addWidget(self.intake_button)
        layout.addLayout(actions)
        self.path_label = QLabel("Ningún dataset seleccionado")
        self.path_label.setObjectName("Muted")
        self.path_label.setWordWrap(True)
        self.intake_label = QLabel("Sin archivo individual seleccionado")
        self.intake_label.setObjectName("Muted")
        self.intake_label.setWordWrap(True)
        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        self.output.setPlaceholderText(
            "El perfilado de carpetas o el preflight de archivos aparecerá aquí."
        )
        layout.addWidget(self.path_label)
        layout.addWidget(self.intake_label)
        output_heading = QLabel("INFORME DE VALIDACIÓN")
        output_heading.setObjectName("SectionEyebrow")
        layout.addWidget(output_heading)
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)
        self.choose_button.clicked.connect(self.choose_dataset)
        self.profile_button.clicked.connect(self.profile_dataset)
        self.intake_button.clicked.connect(self.choose_intake_file)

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
        try:
            intake = DataIntakeService().inspect(self.dataset_path)
            families = ", ".join(intake.candidate_families) or "Ninguna asignación automática"
            intake_summary = (
                f"\nPreflight de ingesta: {intake.detected_format}\n"
                f"Familias candidatas: {families}\n"
                f"Archivos rechazados: {intake.rejected_files}\n"
                f"SHA-256 del conjunto: {intake.dataset_sha256}\n"
                + "\n".join(f"Advertencia: {warning}" for warning in intake.warnings)
            )
        except Exception as error:
            intake_summary = f"\nPreflight de ingesta no disponible: {error}"
        self.output.setPlainText(
            f"Tipo detectado: {profile.tipo}\nArchivos: {profile.total_archivos}\n"
            f"Válidos: {profile.archivos_validos}\nCorruptos: {profile.archivos_corruptos}\n"
            f"Duplicados: {profile.duplicados}\nTamaño validado: {profile.tamano_bytes:,} bytes\n"
            f"Extensiones: {profile.extensiones}\nClases: {profile.clases}\n"
            f"{intake_summary}\n\n"
            "El análisis es de solo lectura. No elimina, ejecuta, extrae ni sube archivos."
        )

    def choose_intake_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Inspeccionar archivo local",
            "",
            "Datos compatibles (*.csv *.json *.jsonl *.txt *.md *.jpg *.jpeg *.png *.bmp *.webp *.onnx);;Todos los archivos (*)",
        )
        if not filename:
            return
        self.inspect_file(filename)

    def inspect_file(self, filename: str | None = None) -> None:
        selected = filename or self.intake_path
        if not selected:
            return
        self.intake_path = selected
        self.intake_label.setText(selected)
        try:
            report = DataIntakeService().inspect(selected)
        except Exception as error:
            QMessageBox.critical(self, "No se pudo inspeccionar", str(error))
            return

        families = ", ".join(report.candidate_families) or "Ninguna asignación automática"
        lines = [
            f"Formato detectado: {report.detected_format}",
            f"Familias candidatas: {families}",
            f"Archivos: {report.total_files}",
            f"Válidos: {report.valid_files}",
            f"Rechazados: {report.rejected_files}",
            f"Tamaño total: {report.total_bytes:,} bytes",
            f"SHA-256 del conjunto: {report.dataset_sha256}",
            "",
            "Archivos:",
        ]
        lines.extend(
            f"• {item.relative_path} · {item.format} · {item.size_bytes:,} bytes · "
            f"{'válido' if item.valid else 'rechazado'}"
            + (f" · {item.error}" if item.error else "")
            for item in report.files
        )
        if report.warnings:
            lines.extend(["", "Advertencias:", *[f"• {warning}" for warning in report.warnings]])
        lines.extend([
            "",
            "Este preflight no inicia entrenamiento. El motor seleccionado debe volver "
            "a validar el dataset antes de ejecutar."
        ])
        self.output.setPlainText("\n".join(lines))
