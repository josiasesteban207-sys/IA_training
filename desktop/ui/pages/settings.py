"""Local workspace and hardware diagnostics; no secrets are modified."""
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from core.hardware_profiler import HardwareProfiler
from desktop.ui.components import add_page_header_widgets, create_page_layout


class SettingsPage(QWidget):
    def __init__(self):
        super().__init__()
        root = create_page_layout(self)
        title = QLabel("Settings & Hardware")
        subtitle = QLabel(
            "Diagnóstico de recursos locales y capacidades detectadas. "
            "Las comprobaciones de esta pantalla son de solo lectura."
        )
        add_page_header_widgets(root, "SYSTEM DIAGNOSTICS", title, subtitle)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(12)

        toolbar = QHBoxLayout()
        heading_group = QVBoxLayout()
        heading_group.setSpacing(3)
        heading = QLabel("Perfil del sistema")
        heading.setObjectName("PanelTitle")
        description = QLabel(
            "CPU, memoria, GPU, CUDA, PyTorch, almacenamiento y capacidades de ejecución."
        )
        description.setObjectName("PanelDescription")
        heading_group.addWidget(heading)
        heading_group.addWidget(description)
        toolbar.addLayout(heading_group)
        toolbar.addStretch(1)

        self.refresh_button = QPushButton("Actualizar diagnóstico")
        self.refresh_button.setObjectName("SecondaryAction")
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)

        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)

        self.refresh_button.clicked.connect(self.refresh)
        self.refresh()

    def refresh(self):
        try:
            profile = HardwareProfiler().analizar()
            self.output.setPlainText(
                f"Equipo: {profile.nombre_equipo}\n"
                f"Sistema: {profile.sistema_operativo} {profile.arquitectura}\n"
                f"CPU: {profile.cpu}\n"
                f"Núcleos: {profile.nucleos_fisicos} físicos / "
                f"{profile.nucleos_logicos} lógicos\n"
                f"RAM: {profile.ram_utilizada_gb:.2f} / {profile.ram_total_gb:.2f} GB "
                f"(disponible {profile.ram_disponible_gb:.2f} GB)\n"
                f"GPU: {profile.gpu_nombre or 'No detectada'}\n"
                f"CUDA: {profile.cuda_disponible} "
                f"({profile.cuda_version or 'no disponible'})\n"
                f"VRAM: {profile.gpu_vram_gb:.2f} GB\n"
                f"PyTorch: {profile.pytorch_disponible}\n"
                f"Disco: {profile.espacio_libre_gb:.2f} GB libres / "
                f"{profile.espacio_total_gb:.2f} GB\n"
                f"ML disponible: {profile.soporta_ml}\n"
                f"DL disponible: {profile.soporta_dl}\n"
                f"Híbrido disponible: {profile.soporta_hibrido}\n\n"
                f"Recomendaciones:\n"
                + ("\n".join(f"• {item}" for item in profile.recomendaciones)
                   if profile.recomendaciones else "Sin recomendaciones adicionales.")
            )
        except Exception as error:
            self.output.setPlainText(f"No se pudo obtener el diagnóstico: {error}")
