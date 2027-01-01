"""Local workspace and hardware diagnostics; no secrets are modified."""
import platform
from pathlib import Path

from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget
from core.hardware_profiler import HardwareProfiler


class SettingsPage(QWidget):
    def __init__(self):
        super().__init__()
        root = create_page_layout(self)
        title = QLabel("Settings & Hardware")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Diagnóstico local de hardware y capacidades. Lectura solamente.")
        subtitle.setObjectName("Muted")
        add_page_header_widgets(root, "SYSTEM DIAGNOSTICS", title, subtitle)
        self.refresh_button = QPushButton("Actualizar diagnóstico")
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
            profile = HardwareProfiler().analizar()
            self.output.setPlainText(
                f"Equipo: {profile.nombre_equipo}\nSistema: {profile.sistema_operativo} {profile.arquitectura}\n"
                f"CPU: {profile.cpu}\nNúcleos: {profile.nucleos_fisicos} físicos / {profile.nucleos_logicos} lógicos\n"
                f"RAM: {profile.ram_utilizada_gb:.2f} / {profile.ram_total_gb:.2f} GB "
                f"(disponible {profile.ram_disponible_gb:.2f} GB)\n"
                f"GPU: {profile.gpu_nombre or 'No detectada'}\nCUDA: {profile.cuda_disponible} "
                f"({profile.cuda_version or 'no disponible'})\n"
                f"VRAM: {profile.gpu_vram_gb:.2f} GB\nPyTorch: {profile.pytorch_disponible}\n"
                f"Disco: {profile.espacio_libre_gb:.2f} GB libres / {profile.espacio_total_gb:.2f} GB\n"
                f"ML disponible: {profile.soporta_ml}\nDL disponible: {profile.soporta_dl}\n"
                f"Híbrido disponible: {profile.soporta_hibrido}\n\n"
                "Recomendaciones:\n- " + "\n- ".join(profile.recomendaciones)
            )
        except Exception as error:
            self.output.setPlainText(f"Diagnóstico no disponible: {error}")
