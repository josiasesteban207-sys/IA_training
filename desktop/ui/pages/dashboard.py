"""Research overview with live, read-only workstation indicators."""
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout, QWidget

from desktop.core.hardware_service import read_hardware_snapshot
from desktop.ui.components import add_page_header_widgets, create_page_layout


class MetricCard(QFrame):
    def __init__(self, title: str, value: str, detail: str) -> None:
        super().__init__()
        self.setObjectName("MetricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(7)

        caption = QLabel(title.upper())
        caption.setObjectName("MetricCaption")
        self.value = QLabel(value)
        self.value.setObjectName("MetricValue")
        self.detail = QLabel(detail)
        self.detail.setObjectName("Muted")
        self.detail.setWordWrap(True)

        layout.addWidget(caption)
        layout.addWidget(self.value)
        layout.addWidget(self.detail)


class DashboardPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        root = create_page_layout(self)
        title = QLabel("Research overview")
        subtitle = QLabel(
            "Resumen de la estación de trabajo y disponibilidad del entorno. "
            "Esta vista es de solo lectura y no inicia procesos de entrenamiento."
        )
        add_page_header_widgets(root, "WORKSPACE OVERVIEW", title, subtitle)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(14)
        metrics.setVerticalSpacing(14)
        self.cpu = MetricCard("CPU", "—", "Uso del procesador")
        self.ram = MetricCard("Memoria RAM", "—", "Memoria utilizada")
        self.torch = MetricCard("PyTorch", "—", "Paquete detectado, no inicializado")
        self.workspace = MetricCard("Workspace", "LOCAL", "AI_TRAINER Core")
        for index, card in enumerate((self.cpu, self.ram, self.torch, self.workspace)):
            metrics.addWidget(card, index // 2, index % 2)
        root.addLayout(metrics)

        panel = QFrame()
        panel.setObjectName("Panel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(20, 18, 20, 18)
        panel_layout.setSpacing(8)
        heading = QLabel("Estado de la estación")
        heading.setObjectName("PanelTitle")
        self.status = QLabel("Consultando recursos…")
        self.status.setObjectName("PanelDescription")
        self.status.setWordWrap(True)
        panel_layout.addWidget(heading)
        panel_layout.addWidget(self.status)
        root.addWidget(panel)
        root.addStretch(1)

        self.refresh()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(3000)

    def refresh(self) -> None:
        try:
            data = read_hardware_snapshot()
        except Exception as exc:
            self.status.setText(f"Monitorización no disponible: {exc}")
            return
        self.cpu.value.setText(f"{data.cpu_percent:.0f}%")
        self.ram.value.setText(f"{data.memory_percent:.0f}%")
        self.ram.detail.setText(
            f"{data.memory_used_gb:.1f} / {data.memory_total_gb:.1f} GB"
        )
        self.torch.value.setText(
            "INSTALADO" if data.torch_installed else "NO DETECTADO"
        )
        self.status.setText(
            "Monitorización activa · solo lectura · "
            "sin entrenamiento iniciado desde esta pantalla."
        )
