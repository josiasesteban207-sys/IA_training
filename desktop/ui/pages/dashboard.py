"""Dashboard with live read-only CPU and RAM metrics."""
from PySide6.QtCore import QTimer
from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout, QWidget
from desktop.core.hardware_service import read_hardware_snapshot

class MetricCard(QFrame):
    def __init__(self, title: str, value: str, detail: str) -> None:
        super().__init__(); self.setObjectName("MetricCard")
        layout=QVBoxLayout(self); layout.setContentsMargins(18,16,18,16)
        caption=QLabel(title.upper()); caption.setObjectName("Muted")
        self.value=QLabel(value); self.value.setObjectName("MetricValue")
        self.detail=QLabel(detail); self.detail.setObjectName("Muted")
        layout.addWidget(caption); layout.addWidget(self.value); layout.addWidget(self.detail)

class DashboardPage(QWidget):
    def __init__(self) -> None:
        super().__init__(); root = create_page_layout(self)
        title=QLabel("Research overview"); title.setObjectName("PageTitle")
        subtitle=QLabel("Estado local de la estación. Lectura de recursos sin iniciar entrenamientos."); subtitle.setObjectName("Muted"); subtitle.setWordWrap(True)
        add_page_header_widgets(root, "WORKSPACE OVERVIEW", title, subtitle); root.addSpacing(20)
        grid=QGridLayout(); grid.setSpacing(14)
        self.cpu=MetricCard("CPU","—","Uso del procesador")
        self.ram=MetricCard("Memoria RAM","—","Memoria utilizada")
        self.torch=MetricCard("PyTorch","—","Paquete detectado, no inicializado")
        self.workspace=MetricCard("Workspace","LOCAL","AI_TRAINER Core")
        for i,card in enumerate((self.cpu,self.ram,self.torch,self.workspace)): grid.addWidget(card,i//2,i%2)
        root.addLayout(grid); root.addSpacing(16)
        panel=QFrame(); panel.setObjectName("Panel"); inner=QVBoxLayout(panel); inner.setContentsMargins(18,16,18,16)
        heading=QLabel("Sistema"); heading.setObjectName("Accent")
        self.status=QLabel("Consultando recursos…"); self.status.setObjectName("Muted"); self.status.setWordWrap(True)
        inner.addWidget(heading); inner.addWidget(self.status); root.addWidget(panel); root.addStretch(1)
        self.refresh(); self.timer=QTimer(self); self.timer.timeout.connect(self.refresh); self.timer.start(3000)

    def refresh(self) -> None:
        try: data=read_hardware_snapshot()
        except Exception as exc:
            self.status.setText(f"Monitorización no disponible: {exc}"); return
        self.cpu.value.setText(f"{data.cpu_percent:.0f}%")
        self.ram.value.setText(f"{data.memory_percent:.0f}%")
        self.ram.detail.setText(f"{data.memory_used_gb:.1f} / {data.memory_total_gb:.1f} GB")
        self.torch.value.setText("INSTALADO" if data.torch_installed else "NO DETECTADO")
        self.status.setText("Monitorización activa · solo lectura · sin entrenamiento iniciado desde esta pantalla.")
