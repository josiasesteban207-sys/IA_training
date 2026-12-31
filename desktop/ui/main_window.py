"""Main window and sidebar navigation."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget, QStatusBar, QVBoxLayout, QWidget
from desktop.ui.pages.dashboard import DashboardPage
from desktop.ui.pages.placeholder_page import PlaceholderPage
from desktop.ui.theme import STYLESHEET


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI_TRAINER Desktop")
        self.resize(1280, 820)
        self.setMinimumSize(960, 640)
        self.setStyleSheet(STYLESHEET)

        shell = QWidget()
        outer = QVBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(238)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 24, 16, 18)
        side.setSpacing(8)
        brand = QLabel("AI_TRAINER")
        brand.setObjectName("Brand")
        eyebrow = QLabel("DESKTOP RESEARCH")
        eyebrow.setObjectName("Eyebrow")
        side.addWidget(brand)
        side.addWidget(eyebrow)
        side.addSpacing(26)

        self.stack = QStackedWidget()
        self.nav_buttons: list[QPushButton] = []
        pages = [
            ("Overview", DashboardPage()),
            ("Model Studio", PlaceholderPage("Model Studio", "Carga e inspección de arquitecturas PyTorch, Scikit-learn y ONNX.")),
            ("Training Center", PlaceholderPage("Training Center", "Configuración y supervisión de entrenamientos mediante workers desacoplados.")),
            ("Datasets", PlaceholderPage("Dataset Manager", "Exploración, validación y preparación reproducible de datasets.")),
            ("Evaluation", PlaceholderPage("Evaluation", "Métricas, reportes y comparación de experimentos.")),
            ("Neural Visualizer", PlaceholderPage("Neural Visualizer", "Integración del visualizador 3D/4D existente en el PR #32.")),
            ("Settings", PlaceholderPage("Settings", "Preferencias de la aplicación y configuración del workspace.")),
        ]
        for index, (name, page) in enumerate(pages):
            self.stack.addWidget(page)
            button = QPushButton(name)
            button.setObjectName("NavButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, page_index=index: self.navigate(page_index))
            self.nav_buttons.append(button)
            side.addWidget(button)

        side.addStretch(1)
        footer = QLabel("LOCAL WORKSPACE\\nAI_TRAINER · 0.1.0")
        footer.setObjectName("Muted")
        side.addWidget(footer)
        row.addWidget(sidebar)
        row.addWidget(self.stack, 1)
        outer.addWidget(body)
        self.setCentralWidget(shell)

        status = QStatusBar()
        status.showMessage("Desktop inicializado · Core existente preservado")
        self.setStatusBar(status)
        self.navigate(0)

    def navigate(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for button_index, button in enumerate(self.nav_buttons):
            button.setChecked(button_index == index)
