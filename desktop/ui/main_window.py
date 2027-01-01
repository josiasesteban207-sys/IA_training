"""Main application shell and grouped navigation for AI_TRAINER 2.0."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QStackedWidget, QStatusBar, QVBoxLayout, QWidget,
)

from desktop.ui.pages.dashboard import DashboardPage
from desktop.ui.pages.datasets import DatasetsPage
from desktop.ui.pages.evaluation import EvaluationPage
from desktop.ui.pages.experiments import ExperimentsPage
from desktop.ui.pages.model_studio import ModelStudioPage
from desktop.ui.pages.neural_visualizer import NeuralVisualizerPage
from desktop.ui.pages.research_lab import ResearchLabPage
from desktop.ui.pages.settings import SettingsPage
from desktop.ui.pages.training_center import TrainingCenterPage
from desktop.ui.theme import STYLESHEET


class MainWindow(QMainWindow):
    """Persistent workspace shell. Every destination is instantiated here."""

    NAVIGATION = (
        ("WORKSPACE", (("Overview", DashboardPage),)),
        ("BUILD", (("Model Studio", ModelStudioPage), ("Training Center", TrainingCenterPage))),
        ("DATA & QUALITY", (("Datasets", DatasetsPage), ("Evaluation", EvaluationPage))),
        ("INSIGHT", (("Neural Visualizer", NeuralVisualizerPage),
                     ("Experiment Manager", ExperimentsPage),
                     ("Research Lab", ResearchLabPage))),
        ("SYSTEM", (("Settings & Hardware", SettingsPage),)),
    )

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI_TRAINER 2.0")
        self.resize(1500, 960)
        self.setMinimumSize(1080, 700)
        self.setStyleSheet(STYLESHEET)

        shell = QWidget()
        outer = QVBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QWidget()
        body_row = QHBoxLayout(body)
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(272)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(18, 24, 18, 18)
        side.setSpacing(4)

        brand = QLabel("AI_TRAINER")
        brand.setObjectName("Brand")
        eyebrow = QLabel("INTELLIGENCE WORKSPACE")
        eyebrow.setObjectName("Eyebrow")
        side.addWidget(brand)
        side.addWidget(eyebrow)
        side.addSpacing(18)

        self.stack = QStackedWidget()
        self.page_names: list[str] = []
        self.nav_buttons: list[QPushButton] = []
        self.pages: list[QWidget] = []

        for group_name, destinations in self.NAVIGATION:
            group_label = QLabel(group_name)
            group_label.setObjectName("NavSection")
            side.addWidget(group_label)
            for page_name, page_type in destinations:
                page = page_type()
                self.page_names.append(page_name)
                self.pages.append(page)
                self.stack.addWidget(page)

                button = QPushButton(page_name)
                button.setObjectName("NavButton")
                button.setCheckable(True)
                button.setCursor(Qt.CursorShape.PointingHandCursor)
                button.clicked.connect(
                    lambda checked=False, page_index=len(self.nav_buttons):
                    self.navigate(page_index)
                )
                self.nav_buttons.append(button)
                side.addWidget(button)

        side.addStretch(1)
        footer = QLabel("LOCAL-FIRST\nAI_TRAINER 2.0")
        footer.setObjectName("Muted")
        side.addWidget(footer)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar_layout = QHBoxLayout(topbar)
        topbar_layout.setContentsMargins(30, 16, 30, 16)
        self.section_label = QLabel("Overview")
        self.section_label.setObjectName("TopBarTitle")
        topbar_layout.addWidget(self.section_label)
        topbar_layout.addStretch(1)
        build_tag = QLabel("AI LAB  /  2.0")
        build_tag.setObjectName("BuildTag")
        topbar_layout.addWidget(build_tag)

        content_layout.addWidget(topbar)
        content_layout.addWidget(self.stack, 1)
        body_row.addWidget(sidebar)
        body_row.addWidget(content, 1)
        outer.addWidget(body, 1)
        self.setCentralWidget(shell)

        status = QStatusBar()
        status.showMessage(
            "LOCAL WORKSPACE     •     Entrenamiento y acceso a red requieren autorización explícita"
        )
        self.setStatusBar(status)
        self.navigate(0)

    def navigate(self, index: int) -> None:
        if not 0 <= index < self.stack.count():
            raise IndexError(f"Índice de navegación fuera de rango: {index}")
        self.stack.setCurrentIndex(index)
        self.section_label.setText(self.page_names[index])
        for button_index, button in enumerate(self.nav_buttons):
            button.setChecked(button_index == index)
