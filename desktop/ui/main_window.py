"""Main window and sidebar navigation for AI_TRAINER Desktop 2.0 preview."""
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
    """Application shell with persistent navigation and section context."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI_TRAINER 2.0")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(STYLESHEET)

        shell = QWidget()
        outer = QVBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(248)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 24, 16, 18)
        side.setSpacing(7)

        brand = QLabel("AI_TRAINER")
        brand.setObjectName("Brand")
        eyebrow = QLabel("INTELLIGENCE WORKSPACE")
        eyebrow.setObjectName("Eyebrow")
        side.addWidget(brand)
        side.addWidget(eyebrow)
        side.addSpacing(24)

        self.stack = QStackedWidget()
        self.nav_buttons: list[QPushButton] = []
        self.page_names = [
            "Overview",
            "Model Studio",
            "Training Center",
            "Datasets",
            "Evaluation",
            "Neural Visualizer",
            "Experiment Manager",
            "Research Lab",
            "Settings & Hardware",
        ]
        pages = [
            DashboardPage(),
            ModelStudioPage(),
            TrainingCenterPage(),
            DatasetsPage(),
            EvaluationPage(),
            NeuralVisualizerPage(),
            ExperimentsPage(),
            ResearchLabPage(),
            SettingsPage(),
        ]
        for index, (name, page) in enumerate(zip(self.page_names, pages)):
            self.stack.addWidget(page)
            button = QPushButton(name)
            button.setObjectName("NavButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda checked=False, page_index=index: self.navigate(page_index)
            )
            self.nav_buttons.append(button)
            side.addWidget(button)

        side.addStretch(1)
        footer = QLabel("LOCAL-FIRST WORKSPACE\nAI_TRAINER · 2.0 PREVIEW")
        footer.setObjectName("Muted")
        side.addWidget(footer)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar_layout = QHBoxLayout(topbar)
        topbar_layout.setContentsMargins(26, 14, 26, 14)
        self.section_label = QLabel("Overview")
        self.section_label.setObjectName("TopBarTitle")
        topbar_layout.addWidget(self.section_label)
        topbar_layout.addStretch(1)
        build_tag = QLabel("2.0 · DEVELOPMENT PREVIEW")
        build_tag.setObjectName("BuildTag")
        topbar_layout.addWidget(build_tag)

        content_layout.addWidget(topbar)
        content_layout.addWidget(self.stack, 1)
        row.addWidget(sidebar)
        row.addWidget(content, 1)
        outer.addWidget(body, 1)
        self.setCentralWidget(shell)

        status = QStatusBar()
        status.showMessage("Local workspace ready · Training and network actions require explicit approval")
        self.setStatusBar(status)
        self.navigate(0)

    def navigate(self, index: int) -> None:
        if not 0 <= index < self.stack.count():
            raise IndexError(f"Índice de navegación fuera de rango: {index}")
        self.stack.setCurrentIndex(index)
        self.section_label.setText(self.page_names[index])
        for button_index, button in enumerate(self.nav_buttons):
            button.setChecked(button_index == index)
