"""Web research UI backed by the existing AIResearcher and WebSearcher."""
from html import escape

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QFormLayout, QFrame, QLabel, QLineEdit, QPushButton, QTextBrowser,
    QVBoxLayout, QWidget,
)

from processing.research.researcher import AIResearcher


class _ResearchWorker(QThread):
    completed = Signal(object, object)
    failed = Signal(str)

    def __init__(self, topic: str, data_type: str, domain: str):
        super().__init__()
        self.topic = topic
        self.data_type = data_type
        self.domain = domain

    def run(self):
        try:
            researcher = AIResearcher()
            results = researcher.investigar(
                self.topic, tipo_datos=self.data_type, dominio=self.domain or None
            )
            self.completed.emit(results, list(researcher.errors))
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class ResearchLabPage(QWidget):
    """Search public web sources; search results are candidates, not verified evidence."""

    def __init__(self):
        super().__init__()
        self.worker = None
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 26, 28, 28)
        title = QLabel("Research Lab")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Investigación web mediante el buscador existente. Los resultados son "
            "fuentes candidatas: deben revisarse antes de incorporarse al conocimiento "
            "o utilizarse para entrenar."
        )
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        form = QFormLayout()
        self.topic = QLineEdit()
        self.topic.setPlaceholderText("Ej. modelos ligeros de visión por computadora")
        self.data_type = QLineEdit("machine learning")
        self.domain = QLineEdit()
        self.domain.setPlaceholderText("Opcional: agricultura, medicina, robótica...")
        form.addRow("Tema", self.topic)
        form.addRow("Tipo de información", self.data_type)
        form.addRow("Dominio", self.domain)
        layout.addLayout(form)
        self.search_button = QPushButton("Buscar en la web")
        layout.addWidget(self.search_button)
        self.status = QLabel("Sin búsquedas activas.")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.results = QTextBrowser()
        self.results.setOpenExternalLinks(True)
        self.results.setPlaceholderText("Los resultados y enlaces aparecerán aquí.")
        layout.addWidget(self.results, 1)
        root.addWidget(panel, 1)
        self.search_button.clicked.connect(self.search)

    def search(self):
        topic = self.topic.text().strip()
        data_type = self.data_type.text().strip()
        domain = self.domain.text().strip()
        if not topic or not data_type:
            self.status.setText("Completa el tema y el tipo de información.")
            return
        if self.worker is not None and self.worker.isRunning():
            self.status.setText("Ya existe una búsqueda en curso.")
            return
        self.search_button.setEnabled(False)
        self.status.setText("Consultando fuentes públicas…")
        self.results.clear()
        self.worker = _ResearchWorker(topic, data_type, domain)
        self.worker.completed.connect(self._on_results)
        self.worker.failed.connect(self._on_error)
        self.worker.finished.connect(lambda: self.search_button.setEnabled(True))
        self.worker.start()

    def _on_results(self, results, errors):
        if not results:
            self.status.setText("La búsqueda terminó sin resultados.")
            if errors:
                self.results.setPlainText("\n".join(errors))
            return
        blocks = []
        for index, result in enumerate(results, 1):
            title = escape(result.titulo)
            url = escape(result.url, quote=True)
            description = escape(result.descripcion)
            blocks.append(
                f"<h3>{index}. {title}</h3>"
                f"<p>{description or 'Sin descripción proporcionada por el buscador.'}</p>"
                f'<p><a href="{url}">{url}</a></p><hr>'
            )
        self.results.setHtml("".join(blocks))
        suffix = f" · {len(errors)} consulta(s) fallaron" if errors else ""
        self.status.setText(
            f"{len(results)} resultados únicos. Son candidatos sin verificación editorial{suffix}."
        )

    def _on_error(self, message):
        self.status.setText("No se pudo completar la búsqueda.")
        self.results.setPlainText(message)
