"""Web research UI with explicit offline and opt-in network modes."""
from html import escape

from PySide6.QtCore import QThread, Signal
from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTextBrowser,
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
    """Search public web sources only after the user explicitly enables it."""

    def __init__(self):
        super().__init__()
        self.worker = None
        root = create_page_layout(self)
        title = QLabel("Research Lab")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "La búsqueda web es opcional. Los resultados son fuentes candidatas, "
            "no evidencia verificada ni datos de entrenamiento."
        )
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        add_page_header_widgets(root, "RESEARCH & DISCOVERY", title, subtitle)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(13)
        section = QLabel("PARÁMETROS DE INVESTIGACIÓN")
        section.setObjectName("SectionEyebrow")
        layout.addWidget(section)
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(11)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.topic = QLineEdit()
        self.topic.setPlaceholderText("Ej. modelos ligeros de visión por computadora")
        self.data_type = QLineEdit("machine learning")
        self.domain = QLineEdit()
        self.domain.setPlaceholderText("Opcional: limitar al dominio, ej. fao.org")
        self.source_mode = QComboBox()
        self.source_mode.addItem("Sin búsqueda web · modo offline", "offline")
        self.source_mode.addItem("DuckDuckGo · búsqueda web", "duckduckgo")
        form.addRow("Tema", self.topic)
        form.addRow("Tipo de información", self.data_type)
        form.addRow("Fuente de búsqueda", self.source_mode)
        form.addRow("Limitar a sitio web", self.domain)
        layout.addLayout(form)
        self.search_button = QPushButton("Buscar en la web")
        self.search_button.setObjectName("PrimaryAction")
        self.search_button.setEnabled(False)
        actions = QHBoxLayout()
        actions.addWidget(self.search_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.status = QLabel(
            "Modo offline activo. No se realizarán solicitudes de red. "
            "Selecciona DuckDuckGo para habilitar la búsqueda web."
        )
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        results_heading = QLabel("FUENTES CANDIDATAS")
        results_heading.setObjectName("SectionEyebrow")
        layout.addWidget(results_heading)
        self.results = QTextBrowser()
        self.results.setObjectName("TechnicalOutput")
        self.results.setOpenExternalLinks(True)
        self.results.setPlaceholderText("Los resultados y enlaces aparecerán aquí.")
        layout.addWidget(self.results, 1)
        root.addWidget(panel, 1)
        self.search_button.clicked.connect(self.search)
        self.source_mode.currentIndexChanged.connect(self._update_source_mode)

    def _update_source_mode(self, _index=None):
        web_enabled = self.source_mode.currentData() == "duckduckgo"
        self.search_button.setEnabled(web_enabled)
        if web_enabled:
            self.status.setText(
                "Búsqueda web habilitada bajo demanda mediante DuckDuckGo. "
                "Los resultados requieren revisión antes de usarse como datos."
            )
        else:
            self.status.setText(
                "Modo offline activo. No se realizarán solicitudes de red."
            )

    def search(self):
        if self.source_mode.currentData() != "duckduckgo":
            self.status.setText(
                "Búsqueda cancelada: el modo offline no permite solicitudes de red."
            )
            return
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
        self.status.setText("Consultando fuentes públicas mediante DuckDuckGo…")
        self.results.clear()
        self.worker = _ResearchWorker(topic, data_type, domain)
        self.worker.completed.connect(self._on_results)
        self.worker.failed.connect(self._on_error)
        self.worker.finished.connect(lambda: self.search_button.setEnabled(
            self.source_mode.currentData() == "duckduckgo"
        ))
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
