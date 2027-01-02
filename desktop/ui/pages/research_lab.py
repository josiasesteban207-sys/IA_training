"""Research Lab UI backed by the supervised role-based analyst manager."""
from html import escape

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QTextBrowser, QVBoxLayout, QWidget,
)

from desktop.ui.components import add_page_header_widgets, create_page_layout
from processing.research.analyst_manager import AnalystManager


class _ResearchWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, topic: str, mode: str, data_type: str, domain: str, search_web: bool):
        super().__init__()
        self.topic = topic
        self.mode = mode
        self.data_type = data_type
        self.domain = domain
        self.search_web = search_web

    def run(self):
        try:
            manager = AnalystManager()
            report = manager.investigate(
                topic=self.topic,
                mode=self.mode,
                data_type=self.data_type,
                domain=self.domain or None,
                search_web=self.search_web,
            )
            self.completed.emit(report)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class ResearchLabPage(QWidget):
    """Offline-first research with opt-in search and visible evidence limits."""

    def __init__(self):
        super().__init__()
        self.worker = None
        root = create_page_layout(self)
        title = QLabel("Research Lab")
        subtitle = QLabel(
            "Coordina seis perspectivas de análisis. El modo offline no consulta la red; "
            "DuckDuckGo es opcional y sus resultados permanecen como fuentes no verificadas."
        )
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
        self.topic = QLineEdit()
        self.topic.setPlaceholderText("Ej. arquitecturas Transformer eficientes")
        self.data_type = QLineEdit("LLM")
        self.mode = QComboBox()
        self.mode.addItem("Investigación puntual · conceptos y aplicaciones", "targeted")
        self.mode.addItem("Investigación técnica · métodos y benchmarks", "technical")
        self.source_mode = QComboBox()
        self.source_mode.addItem("Offline · sin solicitudes de red", False)
        self.source_mode.addItem("DuckDuckGo · búsqueda web bajo demanda", True)
        self.domain = QLineEdit()
        self.domain.setPlaceholderText("Opcional: arxiv.org")
        form.addRow("Tema", self.topic)
        form.addRow("Modo de análisis", self.mode)
        form.addRow("Tipo de información", self.data_type)
        form.addRow("Fuentes", self.source_mode)
        form.addRow("Limitar dominio", self.domain)
        layout.addLayout(form)

        actions = QHBoxLayout()
        self.run_button = QPushButton("Ejecutar análisis")
        self.run_button.setObjectName("PrimaryAction")
        actions.addWidget(self.run_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.status = QLabel(
            "Offline activo. El gestor puede analizar el tema y preparar consultas sin conectarse a internet."
        )
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.results = QTextBrowser()
        self.results.setObjectName("TechnicalOutput")
        self.results.setOpenExternalLinks(True)
        self.results.setPlaceholderText("El informe de los seis analistas aparecerá aquí.")
        layout.addWidget(self.results, 1)
        root.addWidget(panel, 1)

        self.source_mode.currentIndexChanged.connect(self._update_source_mode)
        self.run_button.clicked.connect(self.run_research)

    def _update_source_mode(self, _index=None):
        enabled = bool(self.source_mode.currentData())
        self.status.setText(
            "Búsqueda web habilitada bajo demanda. Los resultados no se verifican ni pasan al entrenamiento."
            if enabled else
            "Offline activo. El gestor no realizará solicitudes de red."
        )

    def run_research(self):
        topic = self.topic.text().strip()
        data_type = self.data_type.text().strip()
        if not topic or not data_type:
            self.status.setText("Completa el tema y el tipo de información.")
            return
        if self.worker is not None and self.worker.isRunning():
            self.status.setText("Ya existe un análisis en curso.")
            return
        search_web = bool(self.source_mode.currentData())
        domain = self.domain.text().strip()
        self.run_button.setEnabled(False)
        self.status.setText("Coordinando los seis roles de análisis…")
        self.results.clear()
        self.worker = _ResearchWorker(
            topic, self.mode.currentData(), data_type, domain, search_web
        )
        self.worker.completed.connect(self._on_report)
        self.worker.failed.connect(self._on_error)
        self.worker.finished.connect(lambda: self.run_button.setEnabled(True))
        self.worker.start()

    def _on_report(self, report):
        blocks = [
            f"<h2>{escape(report.topic)}</h2>",
            f"<p><b>Modo:</b> {escape(report.mode)} · "
            f"<b>Fuentes candidatas:</b> {len(report.sources)} · "
            "<b>Elegible para entrenamiento:</b> No</p>",
            "<h3>Ideas principales</h3><p>"
            + escape(", ".join(report.principal_ideas) or "Sin términos candidatos") + "</p>",
            "<h3>Consultas preparadas</h3><ul>"
            + "".join(f"<li>{escape(query)}</li>" for query in report.queries) + "</ul>",
            "<h3>Gestor de Analistas</h3>",
        ]
        for analyst in report.analysts:
            blocks.append(
                f"<h4>{escape(analyst.role)}</h4>"
                f"<p><b>Objetivo:</b> {escape(analyst.objective)}</p><ul>"
                + "".join(f"<li>{escape(item)}</li>" for item in analyst.findings)
                + "</ul>"
            )
            if analyst.questions:
                blocks.append(
                    "<p><b>Preguntas abiertas:</b> "
                    + " · ".join(escape(item) for item in analyst.questions) + "</p>"
                )
            if analyst.evidence_urls:
                blocks.append(
                    "<p><b>URLs relacionadas:</b> "
                    + " · ".join(
                        f'<a href="{escape(url, quote=True)}">{escape(url)}</a>'
                        for url in analyst.evidence_urls
                    ) + "</p>"
                )
        if report.sources:
            blocks.append("<h3>Fuentes candidatas no verificadas</h3>")
            for source in report.sources:
                blocks.append(
                    f"<p><b>{escape(source.title)}</b> · {escape(source.domain)}<br>"
                    f"{escape(source.description)}<br>"
                    f'<a href="{escape(source.url, quote=True)}">{escape(source.url)}</a></p>'
                )
        blocks.append("<h3>Limitaciones y controles</h3><ul>")
        blocks.extend(f"<li>{escape(item)}</li>" for item in report.limitations)
        blocks.append("</ul>")
        self.results.setHtml("".join(blocks))
        self.status.setText(
            f"Informe generado: {len(report.analysts)} roles · {len(report.sources)} fuentes candidatas · "
            "sin ingestión automática de datos."
        )

    def _on_error(self, message):
        self.status.setText("No se pudo completar el análisis.")
        self.results.setPlainText(message)
