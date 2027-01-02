"""Role-based research analyst coordinator for AI_TRAINER.

The manager uses deterministic, inspectable analyst roles over one shared
candidate-source collection. It does not instantiate six LLMs, verify claims,
or turn web results into training data.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import re
from typing import Iterable, Sequence
from urllib.parse import urlparse

from processing.research.researcher import AIResearcher
from processing.research.web_search import SearchError, SearchResult


_STOPWORDS = {
    "about", "after", "also", "among", "because", "before", "between", "could",
    "from", "have", "into", "more", "most", "other", "over", "should", "some",
    "such", "than", "that", "their", "there", "these", "they", "this", "those",
    "through", "under", "using", "very", "what", "when", "where", "which",
    "while", "with", "within", "would", "para", "como", "desde", "donde",
    "entre", "esta", "este", "estos", "estas", "sobre", "hacia", "hasta",
    "tambien", "todo", "toda", "todos", "todas", "puede", "pueden", "ser",
    "son", "una", "uno", "unos", "unas", "por", "que", "del", "las", "los",
    "con", "sin", "sus", "más", "muy", "cada", "como", "cuando", "donde",
}


@dataclass(frozen=True)
class AnalystFinding:
    analyst_id: str
    role: str
    objective: str
    findings: tuple[str, ...]
    questions: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateSource:
    title: str
    url: str
    description: str
    domain: str
    status: str = "candidate_unverified"


@dataclass
class ResearchReport:
    topic: str
    mode: str
    principal_ideas: list[str]
    queries: list[str]
    sources: list[CandidateSource]
    analysts: list[AnalystFinding]
    limitations: list[str]
    training_eligible: bool = False

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "mode": self.mode,
            "principal_ideas": list(self.principal_ideas),
            "queries": list(self.queries),
            "sources": [asdict(item) for item in self.sources],
            "analysts": [asdict(item) for item in self.analysts],
            "limitations": list(self.limitations),
            "training_eligible": self.training_eligible,
        }


class AnalystManager:
    """Coordinate six analyst roles using a shared and auditable evidence set."""

    MODES = ("targeted", "technical")
    MAX_IDEAS = 8

    def __init__(self, researcher: AIResearcher | None = None) -> None:
        self.researcher = researcher or AIResearcher()

    @staticmethod
    def extract_principal_ideas(topic: str, extra_text: str = "") -> list[str]:
        """Extract transparent keyword candidates; this is not semantic NLP."""
        text = f"{topic} {extra_text}".lower()
        words = re.findall(r"[a-záéíóúüñ][a-záéíóúüñ0-9_-]{2,}", text)
        counts = Counter(
            word for word in words
            if word not in _STOPWORDS and not word.isdigit()
        )
        return [word for word, _ in counts.most_common(AnalystManager.MAX_IDEAS)]

    @staticmethod
    def _build_queries(topic: str, ideas: Sequence[str], mode: str, data_type: str) -> list[str]:
        core = " ".join(ideas[:5]) or topic
        if mode == "targeted":
            return [
                f'"{topic}" conceptos principales fundamentos',
                f'{core} aplicaciones casos de uso resultados',
                f'{core} limitaciones problemas preguntas abiertas',
            ]
        return [
            f'{topic} {data_type} métodos algoritmos arquitectura',
            f'{topic} {data_type} benchmark evaluación métricas',
            f'{topic} implementación reproducibilidad recursos técnicos',
            f'{topic} technical paper ablation study limitations',
        ]

    @staticmethod
    def _normalize_sources(results: Iterable[SearchResult]) -> list[CandidateSource]:
        sources: list[CandidateSource] = []
        seen: set[str] = set()
        for item in results:
            if not item.url or item.url in seen:
                continue
            parsed = urlparse(item.url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                continue
            seen.add(item.url)
            sources.append(CandidateSource(
                title=item.titulo.strip() or item.url,
                url=item.url,
                description=item.descripcion.strip(),
                domain=parsed.hostname.lower(),
            ))
        return sources

    @staticmethod
    def _analyst_findings(topic: str, ideas: Sequence[str], sources: Sequence[CandidateSource], mode: str) -> list[AnalystFinding]:
        idea_text = ", ".join(ideas[:6]) if ideas else "sin conceptos extraídos"
        domains = sorted({source.domain for source in sources})
        source_note = (
            f"Se recopilaron {len(sources)} fuentes candidatas de {len(domains)} dominios."
            if sources else "No hay fuentes candidatas disponibles."
        )
        return [
            AnalystFinding("research", "Investigación", "Localizar y organizar fuentes", (
                source_note, "Los títulos y descripciones proceden del buscador y no están verificados.",
            ), ("¿Qué fuentes primarias respaldan cada afirmación?",)),
            AnalystFinding("conceptual", "Conceptual", "Identificar ideas y relaciones", (
                f"Conceptos candidatos detectados: {idea_text}.",
                "La extracción actual es léxica y requiere revisión humana para validar relaciones conceptuales.",
            ), ("¿Qué conceptos son centrales y cuáles solo aparecen como contexto?",)),
            AnalystFinding("technical", "Técnico", "Identificar métodos y detalles técnicos", (
                "Modo técnico: priorizar arquitectura, algoritmos, datos, métricas y reproducibilidad."
                if mode == "technical" else
                "Modo puntual: priorizar fundamentos, aplicaciones y alcance del tema.",
            ), ("¿Qué configuración, datos y protocolo permiten reproducir los resultados?",)),
            AnalystFinding("critical", "Crítico", "Detectar vacíos, sesgos y contradicciones", (
                "No se han contrastado afirmaciones entre fuentes.",
                "La presencia de una fuente en los resultados no constituye evidencia de calidad ni exactitud.",
            ), ("¿Hay contradicciones, sesgos de selección o resultados no replicados?",)),
            AnalystFinding("comparative", "Comparativo", "Preparar comparación de alternativas", (
                "No se asignan puntuaciones ni se declara un método ganador sin métricas comparables.",
                "Las comparaciones deben controlar conjuntos de datos, particiones y condiciones experimentales.",
            ), ("¿Las alternativas se evaluaron bajo las mismas condiciones?",)),
            AnalystFinding("synthesis", "Síntesis", "Consolidar conclusiones y próximos pasos", (
                f"Investigación organizada alrededor de: {topic}.",
                "Las conclusiones permanecen provisionales hasta revisar fuentes primarias y validar afirmaciones.",
            ), ("¿Qué evidencia mínima falta antes de convertir hallazgos en decisiones?",)),
        ]

    def investigate(
        self,
        topic: str,
        mode: str = "targeted",
        data_type: str = "machine learning",
        domain: str | None = None,
        extra_text: str = "",
        search_web: bool = False,
    ) -> ResearchReport:
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("El tema de investigación no puede estar vacío.")
        if mode not in self.MODES:
            raise ValueError(f"Modo no soportado: {mode}. Usa {', '.join(self.MODES)}.")
        if not isinstance(data_type, str) or not data_type.strip():
            raise ValueError("El tipo de información no puede estar vacío.")

        clean_topic = topic.strip()
        ideas = self.extract_principal_ideas(clean_topic, extra_text)
        queries = self._build_queries(clean_topic, ideas, mode, data_type.strip())
        sources: list[CandidateSource] = []
        limitations = [
            "Los resultados web son fuentes candidatas no verificadas.",
            "La extracción de conceptos es léxica, no una interpretación semántica.",
            "No se ha realizado revisión editorial, evaluación de calidad ni verificación cruzada.",
            "No se autoriza el uso de estas fuentes como datos de entrenamiento.",
        ]

        if search_web:
            collected: list[SearchResult] = []
            seen: set[str] = set()
            for query in queries:
                scoped_query = f"site:{domain.strip()} {query}" if domain and domain.strip() else query
                try:
                    for result in self.researcher.searcher.buscar(scoped_query):
                        if result.url not in seen:
                            seen.add(result.url)
                            collected.append(result)
                except SearchError as error:
                    limitations.append(f"Una consulta no pudo completarse: {error}")
            sources = self._normalize_sources(collected)
        else:
            limitations.append("Búsqueda web desactivada: informe generado en modo offline.")

        analysts = self._analyst_findings(clean_topic, ideas, sources, mode)
        return ResearchReport(
            topic=clean_topic,
            mode=mode,
            principal_ideas=ideas,
            queries=queries,
            sources=sources,
            analysts=analysts,
            limitations=limitations,
            training_eligible=False,
        )
