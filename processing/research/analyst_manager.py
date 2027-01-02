"""Role-based research analyst coordinator for AI_TRAINER.

Six deterministic analyst passes inspect one shared set of unverified sources.
This is an auditable research workflow, not six independent LLM agents.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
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
    "con", "sin", "sus", "más", "muy", "cada", "cuando", "donde", "machine",
    "learning", "research", "study", "studies", "using", "based",
}
_TECH_TERMS = {
    "algorithm", "architecture", "attention", "benchmark", "cnn", "dataset",
    "deep", "embedding", "evaluation", "fine", "inference", "llm", "loss",
    "model", "neural", "parameter", "performance", "precision", "training",
    "transformer", "validation", "accuracy", "f1", "latency", "memory",
}
_COMPARISON_TERMS = {
    "accuracy", "benchmark", "comparison", "f1", "latency", "mae", "metric",
    "performance", "precision", "recall", "rmse", "score", "speed", "throughput",
}


@dataclass(frozen=True)
class AnalystFinding:
    analyst_id: str
    role: str
    objective: str
    findings: tuple[str, ...]
    questions: tuple[str, ...] = ()
    evidence_urls: tuple[str, ...] = ()
    status: str = "provisional"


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
            "schema_version": 1,
            "topic": self.topic,
            "mode": self.mode,
            "principal_ideas": list(self.principal_ideas),
            "queries": list(self.queries),
            "sources": [asdict(item) for item in self.sources],
            "analysts": [asdict(item) for item in self.analysts],
            "limitations": list(self.limitations),
            "training_eligible": False,
        }


class AnalystManager:
    """Coordinate six inspectable analyst roles over a shared evidence set."""

    MODES = ("targeted", "technical")
    MAX_IDEAS = 8

    def __init__(self, researcher: AIResearcher | None = None) -> None:
        self.researcher = researcher or AIResearcher()

    @staticmethod
    def extract_principal_ideas(topic: str, extra_text: str = "") -> list[str]:
        """Extract bounded lexical candidates, not semantic concepts."""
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
                f"{core} aplicaciones casos de uso resultados",
                f"{core} limitaciones problemas preguntas abiertas",
            ]
        return [
            f"{topic} {data_type} métodos algoritmos arquitectura",
            f"{topic} {data_type} benchmark evaluación métricas",
            f"{topic} implementación reproducibilidad recursos técnicos",
            f"{topic} technical paper ablation study limitations",
        ]

    @staticmethod
    def _normalize_sources(results: Iterable[SearchResult]) -> list[CandidateSource]:
        sources: list[CandidateSource] = []
        seen: set[str] = set()
        for item in results:
            if not item.url or item.url in seen:
                continue
            try:
                parsed = urlparse(item.url)
                hostname = parsed.hostname
            except ValueError:
                continue
            if (
                parsed.scheme not in {"http", "https"}
                or not hostname
                or parsed.username
                or parsed.password
            ):
                continue
            seen.add(item.url)
            sources.append(CandidateSource(
                title=item.titulo.strip() or item.url,
                url=item.url,
                description=item.descripcion.strip(),
                domain=hostname.lower(),
            ))
        return sources

    @staticmethod
    def _source_text(source: CandidateSource) -> str:
        return f"{source.title} {source.description}".lower()

    @staticmethod
    def _select_sources(
        sources: Sequence[CandidateSource],
        terms: set[str],
        limit: int = 5,
    ) -> list[CandidateSource]:
        ranked = []
        for source in sources:
            words = set(re.findall(r"[a-záéíóúüñ0-9_-]{3,}", AnalystManager._source_text(source)))
            score = len(words & terms)
            if score:
                ranked.append((score, source))
        ranked.sort(key=lambda item: (-item[0], item[1].domain, item[1].url))
        return [source for _, source in ranked[:limit]]

    @staticmethod
    def _analyst_findings(
        topic: str,
        ideas: Sequence[str],
        sources: Sequence[CandidateSource],
        mode: str,
    ) -> list[AnalystFinding]:
        domains = sorted({source.domain for source in sources})
        urls = tuple(source.url for source in sources)
        idea_terms = set(ideas)
        technical_sources = AnalystManager._select_sources(sources, _TECH_TERMS)
        comparison_sources = AnalystManager._select_sources(sources, _COMPARISON_TERMS)
        descriptions = [source for source in sources if source.description.strip()]
        missing_descriptions = len(sources) - len(descriptions)
        domain_share = (max((sum(s.domain == d for s in sources) for d in domains), default=0) / len(sources)) if sources else 0.0

        concept_sources = AnalystManager._select_sources(sources, idea_terms) if idea_terms else []
        source_terms = Counter()
        for source in sources:
            source_terms.update(
                word for word in re.findall(r"[a-záéíóúüñ][a-záéíóúüñ0-9_-]{2,}", AnalystManager._source_text(source))
                if word not in _STOPWORDS
            )
        recurring_terms = [word for word, count in source_terms.most_common(6) if count > 1]

        research_findings = [
            f"Se recopilaron {len(sources)} fuentes candidatas en {len(domains)} dominios."
        ]
        if domains:
            research_findings.append("Dominios detectados: " + ", ".join(domains[:8]) + ".")
        research_findings.append("Los títulos y resúmenes son metadatos de búsqueda, no evidencia verificada.")

        conceptual_findings = [
            "Ideas del tema: " + (", ".join(ideas[:6]) if ideas else "no se detectaron términos distintivos") + "."
        ]
        if recurring_terms:
            conceptual_findings.append("Términos repetidos en metadatos de fuentes: " + ", ".join(recurring_terms) + ".")
        conceptual_findings.append(
            f"{len(concept_sources)} fuentes presentan coincidencias léxicas con las ideas principales."
        )

        technical_findings = [
            f"{len(technical_sources)} fuentes contienen términos técnicos relevantes en título o descripción."
        ]
        technical_findings.append(
            "Prioridad de revisión: arquitectura, datos, algoritmo, configuración, métricas y reproducibilidad."
            if mode == "technical" else
            "El modo puntual prioriza fundamentos y aplicaciones; los detalles de implementación quedan como ampliación."
        )

        critical_findings = [
            f"{missing_descriptions} fuentes no incluyen descripción del buscador.",
            f"El dominio más repetido representa {domain_share:.0%} de los resultados." if sources else "Sin fuentes para evaluar concentración de dominios.",
            "No se han verificado autores, fecha, método, resultados ni conflictos de interés."
        ]
        if domain_share >= 0.6 and len(sources) >= 3:
            critical_findings.append("Advertencia: posible concentración de fuentes en un solo dominio.")

        comparative_findings = [
            f"{len(comparison_sources)} fuentes contienen términos asociados a métricas o benchmarks.",
            "No se calcula un ranking: las condiciones experimentales y los datasets no se han contrastado."
        ]

        synthesis_findings = [
            f"El informe organiza la investigación sobre «{topic}» en seis perspectivas.",
            f"Hay {len(sources)} fuentes candidatas y {len(urls)} URL únicas.",
            "Las conclusiones siguen siendo provisionales hasta revisar fuentes primarias y contrastar afirmaciones."
        ]

        def evidence(items: Sequence[CandidateSource]) -> tuple[str, ...]:
            return tuple(source.url for source in items[:5])

        return [
            AnalystFinding("research", "Investigación", "Localizar y organizar fuentes",
                           tuple(research_findings),
                           ("¿Qué fuentes primarias respaldan cada afirmación?",), urls),
            AnalystFinding("conceptual", "Conceptual", "Identificar ideas y relaciones",
                           tuple(conceptual_findings),
                           ("¿Qué conceptos son centrales y cuáles solo contextuales?",),
                           evidence(concept_sources)),
            AnalystFinding("technical", "Técnico", "Identificar métodos y detalles técnicos",
                           tuple(technical_findings),
                           ("¿Qué configuración, datos y protocolo permiten reproducir los resultados?",),
                           evidence(technical_sources)),
            AnalystFinding("critical", "Crítico", "Detectar vacíos, sesgos y contradicciones",
                           tuple(critical_findings),
                           ("¿Hay contradicciones, sesgos de selección o resultados no replicados?",), urls),
            AnalystFinding("comparative", "Comparativo", "Preparar comparación de alternativas",
                           tuple(comparative_findings),
                           ("¿Las alternativas se evaluaron bajo las mismas condiciones?",),
                           evidence(comparison_sources)),
            AnalystFinding("synthesis", "Síntesis", "Consolidar conclusiones y próximos pasos",
                           tuple(synthesis_findings),
                           ("¿Qué evidencia falta antes de convertir hallazgos en decisiones?",), urls),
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
        if not isinstance(search_web, bool):
            raise TypeError("search_web debe ser booleano.")
        if domain is not None:
            if not isinstance(domain, str) or not domain.strip():
                raise ValueError("domain debe ser un dominio no vacío o None.")
            domain = domain.strip().lower()
            if not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", domain):
                raise ValueError("domain debe contener solo un nombre de dominio válido, sin ruta ni consulta.")

        clean_topic = topic.strip()
        ideas = self.extract_principal_ideas(clean_topic, extra_text)
        queries = self._build_queries(clean_topic, ideas, mode, data_type.strip())
        sources: list[CandidateSource] = []
        limitations = [
            "Los resultados web son fuentes candidatas no verificadas.",
            "La extracción de conceptos y coincidencias entre fuentes es léxica, no semántica.",
            "No se ha realizado revisión editorial ni verificación cruzada de afirmaciones.",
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
