"""Research orchestration for AI_TRAINER."""
from __future__ import annotations

from processing.research.web_search import SearchError, SearchResult, WebSearcher
from core.knowledge.research_engine import ResearchEngine


class AIResearcher:
    """Generate focused queries, search them and deduplicate their results."""

    def __init__(
        self,
        searcher: WebSearcher | None = None,
        query_engine: ResearchEngine | None = None,
    ) -> None:
        self.searcher = searcher or WebSearcher()
        self.query_engine = query_engine or ResearchEngine()
        self.errors: list[str] = []

    def investigar(
        self,
        tema: str,
        tipo_datos: str = "machine learning",
        dominio: str | None = None,
    ) -> list[SearchResult]:
        if not isinstance(tema, str) or not tema.strip():
            raise ValueError("El tema de investigación no puede estar vacío.")
        if not isinstance(tipo_datos, str) or not tipo_datos.strip():
            raise ValueError("tipo_datos no puede estar vacío.")

        queries = self.query_engine.generar_consultas(
            objetivo=tema.strip(),
            tipo_datos=tipo_datos.strip(),
            dominio=dominio.strip() if isinstance(dominio, str) and dominio.strip() else None,
        )

        self.errors = []
        results: list[SearchResult] = []
        seen: set[str] = set()

        for query in queries:
            try:
                matches = self.searcher.buscar(query.consulta)
            except SearchError as error:
                self.errors.append(str(error))
                continue

            for result in matches:
                if result.url not in seen:
                    seen.add(result.url)
                    results.append(result)

        if self.errors and not results:
            raise SearchError(
                "Todas las consultas de investigación fallaron: "
                + " | ".join(self.errors)
            )
        return results
