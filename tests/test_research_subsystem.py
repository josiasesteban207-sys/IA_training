from __future__ import annotations

from urllib.parse import quote

import pytest

from core.knowledge.research_engine import ResearchEngine
from processing.research.researcher import AIResearcher
from processing.research.source_validator import Source, SourceValidator
from processing.research.web_search import SearchError, SearchResult, WebSearcher
from rules.policies import TrainingPolicy


class FakeHeaders:
    def get_content_charset(self):
        return "utf-8"


class FakeResponse:
    headers = FakeHeaders()

    def __init__(self, body: str):
        self.body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.body


def test_web_searcher_parses_titles_snippets_and_deduplicates_results():
    html = """
    <div class="result">
      <a class="result__a" href="https://example.org/paper">Research Paper</a>
      <a class="result__snippet">A useful description.</a>
    </div>
    <div class="result">
      <a class="result__a" href="https://example.org/paper">Duplicate</a>
    </div>
    <div class="result">
      <a class="result__a" href="javascript:alert(1)">Unsafe</a>
    </div>
    """
    searcher = WebSearcher(opener=lambda *_args, **_kwargs: FakeResponse(html))
    results = searcher.buscar("research topic")

    assert results == [
        SearchResult(
            titulo="Research Paper",
            url="https://example.org/paper",
            descripcion="A useful description.",
        )
    ]


def test_web_searcher_decodes_duckduckgo_redirect_and_validates_query():
    target = "https://example.edu/article"
    redirect = "https://duckduckgo.com/l/?uddg=" + quote(target, safe="")
    html = f'<a class="result__a" href="{redirect}">Paper</a>'
    searcher = WebSearcher(opener=lambda *_args, **_kwargs: FakeResponse(html))

    assert searcher.buscar("topic")[0].url == target
    with pytest.raises(ValueError):
        searcher.buscar("  ")


def test_web_searcher_surfaces_network_failures():
    def failing_opener(*_args, **_kwargs):
        raise TimeoutError("timed out")

    with pytest.raises(SearchError, match="proveedor"):
        WebSearcher(opener=failing_opener).buscar("topic")


def test_researcher_uses_query_engine_and_deduplicates_results():
    class FakeSearcher:
        def buscar(self, query):
            return [
                SearchResult("First", "https://example.org/shared"),
                SearchResult("Second", "https://example.org/" + str(len(query))),
            ]

    researcher = AIResearcher(searcher=FakeSearcher(), query_engine=ResearchEngine())
    results = researcher.investigar("image classification", dominio="agriculture")

    assert len(results) == 5
    assert len({item.url for item in results}) == len(results)


def test_researcher_rejects_empty_topic():
    researcher = AIResearcher(searcher=object())
    with pytest.raises(ValueError):
        researcher.investigar(" ")


def test_source_validator_rejects_invalid_and_blocked_urls():
    policy = TrainingPolicy(
        tema="research",
        fuentes_bloqueadas=["blocked.example"],
        exigir_autor=False,
    )
    validator = SourceValidator(policy)

    invalid = validator.validar(Source("Bad", "javascript:alert(1)"))
    blocked = validator.validar(Source("Blocked", "https://sub.blocked.example/page"))

    assert not invalid.aprobada
    assert not blocked.aprobada
    assert blocked.puntuacion == 0


def test_source_validator_honors_allowlist_and_required_metadata():
    policy = TrainingPolicy(
        tema="research",
        fuentes_permitidas=["example.edu"],
        exigir_autor=True,
        exigir_fecha=True,
        exigir_referencias=True,
    )
    validator = SourceValidator(policy)

    denied = validator.validar(
        Source("Other", "https://other.edu/paper", "Author", "2026", True)
    )
    approved = validator.validar(
        Source("Paper", "https://sub.example.edu/paper", "Author", "2026", True)
    )
    missing_metadata = validator.validar(
        Source("Incomplete", "https://example.edu/paper", "Author", None, True)
    )

    assert not denied.aprobada
    assert approved.aprobada
    assert not missing_metadata.aprobada
    assert "fecha requerida" in " ".join(missing_metadata.razones)


def test_source_validator_rejects_lookalike_trusted_domains():
    policy = TrainingPolicy(tema="research", exigir_autor=False)
    validator = SourceValidator(policy)

    result = validator.validar(
        Source("Spoof", "https://notwho.int/paper", "Author", "2026", True)
    )

    assert result.puntuacion == 60
    assert not result.aprobada


def test_source_validator_does_not_confuse_allowlist_suffix_lookalikes():
    policy = TrainingPolicy(
        tema="research",
        fuentes_permitidas=["example.edu"],
        exigir_autor=False,
    )
    validator = SourceValidator(policy)

    result = validator.validar(
        Source("Spoof", "https://example.edu.attacker.invalid/paper", "Author", "2026", True)
    )

    assert not result.aprobada
