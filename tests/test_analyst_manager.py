from processing.research.analyst_manager import AnalystManager
from processing.research.web_search import SearchResult


class FakeSearcher:
    def __init__(self, results=None):
        self.results = results or []
        self.queries = []

    def buscar(self, query):
        self.queries.append(query)
        return list(self.results)


class FakeResearcher:
    def __init__(self, searcher):
        self.searcher = searcher


def test_targeted_report_is_offline_by_default_and_has_six_roles():
    manager = AnalystManager(researcher=FakeResearcher(FakeSearcher()))
    report = manager.investigate("Redes neuronales convolucionales")

    assert report.mode == "targeted"
    assert len(report.analysts) == 6
    assert report.sources == []
    assert report.training_eligible is False
    assert any("offline" in item for item in report.limitations)


def test_technical_mode_generates_technical_queries_and_searches_when_enabled():
    searcher = FakeSearcher([
        SearchResult("Paper", "https://example.org/paper", "A technical paper"),
        SearchResult("Paper duplicate", "https://example.org/paper", "Duplicate URL"),
        SearchResult("Docs", "https://docs.example.org/guide", "Implementation guide"),
    ])
    manager = AnalystManager(researcher=FakeResearcher(searcher))

    report = manager.investigate(
        "Transformer eficiente", mode="technical", data_type="LLM", search_web=True
    )

    assert report.mode == "technical"
    assert len(searcher.queries) == 4
    assert len(report.sources) == 2
    assert all(source.status == "candidate_unverified" for source in report.sources)
    assert report.training_eligible is False
    assert any("benchmark" in query for query in report.queries)


def test_domain_scope_is_applied_to_each_search_query():
    searcher = FakeSearcher()
    manager = AnalystManager(researcher=FakeResearcher(searcher))

    manager.investigate("Visión artificial", domain="arxiv.org", search_web=True)

    assert len(searcher.queries) == 3
    assert all(query.startswith("site:arxiv.org ") for query in searcher.queries)


def test_invalid_topic_mode_and_data_type_are_rejected():
    manager = AnalystManager(researcher=FakeResearcher(FakeSearcher()))

    for kwargs in (
        {"topic": " "},
        {"topic": "tema", "mode": "automatic"},
        {"topic": "tema", "data_type": ""},
    ):
        try:
            manager.investigate(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {kwargs}")


def test_keyword_extraction_is_bounded_and_deterministic():
    ideas = AnalystManager.extract_principal_ideas(
        "Transformer transformer atención multi-cabeza atención "
        "arquitectura entrenamiento validación"
    )

    assert ideas[:2] == ["transformer", "atención"]
    assert len(ideas) <= AnalystManager.MAX_IDEAS


def test_report_serialization_is_json_friendly():
    manager = AnalystManager(researcher=FakeResearcher(FakeSearcher()))
    payload = manager.investigate("Clasificación de imágenes").to_dict()

    assert payload["training_eligible"] is False
    assert payload["analysts"][0]["analyst_id"] == "research"
    assert payload["sources"] == []
