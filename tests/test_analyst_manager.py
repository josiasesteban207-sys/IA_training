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
    assert all(item.status == "provisional" for item in report.analysts)
    assert any("offline" in item for item in report.limitations)


def test_technical_mode_generates_queries_and_analyst_evidence():
    searcher = FakeSearcher([
        SearchResult("Transformer architecture benchmark", "https://example.org/paper",
                     "Attention layers, accuracy and training metrics"),
        SearchResult("Implementation guide", "https://docs.example.org/guide",
                     "Neural model configuration and inference"),
        SearchResult("Duplicate", "https://example.org/paper", "Duplicate URL"),
    ])
    manager = AnalystManager(researcher=FakeResearcher(searcher))

    report = manager.investigate(
        "Transformer eficiente", mode="technical", data_type="LLM", search_web=True
    )

    assert len(searcher.queries) == 4
    assert len(report.sources) == 2
    assert all(source.status == "candidate_unverified" for source in report.sources)
    assert report.training_eligible is False
    assert any("benchmark" in query for query in report.queries)
    technical = next(item for item in report.analysts if item.analyst_id == "technical")
    comparative = next(item for item in report.analysts if item.analyst_id == "comparative")
    assert technical.evidence_urls
    assert comparative.evidence_urls
    assert any("fuentes contienen términos asociados" in line for line in comparative.findings)


def test_domain_scope_is_applied_to_each_search_query():
    searcher = FakeSearcher()
    manager = AnalystManager(researcher=FakeResearcher(searcher))

    manager.investigate("Visión artificial", domain="arxiv.org", search_web=True)

    assert len(searcher.queries) == 3
    assert all(query.startswith("site:arxiv.org ") for query in searcher.queries)


def test_critical_analyst_flags_domain_concentration():
    searcher = FakeSearcher([
        SearchResult("Paper 1", "https://example.org/a", "Neural architecture"),
        SearchResult("Paper 2", "https://example.org/b", "Model benchmark"),
        SearchResult("Paper 3", "https://example.org/c", "Training metrics"),
    ])
    report = AnalystManager(researcher=FakeResearcher(searcher)).investigate(
        "neural architecture", search_web=True
    )
    critical = next(item for item in report.analysts if item.analyst_id == "critical")
    assert any("concentración" in line for line in critical.findings)


def test_invalid_topic_mode_search_flag_and_data_type_are_rejected():
    manager = AnalystManager(researcher=FakeResearcher(FakeSearcher()))

    for kwargs in (
        {"topic": " "},
        {"topic": "tema", "mode": "automatic"},
        {"topic": "tema", "data_type": ""},
        {"topic": "tema", "search_web": "yes"},
        {"topic": "tema", "domain": ""},
        {"topic": "tema", "domain": "example.org/path"},
    ):
        try:
            manager.investigate(**kwargs)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"Expected validation error for {kwargs}")


def test_keyword_extraction_is_bounded_and_deterministic():
    ideas = AnalystManager.extract_principal_ideas(
        "Transformer transformer atención multi-cabeza atención "
        "arquitectura entrenamiento validación"
    )

    assert ideas[:2] == ["transformer", "atención"]
    assert len(ideas) <= AnalystManager.MAX_IDEAS


def test_report_serialization_is_json_friendly_and_never_training_eligible():
    manager = AnalystManager(researcher=FakeResearcher(FakeSearcher()))
    payload = manager.investigate("Clasificación de imágenes").to_dict()

    assert payload["schema_version"] == 1
    assert payload["training_eligible"] is False
    assert payload["analysts"][0]["analyst_id"] == "research"
    assert payload["analysts"][0]["status"] == "provisional"
    assert payload["sources"] == []


def test_source_normalization_rejects_unsafe_and_non_http_urls():
    sources = AnalystManager._normalize_sources([
        SearchResult("Credentials", "https://user:pass@example.org/a", "bad"),
        SearchResult("FTP", "ftp://example.org/file", "bad"),
        SearchResult("Malformed", "https://[broken", "bad"),
        SearchResult("Valid", "https://example.org/paper", "safe candidate"),
    ])

    assert len(sources) == 1
    assert sources[0].domain == "example.org"
