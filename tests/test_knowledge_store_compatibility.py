from datetime import datetime

from core.knowledge.source_manager import Source, SourceManager
from core.knowledge.evidence_collector import Evidence, EvidenceCollector


def test_legacy_source_and_evidence_objects_keep_callable_date_factories(tmp_path):
    source = Source("https://example.org", "Example", "paper", 0.8, 0.9)
    evidence = Evidence("Title", "https://example.org", "paper", "Summary", 0.7, True)
    assert datetime.fromisoformat(source.fecha_agregada)
    assert datetime.fromisoformat(evidence.fecha)


def test_source_manager_preserves_source_object_api(tmp_path):
    manager = SourceManager(tmp_path / "knowledge.db")
    source = manager.agregar("https://example.org/a", "A", "paper", 0.8, 0.9)
    assert isinstance(source, Source)
    assert isinstance(manager.sources[0], Source)
    assert isinstance(manager.listar()[0], Source)
    assert manager.obtener_fuentes_validas(0.8)[0].url == source.url


def test_evidence_collector_preserves_evidence_object_api(tmp_path):
    collector = EvidenceCollector(tmp_path / "knowledge.db")
    evidence = collector.agregar("A", "https://example.org/a", "paper", "Summary", 0.9, True)
    assert isinstance(evidence, Evidence)
    assert isinstance(collector.evidencias[0], Evidence)
    assert collector.obtener_validas()[0].titulo == "A"
    assert collector.ordenar_por_relevancia()[0].url == evidence.url
