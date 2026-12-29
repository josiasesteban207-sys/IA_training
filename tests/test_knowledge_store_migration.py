import sqlite3

from core.knowledge.knowledge_database import KnowledgeDatabase
from core.knowledge.source_manager import SourceManager
from core.knowledge.evidence_collector import EvidenceCollector
from database.db import Database


def test_legacy_fuentes_rows_are_migrated_and_preserved(tmp_path):
    path = tmp_path / "ai_trainer.db"
    with sqlite3.connect(path) as connection:
        connection.execute("""
            CREATE TABLE fuentes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                titulo TEXT NOT NULL,
                url TEXT UNIQUE NOT NULL,
                autor TEXT,
                fecha TEXT,
                tema TEXT NOT NULL,
                puntuacion INTEGER,
                nivel TEXT,
                estado TEXT NOT NULL,
                fecha_registro TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            INSERT INTO fuentes(titulo,url,autor,fecha,tema,puntuacion,nivel,estado)
            VALUES ('Legacy paper','https://example.edu/paper','A. Author','2026','vision',88,'ALTA','APROBADA')
        """)

    knowledge = KnowledgeDatabase(path)
    database = Database(path)

    source = knowledge.obtener_fuente("https://example.edu/paper")
    reviews = database.obtener_fuentes("vision")

    assert source is not None
    assert source[2] == "Legacy paper"
    assert len(reviews) == 1
    assert reviews[0][1:9] == (
        "Legacy paper", "https://example.edu/paper", "A. Author",
        "2026", "vision", 88, "ALTA", "APROBADA",
    )
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM fuentes").fetchone()[0] == 1


def test_database_and_knowledge_database_share_one_canonical_source_store(tmp_path):
    path = tmp_path / "shared.db"
    knowledge = KnowledgeDatabase(path)
    database = Database(path)

    knowledge.agregar_fuente(
        url="https://example.org/dataset",
        titulo="Dataset paper",
        tipo="paper",
        autoridad=0.9,
        confiabilidad=0.95,
        fecha="2026",
    )
    saved = database.guardar_fuente(
        titulo="Dataset paper",
        url="https://example.org/dataset",
        autor="Researcher",
        fecha="2026",
        tema="datasets",
        puntuacion=92,
        nivel="ALTA",
        estado="APROBADA",
    )

    assert saved is True
    assert database.obtener_fuentes("datasets")[0][2] == "https://example.org/dataset"
    assert knowledge.obtener_fuente("https://example.org/dataset")[0] > 0


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as connection:
        connection.execute("""
            CREATE TABLE fuentes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                titulo TEXT NOT NULL,
                url TEXT UNIQUE NOT NULL,
                autor TEXT,
                fecha TEXT,
                tema TEXT NOT NULL,
                puntuacion INTEGER,
                nivel TEXT,
                estado TEXT NOT NULL,
                fecha_registro TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.execute("""
            INSERT INTO fuentes(titulo,url,tema,puntuacion,nivel,estado)
            VALUES ('Paper','https://example.net/paper','ai',80,'ALTA','APROBADA')
        """)

    KnowledgeDatabase(path)
    KnowledgeDatabase(path)
    assert len(Database(path).obtener_fuentes("ai")) == 1


def test_source_manager_and_evidence_collector_persist_between_instances(tmp_path):
    path = tmp_path / "knowledge.db"
    sources = SourceManager(path)
    sources.agregar("https://example.com/a", "Source A", "paper", 0.8, 0.9)

    restored_sources = SourceManager(path)
    assert len(restored_sources.obtener_fuentes_validas(0.8)) == 1

    collector = EvidenceCollector(path)
    collector.agregar("Evidence A", "https://example.com/a", "paper", "Summary", 0.95, True)
    collector.agregar("Evidence B", "https://example.com/b", "web", "Other", 0.2, False)

    restored_collector = EvidenceCollector(path)
    assert len(restored_collector.obtener_validas()) == 1
    ordered = restored_collector.ordenar_por_relevancia()
    assert ordered[0].titulo == "Evidence A"
    assert len(ordered) == 2


def test_research_and_recommendation_records_are_persistent(tmp_path):
    path = tmp_path / "knowledge.db"
    first = KnowledgeDatabase(path)
    research_id = first.agregar_investigacion(
        "image classification", "images", "agriculture", "2026-12-29", "complete"
    )
    recommendation_id = first.agregar_recomendacion(
        research_id, "CNN", "PyTorch", 0.91, "validation metrics", "2026-12-29"
    )

    second = KnowledgeDatabase(path)
    with sqlite3.connect(path) as connection:
        research_count = connection.execute("SELECT COUNT(*) FROM research").fetchone()[0]
        recommendation = connection.execute(
            "SELECT research_id FROM recommendations WHERE id = ?", (recommendation_id,)
        ).fetchone()

    assert research_id > 0
    assert research_count == 1
    assert recommendation[0] == research_id
