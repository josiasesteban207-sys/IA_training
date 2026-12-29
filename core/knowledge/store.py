"""Canonical SQLite knowledge store with an idempotent legacy migration."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Iterator


class KnowledgeStore:
    SCHEMA_VERSION = 1

    def __init__(self, database_path: str | Path = "data/ai_trainer.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _ensure_columns(connection: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        existing = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        for name, definition in columns.items():
            if name not in existing:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT UNIQUE NOT NULL,
                    titulo TEXT NOT NULL,
                    tipo TEXT,
                    autoridad REAL,
                    confiabilidad REAL,
                    fecha TEXT,
                    autor TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self._ensure_columns(connection, "sources", {
                "tipo": "TEXT", "autoridad": "REAL", "confiabilidad": "REAL",
                "fecha": "TEXT", "autor": "TEXT", "created_at": "TEXT",
            })
            connection.execute("""
                CREATE TABLE IF NOT EXISTS source_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL,
                    tema TEXT NOT NULL,
                    puntuacion INTEGER,
                    nivel TEXT,
                    estado TEXT NOT NULL,
                    fecha_registro TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(source_id) REFERENCES sources(id),
                    UNIQUE(source_id, tema)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS evidences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    titulo TEXT NOT NULL,
                    resumen TEXT,
                    relevancia REAL,
                    fecha TEXT,
                    fuente_validada INTEGER NOT NULL DEFAULT 0,
                    tipo TEXT,
                    FOREIGN KEY(source_id) REFERENCES sources(id)
                )
            """)
            self._ensure_columns(connection, "evidences", {
                "fuente_validada": "INTEGER NOT NULL DEFAULT 0", "tipo": "TEXT",
            })
            connection.execute("""
                CREATE TABLE IF NOT EXISTS research (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    objetivo TEXT NOT NULL,
                    tipo_datos TEXT,
                    dominio TEXT,
                    fecha TEXT,
                    estado TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    research_id INTEGER,
                    modelo TEXT,
                    framework TEXT,
                    confianza REAL,
                    motivo TEXT,
                    fecha TEXT,
                    FOREIGN KEY(research_id) REFERENCES research(id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_schema (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL
                )
            """)

            legacy_exists = connection.execute("""
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'fuentes'
            """).fetchone()
            if legacy_exists:
                legacy_rows = connection.execute("""
                    SELECT titulo, url, autor, fecha, tema, puntuacion,
                           nivel, estado, fecha_registro
                    FROM fuentes
                """).fetchall()
                for row in legacy_rows:
                    connection.execute("""
                        INSERT INTO sources(url, titulo, autor, fecha)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(url) DO UPDATE SET
                            titulo = CASE
                                WHEN sources.titulo IS NULL OR sources.titulo = ''
                                THEN excluded.titulo ELSE sources.titulo END,
                            autor = COALESCE(sources.autor, excluded.autor),
                            fecha = COALESCE(sources.fecha, excluded.fecha)
                    """, (row["url"], row["titulo"], row["autor"], row["fecha"]))
                    source_row = connection.execute(
                        "SELECT id FROM sources WHERE url = ?", (row["url"],)
                    ).fetchone()
                    connection.execute("""
                        INSERT OR IGNORE INTO source_reviews(
                            source_id, tema, puntuacion, nivel, estado, fecha_registro
                        ) VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        source_row["id"], row["tema"], row["puntuacion"],
                        row["nivel"], row["estado"], row["fecha_registro"],
                    ))

            version_row = connection.execute(
                "SELECT version FROM knowledge_schema WHERE id = 1"
            ).fetchone()
            if version_row and version_row["version"] > self.SCHEMA_VERSION:
                raise RuntimeError("La base de conocimiento tiene una versión futura.")
            connection.execute("""
                INSERT INTO knowledge_schema(id, version) VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET version = excluded.version
            """, (self.SCHEMA_VERSION,))
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def agregar_fuente(
        self, url: str, titulo: str, tipo: str | None = None,
        autoridad: float | None = None, confiabilidad: float | None = None,
        fecha: str | None = None, autor: str | None = None,
    ) -> int:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("La URL de la fuente es obligatoria.")
        if not isinstance(titulo, str) or not titulo.strip():
            raise ValueError("El título de la fuente es obligatorio.")
        with self._session() as connection:
            connection.execute("""
                INSERT INTO sources(url, titulo, tipo, autoridad, confiabilidad, fecha, autor)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    titulo = excluded.titulo,
                    tipo = COALESCE(excluded.tipo, sources.tipo),
                    autoridad = COALESCE(excluded.autoridad, sources.autoridad),
                    confiabilidad = COALESCE(excluded.confiabilidad, sources.confiabilidad),
                    fecha = COALESCE(excluded.fecha, sources.fecha),
                    autor = COALESCE(excluded.autor, sources.autor)
            """, (url.strip(), titulo.strip(), tipo, autoridad, confiabilidad, fecha, autor))
            row = connection.execute(
                "SELECT id FROM sources WHERE url = ?", (url.strip(),)
            ).fetchone()
            return int(row["id"])

    def guardar_revision(
        self, titulo: str, url: str, autor: str | None, fecha: str | None,
        tema: str, puntuacion: int, nivel: str, estado: str,
    ) -> bool:
        source_id = self.agregar_fuente(url, titulo, fecha=fecha, autor=autor)
        with self._session() as connection:
            cursor = connection.execute("""
                INSERT OR IGNORE INTO source_reviews(
                    source_id, tema, puntuacion, nivel, estado
                ) VALUES (?, ?, ?, ?, ?)
            """, (source_id, tema, puntuacion, nivel, estado))
            return cursor.rowcount == 1

    def obtener_fuentes(self, tema: str | None = None) -> list[tuple[Any, ...]]:
        query = """
            SELECT sr.id, s.titulo, s.url, s.autor, s.fecha, sr.tema,
                   sr.puntuacion, sr.nivel, sr.estado, sr.fecha_registro
            FROM source_reviews sr JOIN sources s ON s.id = sr.source_id
        """
        parameters: tuple[Any, ...] = ()
        if tema:
            query += " WHERE sr.tema = ?"
            parameters = (tema,)
        query += " ORDER BY sr.id"
        with self._session() as connection:
            return [tuple(row) for row in connection.execute(query, parameters)]

    def obtener_fuente(self, url: str) -> tuple[Any, ...] | None:
        with self._session() as connection:
            row = connection.execute("""
                SELECT id, url, titulo, tipo, autoridad, confiabilidad, fecha, autor
                FROM sources WHERE url = ?
            """, (url,)).fetchone()
            return tuple(row) if row else None

    def listar_fuentes(self, minimo_confiabilidad: float | None = None) -> list[tuple[Any, ...]]:
        query = """
            SELECT id, url, titulo, tipo, autoridad, confiabilidad, fecha, autor
            FROM sources
        """
        parameters: tuple[Any, ...] = ()
        if minimo_confiabilidad is not None:
            query += " WHERE confiabilidad >= ?"
            parameters = (minimo_confiabilidad,)
        query += " ORDER BY id"
        with self._session() as connection:
            return [tuple(row) for row in connection.execute(query, parameters)]

    def agregar_evidencia(
        self, titulo: str, url: str, tipo: str, resumen: str,
        relevancia: float, fuente_validada: bool, fecha: str | None = None,
    ) -> int:
        source_id = self.agregar_fuente(url=url, titulo=titulo, tipo=tipo)
        with self._session() as connection:
            cursor = connection.execute("""
                INSERT INTO evidences(
                    source_id, titulo, resumen, relevancia, fecha, fuente_validada, tipo
                ) VALUES (?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP), ?, ?)
            """, (
                source_id, titulo, resumen, float(relevancia), fecha,
                int(bool(fuente_validada)), tipo,
            ))
            return int(cursor.lastrowid)

    def obtener_evidencias(
        self, solo_validas: bool = False, ordenar_relevancia: bool = False,
    ) -> list[tuple[Any, ...]]:
        query = """
            SELECT e.id, e.titulo, s.url, COALESCE(e.tipo, s.tipo),
                   e.resumen, e.relevancia, e.fuente_validada, e.fecha
            FROM evidences e LEFT JOIN sources s ON s.id = e.source_id
        """
        if solo_validas:
            query += " WHERE e.fuente_validada = 1"
        query += " ORDER BY e.relevancia DESC, e.id" if ordenar_relevancia else " ORDER BY e.id"
        with self._session() as connection:
            return [tuple(row) for row in connection.execute(query)]

    def agregar_investigacion(
        self, objetivo: str, tipo_datos: str | None, dominio: str | None,
        fecha: str | None, estado: str | None,
    ) -> int:
        with self._session() as connection:
            cursor = connection.execute("""
                INSERT INTO research(objetivo, tipo_datos, dominio, fecha, estado)
                VALUES (?, ?, ?, ?, ?)
            """, (objetivo, tipo_datos, dominio, fecha, estado))
            return int(cursor.lastrowid)

    def agregar_recomendacion(
        self, research_id: int | None, modelo: str, framework: str,
        confianza: float, motivo: str, fecha: str | None,
    ) -> int:
        with self._session() as connection:
            cursor = connection.execute("""
                INSERT INTO recommendations(
                    research_id, modelo, framework, confianza, motivo, fecha
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (research_id, modelo, framework, confianza, motivo, fecha))
            return int(cursor.lastrowid)
