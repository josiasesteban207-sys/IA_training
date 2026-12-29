"""Compatibility facade for the canonical knowledge SQLite store."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from core.knowledge.store import KnowledgeStore


class Database:
    def __init__(self, db_path: str | Path = "data/ai_trainer.db"):
        self.db_path = str(db_path)
        self.store = KnowledgeStore(self.db_path)

    def conectar(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def crear_tablas(self) -> None:
        self.store._initialize()

    def guardar_fuente(
        self, titulo, url, autor, fecha, tema, puntuacion, nivel, estado
    ) -> bool:
        return self.store.guardar_revision(
            titulo=titulo, url=url, autor=autor, fecha=fecha, tema=tema,
            puntuacion=puntuacion, nivel=nivel, estado=estado,
        )

    def obtener_fuentes(self, tema=None):
        return self.store.obtener_fuentes(tema)
