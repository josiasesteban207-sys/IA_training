"""Compatibility facade for persistent knowledge, evidence and research data."""
from __future__ import annotations

from pathlib import Path

from core.knowledge.store import KnowledgeStore


class KnowledgeDatabase:
    def __init__(self, database_path: str | Path = "data/ai_trainer.db"):
        self.database_path = Path(database_path)
        self.store = KnowledgeStore(self.database_path)

    def crear_tablas(self) -> None:
        self.store._initialize()

    def agregar_fuente(
        self, url, titulo, tipo, autoridad, confiabilidad, fecha, autor=None
    ) -> int:
        return self.store.agregar_fuente(
            url=url, titulo=titulo, tipo=tipo, autoridad=autoridad,
            confiabilidad=confiabilidad, fecha=fecha, autor=autor,
        )

    def obtener_fuente(self, url):
        return self.store.obtener_fuente(url)

    def listar_fuentes(self, minimo_confiabilidad=None):
        return self.store.listar_fuentes(minimo_confiabilidad)

    def agregar_evidencia(
        self, titulo, url, tipo, resumen, relevancia, fuente_validada, fecha=None
    ):
        return self.store.agregar_evidencia(
            titulo, url, tipo, resumen, relevancia, fuente_validada, fecha
        )

    def obtener_evidencias(self, solo_validas=False, ordenar_relevancia=False):
        return self.store.obtener_evidencias(solo_validas, ordenar_relevancia)

    def agregar_investigacion(self, objetivo, tipo_datos, dominio, fecha, estado):
        return self.store.agregar_investigacion(
            objetivo, tipo_datos, dominio, fecha, estado
        )

    def agregar_recomendacion(
        self, research_id, modelo, framework, confianza, motivo, fecha
    ):
        return self.store.agregar_recomendacion(
            research_id, modelo, framework, confianza, motivo, fecha
        )

    def cerrar(self) -> None:
        # Connections are scoped to individual operations and closed immediately.
        return None
