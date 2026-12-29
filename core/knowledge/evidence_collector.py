"""Persistent evidence collection compatible with the original API."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from core.knowledge.knowledge_database import KnowledgeDatabase


@dataclass
class Evidence:
    titulo: str
    url: str
    tipo: str
    resumen: str
    relevancia: float
    fuente_validada: bool
    fecha: str = field(default_factory=datetime.now().isoformat)


class EvidenceCollector:
    def __init__(self, database_path="data/ai_trainer.db"):
        self.db = KnowledgeDatabase(database_path)

    def agregar(
        self, titulo, url, tipo, resumen, relevancia, fuente_validada
    ):
        return self.db.agregar_evidencia(
            titulo=titulo, url=url, tipo=tipo, resumen=resumen,
            relevancia=relevancia, fuente_validada=fuente_validada,
        )

    def obtener_validas(self):
        return self.db.obtener_evidencias(solo_validas=True)

    def ordenar_por_relevancia(self):
        return self.db.obtener_evidencias(ordenar_relevancia=True)

    def mostrar(self):
        print("\\nEVIDENCIAS RECOPILADAS")
        print("=" * 60)
        evidences = self.ordenar_por_relevancia()
        for evidence in evidences:
            _, title, url, kind, summary, relevance, validated, date = evidence
            print(f"\\n{title}")
            print(f"URL: {url}")
            print(f"Tipo: {kind}")
            print(f"Relevancia: {relevance}")
            print(f"Validada: {bool(validated)}")
            print(f"Resumen: {summary}")
        return evidences
