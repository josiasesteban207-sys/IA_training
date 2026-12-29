"""Persistent evidence collection compatible with the original EvidenceCollector API."""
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
    fecha: str = field(default_factory=lambda: datetime.now().isoformat())


class EvidenceCollector:
    def __init__(self, database_path="data/ai_trainer.db"):
        self.db = KnowledgeDatabase(database_path)
        self.evidencias: list[Evidence] = []
        self._refresh()

    @staticmethod
    def _from_row(row):
        _, title, url, kind, summary, relevance, validated, date = row
        return Evidence(
            titulo=title,
            url=url or "",
            tipo=kind or "",
            resumen=summary or "",
            relevancia=float(relevance or 0.0),
            fuente_validada=bool(validated),
            fecha=date or datetime.now().isoformat(),
        )

    def _refresh(self):
        self.evidencias = [
            self._from_row(row)
            for row in self.db.obtener_evidencias()
        ]

    def agregar(
        self, titulo, url, tipo, resumen, relevancia, fuente_validada
    ):
        self.db.agregar_evidencia(
            titulo=titulo, url=url, tipo=tipo, resumen=resumen,
            relevancia=relevancia, fuente_validada=fuente_validada,
        )
        self._refresh()
        return self.evidencias[-1]

    def obtener_validas(self):
        rows = self.db.obtener_evidencias(solo_validas=True)
        return [self._from_row(row) for row in rows]

    def ordenar_por_relevancia(self):
        rows = self.db.obtener_evidencias(ordenar_relevancia=True)
        return [self._from_row(row) for row in rows]

    def mostrar(self):
        evidences = self.ordenar_por_relevancia()
        print("\\nEVIDENCIAS RECOPILADAS")
        print("=" * 60)
        for evidence in evidences:
            print(f"\\n{evidence.titulo}")
            print(f"URL: {evidence.url}")
            print(f"Tipo: {evidence.tipo}")
            print(f"Relevancia: {evidence.relevancia}")
            print(f"Validada: {evidence.fuente_validada}")
            print(f"Resumen: {evidence.resumen}")
        return evidences
