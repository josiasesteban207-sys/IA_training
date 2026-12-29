"""Persistent source catalog compatible with the original SourceManager API."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from core.knowledge.knowledge_database import KnowledgeDatabase


@dataclass
class Source:
    url: str
    titulo: str
    tipo: str
    autoridad: float
    confiabilidad: float
    fecha_agregada: str = field(default_factory=lambda: datetime.now().isoformat())


class SourceManager:
    def __init__(self, database_path="data/ai_trainer.db"):
        self.db = KnowledgeDatabase(database_path)
        self.sources: list[Source] = []
        self._refresh()

    @staticmethod
    def _from_row(row):
        _, url, title, kind, authority, reliability, date, _author = row
        return Source(
            url=url,
            titulo=title,
            tipo=kind or "",
            autoridad=float(authority or 0.0),
            confiabilidad=float(reliability or 0.0),
            fecha_agregada=date or datetime.now().isoformat(),
        )

    def _refresh(self):
        self.sources = [
            self._from_row(row)
            for row in self.db.listar_fuentes()
        ]

    def agregar(self, url, titulo, tipo, autoridad, confiabilidad):
        self.db.agregar_fuente(
            url=url, titulo=titulo, tipo=tipo, autoridad=autoridad,
            confiabilidad=confiabilidad, fecha=None,
        )
        self._refresh()
        return next(source for source in self.sources if source.url == url)

    def listar(self):
        self._refresh()
        print("\\nFUENTES REGISTRADAS")
        print("=" * 50)
        for source in self.sources:
            print(f"\\n{source.titulo}")
            print(f"URL: {source.url}")
            print(f"Tipo: {source.tipo}")
            print(f"Autoridad: {source.autoridad}")
            print(f"Confiabilidad: {source.confiabilidad}")
        return list(self.sources)

    def obtener_fuentes_validas(self, minimo=0.70):
        rows = self.db.listar_fuentes(minimo_confiabilidad=minimo)
        return [self._from_row(row) for row in rows]
