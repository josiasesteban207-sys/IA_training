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
    fecha_agregada: str = field(default_factory=datetime.now().isoformat)


class SourceManager:
    def __init__(self, database_path="data/ai_trainer.db"):
        self.db = KnowledgeDatabase(database_path)

    def agregar(self, url, titulo, tipo, autoridad, confiabilidad):
        self.db.agregar_fuente(
            url=url, titulo=titulo, tipo=tipo, autoridad=autoridad,
            confiabilidad=confiabilidad, fecha=None,
        )
        return self.db.obtener_fuente(url)

    def listar(self):
        sources = self.db.listar_fuentes()
        print("\\nFUENTES REGISTRADAS")
        print("=" * 50)
        for source in sources:
            _, url, title, kind, authority, reliability, date, author = source
            print(f"\\n{title}")
            print(f"URL: {url}")
            print(f"Tipo: {kind}")
            print(f"Autoridad: {authority}")
            print(f"Confiabilidad: {reliability}")
        return sources

    def obtener_fuentes_validas(self, minimo=0.70):
        return self.db.listar_fuentes(minimo_confiabilidad=minimo)
