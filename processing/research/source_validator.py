"""Policy-aware validation of candidate research sources."""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from rules.policies import TrainingPolicy


@dataclass(frozen=True)
class Source:
    titulo: str
    url: str
    autor: str | None = None
    fecha: str | None = None
    tiene_referencias: bool = False


@dataclass(frozen=True)
class ValidationResult:
    aprobada: bool
    puntuacion: int
    nivel: str
    razones: list[str]


class SourceValidator:
    TRUSTED_SUFFIXES = (
        ".edu", ".gov", ".org", "who.int", "fao.org", "apa.org",
    )

    def __init__(self, policy: TrainingPolicy):
        if policy is None:
            raise ValueError("Se requiere una política de entrenamiento.")
        self.policy = policy

    @staticmethod
    def _host_matches(host: str, configured: str) -> bool:
        value = configured.strip().lower()
        if not value:
            return False
        parsed = urlparse(value if "://" in value else "//" + value)
        candidate = (parsed.hostname or "").rstrip(".")
        return bool(candidate) and (host == candidate or host.endswith("." + candidate))

    @classmethod
    def _is_trusted_host(cls, host: str) -> bool:
        for suffix in cls.TRUSTED_SUFFIXES:
            if suffix.startswith("."):
                if host.endswith(suffix):
                    return True
            elif host == suffix or host.endswith("." + suffix):
                return True
        return False

    def validar(self, source: Source) -> ValidationResult:
        reasons: list[str] = []
        score = 0

        raw_url = source.url.strip() if isinstance(source.url, str) else ""
        parsed = urlparse(raw_url)
        host = (parsed.hostname or "").lower().rstrip(".")
        valid_url = (
            parsed.scheme in {"http", "https"}
            and bool(host)
            and parsed.username is None
            and parsed.password is None
        )

        if not valid_url:
            return ValidationResult(
                aprobada=False,
                puntuacion=0,
                nivel="BAJA",
                razones=["La URL debe ser HTTP/HTTPS y contener un host válido."],
            )

        blocked = any(
            self._host_matches(host, item)
            for item in self.policy.fuentes_bloqueadas
        )
        if blocked:
            return ValidationResult(
                aprobada=False,
                puntuacion=0,
                nivel="BAJA",
                razones=["El dominio está bloqueado por la política."],
            )

        allowed_domains = [
            item for item in self.policy.fuentes_permitidas if item.strip()
        ]
        allowlisted = (
            not allowed_domains
            or any(self._host_matches(host, item) for item in allowed_domains)
        )
        if not allowlisted:
            reasons.append("El dominio no está incluido en la lista permitida.")

        has_author = isinstance(source.autor, str) and bool(source.autor.strip())
        has_date = isinstance(source.fecha, str) and bool(source.fecha.strip())

        if has_author:
            score += 20
            reasons.append("La fuente identifica a su autor.")
        elif self.policy.exigir_autor:
            reasons.append("Falta el autor requerido por la política.")

        if has_date:
            score += 15
            reasons.append("La fuente incluye una fecha.")
        elif self.policy.exigir_fecha:
            reasons.append("Falta la fecha requerida por la política.")

        if source.tiene_referencias:
            score += 25
            reasons.append("La fuente declara referencias.")
        elif self.policy.exigir_referencias:
            reasons.append("Faltan las referencias requeridas por la política.")

        trusted = self._is_trusted_host(host)
        if trusted:
            score += 30
            reasons.append("El dominio pertenece a una categoría prioritaria.")
        else:
            reasons.append("El dominio no pertenece a una categoría prioritaria.")

        if allowlisted and allowed_domains:
            score += 10
            reasons.append("El dominio cumple la lista permitida.")

        missing_required = (
            (self.policy.exigir_autor and not has_author)
            or (self.policy.exigir_fecha and not has_date)
            or (self.policy.exigir_referencias and not source.tiene_referencias)
        )
        approved = (
            allowlisted
            and score >= 75
            and (not missing_required or self.policy.permitir_contenido_no_verificado)
        )

        level = "ALTA" if score >= 75 else "MEDIA" if score >= 50 else "BAJA"
        if not approved:
            reasons.append("La fuente no alcanza los criterios de aprobación.")
        return ValidationResult(approved, score, level, reasons)
