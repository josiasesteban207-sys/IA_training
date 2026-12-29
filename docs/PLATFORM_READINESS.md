# Integración global y observabilidad de AI_TRAINER

Etapas 96–100. Este bloque cierra el roadmap inicial con un contrato común de preparación de plataforma, agregación de observaciones y trazabilidad reproducible.

## Alcance por etapa

- **96, contrato de componentes:** cada subsistema informa nombre, estado, criticidad y detalle breve mediante `ComponentCheck`.
- **97, agregación global:** `evaluate_platform_readiness` consolida los checks en un informe único.
- **98, severidad:** un componente obligatorio no disponible bloquea la preparación; degradaciones y componentes opcionales no disponibles generan advertencias.
- **99, reproducibilidad:** los componentes se ordenan de forma estable y el informe incluye una huella SHA-256 del contenido canónico.
- **100, cierre verificable:** pruebas para escenarios listos, degradados, bloqueados, inventario vacío, duplicados, marcas temporales y determinismo.

## Uso

```python
from datetime import datetime, timezone

from core.platform_readiness import (
    ComponentCheck,
    evaluate_platform_readiness,
)

report = evaluate_platform_readiness(
    [
        ComponentCheck("training", "ready"),
        ComponentCheck("llm_evaluation", "ready"),
        ComponentCheck("remote_runtime", "unavailable", required=False),
        ComponentCheck("durable_workflows", "ready"),
    ],
    checked_at=datetime.now(timezone.utc),
)

print(report.status)
print(report.required_blockers)
print(report.warnings)
print(report.report_hash)
```

## Estados

- `ready`: todos los componentes declarados están disponibles.
- `degraded`: hay componentes degradados o capacidades opcionales no disponibles.
- `blocked`: no se proporcionó inventario o falta un componente obligatorio.

## Límites deliberados

Este módulo agrega observaciones suministradas por el caller. No inspecciona el sistema automáticamente, no importa módulos opcionales, no realiza llamadas de red, no entrena ni despliega modelos y no ejecuta workflows. Un estado `ready` significa que los checks declarados fueron reportados como listos, no que se haya demostrado la disponibilidad integral de toda infraestructura externa. No se registran secretos ni credenciales en el informe.
