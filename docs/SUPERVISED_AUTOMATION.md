# Automatización supervisada

Etapas 80–83 de AI_TRAINER. Este módulo separa política, planificación, aprobación y ejecución.

## Etapas

- **80, políticas:** registro inmutable de allowlists, riesgo máximo, duración y número de ejecuciones.
- **81, dry-run:** valida y calcula una huella SHA-256 del plan; no ejecuta ni agenda acciones.
- **82, aprobación humana:** decisión explícita con revisor distinto del solicitante, motivo, caducidad y vínculo al hash exacto del plan.
- **83, ejecución supervisada:** adaptador inyectado, comprobación de política y aprobación, clave de idempotencia, límite de ejecuciones y registro de resultado. Rollback solo si la política lo permite.

## Ejemplo

```python
from datetime import datetime, timedelta, timezone
from core.supervised_automation import (
    ActionRequest, ActionResult, AutomationPolicy, ExecutionLedger,
    PolicyRegistry, create_dry_run_plan, record_human_approval,
    execute_approved_plan,
)

policy = AutomationPolicy(
    policy_id="evaluation-policy",
    allowed_actions=frozenset({"run_evaluation"}),
    maximum_risk="low",
)
registry = PolicyRegistry()
registry.register(policy)

request = ActionRequest(
    request_id="req-001", requester_id="operator-1",
    action="run_evaluation", parameters={"dataset": "dataset-v1"},
    risk="low", idempotency_key="run-001",
)
plan = create_dry_run_plan(request, registry.get("evaluation-policy"))

approval = record_human_approval(
    plan, reviewer_id="reviewer-1", decision="approved",
    reason_code="meets_policy",
    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
)

# El adaptador real debe ser implementado e inyectado por la aplicación.
```

## Límites de seguridad y operación

- El módulo no ejecuta shell, Python arbitrario, comandos de sistema ni llamadas de red.
- No existe aprobación automática ni autoaprobación del solicitante. La identidad del revisor recibida por esta librería es un dato declarado por el llamador: la aplicación debe autenticar al usuario y autorizar su rol antes de invocar la función.
- La aprobación queda ligada al hash del plan y vence en un máximo de siete días. El hash SHA-256 detecta alteraciones accidentales, pero no es una firma ni prueba quién aprobó; producción debe emitir y verificar aprobaciones con una identidad autenticada y una firma/HMAC protegida por el servidor.
- La política se vuelve a comprobar inmediatamente antes de ejecutar.
- Las claves de idempotencia de ejecución y rollback se controlan dentro del ledger del proceso; un rollback exitoso no puede repetirse con la misma clave.
- El ledger incluido es en memoria. Producción requiere almacenamiento transaccional y control de concurrencia compartido.
- El adaptador debe imponer el límite real de tiempo. La comprobación posterior de duración detecta un exceso reportado, pero no interrumpe por sí misma un proceso bloqueado.
- El rollback exige un registro exitoso, reversible y correspondiente al plan y política; es una solicitud al adaptador, no una garantía de reversión.
- Las acciones no están conectadas a promoción ni despliegue automático. Toda operación sensible debe mantener aprobación humana externa.

Los registros contienen identificadores, códigos y referencias de salida, no prompts ni contenido de datasets. Este módulo es una capa de dominio de referencia, no un sistema de autorización listo para producción.
