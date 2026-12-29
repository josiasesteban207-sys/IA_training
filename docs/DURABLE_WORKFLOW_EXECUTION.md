# Coordinación durable de workflows supervisados

Etapas 92–95. Este bloque conecta los workflows DAG con el journal JSONL durable introducido en las etapas 88–91.

## Etapas

- **92, integración del journal:** cada paso usa su clave de idempotencia y plan exactos. Se verifica la cadena antes de ejecutar y se rechaza cualquier clave ya registrada.
- **93, registro transaccional por paso:** el evento `started` se escribe y sincroniza antes de llamar al adaptador. Solo un `ActionResult` observado produce un evento terminal `succeeded` o `failed`.
- **94, reconciliación tras reinicio:** el informe correlaciona cada paso del plan con el journal: `succeeded`, `failed`, `unknown` o `not_started`. Los inicios sin resultado se convierten en `unknown`.
- **95, reanudación segura:** el sistema no reanuda ni reintenta. Los pasos desconocidos requieren conciliación manual; los pasos no iniciados requieren validar de nuevo la política y obtener aprobaciones vigentes antes de una nueva ejecución explícita.

## Uso

```python
from core.durable_execution_ledger import DurableExecutionLedger
from core.durable_workflow_execution import (
    execute_durable_workflow,
    inspect_durable_workflow_recovery,
)

journal = DurableExecutionLedger("telemetry/workflow-ledger.jsonl")

report = execute_durable_workflow(
    plan,
    policies,
    approvals,
    adapter,  # adaptador explícito ya autorizado
    journal,
)

# Después de un reinicio, inspeccionar y conciliar. Esto no ejecuta acciones.
recovery = inspect_durable_workflow_recovery(plan, journal)
for step in recovery.steps:
    print(step.step_id, step.status, step.recommended_action)
```

## Garantías y límites

- La validación de políticas, hashes y aprobaciones del workflow existente se ejecuta antes de la primera llamada al adaptador.
- El journal registra el inicio durable antes del efecto externo y registra únicamente resultados observados válidos.
- Si el adaptador lanza una excepción o devuelve un resultado inválido, el inicio queda pendiente y la recuperación lo clasifica como `unknown`.
- Las claves de idempotencia presentes en el journal quedan consumidas, incluso si el resultado es desconocido. No se reutilizan.
- La recuperación nunca llama al adaptador, no reintenta y no crea aprobaciones.
- Una aprobación antigua no se considera autorización para una nueva ejecución. Deben volver a validarse la política y la aprobación.
- El journal mantiene las limitaciones documentadas: escritor único coordinado entre hilos del mismo proceso, sin bloqueo multiproceso ni checkpoint externo contra borrado de sufijo completo.
- La ejecución sigue siendo secuencial y fail-fast. No se agregan scheduler, workers, paralelismo, llamadas de red ni rollback implícito.
