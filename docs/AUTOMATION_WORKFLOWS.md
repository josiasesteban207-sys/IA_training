# Orquestación de workflows supervisados

Etapas 84–87. Este bloque amplía la automatización supervisada con workflows declarativos, dependencias explícitas, compilación de planes y ejecución secuencial bajo aprobación por paso.

## Etapas

- **84, definición y dependencias:** workflows de 1 a 50 pasos, identificadores únicos, solicitante consistente, claves de idempotencia no repetidas y grafo acíclico dirigido (DAG). El orden topológico es determinista.
- **85, compilación dry-run:** cada paso reutiliza core.supervised_automation.create_dry_run_plan y su política allowlist. El plan global contiene hashes de los planes individuales y un hash propio.
- **86, aprobación por paso:** se reutiliza HumanApproval de la etapa 82. Cada aprobación debe corresponder al hash exacto del plan de ese paso, pertenecer a un revisor distinto del solicitante y estar vigente. Todas las aprobaciones requeridas se prevalidan antes de invocar el adaptador por primera vez.
- **87, orquestación secuencial:** ejecución en orden topológico mediante execute_approved_plan. La primera acción fallida detiene el workflow y marca los pasos restantes como omitidos.

## Ejemplo

\`\`\`python
from datetime import datetime, timedelta, timezone
from core.supervised_automation import (
    ActionRequest, AutomationPolicy, PolicyRegistry, record_human_approval,
)
from core.automation_workflows import (
    WorkflowDefinition, WorkflowStep, create_workflow_plan, execute_workflow,
)

policies = PolicyRegistry()
policies.register(AutomationPolicy(
    policy_id="evaluation-policy",
    allowed_actions=frozenset({"run_evaluation", "export_report"}),
    maximum_risk="low",
))

workflow = WorkflowDefinition(
    workflow_id="nightly-evaluation",
    requester_id="operator-1",
    steps=(
        WorkflowStep(
            "evaluate",
            ActionRequest("req-1", "operator-1", "run_evaluation",
                          {"dataset": "dataset-v1"}, idempotency_key="run-1"),
            "evaluation-policy",
        ),
        WorkflowStep(
            "report",
            ActionRequest("req-2", "operator-1", "export_report",
                          {"format": "json"}, idempotency_key="run-2"),
            "evaluation-policy",
            depends_on=("evaluate",),
        ),
    ),
)

plan = create_workflow_plan(workflow, policies)
approvals = {
    step.step_id: record_human_approval(
        step.plan,
        reviewer_id="reviewer-1",
        decision="approved",
        reason_code="workflow_reviewed",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    for step in plan.steps
}
# execute_workflow requiere un ActionAdapter explícito y un ExecutionLedger.
\`\`\`

## Límites operativos

- No hay scheduler, ejecución en paralelo, reintentos automáticos, workers persistentes ni llamadas de red.
- El workflow no crea aprobaciones automáticamente. Cada paso sujeto a política requiere su aprobación humana individual.
- Todas las aprobaciones requeridas y las políticas se comprueban antes de la primera llamada al adaptador.
- La ejecución es fail-fast: un resultado fallido detiene los pasos posteriores. No se ejecuta rollback implícito.
- Los hashes detectan alteraciones accidentales, pero no autentican identidades. La aplicación debe autenticar revisores y autorizar sus roles.
- El ledger sigue siendo en memoria; no es una cola distribuida ni un almacén transaccional.
- Los adaptadores deben imponer límites duros de tiempo y garantizar idempotencia externa cuando corresponda.
- Los workflows son contratos de orquestación, no autorización para automatizar despliegues, transferencias de datos o acciones fuera de las allowlists.

Este módulo no sustituye el control de acceso de la aplicación ni convierte la automatización en un proceso autónomo.
