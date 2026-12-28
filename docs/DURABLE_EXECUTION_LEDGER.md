# Durable supervised execution ledger

The module `core/durable_execution_ledger.py` adds a local append-only JSONL journal for supervised operations.

## Event lifecycle

1. Call `begin(plan_id, idempotency_key, approval_id)` and wait for the durable append to finish.
2. Only then may the already-approved caller invoke its explicitly injected adapter.
3. Call `finish(..., success=...)` with the observed adapter result.
4. After a process restart, construct the ledger again and call `recover()`.

Each event contains a sequence number, timestamp, event type, payload, previous hash, and SHA-256 event hash. Every append is flushed and fsynced. Replay verifies the available chain and validates operation state transitions. It detects altered events, reordering, and removal of an interior event, but cannot detect deletion of a complete trailing suffix without an external checkpoint.

## Recovery semantics

An operation with a durable `started` event but no terminal event is ambiguous. Recovery appends an `interrupted` event and reports its status as `unknown`. It is deliberately not retried. An operator must reconcile the external system before any new request is considered.

Terminal operations remain terminal. Re-running recovery does not append duplicate interruption events. Reusing an idempotency key is rejected, including keys belonging to unknown operations.

## Boundaries and limitations

- This is a local single-writer journal. A thread lock coordinates callers in one process; cross-process locking is not provided.
- SHA-256 chaining detects event modification, reordering, and interior deletion when later events remain. It detects a partially written final line, but cannot detect removal of complete trailing events without an external checkpoint. It is not a digital signature and cannot authenticate an operator or prevent a privileged actor from rewriting the whole file and recomputing the chain.
- The caller must place `begin` before the external side effect and `finish` after observing its outcome. A crash between the side effect and `finish` correctly becomes `unknown`.
- The journal does not execute actions, schedule work, retry operations, change policies, or bypass human approvals.
- Keep the journal on a filesystem that honors append and fsync semantics. Back it up using a controlled process.

## Example

```python
from core.durable_execution_ledger import DurableExecutionLedger

ledger = DurableExecutionLedger("telemetry/execution-ledger.jsonl")
ledger.begin(
    plan_id="plan-2026-001",
    idempotency_key="evaluation-2026-001",
    approval_id="approval-2026-001",
)

# Invoke the approved, explicitly injected adapter here.
# After observing its result:
ledger.finish(
    plan_id="plan-2026-001",
    idempotency_key="evaluation-2026-001",
    success=True,
    result_reference="report:2026-001",
)

# On restart:
recovered = ledger.recover()
```
