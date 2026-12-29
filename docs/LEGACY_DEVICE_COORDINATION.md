# Legacy device and coordination reconstruction

## Scope

This change is limited to the compatibility device inventory, selector and
training coordinator. The modern training engines, telemetry, durable workflow
ledger and runtime packages are not modified.

## Corrections

- Map the real HardwareProfile names (sistema, procesador, ram_gb, vram_gb)
  while retaining compatibility aliases for older profile objects.
- Validate device identifiers and resource capacities; reject duplicate IDs.
- Restrict selectable devices to authorized, available states.
- Consolidate duplicated selector scoring into one deterministic path.
- Validate modality and memory requirements.
- Reserve a device before publishing coordinator state, so failed starts do
  not leave stale model or assignment reservations.
- Release reservations only after the device manager confirms completion.
- Protect in-memory transitions with re-entrant locks.

## Boundary

These classes remain in-memory compatibility components. Durable execution
and recovery remain the responsibility of core.runtime and the durable
workflow ledger. This change does not claim distributed locking or durable
multi-process coordination.
