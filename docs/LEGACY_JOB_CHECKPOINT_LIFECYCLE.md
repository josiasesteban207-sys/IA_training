# Legacy job and checkpoint lifecycle

## CheckpointManager

Checkpoint metadata is persisted in an atomic, versioned JSON manifest under
the configured checkpoint directory. Each job has its own best-checkpoint
selection. The manager validates epochs and finite numeric metrics, rejects
duplicate epochs for a job, and fails closed if its manifest is corrupt.

The manager records metadata and paths. It does not serialize model weights,
verify that a referenced artifact exists, or restore a model into memory.

## TrainingJobManager

The legacy job manager is a thread-safe, in-memory metadata state machine.
It validates configuration, monotonic epoch progress, finite metrics, and
legal state transitions. It does not execute training, survive process
restarts, retry failed jobs, or replace the durable supervised workflow
runtime and execution ledger.

Use the durable workflow subsystem for supervised execution and recovery.
