# Legacy job and checkpoint lifecycle

## CheckpointManager

Checkpoint metadata is persisted in a versioned JSON manifest using a
temporary file, file flush/synchronization, and atomic replacement. Each job
has an independent best-checkpoint selection. Epochs and finite numeric
metrics are validated, duplicate epochs are rejected, and malformed or
incompatible manifests fail closed.

Public reads and returned values are defensive deep copies. Mutating a
returned checkpoint, metrics dictionary, or checkpoint collection cannot
mutate the manager's in-memory state.

The atomic replacement prevents readers from observing a partially written
manifest. The lock is local to one manager instance: concurrent writers in
separate processes or separate manager instances targeting the same directory
are not coordinated. Directory-entry durability after sudden power loss
depends on the platform and filesystem.

The manager stores metadata and artifact paths only. It does not serialize
model weights, verify that referenced artifacts exist, or restore model state.

## TrainingJobManager

The legacy job manager is a thread-safe, in-memory metadata state machine.
Public methods return defensive snapshots, and nested configuration data is
copied so caller mutations do not alter internal state. Configurations that
cannot be safely deep-copied are rejected before a job is registered. Job
identifiers are strict positive integers; unknown jobs consistently raise
ValueError.

Progress must be monotonic and cannot exceed the configured epoch total.
Updating metrics at the current epoch is allowed. State transitions are
validated, and terminal states cannot be restarted or cancelled again.

This manager does not execute training, survive process restarts, retry failed
jobs, or replace the durable supervised workflow runtime and execution ledger.
Use the durable workflow subsystem for supervised execution and recovery.
