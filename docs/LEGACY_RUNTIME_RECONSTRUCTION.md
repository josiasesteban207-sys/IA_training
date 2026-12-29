# Legacy runtime reconstruction

## Resource monitoring

The historical `core.resource_monitor.ResourceMonitor` remains as a compatibility
adapter for callers using its Spanish API. It now constructs a snapshot before
generating recommendations and represents unavailable sensors as `None`.
GPU utilization is deliberately unknown when PyTorch does not expose a reliable
device utilization measurement. Device-wide VRAM usage is derived from CUDA free and total memory; process allocation
is not mislabeled as total device usage.

The modern training runtime continues to use `core.telemetry.resources.ResourceMonitor`.
The legacy monitor does not replace or wrap the modern telemetry implementation.

## Resource scheduler

`core.resourcescheduler.ResourceScheduler` is advisory only. It reports
observed capacity and never pauses jobs, changes batch sizes, switches devices,
or creates checkpoints. Critical thresholds are evaluated once in a single
method. VRAM availability is derived from device-wide free memory measurements. If
free VRAM cannot be measured, it remains unknown rather than being reported as zero. Hybrid capacity remains
disabled while the hybrid training engine is intentionally unimplemented.

## Model registry

`core.model_registry.ModelRegistry` persists records to
`models/registry.json` using a versioned JSON document and atomic replacement.
Existing in-memory API methods are retained. Corrupt or unsupported catalogs
raise an explicit error instead of silently starting an empty registry.

This first migration does not import or overwrite any pre-existing model files.
The JSON catalog stores metadata and paths only; it does not copy model weights.
