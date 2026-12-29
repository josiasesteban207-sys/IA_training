# Legacy dataset tools reconstruction

## DatasetProfiler

- Validates the input path before host metadata discovery.
- Requires a directory and skips symbolic links.
- Hashes files in bounded chunks instead of loading whole files into memory.
- Validates JSON and CSV syntax, and verifies image files when Pillow is installed.
- Counts empty, unreadable and invalid supported-format files as corrupt.
- Keeps host/device metadata optional so sensor failures do not prevent profiling.

For unknown binary formats, successful reading and hashing only establish
readability, not semantic file validity. The profiler does not claim otherwise.

## DatasetPreparationEngine

- Validates profile counts and class distributions.
- Emits review actions rather than destructive automatic operations.
- Does not delete duplicates or corrupted files.
- Requires an explicit approved plan before any future execution layer.
- Calls out data leakage prevention when proposing train/validation/test splits.

The modern dataset and training engines are not modified.
