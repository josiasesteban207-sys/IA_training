# Resource Intelligence and Training Forecast

## Goals

The first implementation provides safe storage inspection, point-in-time hardware telemetry, a transparent training-cost estimator, and chart-ready JSON reports. It does not start training jobs, delete data, move datasets, or upload anything.

## StorageManager

- Configure an explicit root path, including an external HDD drive letter.
- inspect() reports total, used, and free bytes.
- initialize() creates standard folders without modifying existing files.
- require_capacity() enforces a configurable free-space reserve before writes.
- A missing external drive is an error; there is no silent fallback to another disk.
- No automatic cleanup is implemented. Dataset/model/checkpoint deletion remains a separate explicit operation.

## Telemetry

collect_hardware_snapshot() takes a point-in-time sample. CPU/RAM require psutil; CUDA data requires a CUDA-enabled PyTorch runtime. Missing sensors are represented as None or explanatory notes. This version does not run a background sampler.

## Training estimates

TrainingRequest calculates steps and declared dataset/checkpoint storage. Duration is only calculated when measured throughput or pilot measurements are supplied. The forecast includes optimistic, expected, and conservative scenarios with an explicit safety factor. Without calibration, time fields remain None rather than inventing a number. Peak VRAM/RAM are accepted as measured/predicted inputs; they are not guessed from dataset size.

## Reports

build_forecast_report() combines the forecast and current telemetry into JSON data, including chart-ready resource and duration series. A future UI can render these as interactive graphs. A point-in-time snapshot is not a prediction of peak usage.

## Human control and safety

This stage is preflight/reporting only. It does not launch, pause, cancel, promote, clean, or transfer jobs. A later orchestrator must require explicit user approval, enforce runtime/memory/storage limits, and record actual measurements for calibration.
