# AI_TRAINER 2.0: integration and release criteria

## Product direction

AI_TRAINER 2.0 is a supervised local-first training workbench. Its interface may recommend actions, but it must not start training, fetch remote data, overwrite artifacts, or transfer user files without an explicit action and confirmation.

## Model families and ONNX boundary

- **ML**: the current `SklearnMLEngine` supports numeric-feature CSV classification and regression with a small allowlist of estimators.
- **DL**: the current `PyTorchDLEngine` supports local image-classification datasets organized by class folders. It is not a general-purpose trainer for every file type.
- **LLM**: the current `LocalLLMSFTEngine` is a local supervised fine-tuning adapter for compatible local causal language models and validated datasets. Optional dependencies and model-specific requirements can make it unavailable.
- **ONNX**: ONNX is an interchange and inference format, not a fourth training family. AI_TRAINER can inspect ONNX graphs and visualize their declared topology/initializers. Training should happen in a supported framework; export to ONNX and validate numerical equivalence separately.

The common engine registry deliberately keeps framework-specific validation and training inside each adapter. A UI selector must not imply that a family is usable unless its engine and dependencies have passed readiness checks.

## Data intake policy

A dataset must be profiled and validated before it is assigned to an engine. `DataIntakeService` provides a read-only local preflight for CSV, JSON, JSONL, UTF-8 text, common image formats, and ONNX artifacts. It records relative paths, sizes, SHA-256 hashes, rejected files, and candidate engine families. It does not extract archives, execute files, upload content, or start training. The accepted format is determined by the selected engine, not by the file extension alone:

| Family | Current supported input | Important boundary |
| --- | --- | --- |
| ML | Numeric-feature CSV with a target column; logistic regression, random forest, ridge, and parameter-bounded MLP estimators | Categorical feature encoding and arbitrary documents are not implemented by the current engine. |
| DL | ImageFolder-style class directories | A folder of mixed files is not automatically a labeled training set. |
| LLM | Engine-specific local SFT dataset format | Tokenizer/model compatibility and assistant-token masks are validated. |
| ONNX | Existing `.onnx` model for inspection/export validation | Not a training dataset or trainable engine. |

A file-intake match is only a candidate: ML must still validate numeric features and a target column, DL must validate its class folders and sample counts, and LLM must validate the conversational JSONL schema and tokenizer chat template. An ONNX extension is only recognized here; use Model Studio's ONNX checker/adapter for model inspection.

Importing a file does not make it safe or suitable for training. Keep source files read-only, record their origin and SHA-256, reject unsupported/corrupt content, and write processed data and artifacts to a separate destination. Archives and executable files must never be extracted or executed implicitly.

## Web research and offline mode

Network access is optional. The existing research adapter uses DuckDuckGo's HTML search endpoint; search results are candidate links, not verified knowledge or a training corpus. Domain filtering can scope a query to a site. The UI should expose an explicit web-search choice and a no-network mode. When offline mode is selected, no search request should be attempted. A user must review and explicitly approve any downloaded or collected material before it becomes training data. Do not scrape authenticated sites, bypass access controls, or treat search snippets as source documents.

## Architecture recommendations and neural visualization

The `core.planning.architecture_recommender` module provides a deterministic, parameter-budgeted MLP starting-point heuristic for tabular tasks. Training Center can pass the suggested hidden-layer widths to the scikit-learn MLP classifier/regressor after explicit approval. The recommendation does not promise best accuracy; manual layer widths remain available, and the engine independently enforces the parameter budget. MLP results record iteration count, loss, iteration-limit status, and any convergence warnings so a completed process is not confused with a converged model.

The Neural Field Visualizer is evidence-based. It may show known topology, stored weights, explicitly captured activations, and recorded training steps. It must not invent neurons, weights, activations, gradients, or training history. A layer width is a model feature/channel count where the adapter can establish that fact, not necessarily a biological-style neuron count.

## Stable 2.0 release gates

1. Every family shown as available passes dependency and capability checks.
2. ML, DL, and LLM have separate end-to-end smoke tests using tiny local fixtures.
3. Data intake tests cover malformed, corrupt, oversized, duplicate, and unsupported files.
4. Web search is opt-in; offline mode is proven not to call a network adapter.
5. Every training run requires explicit approval and writes isolated artifacts.
6. Cancellation, failure, resource cleanup, experiment provenance, and restart behavior are tested rather than inferred from UI labels.
7. The visualizer is tested against real snapshots from supported adapters.
8. Full CI passes, then the packaged desktop application is exercised on the target Windows environment with the actual optional dependencies.
9. Documentation states exactly which formats, model architectures, devices, and optional packages are supported.

A green unit-test suite is necessary but not sufficient for a stable release. Hardware-specific CUDA/VRAM behavior and packaged Windows UI behavior require target-machine validation.
