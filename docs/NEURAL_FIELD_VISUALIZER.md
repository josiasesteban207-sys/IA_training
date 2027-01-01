# Neural Field Visualizer

## Purpose

The Neural Field Visualizer is an evidence-backed inspection subsystem for model topology, parameters, explicitly captured activations, and snapshots across training steps. It does not train models and does not claim every model is a conventional graph of individual neurons.

## Architecture

- Adapters extract model-specific facts. Supported adapters inspect PyTorch nn.Module models, fitted scikit-learn MLP estimators, and ONNX graphs.
- NeuralFieldSnapshot validates finite coordinates, unique node IDs, edge references, metrics, and provenance.
- 4D mathematics rotates points in any of six coordinate planes and projects them to 3D.
- SnapshotTimeline appends snapshots as JSONL and exports a JSON array for downstream viewers.

## Coordinate semantics

X/Y/Z/W are visualization-embedding coordinates, not additional learned axes of the underlying network. W is populated from an explicitly captured activation summary where available; otherwise it is zero and marked layout_default. Time is separate and represented by training_step and ordered snapshots. A 4D projection is not evidence that the model computes in four spatial dimensions.

## Data integrity

- Activations are not_captured unless the caller explicitly supplies sample_input to TorchModelAdapter.capture.
- Activation capture performs one evaluation-mode forward pass under no_grad, restores the original training/evaluation state, and does not call an optimizer.
- Parameter-derived edge weights preserve the signed values of actual Linear/Conv parameters; convolution kernels are averaged over spatial kernel axes. They are not gradients and do not imply causal importance.
- Edges are emitted only when a known prior feature width matches a supported Linear/Conv input width. Unknown or grouped-convolution mappings are omitted rather than guessed.
- Displayed units represent output features/channels where the adapter can establish their width. They are not necessarily individual biological-style neurons. Per-unit activation summaries are captured independently; a layer-wide mean is never copied to every unit.
- Missing values remain None with explicit status. No random or fabricated activations, weights, losses, or metrics are generated.
- Large models are bounded by adapter node/edge limits.

## Current adapter coverage

| Family | Support | Limitations |
|---|---|---|
| PyTorch MLP / Linear | Structure and parameter edges | Activations require explicit sample input |
| PyTorch CNN 1D/2D/3D | Output-channel topology, explicit per-channel activation summaries, supported convolution parameter edges | Spatial activations are reduced across batch/spatial axes; grouped-convolution edges are omitted |
| Other PyTorch modules | Generic leaf-module inventory and known feature widths (for example embeddings and normalization layers) | Unsupported parameter layouts are not drawn as weighted edges; unknown feature widths remain unrepresented |
| scikit-learn MLPClassifier / MLPRegressor | Fitted coefs_ topology and coefficients | Activation capture not exposed |
| LLM / transformer | PyTorch module inventory when loaded as nn.Module | Token, attention-head and KV-cache semantics need dedicated adapter |
| ONNX graphs | Operator topology, inferred tensor shapes, floating-point initializer counts, supported Conv/MatMul weights, and provable identity feature dependencies | Runtime activations and training history are not inferred; unsupported operators/shape mappings are represented conservatively |\n| Remote models | Not implemented | Dedicated adapters and provenance contracts required |

## Example

```python
from core.visualization.neural_field import TorchModelAdapter, SnapshotTimeline
adapter = TorchModelAdapter(max_nodes_per_layer=48, max_edges=2500)
snapshot = adapter.capture(model, sample_input=batch, training_step=epoch)
timeline = SnapshotTimeline("runs/neural_field/history.jsonl")
timeline.append(snapshot)
timeline.export_json("runs/neural_field/export.json")
```

Do not pass sensitive user data as sample_input unless its use is authorized. Prefer a representative synthetic or consented validation batch and avoid retaining raw inputs. Only activation summaries are retained.

## PyTorch DL engine integration

The DL training engine records snapshots only when explicitly enabled in the TrainingRequest config:

```python
{
    "neural_field_enabled": True,
    "neural_field_capture_interval": 1,
    "neural_field_capture_activations": False,
    "neural_field_path": "runs/telemetry/neural_field.jsonl",
}
```

Set `neural_field_capture_activations=True` only when activation summaries are required. The engine uses a single validation batch item for that epoch's capture and stores summary statistics, never the raw image tensor. If capture fails, the training run continues and reports a `neural_field_warning` in its result metadata.

## Current viewer and integration boundaries

The included Canvas viewer loads exported JSON snapshots, rotates the W coordinate in any supported 4D plane, rotates the projected 3D scene, and scrubs/plays the ordered snapshot list. The PyTorch DL engine can now record one snapshot at configured epoch intervals when explicitly enabled. Activation capture remains a separate opt-in and uses one validation sample for summary extraction only; raw inputs are not written to the timeline.

## Roadmap

1. Add training callbacks that record snapshots at configured intervals without retaining raw sample inputs.
2. Add dedicated transformer semantics (attention heads, token dimensions and KV-cache metadata).
3. Add ONNX and remote-runtime adapters with explicit capability/provenance contracts.
4. Add browser automation and larger-model performance tests.


## Planned architecture snapshots

Model Studio can export a topology-only MLP proposal produced by the advisory
architecture recommender. These snapshots use `model_type=architecture_proposal`
and provenance fields that explicitly state `weights=not_trained` and
`activations=not_captured`. Nodes are planned units, not observed trained
neurons. Large layers and dense edge sets may be truncated to the viewer's
configured limits; the snapshot records those limits and truncation flags.
The proposal is a visualization of a recommendation, not a trained model,
performance result, or guarantee of accuracy.
