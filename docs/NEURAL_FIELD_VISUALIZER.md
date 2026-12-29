# Neural Field Visualizer

## Purpose

The Neural Field Visualizer is an evidence-backed inspection subsystem for model topology, parameters, explicitly captured activations, and snapshots across training steps. It does not train models and does not claim every model is a conventional graph of individual neurons.

## Architecture

- Adapters extract model-specific facts. Initial adapters support PyTorch nn.Module leaf modules and fitted scikit-learn MLP estimators.
- NeuralFieldSnapshot validates finite coordinates, unique node IDs, edge references, metrics, and provenance.
- 4D mathematics rotates points in any of six coordinate planes and projects them to 3D.
- SnapshotTimeline appends snapshots as JSONL and exports a JSON array for downstream viewers.

## Coordinate semantics

X/Y/Z/W are visualization-embedding coordinates, not additional learned axes of the underlying network. W is populated from an explicitly captured activation summary where available; otherwise it is zero and marked layout_default. Time is separate and represented by training_step and ordered snapshots. A 4D projection is not evidence that the model computes in four spatial dimensions.

## Data integrity

- Activations are not_captured unless the caller explicitly supplies sample_input to TorchModelAdapter.capture.
- Activation capture performs one evaluation-mode forward pass under no_grad, restores the original training/evaluation state, and does not call an optimizer.
- Parameter-derived edge weights are absolute-value summaries of actual parameters. They are not gradients and do not imply causal importance.
- Missing values remain None with explicit status. No random or fabricated activations, weights, losses, or metrics are generated.
- Large models are bounded by adapter node/edge limits.

## Current adapter coverage

| Family | Support | Limitations |
|---|---|---|
| PyTorch MLP / Linear | Structure and parameter edges | Activations require explicit sample input |
| PyTorch CNN 1D/2D/3D | Leaf-module structure and supported weight tensors | Channel-level abstraction, not every spatial activation |
| Other PyTorch modules | Generic leaf-module inventory | Unsupported weight layouts are not drawn as weighted edges |
| scikit-learn MLPClassifier / MLPRegressor | Fitted coefs_ topology and coefficients | Activation capture not exposed |
| LLM / transformer | PyTorch module inventory when loaded as nn.Module | Token, attention-head and KV-cache semantics need dedicated adapter |
| ONNX / remote models | Not implemented | Dedicated adapters and provenance contracts required |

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

## Roadmap

1. Add the interactive WebGL/Canvas viewer with layer filtering, edge thresholds, W-plane rotation, and a temporal scrubber consuming exported snapshots.
2. Add dedicated transformer, ONNX, and remote-runtime adapters.
3. Add training callbacks that record snapshots at configured intervals.
4. Add adapter-specific tests using tiny real models and optional-dependency markers.
