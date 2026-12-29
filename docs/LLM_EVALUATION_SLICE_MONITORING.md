# LLM Evaluation Slice Monitoring

This module tracks aggregate score movement across repeated slice evaluations.
It consumes compact summaries, not prompts, generated responses, names, or raw
case records.

## Create snapshots

After each run, convert the result of `analyze_evaluation_slices`:

```python
from core.llm import (
    analyze_evaluation_slices,
    build_evaluation_slice_snapshot,
    monitor_evaluation_slice_trends,
)

report = analyze_evaluation_slices(records)
snapshot = build_evaluation_slice_snapshot(
    report,
    run_id="nightly-2026-12-28",
    evaluator_id="judge-v2",
)
```

Persist snapshots in the caller's approved storage, in chronological order.
This module deliberately does not add a second persistence backend.

## Monitor a sequence

```python
monitor = monitor_evaluation_slice_trends(
    snapshots,
    minimum_runs=3,
    minimum_group_samples=5,
    maximum_group_mean_shift=0.05,
    maximum_disparity_growth=0.05,
)
```

The caller must supply snapshots in chronological order and keep evaluator,
group labels, and dimensions consistent. A changed evaluator or schema must
start a separate series.

## Stages 68–71

- **68, snapshot contract:** validates and extracts aggregate means, evaluator
  identity, run identity, and group sample counts from a slice report.
- **69, longitudinal metrics:** calculates first-to-latest changes, mean step,
  largest intermediate step, and maximum inter-group gap for each dimension.
- **70, alerting:** identifies sustained group score movement, intermediate
  spikes, and growth in the largest group gap. Thresholds are explicit.
- **71, evidence and safeguards:** requires enough runs and per-group samples,
  emits stable/watch/drift/insufficient-evidence states, and keeps human review
  mandatory.

## Statuses

- `stable`: observed changes remain within configured thresholds.
- `watch`: a large intermediate movement or disparity volatility needs review.
- `drift_signal`: a first-to-latest group shift or disparity growth exceeds
  its configured threshold.
- `insufficient_evidence`: too few runs or too few samples in any group.

These are deterministic threshold signals, not statistical proof of drift,
causation, unfairness, or future performance. A stable result is not proof
that a model is fair or reliable.

## Data and operational safeguards

- Use pseudonymous group labels and stable evaluator IDs.
- Do not put personal information in group labels, run IDs, or evaluator IDs.
- Snapshots contain only aggregate means and sample counts.
- Keep a chronological series per evaluator and evaluation protocol.
- A changed model, dataset, or evaluation configuration should be tracked by
  the caller as a distinct series/fingerprint.
- No automatic approval, rejection, promotion, or deployment is performed.
- Human review is required before taking action based on an alert.
