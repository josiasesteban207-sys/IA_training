# LLM Evaluation Distribution Drift

AI_TRAINER can compare the distribution of bounded numeric evaluation scores
between a reference dataset and a current dataset. This complements paired
regression analysis: regression checks case-aligned score changes, while drift
monitoring checks whether the overall score distribution has shifted.

## Stages 76–79

- **76, distribution profiles:** normalized equal-width histograms per score dimension.
- **77, shift metrics:** Population Stability Index (PSI) and base-2 Jensen-Shannon divergence.
- **78, temporal persistence:** ordered windows are compared against the first baseline and consecutive recent shifts are counted.
- **79, consolidated report:** combines current and temporal evidence into a human-review status.

## Input contract

Each row contains a pseudonymous `case_id` and a non-empty mapping of dimension
names to finite scores in [0, 1]:

```python
records = [
    {"case_id": "case-001", "scores": {"quality": 0.82, "safety": 0.95}},
    {"case_id": "case-002", "scores": {"quality": 0.65, "safety": 0.90}},
]
```

All rows in one sample must have the same dimensions and unique case IDs.
Reference and current samples may contain different case IDs because the
comparison is distributional, not paired. The module returns aggregates and
histogram counts, not IDs or raw content.

## Current distribution comparison

```python
from core.llm import compare_score_distributions

report = compare_score_distributions(
    reference_records,
    current_records,
    bin_count=10,
    minimum_cases=30,
    psi_threshold=0.20,
    js_threshold=0.10,
)
```

PSI compares relative changes in histogram proportions. Jensen-Shannon
divergence provides a symmetric, bounded comparison using base-2 logarithms.
Both metrics depend on bin configuration and smoothing. Thresholds are
monitoring heuristics that must be validated for the domain, not universal
quality standards.

## Temporal persistence

```python
from core.llm import analyze_temporal_score_drift

temporal = analyze_temporal_score_drift(
    [
        {"window_id": "baseline", "records": baseline_records},
        {"window_id": "week-1", "records": first_window},
        {"window_id": "week-2", "records": second_window},
    ],
    persistence_windows=2,
)
```

Window order is supplied by the caller. Each later window is compared against
the first baseline, and a persistent signal requires the configured number of
consecutive shifted windows at the end of the sequence. This does not infer
calendar dates, causal explanations, or a change point.

## Consolidated report

`build_evaluation_drift_report` combines a current comparison with optional
temporal analysis. Evidence sufficiency and observed signals are reported separately. The
`status` field remains `insufficient_evidence` when sample sizes are
below the configured minimum, while `shift_detected` and
`shifted_dimensions` preserve any observed signal for human review. The
consolidated `overall_status` becomes `review_required` when either
current or temporal analysis detects a shift, even if another sample is too small.

## Interpretation and safeguards

- Distribution drift is not proof of model degradation. It can reflect changes
  in evaluator behavior, case mix, labeling, sampling, or other factors.
- A stable distribution does not prove that the model is correct, fair, safe,
  or useful.
- PSI and Jensen-Shannon values are sensitive to bin count and smoothing.
  Preserve these settings when comparing reports.
- Use equivalent score definitions and collection procedures across windows.
- Reports require human investigation. The module does not identify causes,
  alter models, promote candidates, or deploy artifacts.
- No prompts, completions, personal attributes, or free-form notes are stored.
