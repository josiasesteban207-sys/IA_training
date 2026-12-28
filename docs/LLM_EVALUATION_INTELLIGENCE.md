# LLM Evaluation Intelligence

AI_TRAINER can compare baseline and candidate evaluation reports with paired
case-level deltas, bootstrap uncertainty intervals, and review alerts.

## Regression analysis

```python
from core.llm import analyze_evaluation_regressions

analysis = analyze_evaluation_regressions(
    baseline_report,
    candidate_report,
    thresholds=0.03,
    bootstrap_samples=2000,
    confidence_level=0.95,
    seed=42,
    minimum_cases=10,
)
```

The reports must use the same evaluator, exact case IDs, and score dimensions.
Each dimension is compared case by case. The percentile interval is estimated
by deterministic paired bootstrap resampling. A `regression` alert requires
the full interval to fall below the negative allowed-drop threshold. A
`watch` alert means the observed mean drop exceeds tolerance while the
interval still overlaps it. Samples below `minimum_cases` are marked
`insufficient_evidence`, not passed.

## Historical thresholds

```python
from core.llm import derive_evaluation_thresholds

thresholds = derive_evaluation_thresholds(
    historical_reports,
    minimum_drop=0.02,
    volatility_multiplier=2.0,
)
```

At least three comparable reports are required. Per-dimension tolerance is
the larger of the configured floor and the scaled population standard
deviation of historical run means. This is a monitoring heuristic, not a
statistical guarantee. Domain owners should set and review minimum tolerances.

Pass the complete result directly to `analyze_evaluation_regressions` as its
`thresholds` argument. The evaluator ID, exact case-set fingerprint, and dimension set are checked
before using the derived tolerances.

## Interpretation and safeguards

- Deltas are candidate minus baseline; negative values indicate lower scores.
- Confidence intervals describe resampling uncertainty on the supplied cases.
  They do not guarantee generalization to new data or remove dataset bias.
- The evaluator and case set must remain identical for a paired comparison.
- Alerts are review signals, not automatic approvals or rejections.
- The output never promotes, replaces, or deploys a model.
- Human review remains mandatory, especially when scores influence user-facing
  systems or decisions.
