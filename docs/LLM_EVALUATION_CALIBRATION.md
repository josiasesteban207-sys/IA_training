# LLM Score and Confidence Calibration

AI_TRAINER provides descriptive calibration measurements for evaluator scores
and confidence estimates. These analyses require reference labels supplied by
the caller. They do not determine whether a model is safe, truthful, or fit
for deployment.

## 1. Continuous score calibration

Use matched numeric scores from an evaluator and a human reference:

```python
from core.llm import analyze_score_calibration

report = analyze_score_calibration(
    [
        {"case_id": "case-001", "predicted_score": 0.82, "reference_score": 0.90},
        {"case_id": "case-002", "predicted_score": 0.65, "reference_score": 0.70},
    ],
    minimum_cases=2,
    maximum_mean_absolute_error=0.10,
)
```

The result includes mean absolute error (MAE), root mean squared error (RMSE),
and signed bias. The threshold is configurable and must be selected for the
evaluation domain. Small samples return `insufficient_evidence`.

## 2. Confidence reliability

For confidence calibration, supply a confidence value and a binary outcome
label for each case. The outcome should come from an independently reviewed
or otherwise appropriate reference process:

```python
from core.llm import build_reliability_curve

curve = build_reliability_curve(
    [
        {"case_id": "case-001", "confidence": 0.90, "outcome": True},
        {"case_id": "case-002", "confidence": 0.80, "outcome": False},
    ],
    bin_count=5,
    minimum_samples=2,
)
```

The equal-width reliability bins report sample count, mean confidence,
observed accuracy, and their signed gap. Expected and maximum calibration
errors are descriptive summaries. Empty bins remain explicit and are not
filled with inferred values.

## 3. Overconfidence and underconfidence signals

`detect_confidence_miscalibration` examines bins that meet the configured
minimum sample count. A positive gap means mean confidence exceeds observed
accuracy; a negative gap means confidence is below observed accuracy.
Insufficiently sampled bins do not produce a signal.

```python
from core.llm import detect_confidence_miscalibration

audit = detect_confidence_miscalibration(
    confidence_records,
    overconfidence_tolerance=0.10,
    bin_count=10,
    minimum_samples=20,
    minimum_bin_samples=5,
)
```

Possible statuses include `overconfidence_signal`,
`underconfidence_signal`, `within_tolerance`, and
`insufficient_evidence`.

## 4. Consolidated report

`build_calibration_report` combines continuous score error and confidence
reliability into one review artifact. It does not merge the two datasets or
assume that a continuous quality score is itself a probability.

## Stages 72–75

- **72, score calibration:** matched human-reference error metrics, signed bias,
  configurable MAE tolerance, and sample sufficiency.
- **73, reliability curve:** equal-width bins, observed accuracy, mean
  confidence, expected calibration error, and maximum calibration error.
- **74, confidence diagnostics:** separate overconfidence and underconfidence
  signals using minimum per-bin sample requirements.
- **75, consolidated review:** combines score and confidence diagnostics and
  keeps approval, promotion, and deployment outside the automated workflow.

## Interpretation and safeguards

- Calibration depends on the quality, independence, and representativeness of
  the reference labels. Incorrect labels produce misleading measurements.
- A reliability curve is sensitive to sample size and bin configuration.
  Report both when comparing results.
- A calibrated confidence estimate is not proof of correctness for an
  individual response and does not establish factuality or safety.
- Configure tolerances for the use case; defaults are monitoring starting
  points, not universal standards.
- Use pseudonymous case IDs. Reports contain only IDs and numeric aggregates,
  never prompts, completions, or free-form notes.
- All results require human review. No approval, rejection, model promotion,
  or deployment is performed.
