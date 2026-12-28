# LLM Evaluation Robustness

AI_TRAINER can measure case-level score stability across repeated evaluation
runs. It consumes normalized reports and retains no prompts or generated text.

## Usage

```python
from core.llm import analyze_evaluation_robustness

report = analyze_evaluation_robustness(
    repeated_reports,
    stability_tolerance={"quality": 0.10, "grounding": 0.08},
    minimum_runs=3,
)
```

Each report must use the same evaluator, case IDs, and score dimensions.
The function reports per-case means, ranges, and population standard
deviations, then summarizes average, 95th-percentile, and maximum dispersion
for each dimension. A case is marked unstable when its standard deviation
exceeds the configured tolerance.

## Stages 68–71

- **68, comparable-run validation:** checks report count, evaluator identity,
  exact case-set equality, and consistent score dimensions.
- **69, case-level stability:** measures mean, minimum, maximum, range, and
  population standard deviation across runs for each case and dimension.
- **70, distribution summary:** reports average, 95th-percentile, and maximum
  case-level dispersion, plus the count and IDs of cases above tolerance.
- **71, review signals:** distinguishes `stable`, `instability_signal`, and
  `insufficient_evidence` when fewer than the configured minimum runs exist.

## Interpretation and safeguards

- The tolerance is a monitoring threshold, not a universal quality standard.
- Repeated-run dispersion does not identify its cause. Differences can arise
  from model behavior, evaluator behavior, configuration, or runtime factors.
- A stable score does not establish correctness, factuality, or safety.
- Use pseudonymous case IDs. The report contains numeric aggregates and IDs,
  never prompts or generated responses.
- The output is a human-review signal. It does not approve, reject, promote,
  or deploy a model.
