# LLM Evaluation Slices

AI_TRAINER can inspect score differences across caller-defined evaluation
groups. This is an exploratory audit signal, not proof of unfairness, causation,
or legal compliance.

## Analyze slices

Each row contains a unique case ID, a controlled group label, and one or more
normalized score dimensions. The function retains no prompts, answers, or
group-level source records in its result.

```python
from core.llm import analyze_evaluation_slices

audit = analyze_evaluation_slices(
    records,
    minimum_group_samples=5,
    maximum_mean_gap=0.10,
    bootstrap_samples=2000,
    confidence_level=0.95,
    seed=42,
)
```

## Stages 64–67

- **64, validated slices:** checks unique case IDs, controlled group labels,
  consistent score dimensions, finite scores in [0, 1], and at least two groups.
- **65, descriptive analysis:** reports sample counts, per-group means, and
  maximum pairwise mean gaps for every score dimension.
- **66, uncertainty:** estimates independent percentile-bootstrap intervals
  for each group pair and dimension. A Bonferroni tail adjustment is applied
  across the complete set of comparisons. The seed makes the result repeatable.
- **67, review signals:** distinguishes `disparity_signal`, `watch`,
  `no_material_gap_detected`, and `insufficient_evidence`. A strong signal
  requires the adjusted interval's lower bound to exceed the configured gap.

## Interpretation and safeguards

- Group labels are supplied by the caller. The function does not infer
  demographics, protected attributes, or group membership.
- Use pseudonymous labels and only metadata that is appropriate to process.
  Do not include names, prompts, generated text, or unnecessary personal data.
- Small groups produce `insufficient_evidence`; they are not treated as fair.
- Bootstrap intervals quantify resampling uncertainty on the supplied sample.
  They do not establish representativeness, causation, or generalization.
- The interval is exploratory and does not replace domain-specific review,
  legal assessment, or qualitative investigation.
- No automatic approval, rejection, model promotion, or deployment occurs.
