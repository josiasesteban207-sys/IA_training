# LLM Evaluation History and Reproducibility

AI_TRAINER stores sanitized LLM evaluation metadata through `EvaluationHistoryStore`.

## Persisting a report

```python
from core.llm import EvaluationHistoryStore, run_evaluation

# report = run_evaluation(cases, evaluator)
history = EvaluationHistoryStore("runs/llm_evaluations.jsonl")
record = history.append(report, run_id="evaluation-run-001")
assert history.verify()
```

The store reconstructs a strict allowlist of fields. It persists controlled case IDs, evaluator IDs, numeric scores, finding codes, aggregate metrics, timestamps and integrity hashes. It does not persist prompts, references, generated responses, evidence excerpts or arbitrary extra report fields.

The JSONL records form a SHA-256 linked chain. `verify()` checks each record and its predecessor link. Pass a previously trusted `expected_head_hash` to detect truncation or replacement of the complete file. A hash chain is tamper-evident, not tamper-proof: a party able to rewrite the entire file can rebuild it. Concurrent writers must be externally serialized.

## Longitudinal analysis

`summarize_evaluation_trends(history.records())` compares at least two runs. It requires the same evaluator, case IDs and score dimensions, then reports first-to-latest deltas, means and ranges. It is descriptive and does not approve a model.

## Reproducibility fingerprint

`build_evaluation_reproducibility_fingerprint()` combines model and dataset SHA-256 fingerprints, evaluator version and a hash of the configuration. Raw configuration values are not included in the returned object. Keep the actual configuration in an appropriately protected experiment record if exact replay is required.

## Consolidated quality snapshot

`build_evaluation_quality_snapshot(store, governance_records)` reports history integrity, governance-record integrity, decision counts and longitudinal trends when enough valid history exists. It never promotes or deploys a model. Human review remains mandatory.

## Limitations

- JSONL append-only behavior is an application convention, not filesystem-level immutable storage.
- Hashes establish integrity relative to a trusted head, not authorship or authorization.
- Case IDs and finding codes must be controlled identifiers. Do not place personal data or source text in identifiers.
- A reproducibility fingerprint supports matching configurations; it does not guarantee bit-for-bit determinism across hardware, libraries or remote services.
