# Autonomous Data Intelligence (ADI)

## Purpose

ADI is the governed data-acquisition and preparation layer for AI_TRAINER. It serves ML, DL and LLM workflows without coupling data ingestion to model training.

The initial operating mode is **Level 2: supervised automation**. The architecture reserves a compatible path to **Level 3: controlled autonomy**, activated only after explicit readiness checks and policy configuration.

## Responsibilities

1. Acquire candidate material from enabled sources (local datasets, approved files and explicitly enabled web research).
2. Inspect and classify candidates without executing source content.
3. Assess integrity, format compatibility, duplicates, relevance, diversity, label quality, licensing and provenance.
4. Prepare engine-specific candidate datasets.
5. Produce a deterministic review package with source references, hashes, transformations, warnings and policy decisions.
6. Hand approved datasets to the Training Manager. ADI never starts training by itself.

## Implemented first slice

The initial code lives in `core/data_intelligence/adi.py` and is intentionally a governance core, not yet the complete autonomous acquisition platform.

Implemented:
- Level 2 is the default policy.
- Local candidate preflight delegates to the existing read-only `DataIntakeService`.
- Candidate evaluation applies source, format, file-count, size, duplicate, license, provenance, structural-quality and relevance gates.
- Level 2 requires an explicit approval tied to the candidate's SHA-256.
- Candidate decisions are persisted atomically in a local state file.
- Audit events are append-only JSONL records linked by SHA-256 hashes; appends reject a corrupted chain.
- Quarantine decisions are persisted and audited.
- A transition-readiness report exposes evidence checks without automatically enabling Level 3. Its initial conservative defaults require at least 100 reviewed samples, false-accept rate no higher than 1%, false-reject rate no higher than 10%, a successful dry run, rollback tests and a valid audit chain. These thresholds are configurable and must be justified per task before production use. A Level 3 policy also requires the explicit `level_3_activation_approved=True` configuration flag.

Current limits:
- Only local intake is implemented as an ADI source adapter. Web acquisition is not wired into ADI.
- Structural preflight is not semantic dataset validation. Relevance evidence and task-specific label quality still need to be supplied or implemented by engine-specific analyzers.
- License verification and provenance verification are explicit evidence inputs, not legal determinations made by ADI.
- The current state store is local JSON and the audit log is local JSONL; multi-process locking and remote/shared storage are not implemented.
- Level 3 policy evaluation exists for isolated tests, but production activation is not enabled by a readiness report. Constructing a Level 3 policy is rejected unless `level_3_activation_approved=True` is explicitly supplied after a separately reviewed policy configuration and deployment gate.

## Autonomy levels

### Level 2 (initial)

- Analysis, classification, cleaning proposals and dataset preparation may run automatically.
- New material is staged, not silently admitted to a training dataset.
- A human approval is required before a candidate dataset becomes eligible for training.
- Uncertain licensing, provenance, labels, safety or quality results are blocked for review.
- Every decision and transformation is recorded.

### Level 3 (future)

- ADI may admit a candidate automatically only when every configured policy gate passes.
- Ambiguous or incomplete evidence always routes to human review.
- Automatic admission is limited by source allowlists, license allowlists, file/type restrictions, size and resource budgets, quality thresholds and rate limits.
- Admission remains reversible and auditable.
- Level 3 does not grant permission to start training, publish models, deploy models, or execute arbitrary files.

## Clean transition contract

Both levels use the same pipeline and data contracts. Autonomy is a policy decision at the admission boundary, not a separate implementation of ingestion or processing.

Required components:

- acquisition/: source adapters and acquisition manifests.
- analysis/: integrity, duplicate, relevance, diversity and label checks.
- processing/: cleaning, normalization, annotation and dataset builders.
- governance/: policy evaluation, approval, autonomy mode and audit records.
- evaluation/: quality metrics and transition-readiness reports.

The autonomy policy must be versioned. Every decision records the policy version and the evidence used. Switching from Level 2 to Level 3 must not rewrite existing datasets or erase approval history.

## Candidate decision states

- accepted_for_review: preparation succeeded, approval is still required.
- admitted: all applicable policy gates passed and admission is authorized.
- rejected: a hard policy or integrity failure was detected.
- needs_review: evidence is ambiguous, incomplete or below a confidence threshold.

At Level 2, candidates cannot become admitted without an explicit approval record. At Level 3, automatic admission is permitted only for candidates that satisfy the complete allowlisted policy.

## Mandatory safeguards

- Preserve source URI/path, acquisition time, license evidence, content hash and transformation history.
- Never execute dataset contents during inspection or preparation.
- Keep train/validation/test splits isolated and detect leakage/near-duplicates across splits.
- Do not treat a web search result as a training-ready source. Fetching, parsing, licensing review and quality validation are separate steps.
- Keep sensitive or personal data out unless the project has a documented lawful basis and appropriate safeguards.
- Enforce storage, network, compute and dataset-size budgets.
- Support quarantine, rollback/removal from the eligible catalog, and reproducible rebuilds.
- Do not let ADI initiate ML, DL or LLM training. Training Manager remains a separate approval and execution boundary.

## Level 3 readiness gates

Transition requires evidence, not elapsed time:

1. Quality metrics and thresholds are defined per data family and task.
2. False-accept and false-reject rates have been measured on representative reviewed samples.
3. Provenance and licensing checks are reliable for every enabled source type.
4. Audit records are complete and tamper-evident.
5. Rollback and recovery have passing tests.
6. Dataset leakage and duplicate detection have passing tests.
7. Resource limits, source allowlists and rate limits are enforced.
8. A dry-run period demonstrates stable decisions before automatic admission is enabled.

No universal numeric threshold is hard-coded here; thresholds must be justified by task, dataset type and measured validation results.

## Engine-specific preparation

- ML: tabular schema checks, missing-value handling, type validation, target/feature checks and leakage checks.
- DL: modality validation, image/audio integrity, class balance, annotation checks and split validation.
- LLM: text normalization, deduplication, language/quality checks, source traceability, prompt/response schema validation and contamination checks.
- ONNX remains an interchange/inference artifact, not a training family.

## Operational sequence

1. Acquire candidate.
2. Hash and record provenance.
3. Inspect and classify.
4. Run quality and governance checks.
5. Prepare an engine-specific candidate dataset.
6. Emit a review report and immutable manifest.
7. Level 2: request approval. Level 3: admit only if all allowlisted gates pass.
8. Register the admitted dataset for Training Manager.
9. Train only through the separate, explicitly authorized training workflow.
10. Record evaluation and dataset lineage.

## Non-goals

ADI is not an autonomous web crawler with unrestricted access, a self-modifying model, an automatic training loop, or a model deployment agent.