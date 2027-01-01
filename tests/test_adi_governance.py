import pytest

from core.data_intelligence.adi import (
    ADICandidate, ADIAuditLog, ADIPolicy, AutonomyLevel,
    AutonomousDataIntelligence, CandidateState,
)


def candidate(**overrides):
    values = dict(
        candidate_id="candidate-1", source_kind="local", source_reference="dataset.csv",
        detected_format="tabular_csv", dataset_sha256="a" * 64, file_count=1,
        total_bytes=128, license_id="CC-BY-4.0", license_verified=True,
        provenance_verified=True, quality_score=0.95, relevance_score=0.90,
        quality_verified=True, duplicate=False,
    )
    values.update(overrides)
    return ADICandidate(**values)


def test_level_2_stages_valid_candidate_for_human_approval(tmp_path):
    adi = AutonomousDataIntelligence(ADIPolicy(allowed_licenses=("CC-BY-4.0",)), audit_path=tmp_path / "audit.jsonl")
    result = adi.evaluate(candidate())
    assert result.state is CandidateState.ACCEPTED_FOR_REVIEW
    assert "level_2_requires_explicit_human_approval" in result.reasons
    assert adi.audit.verify()


def test_level_2_approval_is_bound_to_reviewer_and_dataset_hash(tmp_path):
    adi = AutonomousDataIntelligence(ADIPolicy(allowed_licenses=("CC-BY-4.0",)), audit_path=tmp_path / "audit.jsonl")
    adi.evaluate(candidate())
    result = adi.approve("candidate-1", reviewer="reviewer-1", expected_dataset_sha256="a" * 64)
    assert result.state is CandidateState.ADMITTED
    assert result.approval_id
    assert adi.audit.verify()


def test_approval_rejects_unknown_candidate_and_blank_reviewer(tmp_path):
    adi = AutonomousDataIntelligence(audit_path=tmp_path / "audit.jsonl")
    with pytest.raises(KeyError):
        adi.approve("missing", reviewer="reviewer", expected_dataset_sha256="a" * 64)
    with pytest.raises(ValueError):
        adi.approve("missing", reviewer=" ", expected_dataset_sha256="a" * 64)


def test_level_3_admits_only_when_every_gate_passes(tmp_path):
    policy = ADIPolicy(
        autonomy_level=AutonomyLevel.CONTROLLED, allowed_licenses=("CC-BY-4.0",),
        level_3_activation_approved=True,
    )
    adi = AutonomousDataIntelligence(policy, audit_path=tmp_path / "audit.jsonl")
    assert adi.evaluate(candidate()).state is CandidateState.ADMITTED
    assert adi.evaluate(candidate(candidate_id="no-license", license_id=None, dataset_sha256="b" * 64)).state is CandidateState.NEEDS_REVIEW
    assert adi.evaluate(candidate(candidate_id="no-source", source_kind="web", dataset_sha256="c" * 64)).state is CandidateState.REJECTED


@pytest.mark.parametrize("changes, expected", [
    ({"duplicate": True}, CandidateState.REJECTED),
    ({"quality_score": 0.2}, CandidateState.NEEDS_REVIEW),
    ({"provenance_verified": False}, CandidateState.NEEDS_REVIEW),
    ({"license_verified": False}, CandidateState.NEEDS_REVIEW),
    ({"detected_format": "onnx_model"}, CandidateState.REJECTED),
    ({"relevance_score": 0.1}, CandidateState.NEEDS_REVIEW),
])
def test_policy_gates_fail_closed(tmp_path, changes, expected):
    policy = ADIPolicy(allowed_licenses=("CC-BY-4.0",))
    adi = AutonomousDataIntelligence(policy, audit_path=tmp_path / "audit.jsonl")
    assert adi.evaluate(candidate(**changes)).state is expected


def test_policy_validates_thresholds_and_budgets():
    with pytest.raises(ValueError):
        ADIPolicy(minimum_quality=1.5)
    with pytest.raises(ValueError):
        ADIPolicy(maximum_files=0)


def test_audit_log_detects_tampering(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = ADIAuditLog(path)
    audit.append({"action": "first"})
    audit.append({"action": "second"})
    assert audit.verify()
    path.write_text(path.read_text(encoding="utf-8").replace("first", "altered"), encoding="utf-8")
    assert not audit.verify()


def test_transition_readiness_requires_evidence_and_verified_audit(tmp_path):
    adi = AutonomousDataIntelligence(audit_path=tmp_path / "audit.jsonl")
    result = adi.transition_readiness(100, false_accept_rate=0.01, false_reject_rate=0.05, dry_run_passed=True, rollback_tests_passed=True)
    assert result["ready"] is True
    blocked = adi.transition_readiness(99, false_accept_rate=0.01, false_reject_rate=0.05, dry_run_passed=True, rollback_tests_passed=True)
    assert blocked["ready"] is False


def test_evaluation_records_candidate_and_policy_version(tmp_path):
    adi = AutonomousDataIntelligence(ADIPolicy(version="2.1"), audit_path=tmp_path / "audit.jsonl")
    result = adi.evaluate(candidate())
    assert result.policy_version == "2.1"
    assert adi.audit.verify()

def test_approval_rejects_dataset_hash_mismatch(tmp_path):
    adi = AutonomousDataIntelligence(ADIPolicy(allowed_licenses=("CC-BY-4.0",)), audit_path=tmp_path / "audit.jsonl", state_path=tmp_path / "state.json")
    adi.evaluate(candidate())
    with pytest.raises(ValueError, match="hash del dataset cambió"):
        adi.approve("candidate-1", reviewer="reviewer", expected_dataset_sha256="b" * 64)


def test_candidate_decisions_survive_restart(tmp_path):
    policy = ADIPolicy(allowed_licenses=("CC-BY-4.0",))
    audit_path = tmp_path / "audit.jsonl"
    state_path = tmp_path / "state.json"
    first = AutonomousDataIntelligence(policy, audit_path=audit_path, state_path=state_path)
    first.evaluate(candidate())
    restored = AutonomousDataIntelligence(policy, audit_path=audit_path, state_path=state_path)
    decision = restored.get_decision("candidate-1")
    assert decision is not None
    assert decision.state is CandidateState.ACCEPTED_FOR_REVIEW
    approved = restored.approve("candidate-1", reviewer="reviewer", expected_dataset_sha256="a" * 64)
    assert approved.state is CandidateState.ADMITTED


def test_quarantine_is_audited_and_persisted(tmp_path):
    policy = ADIPolicy(allowed_licenses=("CC-BY-4.0",))
    audit_path = tmp_path / "audit.jsonl"
    state_path = tmp_path / "state.json"
    adi = AutonomousDataIntelligence(policy, audit_path=audit_path, state_path=state_path)
    adi.evaluate(candidate())
    result = adi.quarantine("candidate-1", reviewer="reviewer", reason="manual review failed")
    assert result.state is CandidateState.REJECTED
    restored = AutonomousDataIntelligence(policy, audit_path=audit_path, state_path=state_path)
    assert restored.get_decision("candidate-1").state is CandidateState.REJECTED
    assert restored.audit.verify()


def test_duplicate_dataset_fingerprint_is_detected_automatically(tmp_path):
    policy = ADIPolicy(allowed_licenses=("CC-BY-4.0",))
    adi = AutonomousDataIntelligence(policy, audit_path=tmp_path / "audit.jsonl")
    assert adi.evaluate(candidate()).state is CandidateState.ACCEPTED_FOR_REVIEW
    duplicate = candidate(candidate_id="candidate-2")
    decision = adi.evaluate(duplicate)
    assert decision.state is CandidateState.REJECTED
    assert "duplicate_dataset" in decision.reasons


def test_level_3_cannot_be_enabled_without_explicit_activation_approval():
    with pytest.raises(ValueError, match="aprobación explícita"):
        ADIPolicy(autonomy_level=AutonomyLevel.CONTROLLED, allowed_licenses=("CC-BY-4.0",))


def test_transition_readiness_enforces_configured_error_rate_thresholds(tmp_path):
    adi = AutonomousDataIntelligence(audit_path=tmp_path / "audit.jsonl")
    result = adi.transition_readiness(
        100, false_accept_rate=0.02, false_reject_rate=0.05,
        dry_run_passed=True, rollback_tests_passed=True,
    )
    assert result["ready"] is False
    with pytest.raises(ValueError, match="maximum_false_accept_rate"):
        adi.transition_readiness(
            100, false_accept_rate=0.0, false_reject_rate=0.0,
            dry_run_passed=True, rollback_tests_passed=True,
            maximum_false_accept_rate=1.5,
        )


def test_local_intake_does_not_assume_provenance_is_verified(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("feature,target\n1,yes\n2,no\n", encoding="utf-8")
    adi = AutonomousDataIntelligence(
        ADIPolicy(allowed_licenses=("CC-BY-4.0",)),
        audit_path=tmp_path / "audit.jsonl",
    )
    item, report, decision = adi.inspect_local(
        source, license_id="CC-BY-4.0", license_verified=True, relevance_score=0.9,
    )
    assert report.detected_format == "tabular_csv"
    assert item.provenance_verified is False
    assert decision.state is CandidateState.NEEDS_REVIEW
