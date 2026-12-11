"""Regression tests for Milestone 1 contract hardening requirements."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from evidenceflow.core import (
    DeterministicEligibilityEvaluator,
    resolve_eligibility_decision,
    validate_claim_citations,
)
from evidenceflow.delivery import (
    compute_email_fingerprint,
    create_approval_record,
    verify_approval_for_payload,
)
from evidenceflow.schemas import (
    ApprovalDecision,
    DeliveryRecord,
    DeliveryStatus,
    EligibilityDecision,
    EligibilityRuleName,
    EligibilityStatus,
    EmailPayload,
    EvidenceCitation,
    EvidenceClaim,
    ExtractedStudyFacts,
    IncludedStudy,
    PublicationDateRange,
    ResearchRequest,
    RetrievalCompleteness,
    RetrievalResult,
    RuleOutcome,
    SourceRecord,
    SourceRetrievalStatus,
    SourceType,
    StudyDesign,
    StudyPopulation,
)


def _sample_request(*, with_date_range: bool = False) -> ResearchRequest:
    return ResearchRequest(
        question="Do SGLT2 inhibitors reduce cardiovascular death in heart failure?",
        population="Adults with heart failure",
        intervention="SGLT2 inhibitor",
        outcomes=["Cardiovascular death"],
        publication_date_range=(
            PublicationDateRange(start_year=2020, end_year=2026) if with_date_range else None
        ),
        requested_sources=[SourceType.PUBMED, SourceType.SYNTHETIC],
    )


def _sample_record(
    *,
    source_id: str = "pmid-1",
    publication_year: int | None = 2024,
    abstract: str | None = "Randomized trial in adults with heart failure receiving empagliflozin.",
) -> SourceRecord:
    return SourceRecord(
        source_id=source_id,
        source_type=SourceType.PUBMED,
        title="Empagliflozin in Heart Failure",
        publication_year=publication_year,
        abstract=abstract,
    )


def _sample_facts(
    *,
    source_id: str = "pmid-1",
    study_design: StudyDesign | None = StudyDesign.RANDOMIZED_TRIAL,
    human_or_animal: StudyPopulation | None = StudyPopulation.HUMAN,
    population: str | None = "Adults with heart failure",
    intervention: str | None = "SGLT2 inhibitor",
    comparator: str | None = "Placebo",
    total_sample_size: int | None = 500,
    outcome: str | None = "Cardiovascular death",
) -> ExtractedStudyFacts:
    return ExtractedStudyFacts(
        source_id=source_id,
        study_design=study_design,
        human_or_animal=human_or_animal,
        population=population,
        intervention=intervention,
        comparator=comparator,
        total_sample_size=total_sample_size,
        outcome=outcome,
    )


def _all_pass_decision(source_id: str = "pmid-1") -> EligibilityDecision:
    return EligibilityDecision(
        source_id=source_id,
        decision=EligibilityStatus.INCLUDE,
        rule_results={rule: RuleOutcome.PASS for rule in EligibilityRuleName},
        reasons=["All criteria met."],
        evidence_references=[f"{source_id}:abstract"],
    )


# 1. Missing study design
def test_missing_study_design_allowed_and_yields_needs_review() -> None:
    facts = _sample_facts(study_design=None)
    assert facts.study_design is None

    decision = DeterministicEligibilityEvaluator().evaluate(
        _sample_record(), facts, _sample_request()
    )
    assert decision.rule_results[EligibilityRuleName.RANDOMIZED_TRIAL] is RuleOutcome.UNKNOWN
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW


# 2. Missing population classification
def test_missing_population_classification_allowed_and_yields_needs_review() -> None:
    facts = _sample_facts(human_or_animal=None)
    assert facts.human_or_animal is None

    decision = DeterministicEligibilityEvaluator().evaluate(
        _sample_record(), facts, _sample_request()
    )
    assert decision.rule_results[EligibilityRuleName.HUMAN_POPULATION] is RuleOutcome.UNKNOWN
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW


# 3. Missing publication year
def test_missing_publication_year_allowed_and_flagged_when_range_requested() -> None:
    record = _sample_record(publication_year=None)
    assert record.publication_year is None

    decision = DeterministicEligibilityEvaluator().evaluate(
        record, _sample_facts(), _sample_request(with_date_range=True)
    )
    assert decision.rule_results[EligibilityRuleName.PUBLICATION_YEAR] is RuleOutcome.UNKNOWN
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW


# 4. Missing abstract
def test_missing_abstract_allowed_and_not_automatically_excluded() -> None:
    record = _sample_record(abstract=None)
    assert record.abstract is None

    missing_facts = ExtractedStudyFacts(source_id=record.source_id)
    decision = DeterministicEligibilityEvaluator().evaluate(
        record, missing_facts, _sample_request()
    )
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW

    # Definite exclusion still takes precedence even if abstract is unavailable.
    animal_facts = ExtractedStudyFacts(
        source_id=record.source_id,
        human_or_animal=StudyPopulation.ANIMAL,
    )
    excluded = DeterministicEligibilityEvaluator().evaluate(record, animal_facts, _sample_request())
    assert excluded.decision is EligibilityStatus.EXCLUDE


# 5-8. Numeric p-value bounds and finiteness
@pytest.mark.parametrize(
    "bad_p_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.0001,
        1.0001,
    ],
)
def test_invalid_numeric_p_values_rejected(bad_p_value: float) -> None:
    with pytest.raises(ValidationError):
        ExtractedStudyFacts(source_id="pmid-1", p_value=bad_p_value)


def test_boundary_numeric_p_values_accepted() -> None:
    assert ExtractedStudyFacts(source_id="pmid-1", p_value=0.0).p_value == 0.0
    assert ExtractedStudyFacts(source_id="pmid-1", p_value=1.0).p_value == 1.0


# 9. Naive datetime rejected
def test_naive_datetimes_rejected_for_source_and_approval() -> None:
    naive_dt = datetime(2026, 12, 9, 12, 0, 0)
    with pytest.raises(ValidationError):
        SourceRecord(
            source_id="pmid-1",
            source_type=SourceType.PUBMED,
            title="Study Title",
            retrieved_at=naive_dt,
        )

    payload = EmailPayload(
        recipient="reviewer@example.org",
        subject="Summary",
        body="Body text",
    )
    with pytest.raises(ValidationError):
        create_approval_record(payload, ApprovalDecision.APPROVED, timestamp=naive_dt)


# 10. Include decision with a failed rule rejected by deterministic decision boundary
def test_include_decision_with_failed_rule_rejected() -> None:
    rules = {rule: RuleOutcome.PASS for rule in EligibilityRuleName}
    rules[EligibilityRuleName.HUMAN_POPULATION] = RuleOutcome.FAIL

    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="pmid-1",
            decision=EligibilityStatus.INCLUDE,
            rule_results=rules,
        )

    resolved = resolve_eligibility_decision("pmid-1", rules)
    assert resolved.decision is EligibilityStatus.EXCLUDE


# 11. Include decision with unknown required rule rejected
def test_include_decision_with_unknown_required_rule_rejected() -> None:
    rules = {rule: RuleOutcome.PASS for rule in EligibilityRuleName}
    rules[EligibilityRuleName.SAMPLE_SIZE] = RuleOutcome.UNKNOWN

    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="pmid-1",
            decision=EligibilityStatus.INCLUDE,
            rule_results=rules,
        )

    # Omitting a required rule defaults it to UNKNOWN and produces NEEDS_REVIEW.
    partial_rules: dict[EligibilityRuleName, RuleOutcome] = {
        rule: RuleOutcome.PASS
        for rule in EligibilityRuleName
        if rule is not EligibilityRuleName.SAMPLE_SIZE
    }
    resolved = resolve_eligibility_decision("pmid-1", partial_rules)
    assert resolved.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.UNKNOWN
    assert resolved.decision is EligibilityStatus.NEEDS_REVIEW


# 12. Needs-review with unknown rule accepted
def test_needs_review_with_unknown_rule_accepted() -> None:
    rules = {rule: RuleOutcome.PASS for rule in EligibilityRuleName}
    rules[EligibilityRuleName.SAMPLE_SIZE] = RuleOutcome.UNKNOWN

    decision = EligibilityDecision(
        source_id="pmid-1",
        decision=EligibilityStatus.NEEDS_REVIEW,
        rule_results=rules,
        reasons=["Sample size missing."],
    )
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW


# 13. Excluded studies cannot construct IncludedStudy
@pytest.mark.parametrize("status", [EligibilityStatus.EXCLUDE, EligibilityStatus.NEEDS_REVIEW])
def test_non_included_studies_cannot_construct_included_study(status: EligibilityStatus) -> None:
    rule_map = (
        {EligibilityRuleName.HUMAN_POPULATION: RuleOutcome.FAIL}
        if status is EligibilityStatus.EXCLUDE
        else {EligibilityRuleName.SAMPLE_SIZE: RuleOutcome.UNKNOWN}
    )
    decision = EligibilityDecision(
        source_id="pmid-1",
        decision=status,
        rule_results=rule_map,
    )
    with pytest.raises(ValidationError):
        IncludedStudy(
            record=_sample_record(),
            facts=_sample_facts(),
            decision=decision,
        )


# 14. IncludedStudy rejects mismatched source IDs
def test_included_study_rejects_mismatched_source_ids() -> None:
    with pytest.raises(ValidationError):
        IncludedStudy(
            record=_sample_record(source_id="pmid-1"),
            facts=_sample_facts(source_id="pmid-2"),
            decision=_all_pass_decision(source_id="pmid-1"),
        )

    with pytest.raises(ValidationError):
        IncludedStudy(
            record=_sample_record(source_id="pmid-1"),
            facts=_sample_facts(source_id="pmid-1"),
            decision=_all_pass_decision(source_id="pmid-3"),
        )


# 15. EvidenceClaim requires structured citations
def test_evidence_claim_requires_structured_citations() -> None:
    with pytest.raises(ValidationError):
        EvidenceClaim(
            claim_id="c-1",
            claim_text="Empagliflozin reduced cardiovascular events.",
            citations=[],
        )

    claim = EvidenceClaim(
        claim_id="c-1",
        claim_text="Empagliflozin reduced cardiovascular events.",
        citations=[
            EvidenceCitation(
                source_id="pmid-1",
                evidence_reference="pmid-1:abstract",
                quoted_text="adults with heart failure",
            )
        ],
    )
    assert claim.citations[0].source_id == "pmid-1"


# 16. Citation source/reference validation works
def test_citation_source_and_reference_validation() -> None:
    record = _sample_record(
        source_id="pmid-1",
        abstract="Randomized trial in adults with heart failure receiving empagliflozin.",
    )
    valid_claim = EvidenceClaim(
        claim_id="c-1",
        claim_text="Trial enrolled adults with heart failure.",
        citations=[
            EvidenceCitation(
                source_id="pmid-1",
                evidence_reference="pmid-1:abstract",
                quoted_text="adults with heart failure",
            )
        ],
    )
    assert validate_claim_citations([valid_claim], records=[record]) == []

    unknown_source_claim = EvidenceClaim(
        claim_id="c-2",
        claim_text="Unsupported source.",
        citations=[
            EvidenceCitation(
                source_id="pmid-999",
                evidence_reference="pmid-999:abstract",
            )
        ],
    )
    issues = validate_claim_citations([unknown_source_claim], records=[record])
    assert len(issues) == 1
    assert "pmid-999" in issues[0]

    fabricated_quote_claim = EvidenceClaim(
        claim_id="c-3",
        claim_text="Hallucinated quote.",
        citations=[
            EvidenceCitation(
                source_id="pmid-1",
                evidence_reference="pmid-1:abstract",
                quoted_text="50% mortality reduction",
            )
        ],
    )
    quote_issues = validate_claim_citations([fabricated_quote_claim], records=[record])
    assert len(quote_issues) == 1
    assert "quoted_text" in quote_issues[0]

    class StubRegistry:
        def get_source(self, source_id: str) -> SourceRecord | None:
            return record if source_id == record.source_id else None

    assert validate_claim_citations([valid_claim], registry=StubRegistry()) == []
    bad_ref_claim = EvidenceClaim(
        claim_id="c-4",
        claim_text="Bad reference.",
        citations=[EvidenceCitation(source_id="pmid-1", evidence_reference="pmid-1:missing")],
    )
    assert len(validate_claim_citations([bad_ref_claim], registry=StubRegistry())) == 1


# 17-20. DeliveryRecord lifecycle invariants + validate_assignment=True
def test_delivery_record_lifecycle_invariants() -> None:
    # 17. Sent delivery without Gmail message ID rejected
    with pytest.raises(ValidationError):
        DeliveryRecord(delivery_key="k1", status=DeliveryStatus.SENT, attempt_count=1)

    # 18. Failed delivery without error rejected
    with pytest.raises(ValidationError):
        DeliveryRecord(delivery_key="k2", status=DeliveryStatus.FAILED, attempt_count=1)

    # 19. Unknown delivery without uncertainty information rejected
    with pytest.raises(ValidationError):
        DeliveryRecord(delivery_key="k3", status=DeliveryStatus.UNKNOWN, attempt_count=1)

    # 20. SENDING without an attempt rejected
    with pytest.raises(ValidationError):
        DeliveryRecord(delivery_key="k4", status=DeliveryStatus.SENDING, attempt_count=0)

    # PENDING with Gmail message ID rejected
    with pytest.raises(ValidationError):
        DeliveryRecord(
            delivery_key="k5",
            status=DeliveryStatus.PENDING,
            gmail_message_id="msg-1",
        )

    # validate_assignment=True catches invalid post-init mutations
    record = DeliveryRecord(delivery_key="k6", status=DeliveryStatus.PENDING, attempt_count=0)
    with pytest.raises(ValidationError):
        record.status = DeliveryStatus.SENT


# 21-23. Approval fingerprint sensitivity across recipient, subject, and body
def test_approval_fingerprint_changes_on_recipient_subject_or_body() -> None:
    base_payload = EmailPayload(
        recipient="clinician@example.org",
        subject="EvidenceFlow Summary: SGLT2 Inhibitors",
        body="Summary with unicode — empagliflozin reduced events.",
    )
    base_fingerprint = compute_email_fingerprint(base_payload)
    approval = create_approval_record(
        base_payload,
        ApprovalDecision.APPROVED,
        timestamp=datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
    )
    assert verify_approval_for_payload(approval, base_payload) is True

    # 21. Recipient change invalidates approval
    changed_recipient = EmailPayload(
        recipient="other@example.org",
        subject=base_payload.subject,
        body=base_payload.body,
    )
    assert compute_email_fingerprint(changed_recipient) != base_fingerprint
    assert verify_approval_for_payload(approval, changed_recipient) is False

    # 22. Subject change invalidates approval
    changed_subject = EmailPayload(
        recipient=base_payload.recipient,
        subject="Different Subject",
        body=base_payload.body,
    )
    assert compute_email_fingerprint(changed_subject) != base_fingerprint
    assert verify_approval_for_payload(approval, changed_subject) is False

    # 23. Body change invalidates approval
    changed_body = EmailPayload(
        recipient=base_payload.recipient,
        subject=base_payload.subject,
        body="Modified body text.",
    )
    assert compute_email_fingerprint(changed_body) != base_fingerprint
    assert verify_approval_for_payload(approval, changed_body) is False


# 24. Successful empty retrieval is distinguishable from retrieval failure
def test_successful_empty_retrieval_distinct_from_failure() -> None:
    empty_success = RetrievalResult(
        records=[],
        source_statuses={SourceType.PUBMED: SourceRetrievalStatus.SUCCEEDED},
        query_info={"pubmed_query": "nonexistent_term_xyz"},
        completeness=RetrievalCompleteness.COMPLETE,
        source_errors={},
    )
    assert empty_success.completeness is RetrievalCompleteness.COMPLETE
    assert empty_success.records == []

    complete_failure = RetrievalResult(
        records=[],
        source_statuses={SourceType.PUBMED: SourceRetrievalStatus.FAILED},
        query_info={"pubmed_query": "heart failure"},
        completeness=RetrievalCompleteness.FAILED,
        source_errors={SourceType.PUBMED: "PubMed E-utilities HTTP 503"},
    )
    assert complete_failure.completeness is RetrievalCompleteness.FAILED
    assert SourceType.PUBMED in complete_failure.source_errors

    # Failed source cannot masquerade as COMPLETE or omit source_errors
    with pytest.raises(ValidationError):
        RetrievalResult(
            records=[],
            source_statuses={SourceType.PUBMED: SourceRetrievalStatus.FAILED},
            completeness=RetrievalCompleteness.COMPLETE,
            source_errors={},
        )


# 25. Partial retrieval failure is represented explicitly
def test_partial_retrieval_failure_represented_explicitly() -> None:
    synthetic_record = SourceRecord(
        source_id="syn-1",
        source_type=SourceType.SYNTHETIC,
        title="Synthetic Trial",
        publication_year=2024,
        abstract="Synthetic study.",
    )
    partial = RetrievalResult(
        records=[synthetic_record],
        source_statuses={
            SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED,
            SourceType.PUBMED: SourceRetrievalStatus.FAILED,
        },
        query_info={"synthetic": "loaded", "pubmed": "timed_out"},
        completeness=RetrievalCompleteness.PARTIAL,
        source_errors={SourceType.PUBMED: "Request timed out after 10s"},
    )
    assert partial.completeness is RetrievalCompleteness.PARTIAL
    assert len(partial.records) == 1
    assert partial.source_statuses[SourceType.PUBMED] is SourceRetrievalStatus.FAILED

    # Marking PARTIAL as COMPLETE is rejected
    with pytest.raises(ValidationError):
        RetrievalResult(
            records=[synthetic_record],
            source_statuses={
                SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED,
                SourceType.PUBMED: SourceRetrievalStatus.FAILED,
            },
            completeness=RetrievalCompleteness.COMPLETE,
            source_errors={SourceType.PUBMED: "Timed out"},
        )
