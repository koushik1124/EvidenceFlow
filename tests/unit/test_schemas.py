"""Unit tests for EvidenceFlow Pydantic data contracts."""

import hashlib
from datetime import datetime, timezone

import pytest
from pydantic import HttpUrl, ValidationError

from evidenceflow.schemas import (
    ApprovalDecision,
    ApprovalRecord,
    CriticReport,
    DeliveryRecord,
    DeliveryStatus,
    EligibilityDecision,
    EligibilityRuleName,
    EligibilityStatus,
    EvidenceCitation,
    EvidenceClaim,
    ExtractedStudyFacts,
    PublicationDateRange,
    ResearchRequest,
    RuleOutcome,
    SourceRecord,
    SourceType,
    StudyDesign,
    StudyPopulation,
    WorkflowStatus,
)


def _all_pass_rules() -> dict[EligibilityRuleName, RuleOutcome]:
    return {rule: RuleOutcome.PASS for rule in EligibilityRuleName}


def test_research_request_valid_minimal_and_full() -> None:
    minimal = ResearchRequest(
        question="Does metformin reduce cardiovascular events in type 2 diabetes?",
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Major adverse cardiovascular events"],
        requested_sources=[SourceType.PUBMED],
    )
    assert minimal.publication_date_range is None
    assert minimal.requested_sources == [SourceType.PUBMED]

    full = ResearchRequest(
        question="Effect of SGLT2 inhibitors on heart failure hospitalization",
        population="Adults with HFrEF",
        intervention="SGLT2 inhibitors",
        outcomes=["Heart failure hospitalization", "All-cause mortality"],
        publication_date_range=PublicationDateRange(start_year=2020, end_year=2025),
        requested_sources=["synthetic", "pubmed"],
    )
    assert full.publication_date_range is not None
    assert full.publication_date_range.start_year == 2020
    assert full.requested_sources == [SourceType.SYNTHETIC, SourceType.PUBMED]


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "question": "   ",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": ["Mortality"],
            "requested_sources": ["pubmed"],
        },
        {
            "question": "Valid question?",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": [],
            "requested_sources": ["pubmed"],
        },
        {
            "question": "Valid question?",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": ["Mortality"],
            "requested_sources": [],
        },
        {
            "question": "Valid question?",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": ["Mortality"],
            "requested_sources": ["pubmed", "pubmed"],
        },
        {
            "question": "Valid question?",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": ["Mortality"],
            "requested_sources": ["clinicaltrials"],
        },
        {
            "question": "Valid question?",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": ["Mortality"],
            "requested_sources": ["pubmed"],
            "recent_years": 5,
        },
        {
            "question": "Valid question?",
            "population": "Adults",
            "intervention": "Drug A",
            "outcomes": ["Mortality"],
            "requested_sources": ["pubmed"],
            "unexpected_field": "disallowed",
        },
    ],
)
def test_research_request_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(**kwargs)


def test_publication_date_range_rejects_empty_and_inverted_bounds() -> None:
    with pytest.raises(ValidationError):
        PublicationDateRange()

    with pytest.raises(ValidationError):
        PublicationDateRange(start_year=2025, end_year=2020)


def test_source_record_valid_source_types_and_url_validation() -> None:
    synthetic_record = SourceRecord(
        source_id="syn-001",
        source_type=SourceType.SYNTHETIC,
        title="Synthetic Trial A",
        publication_year=2024,
        abstract="Randomized synthetic trial evaluating glycemic control.",
        source_url=None,
    )
    assert synthetic_record.source_type is SourceType.SYNTHETIC
    assert synthetic_record.retrieved_at.tzinfo is not None

    pubmed_record = SourceRecord(
        source_id="38492011",
        source_type="pubmed",
        title="PubMed Trial B",
        publication_year=2023,
        abstract="Double-blind placebo-controlled clinical study.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/38492011/",
        metadata={"journal": "NEJM"},
    )
    assert pubmed_record.source_type is SourceType.PUBMED
    assert isinstance(pubmed_record.source_url, HttpUrl)

    with pytest.raises(ValidationError):
        SourceRecord(
            source_id="x-1",
            source_type="arxiv",
            title="Invalid source",
            publication_year=2023,
            abstract="Not a supported clinical source.",
        )

    for bad_url in ("ftp://example.com/123", "https://", "not-a-url"):
        with pytest.raises(ValidationError):
            SourceRecord(
                source_id="x-2",
                source_type=SourceType.PUBMED,
                title="Invalid URL",
                publication_year=2023,
                abstract="Abstract text.",
                source_url=bad_url,
            )


def test_extracted_study_facts_nullable_and_populated_fields() -> None:
    facts_with_nulls = ExtractedStudyFacts(
        source_id="syn-001",
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Adults with hypertension",
        intervention="Lisinopril",
        comparator="Placebo",
        total_sample_size=None,
        outcome="Systolic blood pressure reduction",
        event_counts=None,
        follow_up=None,
        confidence_interval=None,
        p_value=None,
        missing_fields=[
            "total_sample_size",
            "event_counts",
            "follow_up",
            "confidence_interval",
            "p_value",
        ],
    )
    assert facts_with_nulls.total_sample_size is None
    assert facts_with_nulls.p_value is None
    assert len(facts_with_nulls.missing_fields) == 5

    facts_populated = ExtractedStudyFacts(
        source_id="38492011",
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Adults with HFrEF",
        intervention="Empagliflozin",
        comparator="Placebo",
        total_sample_size=3730,
        outcome="Cardiovascular death or hospitalization",
        event_counts={"intervention": 361, "comparator": 462},
        follow_up="16 months",
        confidence_interval="95% CI 0.65-0.86",
        p_value=0.001,
        missing_fields=[],
    )
    assert facts_populated.total_sample_size == 3730
    assert facts_populated.p_value == pytest.approx(0.001)

    with pytest.raises(ValidationError):
        ExtractedStudyFacts(
            source_id="38492011",
            study_design=StudyDesign.RANDOMIZED_TRIAL,
            human_or_animal=StudyPopulation.HUMAN,
            population="Adults",
            intervention="Drug",
            comparator="Placebo",
            total_sample_size=-10,
            outcome="Mortality",
        )


def test_eligibility_decision_valid_and_invalid_values() -> None:
    include_decision = EligibilityDecision(
        source_id="38492011",
        decision=EligibilityStatus.INCLUDE,
        rule_results=_all_pass_rules(),
        reasons=["All eligibility criteria satisfied."],
        evidence_references=["38492011:abstract"],
    )
    assert include_decision.decision is EligibilityStatus.INCLUDE

    exclude_decision = EligibilityDecision(
        source_id="38492012",
        decision="exclude",
        rule_results={
            EligibilityRuleName.HUMAN_POPULATION: RuleOutcome.FAIL,
            EligibilityRuleName.RANDOMIZED_TRIAL: RuleOutcome.UNKNOWN,
        },
        reasons=["Animal experiment excluded."],
    )
    assert exclude_decision.decision is EligibilityStatus.EXCLUDE

    needs_review = EligibilityDecision(
        source_id="38492013",
        decision="needs_review",
        rule_results={
            EligibilityRuleName.HUMAN_POPULATION: RuleOutcome.PASS,
            EligibilityRuleName.SAMPLE_SIZE: RuleOutcome.UNKNOWN,
        },
        reasons=["Sample size missing."],
    )
    assert needs_review.decision is EligibilityStatus.NEEDS_REVIEW

    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="38492011",
            decision="uncertain",
            rule_results={EligibilityRuleName.HUMAN_POPULATION: RuleOutcome.PASS},
        )

    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="38492011",
            decision=EligibilityStatus.EXCLUDE,
            rule_results={"invented_rule_key": RuleOutcome.FAIL},
        )

    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="",
            decision=EligibilityStatus.NEEDS_REVIEW,
        )


def test_workflow_and_delivery_statuses() -> None:
    expected_workflow = {
        "initialized",
        "retrieving",
        "screening",
        "summarizing",
        "critiquing",
        "awaiting_approval",
        "delivering",
        "completed",
        "rejected",
        "failed",
    }
    assert {status.value for status in WorkflowStatus} == expected_workflow

    valid_records = [
        DeliveryRecord(delivery_key="k1", status="pending", attempt_count=0),
        DeliveryRecord(delivery_key="k2", status="sending", attempt_count=1),
        DeliveryRecord(
            delivery_key="k3",
            status="sent",
            gmail_message_id="gmail-123",
            attempt_count=1,
        ),
        DeliveryRecord(delivery_key="k4", status="failed", error="Timeout", attempt_count=2),
        DeliveryRecord(
            delivery_key="k5",
            status="unknown",
            error="Connection dropped after send",
            attempt_count=1,
        ),
    ]
    for record, expected in zip(
        valid_records,
        [
            DeliveryStatus.PENDING,
            DeliveryStatus.SENDING,
            DeliveryStatus.SENT,
            DeliveryStatus.FAILED,
            DeliveryStatus.UNKNOWN,
        ],
        strict=True,
    ):
        assert record.status is expected

    with pytest.raises(ValidationError):
        DeliveryRecord(delivery_key="deliv-002", status="queued")

    with pytest.raises(ValidationError):
        DeliveryRecord(delivery_key="deliv-003", status=DeliveryStatus.PENDING, attempt_count=-1)


def test_approval_record_content_fingerprint_presence_and_validation() -> None:
    digest = hashlib.sha256(b"approved-email-body").hexdigest().upper()
    approval = ApprovalRecord(
        recipient="reviewer@example.org",
        subject="EvidenceFlow Screening Summary",
        content_fingerprint=digest,
        decision=ApprovalDecision.APPROVED,
        timestamp=datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
    )
    assert approval.content_fingerprint == digest.lower()
    assert approval.decision is ApprovalDecision.APPROVED

    with pytest.raises(ValidationError):
        ApprovalRecord(
            recipient="reviewer@example.org",
            subject="Summary",
            decision=ApprovalDecision.APPROVED,
        )  # type: ignore[call-arg]

    for bad_fingerprint in ("", "   ", "abc123", "z" * 64):
        with pytest.raises(ValidationError):
            ApprovalRecord(
                recipient="reviewer@example.org",
                subject="Summary",
                content_fingerprint=bad_fingerprint,
                decision=ApprovalDecision.APPROVED,
            )

    with pytest.raises(ValidationError):
        ApprovalRecord(
            recipient="not-an-email",
            subject="Summary",
            content_fingerprint=digest,
            decision=ApprovalDecision.REJECTED,
        )

    with pytest.raises(ValidationError):
        ApprovalRecord(
            recipient="reviewer@example.org",
            subject="Summary",
            content_fingerprint=digest,
            decision="maybe",
        )


def test_evidence_claim_and_critic_report_validation() -> None:
    claim = EvidenceClaim(
        claim_id="claim-1",
        claim_text="Empagliflozin reduced cardiovascular death or HF hospitalization.",
        citations=[
            EvidenceCitation(
                source_id="38492011",
                evidence_reference="38492011:results",
                quoted_text="reduced cardiovascular death",
            )
        ],
    )
    assert len(claim.citations) == 1

    with pytest.raises(ValidationError):
        EvidenceClaim(
            claim_id="claim-2",
            claim_text="Unsupported claim.",
            citations=[],
        )

    passed_report = CriticReport(
        passed=True,
        issues=[],
        revision_instructions=[],
        revision_number=0,
    )
    assert passed_report.passed is True

    with pytest.raises(ValidationError):
        CriticReport(
            passed=False,
            issues=[],
            revision_instructions=["Add missing citation."],
            revision_number=1,
        )
