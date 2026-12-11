"""Regression tests for Stage 1 M1 contract corrections."""

import pytest
from pydantic import ValidationError

from evidenceflow.core import (
    MANDATORY_MIN_PUBLICATION_YEAR,
    MANDATORY_MIN_SAMPLE_SIZE,
    DeterministicEligibilityEvaluator,
    resolve_eligibility_decision,
    validate_claim_citations,
    validate_retrieval_coverage,
)
from evidenceflow.schemas import (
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
    RetrievalCompleteness,
    RetrievalResult,
    RuleOutcome,
    SourceRecord,
    SourceRetrievalStatus,
    SourceType,
    StudyDesign,
    StudyPopulation,
)


def _metformin_request(
    *,
    date_range: PublicationDateRange | None = None,
    sources: list[SourceType] | None = None,
) -> ResearchRequest:
    return ResearchRequest(
        question="Does metformin reduce cardiovascular events in adults with type 2 diabetes?",
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Cardiovascular events"],
        publication_date_range=date_range,
        requested_sources=sources or [SourceType.PUBMED],
    )


def _base_record(
    *,
    source_id: str = "SYN001",
    publication_year: int | None = 2019,
    title: str = "Metformin and cardiovascular events in adults with type 2 diabetes",
    abstract: str | None = (
        "Randomized controlled trial in 240 adults with type 2 diabetes "
        "comparing metformin with placebo for cardiovascular death and stroke."
    ),
) -> SourceRecord:
    return SourceRecord(
        source_id=source_id,
        source_type=SourceType.SYNTHETIC,
        title=title,
        publication_year=publication_year,
        abstract=abstract,
    )


def _base_facts(
    *,
    source_id: str = "SYN001",
    study_design: StudyDesign | None = StudyDesign.RANDOMIZED_TRIAL,
    human_or_animal: StudyPopulation | None = StudyPopulation.HUMAN,
    population: str | None = "Adults with type 2 diabetes",
    intervention: str | None = "Metformin",
    comparator: str | None = "Placebo",
    total_sample_size: int | None = 240,
    outcome: str | None = "Composite of cardiovascular death, myocardial infarction, and stroke",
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


# 1. Sample size threshold (> 50, i.e., minimum 51)
def test_sample_size_threshold_50_51_and_missing() -> None:
    evaluator = DeterministicEligibilityEvaluator()
    assert evaluator.min_sample_size == MANDATORY_MIN_SAMPLE_SIZE == 51

    with pytest.raises(ValueError):
        DeterministicEligibilityEvaluator(min_sample_size=50)

    decision_50 = evaluator.evaluate(
        _base_record(),
        _base_facts(total_sample_size=50),
        _metformin_request(),
    )
    assert decision_50.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.FAIL
    assert decision_50.decision is EligibilityStatus.EXCLUDE

    decision_51 = evaluator.evaluate(
        _base_record(),
        _base_facts(total_sample_size=51),
        _metformin_request(),
    )
    assert decision_51.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.PASS
    assert decision_51.decision is EligibilityStatus.INCLUDE

    decision_missing = evaluator.evaluate(
        _base_record(),
        _base_facts(total_sample_size=None),
        _metformin_request(),
    )
    assert decision_missing.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.UNKNOWN
    assert decision_missing.decision is EligibilityStatus.NEEDS_REVIEW


# 2. Publication year mandatory 2015 baseline + optional date ranges
def test_publication_year_baseline_2015_and_optional_ranges() -> None:
    evaluator = DeterministicEligibilityEvaluator()
    assert MANDATORY_MIN_PUBLICATION_YEAR == 2015

    # 2014 fails even with no optional date range and even with start_year=2010
    for req in (
        _metformin_request(date_range=None),
        _metformin_request(date_range=PublicationDateRange(start_year=2010, end_year=2025)),
    ):
        decision_2014 = evaluator.evaluate(
            _base_record(publication_year=2014),
            _base_facts(),
            req,
        )
        assert decision_2014.rule_results[EligibilityRuleName.PUBLICATION_YEAR] is RuleOutcome.FAIL
        assert decision_2014.decision is EligibilityStatus.EXCLUDE

    # 2015 passes with no optional date range
    decision_2015 = evaluator.evaluate(
        _base_record(publication_year=2015),
        _base_facts(),
        _metformin_request(date_range=None),
    )
    assert decision_2015.rule_results[EligibilityRuleName.PUBLICATION_YEAR] is RuleOutcome.PASS
    assert decision_2015.decision is EligibilityStatus.INCLUDE

    # Missing year produces UNKNOWN -> NEEDS_REVIEW even without optional date range
    decision_missing = evaluator.evaluate(
        _base_record(publication_year=None),
        _base_facts(),
        _metformin_request(date_range=None),
    )
    pub_year_outcome = decision_missing.rule_results[EligibilityRuleName.PUBLICATION_YEAR]
    assert pub_year_outcome is RuleOutcome.UNKNOWN
    assert decision_missing.decision is EligibilityStatus.NEEDS_REVIEW

    # Optional date range can narrow 2015 baseline (e.g., 2020..2023)
    narrow_req = _metformin_request(date_range=PublicationDateRange(start_year=2020, end_year=2023))
    assert (
        evaluator.evaluate(_base_record(publication_year=2019), _base_facts(), narrow_req).decision
        is EligibilityStatus.EXCLUDE
    )
    assert (
        evaluator.evaluate(_base_record(publication_year=2024), _base_facts(), narrow_req).decision
        is EligibilityStatus.EXCLUDE
    )
    assert (
        evaluator.evaluate(_base_record(publication_year=2022), _base_facts(), narrow_req).decision
        is EligibilityStatus.INCLUDE
    )


# 3. Direct EligibilityDecision completeness & resolver consistency
def test_direct_eligibility_decision_completeness_and_resolver() -> None:
    partial_pass = {
        EligibilityRuleName.HUMAN_POPULATION: RuleOutcome.PASS,
        EligibilityRuleName.RANDOMIZED_TRIAL: RuleOutcome.PASS,
    }
    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="SYN001",
            decision=EligibilityStatus.INCLUDE,
            rule_results=partial_pass,
        )

    all_pass = {rule: RuleOutcome.PASS for rule in EligibilityRuleName}
    with pytest.raises(ValidationError):
        EligibilityDecision(
            source_id="SYN001",
            decision=EligibilityStatus.NEEDS_REVIEW,
            rule_results=all_pass,
        )

    with pytest.raises(ValueError):
        resolve_eligibility_decision(
            "SYN001",
            partial_pass,
            required_rules=frozenset({EligibilityRuleName.HUMAN_POPULATION}),
        )


# 4. Conservative explainable relevance matching and trust boundary
def test_relevance_matching_and_trust_boundaries() -> None:
    evaluator = DeterministicEligibilityEvaluator()
    request = _metformin_request()

    # Clearly relevant metformin/T2D/cardiovascular evidence passes
    relevant = evaluator.evaluate(_base_record(), _base_facts(), request)
    assert relevant.decision is EligibilityStatus.INCLUDE

    # Irrelevant study with superficial generic word overlap ("adults", "events") stays UNKNOWN
    superficial_overlap = evaluator.evaluate(
        _base_record(),
        _base_facts(
            population="Adults with hypertension",
            intervention="Lisinopril",
            outcome="Renal events",
        ),
        request,
    )
    assert (
        superficial_overlap.rule_results[EligibilityRuleName.POPULATION_RELEVANCE]
        is RuleOutcome.UNKNOWN
    )
    assert (
        superficial_overlap.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE]
        is RuleOutcome.UNKNOWN
    )
    assert (
        superficial_overlap.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
        is RuleOutcome.UNKNOWN
    )
    assert superficial_overlap.decision is EligibilityStatus.NEEDS_REVIEW

    # Missing or ambiguous intervention -> UNKNOWN
    for ambiguous_intervention in (None, "Oral glucose-lowering therapy"):
        res = evaluator.evaluate(
            _base_record(),
            _base_facts(intervention=ambiguous_intervention),
            request,
        )
        assert res.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.UNKNOWN
        assert res.decision is EligibilityStatus.NEEDS_REVIEW

    # Missing or ambiguous outcome -> UNKNOWN
    for ambiguous_outcome in (None, "Biochemical and histological markers"):
        res = evaluator.evaluate(
            _base_record(),
            _base_facts(outcome=ambiguous_outcome),
            request,
        )
        assert (
            res.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
            is RuleOutcome.UNKNOWN
        )
        assert res.decision is EligibilityStatus.NEEDS_REVIEW

    # Request phrasing "Cardiovascular outcomes" maps to target concept without relaxing
    # extracted abstract outcome specificity.
    outcomes_request = request.model_copy(update={"outcomes": ["Cardiovascular outcomes"]})
    mi_stroke = evaluator.evaluate(
        _base_record(),
        _base_facts(outcome="Myocardial infarction or stroke"),
        outcomes_request,
    )
    assert (
        mi_stroke.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
        is RuleOutcome.PASS
    )
    assert mi_stroke.decision is EligibilityStatus.INCLUDE

    vague_outcome = evaluator.evaluate(
        _base_record(),
        _base_facts(outcome="Cardiovascular outcomes (unspecified)"),
        outcomes_request,
    )
    assert (
        vague_outcome.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
        is RuleOutcome.UNKNOWN
    )
    assert vague_outcome.decision is EligibilityStatus.NEEDS_REVIEW

    # Untrusted override attempt is impossible on evaluator
    with pytest.raises(TypeError):
        evaluator.evaluate(
            _base_record(),
            _base_facts(),
            request,
            relevance_overrides={EligibilityRuleName.POPULATION_RELEVANCE: RuleOutcome.PASS},  # type: ignore[call-arg]
        )


# 5. Citation reference validation across records and EvidenceRegistry
def test_citation_reference_validation_comprehensive() -> None:
    record = _base_record(
        source_id="SYN001",
        title="Metformin and cardiovascular events in adults with type 2 diabetes",
        abstract="Enrolled 240 adults randomized to metformin or placebo for 18 months.",
    )
    record_without_abstract = _base_record(
        source_id="SYN002",
        title="Title-only synthetic record",
        abstract=None,
    )

    class DictRegistry:
        def __init__(self, items: list[SourceRecord]) -> None:
            self._items = {item.source_id: item for item in items}

        def get_source(self, source_id: str) -> SourceRecord | None:
            return self._items.get(source_id)

    records = [record, record_without_abstract]
    registry = DictRegistry(records)

    def check_both(claim: EvidenceClaim) -> tuple[list[str], list[str]]:
        return (
            validate_claim_citations([claim], records=records),
            validate_claim_citations([claim], registry=registry),
        )

    # Valid abstract reference and quote
    valid_abs = EvidenceClaim(
        claim_id="c1",
        claim_text="Trial enrolled 240 adults.",
        citations=[
            EvidenceCitation(
                source_id="SYN001",
                evidence_reference="SYN001:abstract",
                quoted_text="240 adults randomized to metformin",
            )
        ],
    )
    assert check_both(valid_abs) == ([], [])

    # Valid title reference and quote
    valid_title = EvidenceClaim(
        claim_id="c2",
        claim_text="Title mentions type 2 diabetes.",
        citations=[
            EvidenceCitation(
                source_id="SYN001",
                evidence_reference="SYN001:title",
                quoted_text="adults with type 2 diabetes",
            )
        ],
    )
    assert check_both(valid_title) == ([], [])

    # Unknown source, invalid field, malformed ref, wrong-field quote,
    # fabricated quote, and absent field cases.
    invalid_cases = [
        EvidenceCitation(source_id="SYN999", evidence_reference="SYN999:abstract"),
        EvidenceCitation(source_id="SYN001", evidence_reference="SYN001:methods"),
        EvidenceCitation(source_id="SYN001", evidence_reference="malformed-ref"),
        EvidenceCitation(source_id="SYN001", evidence_reference="SYN002:abstract"),
        EvidenceCitation(
            source_id="SYN001",
            evidence_reference="SYN001:title",
            quoted_text="Enrolled 240 adults",
        ),
        EvidenceCitation(
            source_id="SYN001",
            evidence_reference="SYN001:abstract",
            quoted_text="completely fabricated sentence",
        ),
        EvidenceCitation(source_id="SYN002", evidence_reference="SYN002:abstract"),
    ]
    for idx, citation in enumerate(invalid_cases):
        bad_claim = EvidenceClaim(claim_id=f"bad-{idx}", claim_text="Claim.", citations=[citation])
        rec_issues, reg_issues = check_both(bad_claim)
        assert len(rec_issues) == 1
        assert len(reg_issues) == 1


# 6. DeliveryRecord status matrix invariants
def test_delivery_record_status_matrix_valid_and_invalid() -> None:
    # Valid combinations
    pending = DeliveryRecord(delivery_key="d1", status=DeliveryStatus.PENDING, attempt_count=0)
    sending = DeliveryRecord(delivery_key="d2", status=DeliveryStatus.SENDING, attempt_count=1)
    sent = DeliveryRecord(
        delivery_key="d3",
        status=DeliveryStatus.SENT,
        gmail_message_id="msg-123",
        attempt_count=1,
    )
    failed = DeliveryRecord(
        delivery_key="d4",
        status=DeliveryStatus.FAILED,
        error="SMTP 550",
        attempt_count=1,
    )
    unknown = DeliveryRecord(
        delivery_key="d5",
        status=DeliveryStatus.UNKNOWN,
        error="Socket reset before response received",
        attempt_count=1,
    )
    assert pending.allows_auto_retry is True
    assert sending.allows_auto_retry is False
    assert sent.allows_auto_retry is False
    assert failed.allows_auto_retry is True
    assert unknown.allows_auto_retry is False

    # Invalid combinations across all statuses
    invalid_kwargs: list[dict[str, object]] = [
        {"delivery_key": "x1", "status": DeliveryStatus.PENDING, "gmail_message_id": "m1"},
        {"delivery_key": "x2", "status": DeliveryStatus.PENDING, "attempt_count": 1},
        {"delivery_key": "x3", "status": DeliveryStatus.PENDING, "error": "err"},
        {"delivery_key": "x4", "status": DeliveryStatus.SENDING, "attempt_count": 0},
        {
            "delivery_key": "x5",
            "status": DeliveryStatus.SENDING,
            "attempt_count": 1,
            "gmail_message_id": "m1",
        },
        {
            "delivery_key": "x6",
            "status": DeliveryStatus.SENDING,
            "attempt_count": 1,
            "error": "err",
        },
        {"delivery_key": "x7", "status": DeliveryStatus.SENT, "attempt_count": 1},
        {
            "delivery_key": "x8",
            "status": DeliveryStatus.SENT,
            "gmail_message_id": "m1",
            "error": "err",
            "attempt_count": 1,
        },
        {
            "delivery_key": "x9",
            "status": DeliveryStatus.SENT,
            "gmail_message_id": "m1",
            "attempt_count": 0,
        },
        {"delivery_key": "x10", "status": DeliveryStatus.FAILED, "attempt_count": 1},
        {
            "delivery_key": "x11",
            "status": DeliveryStatus.FAILED,
            "error": "err",
            "gmail_message_id": "m1",
            "attempt_count": 1,
        },
        {"delivery_key": "x12", "status": DeliveryStatus.UNKNOWN, "attempt_count": 1},
        {
            "delivery_key": "x13",
            "status": DeliveryStatus.UNKNOWN,
            "error": "uncertain",
            "gmail_message_id": "m1",
            "attempt_count": 1,
        },
        {
            "delivery_key": "x14",
            "status": DeliveryStatus.UNKNOWN,
            "error": "uncertain",
            "attempt_count": 0,
        },
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValidationError):
            DeliveryRecord(**kwargs)


# 7. Retrieval source coverage validation
def test_retrieval_source_coverage_validator() -> None:
    req = _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])

    covered = RetrievalResult(
        records=[],
        source_statuses={
            SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED,
            SourceType.PUBMED: SourceRetrievalStatus.FAILED,
        },
        completeness=RetrievalCompleteness.PARTIAL,
        source_errors={SourceType.PUBMED: "HTTP 503"},
    )
    validate_retrieval_coverage(req, covered)

    missing_pubmed = RetrievalResult(
        records=[],
        source_statuses={SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED},
        completeness=RetrievalCompleteness.COMPLETE,
        source_errors={},
    )
    with pytest.raises(ValueError, match="missing statuses"):
        validate_retrieval_coverage(req, missing_pubmed)

    single_req = _metformin_request(sources=[SourceType.SYNTHETIC])
    with pytest.raises(ValueError, match="unrequested source"):
        validate_retrieval_coverage(single_req, covered)
