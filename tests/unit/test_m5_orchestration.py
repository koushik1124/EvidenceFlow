"""Offline unit tests for M5 EvidenceRegistry, state-machine orchestrator, and ResearchReport."""

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evidenceflow.agents import EligibilityAgent, SearchRetrievalAgent
from evidenceflow.core import EvidenceRegistry
from evidenceflow.core.eligibility import extract_study_facts_deterministic
from evidenceflow.delivery import compute_email_fingerprint
from evidenceflow.orchestration import (
    EvidenceTableRow,
    InvalidStateTransitionError,
    ResearchOrchestrator,
    WorkflowStateMachine,
)
from evidenceflow.orchestration.workflow import _build_needs_review_disclosures
from evidenceflow.retrieval import PubMedClient
from evidenceflow.schemas import (
    CriticReport,
    EligibilityDecision,
    EligibilityRuleName,
    EligibilityStatus,
    EvidenceCitation,
    EvidenceClaim,
    ExtractedStudyFacts,
    IncludedStudy,
    InterventionRole,
    ResearchRequest,
    RetrievalCompleteness,
    RetrievalResult,
    RuleOutcome,
    SourceRecord,
    SourceRetrievalStatus,
    SourceType,
    StudyDesign,
    StudyPopulation,
    WorkflowStatus,
)

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


def _metformin_request(
    *,
    sources: list[SourceType] | None = None,
) -> ResearchRequest:
    return ResearchRequest(
        question="Metformin and cardiovascular outcomes in adults with Type 2 diabetes",
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Cardiovascular events"],
        requested_sources=sources or [SourceType.SYNTHETIC],
    )


def _pubmed_sample_record(
    *,
    pmid: str = "38001099",
    year: int = 2023,
    abstract: str | None = (
        "This randomized controlled trial enrolled 400 adults with type 2 diabetes "
        "and compared metformin with placebo for cardiovascular death over 24 months."
    ),
) -> SourceRecord:
    return SourceRecord(
        source_id=f"PMID:{pmid}",
        source_type=SourceType.PUBMED,
        title="Live PubMed trial of metformin in type 2 diabetes",
        publication_year=year,
        abstract=abstract,
        source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        metadata={
            "pmid": pmid,
            "is_synthetic": False,
            "original": {"publication_types": ["Randomized Controlled Trial"]},
        },
    )


def test_evidence_registry_provenance_separation_and_citation_resolution() -> None:
    syn = SourceRecord(
        source_id="SYN001",
        source_type=SourceType.SYNTHETIC,
        title="Metformin synthetic study",
        publication_year=2019,
        abstract="Enrolled 240 adults with type 2 diabetes.",
        metadata={"is_synthetic": True},
    )
    pm = _pubmed_sample_record()
    registry = EvidenceRegistry([syn, pm])

    assert [r.source_id for r in registry.all_records()] == ["SYN001", "PMID:38001099"]
    assert [r.source_id for r in registry.synthetic_records()] == ["SYN001"]
    assert [r.source_id for r in registry.pubmed_records()] == ["PMID:38001099"]

    conflicting_syn = SourceRecord(
        source_id="SYN001",
        source_type=SourceType.SYNTHETIC,
        title="Different title breaks conflict check",
        publication_year=2020,
        abstract="Different abstract",
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        registry.register_record(conflicting_syn)

    rec, abstract_text = registry.resolve_citation("SYN001", "SYN001:abstract")
    assert rec.source_id == "SYN001"
    assert "240 adults" in abstract_text

    with pytest.raises(ValueError, match="Unknown source_id"):
        registry.resolve_citation("PMID:99999999", "PMID:99999999:abstract")
    with pytest.raises(ValueError, match="Unsupported reference field"):
        registry.resolve_citation("SYN001", "SYN001:metadata")

    agent = EligibilityAgent()
    req = _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    for item in [syn, pm]:
        facts = agent.extract_facts(item, req)
        decision = agent.evaluate(item, facts, req)
        registry.attach_screening_result(facts, decision)

    table = registry.build_evidence_table()
    assert len(table) == 2
    assert table[0].is_synthetic is True
    assert table[0].pmid is None
    assert table[1].is_synthetic is False
    assert table[1].pmid == "38001099"

    with pytest.raises(ValueError, match="must not contain a PMID"):
        EvidenceTableRow(
            source_id="SYN001",
            source_type=SourceType.SYNTHETIC,
            is_synthetic=True,
            pmid="12345678",
            title="Invalid synthetic row",
            decision=EligibilityStatus.EXCLUDE,
        )


def test_orchestrator_end_to_end_synthetic_assessment_run() -> None:
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=DATASET_PATH),
    )
    request = _metformin_request(sources=[SourceType.SYNTHETIC])
    report = orchestrator.run(request, recipient="reviewer@example.com", run_id="run-m5-001")

    assert report.run_id == "run-m5-001"
    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert report.retrieval_completeness is RetrievalCompleteness.COMPLETE
    assert report.critic_passed is True
    assert report.revision_count == 0

    transitions = [(t.from_status, t.to_status) for t in report.state_history]
    assert transitions == [
        (WorkflowStatus.INITIALIZED, WorkflowStatus.RETRIEVING),
        (WorkflowStatus.RETRIEVING, WorkflowStatus.SCREENING),
        (WorkflowStatus.SCREENING, WorkflowStatus.SUMMARIZING),
        (WorkflowStatus.SUMMARIZING, WorkflowStatus.CRITIQUING),
        (WorkflowStatus.CRITIQUING, WorkflowStatus.AWAITING_APPROVAL),
    ]

    assert report.included_source_ids == ["SYN001", "SYN002", "SYN008"]
    assert report.needs_review_source_ids == ["SYN003"]
    assert report.excluded_source_ids == ["SYN004", "SYN005", "SYN006", "SYN007"]

    assert len(report.evidence_table) == 8
    table_by_id = {row.source_id: row for row in report.evidence_table}
    assert all(row.is_synthetic and row.pmid is None for row in report.evidence_table)
    assert table_by_id["SYN004"].decision is EligibilityStatus.EXCLUDE
    assert table_by_id["SYN003"].decision is EligibilityStatus.NEEDS_REVIEW
    assert table_by_id["SYN001"].decision is EligibilityStatus.INCLUDE

    for expected_ratio in ("12/120", "20/120", "24/160", "16/160", "6/80", "7/80"):
        assert expected_ratio in report.synthetic_synthesis
        assert expected_ratio in report.plain_language_summary

    joined_disclosures = " ".join(report.limitations_and_disclosures).lower()
    assert "synthetic" in joined_disclosures
    assert "confidence interval" in joined_disclosures
    assert "syn003" in joined_disclosures

    assert report.draft_email is not None
    assert report.draft_email.recipient == "reviewer@example.com"
    assert len(compute_email_fingerprint(report.draft_email)) == 64
    assert "SYN001" in report.draft_email.body
    assert "SCREENED EVIDENCE TABLE" in report.draft_email.body


def test_orchestrator_mixed_synthetic_and_live_pubmed_provenance_separation() -> None:
    esearch_xml = (
        "<eSearchResult><Count>1</Count><IdList><Id>38001099</Id></IdList></eSearchResult>"
    )
    efetch_xml = """<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID>38001099</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Live PubMed metformin cardiovascular RCT</ArticleTitle>
            <Abstract>
              <AbstractText>
                This randomized controlled trial enrolled 400 adults with type 2 diabetes
                and compared metformin with placebo for cardiovascular death over 24 months.
              </AbstractText>
            </Abstract>
            <PublicationTypeList>
              <PublicationType>Randomized Controlled Trial</PublicationType>
            </PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    def ok_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        return (200, esearch_xml) if "esearch.fcgi" in url else (200, efetch_xml)

    fixed_now = datetime(2026, 12, 9, 18, 0, tzinfo=timezone.utc)
    retrieval_agent = SearchRetrievalAgent(
        synthetic_dataset_path=DATASET_PATH,
        pubmed_client=PubMedClient(
            transport=ok_transport,
            min_request_interval_seconds=0.0,
            now_fn=lambda: fixed_now,
        ),
        pubmed_recent_days=3650,
        now_fn=lambda: fixed_now,
    )
    orchestrator = ResearchOrchestrator(retrieval_agent=retrieval_agent, now_fn=lambda: fixed_now)
    report = orchestrator.run(
        _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED]),
        recipient="clinician@example.org",
    )

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert report.search_date_utc == "2026-12-09T18:00:00+00:00"
    assert report.recent_definition == "pdat:reldate=3650_days"
    assert "PMID:38001099" in report.included_source_ids
    assert "PMID:38001099" in report.pubmed_synthesis
    assert "SYN001" not in report.pubmed_synthesis
    assert "SYN001" in report.synthetic_synthesis
    assert "PMID:38001099" not in report.synthetic_synthesis
    assert report.draft_email is not None
    assert "pdat:reldate=3650_days" in report.draft_email.body
    assert "2026-12-09T18:00:00+00:00" in report.draft_email.body


def test_orchestrator_zero_qualifying_studies_honest_reporting() -> None:
    # Live PubMed returns 0 records and only PubMed is requested (Sample Question 3 empty case).
    empty_esearch = "<eSearchResult><Count>0</Count><IdList></IdList></eSearchResult>"
    retrieval_agent = SearchRetrievalAgent(
        pubmed_client=PubMedClient(
            transport=lambda *_: (200, empty_esearch),
            min_request_interval_seconds=0.0,
        ),
    )
    orchestrator = ResearchOrchestrator(retrieval_agent=retrieval_agent)
    request = ResearchRequest(
        question="Recent RCTs of metformin for rare biomarker XYZ in diabetes",
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Rare biomarker XYZ"],
        requested_sources=[SourceType.PUBMED],
    )
    report = orchestrator.run(request, recipient="reviewer@example.com")

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert report.included_source_ids == []
    assert report.claims == []
    assert report.critic_passed is True
    assert [(t.from_status, t.to_status) for t in report.state_history] == [
        (WorkflowStatus.INITIALIZED, WorkflowStatus.RETRIEVING),
        (WorkflowStatus.RETRIEVING, WorkflowStatus.SCREENING),
        (WorkflowStatus.SCREENING, WorkflowStatus.SUMMARIZING),
        (WorkflowStatus.SUMMARIZING, WorkflowStatus.CRITIQUING),
        (WorkflowStatus.CRITIQUING, WorkflowStatus.AWAITING_APPROVAL),
    ]
    assert "Zero" in report.pubmed_synthesis
    assert "Zero" in report.plain_language_summary
    assert any("Zero retrieved studies" in item for item in report.limitations_and_disclosures)
    assert report.draft_email is not None


def test_orchestrator_critic_revision_loop_pass_and_bounded_stop() -> None:
    request = _metformin_request(sources=[SourceType.SYNTHETIC])
    retrieval_agent = SearchRetrievalAgent(synthetic_dataset_path=DATASET_PATH)

    class ReviseOnceSummarizer:
        def summarize(
            self,
            request: ResearchRequest,
            included_studies: Sequence[IncludedStudy],
            critic_feedback: CriticReport | None = None,
        ) -> list[EvidenceClaim]:
            del request
            first = included_studies[0].record
            if critic_feedback is None:
                return [
                    EvidenceClaim(
                        claim_id="draft-0",
                        claim_text=(
                            f"{first.source_id} proved a statistically significant benefit "
                            "(p < 0.01) with metformin."
                        ),
                        citations=[
                            EvidenceCitation(
                                source_id=first.source_id,
                                evidence_reference=f"{first.source_id}:abstract",
                                quoted_text="enrolled 240 adults",
                            )
                        ],
                    )
                ]
            return [
                EvidenceClaim(
                    claim_id="draft-1",
                    claim_text=(
                        f"[Synthetic fixture] {first.source_id} reported 12/120 vs 20/120 events; "
                        "confidence interval and p-value not reported."
                    ),
                    citations=[
                        EvidenceCitation(
                            source_id=first.source_id,
                            evidence_reference=f"{first.source_id}:abstract",
                            quoted_text="enrolled 240 adults",
                        )
                    ],
                )
            ]

    pass_orchestrator = ResearchOrchestrator(
        retrieval_agent=retrieval_agent,
        summarizer_agent=ReviseOnceSummarizer(),
        max_revisions=2,
    )
    pass_report = pass_orchestrator.run(request)
    assert pass_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert pass_report.revision_count == 1
    assert pass_report.critic_passed is True
    assert [r.passed for r in pass_report.critic_reports] == [False, True]
    assert [(t.from_status, t.to_status) for t in pass_report.state_history] == [
        (WorkflowStatus.INITIALIZED, WorkflowStatus.RETRIEVING),
        (WorkflowStatus.RETRIEVING, WorkflowStatus.SCREENING),
        (WorkflowStatus.SCREENING, WorkflowStatus.SUMMARIZING),
        (WorkflowStatus.SUMMARIZING, WorkflowStatus.CRITIQUING),
        (WorkflowStatus.CRITIQUING, WorkflowStatus.SUMMARIZING),
        (WorkflowStatus.SUMMARIZING, WorkflowStatus.CRITIQUING),
        (WorkflowStatus.CRITIQUING, WorkflowStatus.AWAITING_APPROVAL),
    ]

    class StubbornBadSummarizer:
        def summarize(
            self,
            request: ResearchRequest,
            included_studies: Sequence[IncludedStudy],
            critic_feedback: CriticReport | None = None,
        ) -> list[EvidenceClaim]:
            del request, included_studies, critic_feedback
            # Keeps failing due to unsupported p-value claim AND excluded SYN004 citation
            return [
                EvidenceClaim(
                    claim_id="bad-1",
                    claim_text="SYN001 proved statistically significant benefit (p < 0.01).",
                    citations=[
                        EvidenceCitation(
                            source_id="SYN001",
                            evidence_reference="SYN001:abstract",
                            quoted_text="enrolled 240 adults",
                        )
                    ],
                ),
                EvidenceClaim(
                    claim_id="bad-2",
                    claim_text="SYN004 is cited despite exclusion.",
                    citations=[
                        EvidenceCitation(
                            source_id="SYN004",
                            evidence_reference="SYN004:abstract",
                            quoted_text="enrolled 180 adults",
                        )
                    ],
                ),
            ]

    bounded_orchestrator = ResearchOrchestrator(
        retrieval_agent=retrieval_agent,
        summarizer_agent=StubbornBadSummarizer(),
        max_revisions=2,
    )
    bounded_report = bounded_orchestrator.run(request)
    assert bounded_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert bounded_report.revision_count == 2
    assert bounded_report.critic_passed is False
    assert [r.revision_number for r in bounded_report.critic_reports] == [0, 1, 2]
    assert all(not r.passed for r in bounded_report.critic_reports)
    # Invalid excluded-study citation (bad-2) must never survive into final report claims
    assert all(
        citation.source_id in bounded_report.included_source_ids
        for claim in bounded_report.claims
        for citation in claim.citations
    )
    joined_disclosures = "\n".join(bounded_report.limitations_and_disclosures)
    assert "max_revisions=2" in joined_disclosures
    assert "SYN004" in joined_disclosures


def test_orchestrator_partial_and_total_retrieval_failure(tmp_path: Path) -> None:
    def failing_pubmed_transport(url: str, timeout: float) -> tuple[int, str]:
        del url, timeout
        return 503, "NCBI upstream error"

    partial_retrieval = SearchRetrievalAgent(
        synthetic_dataset_path=DATASET_PATH,
        pubmed_client=PubMedClient(
            transport=failing_pubmed_transport,
            sleep_fn=lambda _: None,
            min_request_interval_seconds=0.0,
            max_retries=0,
        ),
    )
    partial_orch = ResearchOrchestrator(retrieval_agent=partial_retrieval)
    partial_report = partial_orch.run(
        _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    )
    assert partial_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert partial_report.retrieval_completeness is RetrievalCompleteness.PARTIAL
    assert SourceType.PUBMED in partial_report.source_errors
    assert any("Partial retrieval failure" in d for d in partial_report.limitations_and_disclosures)

    total_fail_retrieval = SearchRetrievalAgent(
        synthetic_dataset_path=tmp_path / "missing.json",
        pubmed_client=PubMedClient(
            transport=failing_pubmed_transport,
            sleep_fn=lambda _: None,
            min_request_interval_seconds=0.0,
            max_retries=0,
        ),
    )
    failed_orch = ResearchOrchestrator(retrieval_agent=total_fail_retrieval)
    failed_report = failed_orch.run(
        _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    )
    assert failed_report.status is WorkflowStatus.FAILED
    assert failed_report.retrieval_completeness is RetrievalCompleteness.FAILED
    assert set(failed_report.source_errors.keys()) == {SourceType.SYNTHETIC, SourceType.PUBMED}
    assert [(t.from_status, t.to_status) for t in failed_report.state_history] == [
        (WorkflowStatus.INITIALIZED, WorkflowStatus.RETRIEVING),
        (WorkflowStatus.RETRIEVING, WorkflowStatus.FAILED),
    ]
    assert failed_report.draft_email is None


def test_invalid_state_transition_guard() -> None:
    with pytest.raises(InvalidStateTransitionError):
        ResearchOrchestrator.validate_transition(
            WorkflowStatus.INITIALIZED,
            WorkflowStatus.AWAITING_APPROVAL,
        )

    machine = WorkflowStateMachine()
    with pytest.raises(InvalidStateTransitionError):
        machine.transition(WorkflowStatus.AWAITING_APPROVAL, reason="Attempted jump")

    # Sanity check: deterministic helper types cleanly via EvidenceRegistry as well
    rec = _pubmed_sample_record()
    facts = extract_study_facts_deterministic(rec)
    reg = EvidenceRegistry([rec])
    assert reg.get_source(rec.source_id) == rec
    assert facts.source_id == rec.source_id

    # Manual ungrounded/incomplete decisions still rejected by EligibilityDecision invariants
    rule_map = dict.fromkeys(EligibilityRuleName, RuleOutcome.PASS)
    rule_map[EligibilityRuleName.PUBLICATION_YEAR] = RuleOutcome.FAIL
    dec = EligibilityDecision(
        source_id=rec.source_id,
        decision=EligibilityStatus.EXCLUDE,
        rule_results=rule_map,
        reasons=["Excluded rule failure check"],
        evidence_references=[f"{rec.source_id}:abstract"],
    )
    assert reg.attach_screening_result(facts, dec) is None


def test_needs_review_disclosures_distinguish_missing_data_stats_and_uncertainty() -> None:
    """Distinguish missing required fields, missing stats, and eligibility uncertainty."""
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)

    def _rec(source_id: str, title: str, year: int = 2024) -> SourceRecord:
        pmid = source_id.split(":")[1]
        return SourceRecord(
            source_id=source_id,
            source_type=SourceType.PUBMED,
            title=title,
            publication_year=year,
            abstract=f"Abstract text for {source_id}.",
            source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            retrieved_at=now,
            metadata={"is_synthetic": False, "pmid": pmid},
        )

    def _rule_map(
        *,
        sample_size: RuleOutcome = RuleOutcome.PASS,
        pop_rel: RuleOutcome = RuleOutcome.PASS,
        int_rel: RuleOutcome = RuleOutcome.PASS,
        cv_rel: RuleOutcome = RuleOutcome.PASS,
    ) -> dict[EligibilityRuleName, RuleOutcome]:
        rules = dict.fromkeys(EligibilityRuleName, RuleOutcome.PASS)
        rules[EligibilityRuleName.SAMPLE_SIZE] = sample_size
        rules[EligibilityRuleName.POPULATION_RELEVANCE] = pop_rel
        rules[EligibilityRuleName.INTERVENTION_RELEVANCE] = int_rel
        rules[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE] = cv_rel
        return rules

    # 1. missing_fields=[] with intervention role + outcome relevance uncertainty
    r_no_missing = _rec("PMID:10000001", "Lifestyle or metformin microvascular trial")
    f_no_missing = ExtractedStudyFacts(
        source_id="PMID:10000001",
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Adults with prediabetes or diabetes",
        intervention="Intensive lifestyle intervention or metformin",
        comparator="Placebo",
        total_sample_size=2776,
        outcome="Microvascular complications",
        event_counts={"metformin": 10, "placebo": 12},
        follow_up="15 years",
        confidence_interval="0.80 to 1.15",
        p_value=0.45,
        missing_fields=[],
    )
    d_no_missing = EligibilityDecision(
        source_id="PMID:10000001",
        decision=EligibilityStatus.NEEDS_REVIEW,
        intervention_role=InterventionRole.UNCLEAR,
        rule_results=_rule_map(int_rel=RuleOutcome.UNKNOWN, cv_rel=RuleOutcome.UNKNOWN),
        reasons=[
            "Unclear intervention role without establishing a specific metformin arm.",
            "cardiovascular_outcome_relevance: insufficient specific evidence.",
        ],
        evidence_references=["PMID:10000001:title", "PMID:10000001:abstract"],
    )

    # 2. Missing outcome statistics only (p_value), plus population + intervention uncertainty
    r_stats_only = _rec("PMID:10000002", "Metformin in pregnancy diabetes")
    f_stats_only = ExtractedStudyFacts(
        source_id="PMID:10000002",
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Pregnant adults with early gestational or type 2 diabetes",
        intervention="Metformin added to insulin",
        comparator="Placebo added to insulin",
        total_sample_size=831,
        outcome="Preterm preeclampsia",
        event_counts={"metformin": 15, "placebo": 18},
        follow_up="delivery",
        confidence_interval="0.62 to 1.18",
        p_value=None,
        missing_fields=["p_value"],
    )
    d_stats_only = EligibilityDecision(
        source_id="PMID:10000002",
        decision=EligibilityStatus.NEEDS_REVIEW,
        intervention_role=InterventionRole.UNCLEAR,
        rule_results=_rule_map(pop_rel=RuleOutcome.UNKNOWN, int_rel=RuleOutcome.UNKNOWN),
        reasons=[
            "population_relevance: mixed gestational/T2DM population requires review.",
            "intervention_relevance (unclear): multi-drug regimen.",
        ],
        evidence_references=["PMID:10000002:abstract"],
    )

    # 3. Missing required eligibility data (total_sample_size) AND outcome specificity uncertainty
    r_both = _rec("PMID:10000003", "Metformin crossover physiological trial")
    f_both = ExtractedStudyFacts(
        source_id="PMID:10000003",
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        comparator="Placebo",
        total_sample_size=None,
        outcome="Postprandial blood pressure",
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
    d_both = EligibilityDecision(
        source_id="PMID:10000003",
        decision=EligibilityStatus.NEEDS_REVIEW,
        intervention_role=InterventionRole.TARGET_INTERVENTION,
        rule_results=_rule_map(sample_size=RuleOutcome.UNKNOWN, cv_rel=RuleOutcome.UNKNOWN),
        reasons=[
            "Total sample size is missing.",
            "cardiovascular_outcome_relevance: physiological surrogate outcome.",
        ],
        evidence_references=["PMID:10000003:abstract"],
    )

    # 4. Multiple review reasons (population + intervention + outcome + stats)
    r_multi = _rec("PMID:10000004", "Metformin and diet metabolic syndrome trial")
    f_multi = ExtractedStudyFacts(
        source_id="PMID:10000004",
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Adults with metabolic syndrome",
        intervention="Metformin with or without diet",
        comparator="Placebo",
        total_sample_size=1442,
        outcome="Age-related conditions",
        event_counts=None,
        follow_up="5 years",
        confidence_interval=None,
        p_value=None,
        missing_fields=["event_counts", "confidence_interval", "p_value"],
    )
    d_multi = EligibilityDecision(
        source_id="PMID:10000004",
        decision=EligibilityStatus.NEEDS_REVIEW,
        intervention_role=InterventionRole.UNCLEAR,
        rule_results=_rule_map(
            pop_rel=RuleOutcome.UNKNOWN,
            int_rel=RuleOutcome.UNKNOWN,
            cv_rel=RuleOutcome.UNKNOWN,
        ),
        reasons=[
            "population_relevance: could not confirm type 2 diabetes.",
            "intervention_relevance: unclear multi-arm intervention.",
            "cardiovascular_outcome_relevance: insufficient specificity.",
        ],
        evidence_references=["PMID:10000004:abstract"],
    )

    registry = EvidenceRegistry([r_no_missing, r_stats_only, r_both, r_multi])
    registry.attach_screening_result(f_no_missing, d_no_missing)
    registry.attach_screening_result(f_stats_only, d_stats_only)
    registry.attach_screening_result(f_both, d_both)
    registry.attach_screening_result(f_multi, d_multi)

    disclosures = _build_needs_review_disclosures(
        ["PMID:10000001", "PMID:10000002", "PMID:10000003", "PMID:10000004"],
        registry,
    )
    joined = "\n".join(disclosures)

    assert "missing required eligibility fields" not in joined.lower()

    req_lines = [
        line for line in disclosures if "missing required eligibility data" in line.lower()
    ]
    assert len(req_lines) == 1
    assert "PMID:10000003 (total_sample_size)" in req_lines[0]
    for non_missing_req_id in ("PMID:10000001", "PMID:10000002", "PMID:10000004"):
        assert non_missing_req_id not in req_lines[0]

    pop_lines = [line for line in disclosures if "population relevance uncertainty" in line.lower()]
    assert len(pop_lines) == 1
    assert "PMID:10000002" in pop_lines[0]
    assert "PMID:10000004" in pop_lines[0]
    assert "PMID:10000001" not in pop_lines[0]

    int_lines = [line for line in disclosures if "intervention role uncertainty" in line.lower()]
    assert len(int_lines) == 1
    assert "PMID:10000001" in int_lines[0]
    assert "PMID:10000002" in int_lines[0]
    assert "PMID:10000004" in int_lines[0]
    assert "PMID:10000003" not in int_lines[0]

    out_lines = [
        line
        for line in disclosures
        if "outcome relevance or specificity uncertainty" in line.lower()
    ]
    assert len(out_lines) == 1
    assert "PMID:10000001" in out_lines[0]
    assert "PMID:10000003" in out_lines[0]
    assert "PMID:10000004" in out_lines[0]
    assert "PMID:10000002" not in out_lines[0]

    stats_lines = [
        line for line in disclosures if "missing outcome/statistical details" in line.lower()
    ]
    assert len(stats_lines) == 1
    assert "do not determine ineligibility" in stats_lines[0]
    assert "PMID:10000001" not in stats_lines[0]
    assert "PMID:10000002 (p_value)" in stats_lines[0]
    assert "PMID:10000004 (event_counts, confidence_interval, p_value)" in stats_lines[0]

    # 5. Report with zero needs-review records emits no needs_review disclosures
    assert _build_needs_review_disclosures([], registry) == []

    # 6. End-to-end orchestrator preserves unrelated limitations alongside accurate wording
    class _FixedRetrieval:
        def retrieve(self, request: ResearchRequest) -> RetrievalResult:
            del request
            return RetrievalResult(
                records=[r_no_missing, r_stats_only],
                completeness=RetrievalCompleteness.COMPLETE,
                source_statuses={SourceType.PUBMED: SourceRetrievalStatus.SUCCEEDED},
            )

    class _FixedEligibility:
        def extract_facts(
            self,
            record: SourceRecord,
            request: ResearchRequest,
        ) -> ExtractedStudyFacts:
            del request
            return {
                "PMID:10000001": f_no_missing,
                "PMID:10000002": f_stats_only,
            }[record.source_id]

        def evaluate(
            self,
            record: SourceRecord,
            facts: ExtractedStudyFacts,
            request: ResearchRequest,
        ) -> EligibilityDecision:
            del facts, request
            return {
                "PMID:10000001": d_no_missing,
                "PMID:10000002": d_stats_only,
            }[record.source_id]

    report = ResearchOrchestrator(
        retrieval_agent=_FixedRetrieval(),
        eligibility_agent=_FixedEligibility(),
    ).run(_metformin_request(sources=[SourceType.PUBMED]))

    report_disclosures = "\n".join(report.limitations_and_disclosures)
    assert (
        "Zero retrieved studies met all deterministic eligibility criteria."
        in report.limitations_and_disclosures
    )
    assert (
        "Zero evidence claims were generated (0 qualifying studies); Critic validation "
        "checked 0 claims and does not represent substantive evidence validation."
    ) in report.limitations_and_disclosures
    assert "missing required" not in report_disclosures.lower()
    assert "PMID:10000001" in report_disclosures
    assert "PMID:10000002" in report_disclosures
