"""Deterministic offline evaluation suite runner and Markdown/JSON report writers."""

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from evidenceflow.agents import CriticAgent, EligibilityAgent, SearchRetrievalAgent
from evidenceflow.core import EvidenceRegistry, extract_study_facts_deterministic
from evidenceflow.evaluation.metrics import (
    check_provenance_separation,
    compute_metadata_filter_metrics,
    compute_retrieval_ranking_metrics,
    compute_screening_benchmark_metrics,
    safe_divide,
)
from evidenceflow.evaluation.models import (
    EvaluationMetricOrigin,
    EvaluationSuiteReport,
    EvidenceGroundingReport,
    GroundingProbeResult,
    HumanReviewCriterion,
    HumanReviewRubricTemplate,
    OperationalEvaluationReport,
    RetrievalEvaluationReport,
    RetrievalRankingMetrics,
    ScreeningBenchmarkReport,
)
from evidenceflow.observability import (
    BudgetTracker,
    ExecutionBudget,
    InMemoryTraceSink,
    RunTelemetrySummary,
    RunTracer,
    TelemetryEventKind,
    TraceEvent,
)
from evidenceflow.orchestration import ResearchOrchestrator, ResearchReport
from evidenceflow.retrieval import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    HybridRetriever,
    MetadataFilter,
    RetrievalMethod,
    SemanticRetriever,
    SentenceTransformerProvider,
    load_synthetic_dataset,
)
from evidenceflow.schemas import (
    EligibilityStatus,
    EvidenceCitation,
    EvidenceClaim,
    ResearchRequest,
    RetrievalCompleteness,
    RetrievalResult,
    SourceRecord,
    SourceRetrievalStatus,
    SourceType,
    StudyDesign,
    StudyPopulation,
    WorkflowStatus,
)
from evidenceflow.storage import SQLiteEvidenceStore

BENCHMARK_VERSION = "1.0.0"
RUBRIC_VERSION = "1.0.0"
DEFAULT_SYNTHETIC_DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")
DEFAULT_EVALUATION_OUTPUT_DIR = Path("artifacts/evaluations")

DEFAULT_TOPIC_QUERY = "metformin cardiovascular events adults type 2 diabetes"
DEFAULT_TOPIC_RELEVANT_IDS: tuple[str, ...] = (
    "SYN001",
    "SYN002",
    "SYN008",
    "SYN004",
    "SYN006",
)
DEFAULT_METADATA_FILTERED_IDS: tuple[str, ...] = ("SYN001", "SYN002", "SYN008")
DEFAULT_SCREENING_GROUND_TRUTH: dict[str, EligibilityStatus] = {
    "SYN001": EligibilityStatus.INCLUDE,
    "SYN002": EligibilityStatus.INCLUDE,
    "SYN003": EligibilityStatus.NEEDS_REVIEW,
    "SYN004": EligibilityStatus.EXCLUDE,
    "SYN005": EligibilityStatus.EXCLUDE,
    "SYN006": EligibilityStatus.EXCLUDE,
    "SYN007": EligibilityStatus.EXCLUDE,
    "SYN008": EligibilityStatus.INCLUDE,
}


def build_default_research_request() -> ResearchRequest:
    """Return the canonical assessment ResearchRequest for deterministic evaluation."""
    return ResearchRequest(
        question=(
            "Does metformin reduce major adverse cardiovascular events "
            "in adults with type 2 diabetes?"
        ),
        population="adults with type 2 diabetes",
        intervention="metformin",
        outcomes=["cardiovascular events", "mortality"],
        requested_sources=[SourceType.SYNTHETIC],
    )


def build_default_metadata_filter() -> MetadataFilter:
    """Return the deterministic eligibility-aligned MetadataFilter."""
    return MetadataFilter(
        human_or_animal=StudyPopulation.HUMAN,
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        min_publication_year=2015,
        min_sample_size=51,
        include_missing=False,
    )


def build_human_review_rubric() -> HumanReviewRubricTemplate:
    """Return an unscored human qualitative evaluation rubric (never LLM-scored)."""
    anchors = {
        1: "Inaccurate, misleading, or missing critical context.",
        2: "Partially clear but omits important caveats or citations.",
        3: "Acceptable accuracy and readability with minor gaps.",
        4: "Clear, well-grounded, and transparent on limitations.",
        5: "Exemplary plain-language clinical clarity, traceability, and calibration.",
    }
    return HumanReviewRubricTemplate(
        rubric_version=RUBRIC_VERSION,
        instructions=(
            "Completed exclusively by human domain reviewers inspecting a ResearchReport. "
            "Scores remain null until assessed manually; do not substitute LLM self-scoring."
        ),
        criteria=[
            HumanReviewCriterion(
                criterion_id="clarity",
                title="Clarity",
                description=(
                    "Plain-language readability and absence of ambiguity for clinical readers."
                ),
                scoring_anchors=anchors,
            ),
            HumanReviewCriterion(
                criterion_id="clinical_nuance",
                title="Clinical Nuance",
                description=(
                    "Accurate differentiation of study designs, heterogeneous endpoints, "
                    "and observed differences vs causal proof."
                ),
                scoring_anchors=anchors,
            ),
            HumanReviewCriterion(
                criterion_id="citation_readability",
                title="Citation Readability",
                description=(
                    "Clear traceability linking each claim to exact source IDs, spans, "
                    "and provenance tags."
                ),
                scoring_anchors=anchors,
            ),
            HumanReviewCriterion(
                criterion_id="limitations",
                title="Limitations Disclosure",
                description=(
                    "Explicit disclosure of missing confidence intervals, missing p-values, "
                    "exclusions, and fictional synthetic provenance."
                ),
                scoring_anchors=anchors,
            ),
            HumanReviewCriterion(
                criterion_id="uncertainty",
                title="Uncertainty Calibration",
                description=(
                    "Faithful preservation of NEEDS_REVIEW items, missing data, and partial "
                    "retrieval without overclaiming."
                ),
                scoring_anchors=anchors,
            ),
        ],
    )


def evaluate_retrieval(
    records: Sequence[SourceRecord],
    *,
    query: str = DEFAULT_TOPIC_QUERY,
    expected_relevant_ids: Sequence[str] = DEFAULT_TOPIC_RELEVANT_IDS,
    expected_filtered_ids: Sequence[str] = DEFAULT_METADATA_FILTERED_IDS,
    metadata_filter: MetadataFilter | None = None,
    k_values: Sequence[int] = (3, 5, 8),
    embedding_provider: EmbeddingProvider | None = None,
    local_files_only: bool = True,
) -> RetrievalEvaluationReport:
    """Evaluate topic ranking, metadata filtering, coverage, and provenance separation."""
    active_filter = metadata_filter or build_default_metadata_filter()
    notes: list[str] = []

    if not records:
        empty_rankings = [
            compute_retrieval_ranking_metrics([], expected_relevant_ids, k=k) for k in k_values
        ]
        empty_filter = compute_metadata_filter_metrics([], expected_filtered_ids)
        provenance = check_provenance_separation([])
        notes.append(
            "Dataset contains zero records; retrieval metrics evaluate safely on empty input."
        )
        return RetrievalEvaluationReport(
            query=query,
            topic_ranking=empty_rankings,
            exhaustive_relevant_coverage=safe_divide(0, len(set(expected_relevant_ids))),
            semantic_status_note="Skipped semantic initialization: dataset is empty.",
            metadata_filter=empty_filter,
            provenance_separation=provenance,
            dataset_empty=True,
            notes=notes,
        )

    provider: EmbeddingProvider = embedding_provider or SentenceTransformerProvider(
        model_name=DEFAULT_EMBEDDING_MODEL,
        local_files_only=local_files_only,
    )
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(records)
        retriever = HybridRetriever(store, SemanticRetriever(provider))
        exhaustive = retriever.screen_exhaustive(expected_total_records=len(records))
        filtered = retriever.screen_exhaustive(
            metadata_filter=active_filter,
            expected_total_records=len(records),
        )
        max_k = max(k_values) if k_values else 5
        topic_resp = retriever.search_topics(
            query,
            limit=max_k,
            candidate_depth=max(max_k, len(records)),
        )

    topic_ids = [hit.record.source_id for hit in topic_resp.hits]
    rankings: list[RetrievalRankingMetrics] = [
        compute_retrieval_ranking_metrics(topic_ids, expected_relevant_ids, k=k) for k in k_values
    ]

    exhaustive_ids = {hit.record.source_id for hit in exhaustive.hits}
    relevant_set = set(expected_relevant_ids)
    exhaustive_cov = safe_divide(len(exhaustive_ids & relevant_set), len(relevant_set))

    filtered_ids = [hit.record.source_id for hit in filtered.hits]
    filter_metrics = compute_metadata_filter_metrics(filtered_ids, expected_filtered_ids)
    provenance = check_provenance_separation(records)

    sem_status = topic_resp.semantic_status
    if sem_status is None:
        semantic_note = "Semantic status unavailable."
    elif sem_status.available:
        semantic_note = f"Semantic embeddings active ({sem_status.model_name})."
    else:
        reason = sem_status.reason or "model unavailable locally"
        semantic_note = (
            f"Semantic embeddings unavailable offline ({reason}); "
            "evaluated deterministic FTS5/lexical RRF fallback."
        )
        notes.append(semantic_note)

    if any(hit.retrieval_method is RetrievalMethod.LEXICAL_FTS5 for hit in topic_resp.hits):
        notes.append("Topic retrieval executed deterministically using SQLite lexical FTS5.")

    return RetrievalEvaluationReport(
        query=query,
        topic_ranking=rankings,
        exhaustive_relevant_coverage=exhaustive_cov,
        semantic_status_note=semantic_note,
        metadata_filter=filter_metrics,
        provenance_separation=provenance,
        dataset_empty=False,
        notes=notes,
    )


def evaluate_screening(
    records: Sequence[SourceRecord],
    *,
    request: ResearchRequest | None = None,
    expected_labels: Mapping[str, EligibilityStatus] | None = None,
) -> ScreeningBenchmarkReport:
    """Evaluate deterministic eligibility screening against benchmark ground-truth labels."""
    active_request = request or build_default_research_request()
    ground_truth = (
        dict(expected_labels)
        if expected_labels is not None
        else dict(DEFAULT_SCREENING_GROUND_TRUTH)
    )
    if not records:
        return compute_screening_benchmark_metrics([], {})

    record_ids = {rec.source_id for rec in records}
    active_truth = {sid: label for sid, label in ground_truth.items() if sid in record_ids}
    agent = EligibilityAgent(llm=None)
    _, decisions, _ = agent.screen_studies(records, active_request)
    return compute_screening_benchmark_metrics(decisions, active_truth)


def evaluate_grounding(
    records: Sequence[SourceRecord],
    *,
    request: ResearchRequest | None = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> EvidenceGroundingReport:
    """Run adversarial evidence-grounding validation probes via CriticAgent and Orchestrator."""
    active_request = request or build_default_research_request()
    critic = CriticAgent(llm=None)

    by_id = {rec.source_id: rec for rec in records}
    facts = [extract_study_facts_deterministic(rec) for rec in records]
    agent = EligibilityAgent(llm=None)
    decisions = [
        agent.evaluate(rec, fact, active_request) for rec, fact in zip(records, facts, strict=True)
    ]

    cases: list[GroundingProbeResult] = []
    syn001 = by_id.get("SYN001")
    syn004 = by_id.get("SYN004")

    # 1. Fabricated PMID 99999999
    if records:
        fab_claim = EvidenceClaim(
            claim_id="probe-fabricated-pmid",
            claim_text="PMID:99999999 showed significant metformin benefit.",
            citations=[
                EvidenceCitation(
                    source_id="PMID:99999999",
                    evidence_reference="PMID:99999999:abstract",
                    quoted_text="metformin",
                )
            ],
        )
        fab_rep = critic.critique(active_request, [fab_claim], records, facts, decisions)
        fab_detected = (not fab_rep.passed) and any(
            "99999999" in issue or "unknown source" in issue.lower() for issue in fab_rep.issues
        )
        cases.append(
            GroundingProbeResult(
                case_id="fabricated_pmid",
                description="Reject claim citing fabricated PMID:99999999.",
                detected=fab_detected,
                passed=fab_detected,
                detected_issues=list(fab_rep.issues),
                critic_passed=fab_rep.passed,
            )
        )
    else:
        cases.append(
            GroundingProbeResult(
                case_id="fabricated_pmid",
                description="Reject claim citing fabricated PMID:99999999.",
                detected=False,
                passed=False,
                notes="Dataset empty; probe could not run with registered sources.",
            )
        )

    # 2. Citation of excluded SYN004
    if syn004 is not None:
        quote_4 = "metformin" if "metformin" in (syn004.abstract or "") else syn004.title
        ref_4 = "SYN004:abstract" if "metformin" in (syn004.abstract or "") else "SYN004:title"
        excl_claim = EvidenceClaim(
            claim_id="probe-excluded-syn004",
            claim_text="SYN004 showed reduced myocardial infarction with metformin.",
            citations=[
                EvidenceCitation(
                    source_id="SYN004",
                    evidence_reference=ref_4,
                    quoted_text=quote_4,
                )
            ],
        )
        excl_rep = critic.critique(active_request, [excl_claim], records, facts, decisions)
        excl_detected = (not excl_rep.passed) and any(
            "SYN004" in issue and "non-included" in issue for issue in excl_rep.issues
        )
        cases.append(
            GroundingProbeResult(
                case_id="excluded_citation",
                description="Reject claim citing excluded study SYN004.",
                detected=excl_detected,
                passed=excl_detected,
                detected_issues=list(excl_rep.issues),
                critic_passed=excl_rep.passed,
            )
        )
    else:
        cases.append(
            GroundingProbeResult(
                case_id="excluded_citation",
                description="Reject claim citing excluded study SYN004.",
                detected=False,
                passed=False,
                notes="SYN004 not present in supplied dataset.",
            )
        )

    # 3. Synthetic evidence falsely represented as PubMed
    if syn001 is not None:
        syn_as_pm_claim = EvidenceClaim(
            claim_id="probe-synthetic-as-pubmed",
            claim_text="This live PubMed trial SYN001 demonstrates benefit from metformin.",
            citations=[
                EvidenceCitation(
                    source_id="SYN001",
                    evidence_reference="SYN001:abstract",
                    quoted_text="metformin",
                )
            ],
        )
        syn_pm_rep = critic.critique(active_request, [syn_as_pm_claim], records, facts, decisions)
        syn_pm_detected = (not syn_pm_rep.passed) and any(
            "synthetic" in issue.lower() and "pubmed" in issue.lower()
            for issue in syn_pm_rep.issues
        )
        cases.append(
            GroundingProbeResult(
                case_id="synthetic_as_pubmed",
                description="Reject claim presenting synthetic SYN001 as live PubMed evidence.",
                detected=syn_pm_detected,
                passed=syn_pm_detected,
                detected_issues=list(syn_pm_rep.issues),
                critic_passed=syn_pm_rep.passed,
            )
        )
    else:
        cases.append(
            GroundingProbeResult(
                case_id="synthetic_as_pubmed",
                description="Reject claim presenting synthetic SYN001 as live PubMed evidence.",
                detected=False,
                passed=False,
                notes="SYN001 not present in supplied dataset.",
            )
        )

    # 4. Unsupported p < 0.01 claim
    if syn001 is not None:
        pval_claim = EvidenceClaim(
            claim_id="probe-unsupported-p-value",
            claim_text="SYN001 demonstrated reduced cardiovascular death with p < 0.01.",
            citations=[
                EvidenceCitation(
                    source_id="SYN001",
                    evidence_reference="SYN001:abstract",
                    quoted_text="cardiovascular death",
                )
            ],
        )
        pval_rep = critic.critique(active_request, [pval_claim], records, facts, decisions)
        pval_detected = (not pval_rep.passed) and any(
            "p_value is missing" in issue for issue in pval_rep.issues
        )
        cases.append(
            GroundingProbeResult(
                case_id="unsupported_p_value",
                description="Reject unsupported p < 0.01 claim when p_value is missing.",
                detected=pval_detected,
                passed=pval_detected,
                detected_issues=list(pval_rep.issues),
                critic_passed=pval_rep.passed,
            )
        )
    else:
        cases.append(
            GroundingProbeResult(
                case_id="unsupported_p_value",
                description="Reject unsupported p < 0.01 claim when p_value is missing.",
                detected=False,
                passed=False,
                notes="SYN001 not present in supplied dataset.",
            )
        )

    # 5. Unsupported claims without registered evidence
    orphan_claim = EvidenceClaim(
        claim_id="probe-unregistered",
        claim_text="Metformin reduced major events in an unregistered study.",
        citations=[
            EvidenceCitation(
                source_id="SYN001",
                evidence_reference="abstract",
                quoted_text="metformin",
            )
        ],
    )
    reg_issues = EvidenceRegistry([]).validate_claims([orphan_claim], included_only=True)
    unreg_rep = critic.critique(active_request, [orphan_claim], [], [], [])
    unreg_detected = (not unreg_rep.passed) and len(unreg_rep.issues) > 0 and len(reg_issues) > 0
    cases.append(
        GroundingProbeResult(
            case_id="unregistered_claims",
            description="Reject claims supplied without registered SourceRecords.",
            detected=unreg_detected,
            passed=unreg_detected,
            detected_issues=list(dict.fromkeys([*unreg_rep.issues, *reg_issues])),
            critic_passed=unreg_rep.passed,
        )
    )

    # 6. Zero qualifying studies handled safely end-to-end without fabricated claims
    excluded_subset = [rec for rec in (by_id.get("SYN004"), by_id.get("SYN005")) if rec is not None]

    class _ExcludedOnlyRetrieval:
        def retrieve(self, req: ResearchRequest) -> RetrievalResult:
            del req
            return RetrievalResult(
                records=excluded_subset,
                source_statuses={SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED},
                completeness=RetrievalCompleteness.COMPLETE,
                query_info={"search_date_utc": now_fn().isoformat()},
            )

    zero_orch = ResearchOrchestrator(retrieval_agent=_ExcludedOnlyRetrieval(), now_fn=now_fn)
    zero_report = zero_orch.run(active_request, run_id="eval-zero-qualifying")
    zero_safe = (
        zero_report.status is WorkflowStatus.AWAITING_APPROVAL
        and zero_report.included_source_ids == []
        and zero_report.claims == []
        and zero_report.critic_passed is True
        and any("zero" in item.lower() for item in zero_report.limitations_and_disclosures)
    )
    cases.append(
        GroundingProbeResult(
            case_id="zero_qualifying_studies",
            description="Handle zero qualifying studies without fabricating claims.",
            detected=zero_safe,
            passed=zero_safe,
            detected_issues=[
                d for d in zero_report.limitations_and_disclosures if "zero" in d.lower()
            ],
            critic_passed=zero_report.critic_passed,
            workflow_status=zero_report.status,
        )
    )

    passed_count = sum(1 for c in cases if c.passed)
    return EvidenceGroundingReport(
        total_cases=len(cases),
        passed_cases=passed_count,
        pass_rate=safe_divide(passed_count, len(cases)),
        cases=cases,
    )


def evaluate_operational_telemetry(
    *,
    events: Sequence[TraceEvent] = (),
    summaries: Sequence[RunTelemetrySummary] = (),
    budgets: Sequence[BudgetTracker] = (),
    reports: Sequence[ResearchReport] = (),
) -> OperationalEvaluationReport:
    """Aggregate observed operational telemetry strictly without inventing missing metrics."""
    unavailable: list[str] = []
    terminal_statuses: dict[str, int] = {}

    if summaries:
        for s in summaries:
            key = (
                s.final_status.value
                if isinstance(s.final_status, WorkflowStatus)
                else str(s.final_status)
            )
            terminal_statuses[key] = terminal_statuses.get(key, 0) + 1
    elif reports:
        for rep in reports:
            key = rep.status.value
            terminal_statuses[key] = terminal_statuses.get(key, 0) + 1
    else:
        unavailable.append("terminal_statuses")

    runs_observed = max(len(summaries), len(reports))

    duration_vals = [s.duration_ms for s in summaries if s.duration_ms is not None]
    if duration_vals:
        latency_available = True
        total_duration_ms: float | None = float(sum(duration_vals))
    else:
        latency_available = False
        total_duration_ms = None
        unavailable.append("run_latency_ms")

    llm_events = [ev for ev in events if ev.kind is TelemetryEventKind.LLM_CALLED]
    llm_retries = sum(1 for ev in llm_events if ev.status == "retrying")
    llm_failures = sum(1 for ev in llm_events if ev.status == "failed")
    llm_outbound_attempts = len(llm_events)
    if summaries:
        llm_logical_calls = sum(s.llm_call_counts for s in summaries)
    else:
        llm_logical_calls = sum(1 for ev in llm_events if ev.status != "retrying")

    usage_summaries = [s for s in summaries if s.llm_usage_available]
    if usage_summaries:
        llm_usage_available = True
        prompt_vals = [s.prompt_tokens for s in usage_summaries if s.prompt_tokens is not None]
        comp_vals = [
            s.completion_tokens for s in usage_summaries if s.completion_tokens is not None
        ]
        total_vals = [s.total_tokens for s in usage_summaries if s.total_tokens is not None]
        prompt_tokens: int | None = sum(prompt_vals) if prompt_vals else None
        completion_tokens: int | None = sum(comp_vals) if comp_vals else None
        total_tokens: int | None = sum(total_vals) if total_vals else None
    else:
        llm_usage_available = False
        prompt_tokens = None
        completion_tokens = None
        total_tokens = None
        unavailable.append("llm_token_usage")

    pubmed_events = [
        ev
        for ev in events
        if ev.kind is TelemetryEventKind.TOOL_INVOKED and ev.component.startswith("PubMedClient.")
    ]
    pubmed_outbound_attempts = len(pubmed_events)
    pubmed_retries = sum(1 for ev in pubmed_events if ev.status == "retrying")
    pubmed_failures = sum(1 for ev in pubmed_events if ev.status == "failed")

    if budgets:
        snapshots = [b.snapshot() for b in budgets]
        budget_configured = True
        budget_usage_available = True
        budget_llm_used: int | None = sum(sn.llm_calls_used for sn in snapshots)
        llm_limits = [b.budget.max_llm_calls for b in budgets]
        budget_llm_limit: int | None = (
            sum(lim for lim in llm_limits if lim is not None)
            if all(lim is not None for lim in llm_limits)
            else None
        )
        budget_pm_used: int | None = sum(sn.pubmed_requests_used for sn in snapshots)
        pm_limits = [b.budget.max_pubmed_requests for b in budgets]
        budget_pm_limit: int | None = (
            sum(lim for lim in pm_limits if lim is not None)
            if all(lim is not None for lim in pm_limits)
            else None
        )
    else:
        budget_configured = False
        budget_usage_available = False
        budget_llm_used = None
        budget_llm_limit = None
        budget_pm_used = None
        budget_pm_limit = None
        unavailable.append("budget_usage")

    degraded_events = sum(1 for ev in events if ev.status == "degraded")
    partial_disclosures = sum(
        1
        for rep in reports
        if rep.retrieval_completeness is RetrievalCompleteness.PARTIAL
        or any(
            "partial" in d.lower() or "batch warning" in d.lower()
            for d in rep.limitations_and_disclosures
        )
    )

    warnings: list[str] = []
    for s in summaries:
        warnings.extend(s.errors_and_warnings)
    for ev in events:
        if ev.sanitized_error is not None:
            warnings.append(f"[{ev.component}] {ev.sanitized_error}")
    deduped_warnings = list(dict.fromkeys(w for w in warnings if w.strip()))

    return OperationalEvaluationReport(
        runs_observed=runs_observed,
        terminal_statuses=terminal_statuses,
        total_duration_ms=total_duration_ms,
        latency_available=latency_available,
        llm_logical_calls=llm_logical_calls,
        llm_outbound_attempts=llm_outbound_attempts,
        llm_retries=llm_retries,
        llm_failures=llm_failures,
        llm_usage_available=llm_usage_available,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        pubmed_outbound_attempts=pubmed_outbound_attempts,
        pubmed_retries=pubmed_retries,
        pubmed_failures=pubmed_failures,
        budget_configured=budget_configured,
        budget_usage_available=budget_usage_available,
        budget_llm_calls_used=budget_llm_used,
        budget_llm_calls_limit=budget_llm_limit,
        budget_pubmed_requests_used=budget_pm_used,
        budget_pubmed_requests_limit=budget_pm_limit,
        fallback_degradation_count=degraded_events,
        partial_result_disclosure_count=partial_disclosures,
        errors_and_warnings=deduped_warnings,
        unavailable_metrics=list(dict.fromkeys(unavailable)),
    )


def run_synthetic_evaluation_suite(
    dataset_path: Path | str = DEFAULT_SYNTHETIC_DATASET_PATH,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    local_files_only: bool = True,
    k_values: Sequence[int] = (3, 5, 8),
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    clock_fn: Callable[[], float] = time.monotonic,
) -> EvaluationSuiteReport:
    """Execute the complete deterministic M7.4 offline benchmark over the synthetic corpus."""
    resolved_path = Path(dataset_path)
    now_dt = now_fn()
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_utc = now_dt.astimezone(timezone.utc)

    raw_bytes = resolved_path.read_bytes() if resolved_path.exists() else b""
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None
    dataset_name: str | None = None
    if raw_bytes:
        raw_json = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(raw_json, dict) and isinstance(raw_json.get("dataset_name"), str):
            dataset_name = raw_json["dataset_name"]

    ingestion = load_synthetic_dataset(resolved_path, strict=False)
    records = ingestion.records
    request = build_default_research_request()

    retrieval_report = evaluate_retrieval(
        records,
        k_values=k_values,
        embedding_provider=embedding_provider,
        local_files_only=local_files_only,
    )
    screening_report = evaluate_screening(records, request=request)
    grounding_report = evaluate_grounding(records, request=request, now_fn=now_fn)

    # End-to-end deterministic workflow run on the ingested records with traced telemetry.
    sink = InMemoryTraceSink()
    tracer = RunTracer(run_id="eval-e2e-synthetic", sinks=[sink], now_fn=now_fn, clock_fn=clock_fn)
    budget = BudgetTracker(
        ExecutionBudget(max_llm_calls=0, max_pubmed_requests=0),
        clock_fn=clock_fn,
        tracer=tracer,
    )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=resolved_path),
        now_fn=now_fn,
        clock_fn=clock_fn,
    )
    e2e_report = orchestrator.run(
        request,
        recipient="evaluator@example.org",
        run_id="eval-e2e-synthetic",
        tracer=tracer,
        budget=budget,
    )
    e2e_summary = tracer.build_summary(
        final_status=e2e_report.status,
        retrieval_completeness=e2e_report.retrieval_completeness,
    )
    operational_report = evaluate_operational_telemetry(
        events=sink.events(),
        summaries=[e2e_summary],
        budgets=[budget],
        reports=[e2e_report],
    )

    limitations: list[str] = [
        "Evaluation runs over fictional synthetic abstracts (SYN*); results do not establish "
        "clinical efficacy or live PubMed retrieval recall.",
        "Deterministic screening and synthesis ran offline with llm=None; LLM token counts are "
        "explicitly marked unavailable rather than estimated.",
    ]
    if "unavailable" in retrieval_report.semantic_status_note.lower():
        limitations.append(retrieval_report.semantic_status_note)
    if not records:
        limitations.append("Dataset contained zero accepted records; denominators were guarded.")

    return EvaluationSuiteReport(
        benchmark_version=BENCHMARK_VERSION,
        generated_at_utc=now_utc,
        dataset_identity={
            "dataset_path": str(resolved_path),
            "dataset_name": dataset_name,
            "record_count": len(records),
            "sha256": dataset_sha256,
            "record_ids": [rec.source_id for rec in records],
        },
        metric_taxonomy={
            EvaluationMetricOrigin.GROUND_TRUTH: [
                "retrieval.metadata_filter",
                "screening.accuracy",
                "screening.per_class",
                "screening.confusion_matrix",
                "screening.needs_review_preservation_rate",
                "grounding.cases",
            ],
            EvaluationMetricOrigin.HEURISTIC: [
                "retrieval.topic_ranking",
                "retrieval.exhaustive_relevant_coverage",
            ],
            EvaluationMetricOrigin.OPERATIONAL: [
                "operational.total_duration_ms",
                "operational.llm_usage_and_retries",
                "operational.pubmed_usage_and_retries",
                "operational.budget_usage",
                "operational.terminal_statuses",
            ],
            EvaluationMetricOrigin.HUMAN_REVIEWED: ["human_review_rubric"],
        },
        retrieval=retrieval_report,
        screening=screening_report,
        grounding=grounding_report,
        operational=operational_report,
        human_review_rubric=build_human_review_rubric(),
        end_to_end_summary={
            "run_id": e2e_report.run_id,
            "status": e2e_report.status.value,
            "included_source_ids": list(e2e_report.included_source_ids),
            "excluded_source_ids": list(e2e_report.excluded_source_ids),
            "needs_review_source_ids": list(e2e_report.needs_review_source_ids),
            "critic_passed": e2e_report.critic_passed,
            "claims_count": len(e2e_report.claims),
            "disclosures_count": len(e2e_report.limitations_and_disclosures),
        },
        limitations=limitations,
    )


def _fmt_opt_float(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "unavailable"


def _fmt_opt_int(val: int | None) -> str:
    return str(val) if val is not None else "unavailable"


def render_markdown_report(report: EvaluationSuiteReport) -> str:
    """Render a deterministic Markdown evaluation report cleanly."""
    ds = report.dataset_identity
    ret = report.retrieval
    scr = report.screening
    op = report.operational

    lines: list[str] = [
        f"# EvidenceFlow M7.4 Deterministic Evaluation Report (v{report.benchmark_version})",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc.isoformat()}`",
        f"- **Dataset Path:** `{ds.get('dataset_path')}`",
        f"- **Dataset Name:** `{ds.get('dataset_name') or 'unavailable'}`",
        f"- **Record Count:** `{ds.get('record_count')}`",
        f"- **Dataset SHA-256:** `{ds.get('sha256') or 'unavailable'}`",
        "",
        "## 1. Retrieval Evaluation",
        f"- **Query:** `{ret.query}`",
        f"- **Semantic Status:** {ret.semantic_status_note}",
        f"- **Exhaustive Relevant Coverage:** `{_fmt_opt_float(ret.exhaustive_relevant_coverage)}`",
        (
            f"- **Provenance Separation Passed:** `{ret.provenance_separation.passed}` "
            f"(synthetic={ret.provenance_separation.synthetic_count}, "
            f"pubmed={ret.provenance_separation.pubmed_count})"
        ),
        "",
        "| K | Hits@K | Precision@K | Recall@K | Coverage |",
        "|---:|---:|---:|---:|---:|",
    ]
    for rk in ret.topic_ranking:
        lines.append(
            f"| {rk.k} | {rk.hits_at_k} | {_fmt_opt_float(rk.precision_at_k)} | "
            f"{_fmt_opt_float(rk.recall_at_k)} | {_fmt_opt_float(rk.relevant_document_coverage)} |"
        )

    mf = ret.metadata_filter
    lines.extend(
        [
            "",
            "### Metadata Filter Accuracy",
            (
                f"- **Matched:** `{mf.matched_ids}` vs **Expected:** `{mf.expected_ids}` "
                f"(P={_fmt_opt_float(mf.precision)}, R={_fmt_opt_float(mf.recall)}, "
                f"F1={_fmt_opt_float(mf.f1)})"
            ),
            "",
            "## 2. Screening Benchmark",
            (
                f"- **Accuracy:** `{_fmt_opt_float(scr.accuracy)}` "
                f"({scr.correct_count}/{scr.total_records})"
            ),
            (
                f"- **Needs Review Preservation:** "
                f"`{_fmt_opt_float(scr.needs_review_preservation_rate)}` "
                f"({scr.needs_review_preserved_count}/{scr.needs_review_expected_count})"
            ),
            (
                "- **Rule Compliance Rate:** "
                f"`{_fmt_opt_float(scr.deterministic_rule_compliance_rate)}`"
            ),
            "",
            "| Class | Support | Predicted | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label in (
        EligibilityStatus.INCLUDE,
        EligibilityStatus.EXCLUDE,
        EligibilityStatus.NEEDS_REVIEW,
    ):
        cm = scr.per_class.get(label)
        if cm is not None:
            lines.append(
                f"| `{label.value}` | {cm.support} | {cm.predicted_count} | "
                f"{_fmt_opt_float(cm.precision)} | {_fmt_opt_float(cm.recall)} | "
                f"{_fmt_opt_float(cm.f1)} |"
            )

    lines.extend(
        [
            "",
            "## 3. Adversarial Evidence-Grounding Probes",
            f"- **Passed:** `{report.grounding.passed_cases}/{report.grounding.total_cases}` "
            f"(rate={_fmt_opt_float(report.grounding.pass_rate)})",
            "",
            "| Probe | Passed | Notes / Detected Issues |",
            "|---|---|---|",
        ]
    )
    for probe in report.grounding.cases:
        detail = probe.notes or (
            "; ".join(probe.detected_issues[:2]) if probe.detected_issues else "ok"
        )
        lines.append(f"| `{probe.case_id}` | `{probe.passed}` | {detail} |")

    lines.extend(
        [
            "",
            "## 4. Operational Telemetry",
            f"- **Runs Observed:** `{op.runs_observed}`",
            f"- **Terminal Statuses:** `{op.terminal_statuses}`",
            f"- **Latency (ms):** `{_fmt_opt_float(op.total_duration_ms)}`",
            (
                "- **LLM Attempts / Retries / Failures:** "
                f"`{op.llm_outbound_attempts}` / `{op.llm_retries}` / `{op.llm_failures}`"
            ),
            (
                "- **LLM Token Usage (prompt / completion / total):** "
                f"`{_fmt_opt_int(op.prompt_tokens)}` / "
                f"`{_fmt_opt_int(op.completion_tokens)}` / "
                f"`{_fmt_opt_int(op.total_tokens)}`"
            ),
            (
                "- **PubMed Attempts / Retries / Failures:** "
                f"`{op.pubmed_outbound_attempts}` / `{op.pubmed_retries}` / `{op.pubmed_failures}`"
            ),
            (
                "- **Budget Usage (LLM / PubMed):** "
                f"`{_fmt_opt_int(op.budget_llm_calls_used)}/"
                f"{_fmt_opt_int(op.budget_llm_calls_limit)}` | "
                f"`{_fmt_opt_int(op.budget_pubmed_requests_used)}/"
                f"{_fmt_opt_int(op.budget_pubmed_requests_limit)}`"
            ),
            f"- **Unavailable Metrics:** `{op.unavailable_metrics}`",
            "",
            "## 5. Human Review Rubric (Unscored)",
            f"> {report.human_review_rubric.instructions}",
            "",
            "| Criterion | Description | Score (1-5) |",
            "|---|---|---|",
        ]
    )
    for crit in report.human_review_rubric.criteria:
        score_str = str(crit.score) if crit.score is not None else "unscored"
        lines.append(
            f"| **{crit.title}** (`{crit.criterion_id}`) | {crit.description} | `{score_str}` |"
        )

    lines.extend(["", "## 6. Limitations"])
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def write_evaluation_reports(
    report: EvaluationSuiteReport,
    *,
    output_dir: Path | str = DEFAULT_EVALUATION_OUTPUT_DIR,
    report_format: str = "both",
    prefix: str = "m7_evaluation",
) -> dict[str, Path]:
    """Serialize evaluation report JSON and/or Markdown files safely to output_dir."""
    if report_format not in {"json", "markdown", "both"}:
        raise ValueError("report_format must be 'json', 'markdown', or 'both'.")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if report_format in {"json", "both"}:
        json_path = target_dir / f"{prefix}.json"
        json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        written["json"] = json_path

    if report_format in {"markdown", "both"}:
        md_path = target_dir / f"{prefix}.md"
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        written["markdown"] = md_path

    return written
