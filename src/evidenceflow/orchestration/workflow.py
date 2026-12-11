"""Explicit deterministic state-machine orchestrator for EvidenceFlow."""

import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from evidenceflow.agents import (
    MAX_CRITIC_REVISIONS,
    CriticAgent,
    CriticAgentProtocol,
    EligibilityAgent,
    EligibilityAgentProtocol,
    SearchRetrievalAgent,
    SearchRetrievalAgentProtocol,
    SummarizerAgent,
    SummarizerAgentProtocol,
    SummaryResult,
)
from evidenceflow.core.eligibility import MANDATORY_MIN_PUBLICATION_YEAR
from evidenceflow.core.evidence_registry import EvidenceRegistry
from evidenceflow.core.retrieval import validate_retrieval_coverage
from evidenceflow.observability.budget import BudgetTracker, ExecutionBudget
from evidenceflow.observability.context import (
    execution_context,
    get_active_span_id,
    get_active_tracer,
    span_context,
)
from evidenceflow.observability.models import TelemetryEventKind
from evidenceflow.observability.sanitizer import format_sanitized_error, redact_secrets_text
from evidenceflow.observability.tracer import RunTracer
from evidenceflow.orchestration.email_renderer import render_draft_email
from evidenceflow.orchestration.models import (
    EvidenceTableRow,
    ResearchReport,
    StateTransition,
)
from evidenceflow.schemas import (
    CriticReport,
    EligibilityDecision,
    EligibilityRuleName,
    EmailPayload,
    EvidenceClaim,
    ExtractedStudyFacts,
    IncludedStudy,
    ResearchRequest,
    RetrievalCompleteness,
    RetrievalResult,
    RuleOutcome,
    SourceType,
    WorkflowStatus,
)

_REQUIRED_FACT_FIELDS: frozenset[str] = frozenset(
    {
        "study_design",
        "human_or_animal",
        "total_sample_size",
        "population",
        "intervention",
        "outcome",
    }
)
_OUTCOME_STAT_FIELDS: frozenset[str] = frozenset(
    {
        "event_counts",
        "follow_up",
        "confidence_interval",
        "p_value",
        "comparator",
    }
)
_CORE_RULE_TO_FIELD: tuple[tuple[EligibilityRuleName, str], ...] = (
    (EligibilityRuleName.HUMAN_POPULATION, "human_or_animal"),
    (EligibilityRuleName.RANDOMIZED_TRIAL, "study_design"),
    (EligibilityRuleName.PUBLICATION_YEAR, "publication_year"),
    (EligibilityRuleName.SAMPLE_SIZE, "total_sample_size"),
)


def _build_needs_review_disclosures(
    needs_review_ids: Sequence[str],
    registry: EvidenceRegistry,
) -> list[str]:
    """Summarize why records were held as needs_review using actual fields and rule outcomes."""
    if not needs_review_ids:
        return []

    missing_required_entries: list[str] = []
    unresolved_core_ids: list[str] = []
    uncertain_population_ids: list[str] = []
    uncertain_intervention_ids: list[str] = []
    uncertain_outcome_ids: list[str] = []
    missing_stats_entries: list[str] = []
    unclassified_ids: list[str] = []

    for sid in needs_review_ids:
        record = registry.get_source(sid)
        facts = registry.get_facts(sid)
        decision = registry.get_decision(sid)
        classified = False

        missing_req: list[str] = []
        if facts is not None:
            missing_req.extend(f for f in facts.missing_fields if f in _REQUIRED_FACT_FIELDS)
            if record is not None and record.publication_year is None:
                missing_req.append("publication_year")
        elif decision is not None:
            missing_req.extend(
                field
                for rule, field in _CORE_RULE_TO_FIELD
                if decision.rule_results.get(rule) is RuleOutcome.UNKNOWN
            )
        missing_req = list(dict.fromkeys(missing_req))
        if missing_req:
            missing_required_entries.append(f"{sid} ({', '.join(missing_req)})")
            classified = True

        if decision is not None:
            if any(
                decision.rule_results.get(rule) is RuleOutcome.UNKNOWN and field not in missing_req
                for rule, field in (
                    (EligibilityRuleName.HUMAN_POPULATION, "human_or_animal"),
                    (EligibilityRuleName.RANDOMIZED_TRIAL, "study_design"),
                )
            ):
                unresolved_core_ids.append(sid)
                classified = True
            if (
                decision.rule_results.get(EligibilityRuleName.POPULATION_RELEVANCE)
                is RuleOutcome.UNKNOWN
            ):
                uncertain_population_ids.append(sid)
                classified = True
            if (
                decision.rule_results.get(EligibilityRuleName.INTERVENTION_RELEVANCE)
                is RuleOutcome.UNKNOWN
            ):
                uncertain_intervention_ids.append(sid)
                classified = True
            if (
                decision.rule_results.get(EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE)
                is RuleOutcome.UNKNOWN
            ):
                uncertain_outcome_ids.append(sid)
                classified = True

        if facts is not None:
            missing_stats = [f for f in facts.missing_fields if f in _OUTCOME_STAT_FIELDS]
            if missing_stats:
                missing_stats_entries.append(f"{sid} ({', '.join(missing_stats)})")

        if not classified:
            unclassified_ids.append(sid)

    lines: list[str] = []
    if missing_required_entries:
        lines.append(
            "Records held as needs_review due to missing required eligibility data: "
            + "; ".join(missing_required_entries)
            + "."
        )
    if unresolved_core_ids:
        lines.append(
            "Records held as needs_review due to unresolved study-design or study-population "
            "classification: " + ", ".join(unresolved_core_ids) + "."
        )
    if uncertain_population_ids:
        lines.append(
            "Records held as needs_review due to population relevance uncertainty: "
            + ", ".join(uncertain_population_ids)
            + "."
        )
    if uncertain_intervention_ids:
        lines.append(
            "Records held as needs_review due to intervention role uncertainty: "
            + ", ".join(uncertain_intervention_ids)
            + "."
        )
    if uncertain_outcome_ids:
        lines.append(
            "Records held as needs_review due to outcome relevance or specificity uncertainty: "
            + ", ".join(uncertain_outcome_ids)
            + "."
        )
    if missing_stats_entries:
        lines.append(
            "Needs-review record(s) missing outcome/statistical details (missing p-values, "
            "confidence intervals, or event counts alone do not determine ineligibility): "
            + "; ".join(missing_stats_entries)
            + "."
        )
    if unclassified_ids:
        lines.append(
            "Records flagged as needs_review requiring human verification: "
            + ", ".join(unclassified_ids)
            + "."
        )
    return lines


class InvalidStateTransitionError(Exception):
    """Raised when an orchestrator attempts a disallowed workflow state transition."""


ALLOWED_STATE_TRANSITIONS: dict[WorkflowStatus, frozenset[WorkflowStatus]] = {
    WorkflowStatus.INITIALIZED: frozenset({WorkflowStatus.RETRIEVING, WorkflowStatus.FAILED}),
    WorkflowStatus.RETRIEVING: frozenset({WorkflowStatus.SCREENING, WorkflowStatus.FAILED}),
    WorkflowStatus.SCREENING: frozenset({WorkflowStatus.SUMMARIZING, WorkflowStatus.FAILED}),
    WorkflowStatus.SUMMARIZING: frozenset({WorkflowStatus.CRITIQUING, WorkflowStatus.FAILED}),
    WorkflowStatus.CRITIQUING: frozenset(
        {
            WorkflowStatus.SUMMARIZING,
            WorkflowStatus.AWAITING_APPROVAL,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.AWAITING_APPROVAL: frozenset(
        {
            WorkflowStatus.AWAITING_APPROVAL,
            WorkflowStatus.REJECTED,
            WorkflowStatus.DELIVERING,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.DELIVERING: frozenset(
        {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.COMPLETED: frozenset(),
    WorkflowStatus.REJECTED: frozenset(),
    WorkflowStatus.FAILED: frozenset(),
}


def validate_state_transition(
    from_status: WorkflowStatus,
    to_status: WorkflowStatus,
) -> None:
    """Enforce allowed explicit state-machine transitions."""
    allowed = ALLOWED_STATE_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStateTransitionError(
            f"Illegal workflow state transition: {from_status.value!r} -> {to_status.value!r}."
        )


@runtime_checkable
class _NarrativeSummarizerProtocol(Protocol):
    def summarize_with_narrative(
        self,
        request: ResearchRequest,
        included_studies: Sequence[IncludedStudy],
        critic_feedback: CriticReport | None = None,
    ) -> SummaryResult: ...


class WorkflowStateMachine:
    """Mutable state tracker enforcing ALLOWED_STATE_TRANSITIONS and recording history."""

    def __init__(
        self,
        *,
        initial_status: WorkflowStatus = WorkflowStatus.INITIALIZED,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        tracer: RunTracer | None = None,
    ) -> None:
        self.status: WorkflowStatus = initial_status
        self.history: list[StateTransition] = []
        self._now_fn = now_fn
        self._tracer = tracer

    def transition(self, to_status: WorkflowStatus, *, reason: str) -> StateTransition:
        """Validate and apply a transition to to_status, recording an auditable entry."""
        validate_state_transition(self.status, to_status)
        safe_reason = redact_secrets_text(reason).strip() or f"Transition to {to_status.value}"
        timestamp = self._now_fn()
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        entry = StateTransition(
            from_status=self.status,
            to_status=to_status,
            reason=safe_reason,
            timestamp=timestamp,
        )
        self.history.append(entry)
        self.status = to_status

        active_tracer = self._tracer or get_active_tracer()
        if active_tracer is not None:
            active_tracer.record_event(
                TelemetryEventKind.STATE_TRANSITION,
                component="WorkflowStateMachine",
                status=to_status.value,
                parent_span_id=get_active_span_id(),
                attributes={
                    "from_status": entry.from_status.value,
                    "to_status": entry.to_status.value,
                    "reason": safe_reason,
                },
            )
        return entry


def _classify_claim_provenance(
    claim: EvidenceClaim,
    registry: EvidenceRegistry,
) -> str:
    """Return 'synthetic', 'pubmed', or 'mixed' based on claim citations."""
    has_syn = False
    has_pm = False
    for citation in claim.citations:
        rec = registry.get_source(citation.source_id)
        if rec is None:
            continue
        if rec.source_type is SourceType.SYNTHETIC or bool(rec.metadata.get("is_synthetic")):
            has_syn = True
        else:
            has_pm = True
    if has_pm and not has_syn:
        return "pubmed"
    if has_syn and not has_pm:
        return "synthetic"
    return "mixed"


def _format_zero_studies_breakdown(
    evidence_table: Sequence[EvidenceTableRow],
    source_filter: SourceType | None = None,
) -> str:
    rows = [
        row for row in evidence_table if source_filter is None or row.source_type is source_filter
    ]
    if not rows:
        if source_filter is None:
            return "Zero records were retrieved from the requested sources."
        return f"Zero {source_filter.value} records were retrieved."

    lines = [f"Zero of {len(rows)} retrieved record(s) met all deterministic inclusion criteria:"]
    for row in rows:
        reason_summary = "; ".join(row.reasons) if row.reasons else "unclassified criterion gap"
        lines.append(f"- {row.source_id} ({row.decision.value}): {reason_summary}")
    return "\n".join(lines)


def _compose_syntheses(
    request: ResearchRequest,
    *,
    registry: EvidenceRegistry,
    claims: Sequence[EvidenceClaim],
    evidence_table: Sequence[EvidenceTableRow],
    summary_result: SummaryResult | None,
) -> tuple[str, str, str]:
    """Compose provenance-separated PubMed, synthetic, and plain-language summaries."""
    included = registry.included_studies()
    pubmed_included = [s for s in included if s.record.source_type is SourceType.PUBMED]
    synthetic_included = [s for s in included if s.record.source_type is SourceType.SYNTHETIC]

    pubmed_claims: list[EvidenceClaim] = []
    synthetic_claims: list[EvidenceClaim] = []
    mixed_claims: list[EvidenceClaim] = []
    for claim in claims:
        origin = _classify_claim_provenance(claim, registry)
        if origin == "pubmed":
            pubmed_claims.append(claim)
        elif origin == "synthetic":
            synthetic_claims.append(claim)
        else:
            mixed_claims.append(claim)

    if SourceType.PUBMED not in request.requested_sources:
        pubmed_synthesis = "Live PubMed search was not requested for this run."
    elif not pubmed_included:
        pubmed_synthesis = _format_zero_studies_breakdown(
            evidence_table, source_filter=SourceType.PUBMED
        )
    elif pubmed_claims or mixed_claims:
        bullet_lines = [f"- {c.claim_text}" for c in [*pubmed_claims, *mixed_claims]]
        pubmed_synthesis = (
            f"Included {len(pubmed_included)} live PubMed study/studies:\n"
            + "\n".join(bullet_lines)
        )
    else:
        ids_str = ", ".join(s.record.source_id for s in pubmed_included)
        pubmed_synthesis = (
            f"Included {len(pubmed_included)} live PubMed study/studies ({ids_str}); "
            "grounded claims were withheld due to unresolved citation validation."
        )

    if SourceType.SYNTHETIC not in request.requested_sources:
        synthetic_synthesis = "Synthetic test-fixture retrieval was not requested for this run."
    elif not synthetic_included:
        synthetic_synthesis = _format_zero_studies_breakdown(
            evidence_table, source_filter=SourceType.SYNTHETIC
        )
    elif synthetic_claims:
        bullet_lines = [f"- {c.claim_text}" for c in synthetic_claims]
        synthetic_synthesis = (
            f"Included {len(synthetic_included)} synthetic test-fixture study/studies "
            "(fictional records — not real clinical evidence):\n" + "\n".join(bullet_lines)
        )
    else:
        ids_str = ", ".join(s.record.source_id for s in synthetic_included)
        synthetic_synthesis = (
            f"Included {len(synthetic_included)} synthetic test-fixture study/studies ({ids_str}); "
            "grounded claims were withheld due to unresolved citation validation."
        )

    parts: list[str] = [
        f"Research Question: {request.question}",
        (
            f"Screening Overview: {len(included)} included, "
            f"{len(registry.excluded_decisions())} excluded, "
            f"{len(registry.needs_review_decisions())} needs review "
            f"(out of {len(evidence_table)} screened record(s))."
        ),
        "",
        "## Live PubMed Evidence",
        pubmed_synthesis,
        "",
        "## Synthetic Test-Fixture Evidence (Fictional — Not Clinical Evidence)",
        synthetic_synthesis,
    ]

    if not included:
        parts.extend(
            ["", "## Screening Disposition", _format_zero_studies_breakdown(evidence_table)]
        )
    elif summary_result is not None and summary_result.missing_statistics_notes:
        parts.extend(
            [
                "",
                "## Statistical Caveats",
                (
                    "Results are reported per study without quantitative pooling. "
                    "Missing confidence intervals or p-values preclude confirming statistical "
                    "significance or clinical efficacy."
                ),
            ]
        )

    return synthetic_synthesis, pubmed_synthesis, "\n".join(parts)


def _build_draft_email(report: ResearchReport, recipient: str) -> EmailPayload:
    """Format a neutral, reviewable multipart EmailPayload ready for approval fingerprinting."""
    return render_draft_email(report, recipient)


class ResearchOrchestrator:
    """Explicit deterministic state-machine orchestrator coordinating all four agents."""

    def __init__(
        self,
        *,
        retrieval_agent: SearchRetrievalAgentProtocol | None = None,
        eligibility_agent: EligibilityAgentProtocol | None = None,
        summarizer_agent: SummarizerAgentProtocol | None = None,
        critic_agent: CriticAgentProtocol | None = None,
        max_revisions: int = MAX_CRITIC_REVISIONS,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        clock_fn: Callable[[], float] = time.monotonic,
        run_id_factory: Callable[[], str] | None = None,
        tracer: RunTracer | None = None,
        budget: BudgetTracker | None = None,
        execution_budget: ExecutionBudget | None = None,
    ) -> None:
        if max_revisions < 0:
            raise ValueError("max_revisions must be non-negative.")
        self.retrieval_agent: SearchRetrievalAgentProtocol = (
            retrieval_agent or SearchRetrievalAgent()
        )
        self.eligibility_agent: EligibilityAgentProtocol = eligibility_agent or EligibilityAgent()
        self.summarizer_agent: SummarizerAgentProtocol = summarizer_agent or SummarizerAgent()
        self.critic_agent: CriticAgentProtocol = critic_agent or CriticAgent()
        self.max_revisions = max_revisions
        self.now_fn = now_fn
        self.clock_fn = clock_fn
        self.run_id_factory = run_id_factory or (lambda: f"run-{uuid.uuid4().hex[:12]}")
        self.tracer = tracer
        self.budget = budget
        self.execution_budget = execution_budget

    @staticmethod
    def validate_transition(
        from_status: WorkflowStatus,
        to_status: WorkflowStatus,
    ) -> None:
        """Validate a state transition against the orchestrator transition table."""
        validate_state_transition(from_status, to_status)

    def run(
        self,
        request: ResearchRequest,
        *,
        recipient: str | None = None,
        run_id: str | None = None,
        tracer: RunTracer | None = None,
        budget: BudgetTracker | None = None,
    ) -> ResearchReport:
        """Execute retrieval, screening, bounded synthesis/critique, and approval drafting."""
        effective_run_id = run_id or self.run_id_factory()
        if recipient is not None:
            # Validate recipient format upfront before starting agent execution.
            EmailPayload(recipient=recipient, subject="validation", body="validation")

        effective_tracer = tracer if tracer is not None else self.tracer
        effective_budget: BudgetTracker | None
        if budget is not None:
            effective_budget = budget
        elif self.budget is not None:
            effective_budget = self.budget
        elif self.execution_budget is not None:
            effective_budget = BudgetTracker(
                self.execution_budget,
                clock_fn=self.clock_fn,
                tracer=effective_tracer,
            )
        else:
            effective_budget = None

        runtime_warnings: list[str] = []
        run_start_clk = self.clock_fn()

        with execution_context(
            tracer=effective_tracer,
            budget=effective_budget,
            warnings_sink=runtime_warnings,
            isolate=True,
        ):
            root_span_id: str | None = None
            if effective_tracer is not None:
                root_span_id = effective_tracer.new_span_id()
                effective_tracer.record_event(
                    TelemetryEventKind.RUN_STARTED,
                    component="ResearchOrchestrator",
                    status="started",
                    span_id=root_span_id,
                    attributes={
                        "question": request.question,
                        "requested_sources": [s.value for s in request.requested_sources],
                    },
                )

            with span_context(root_span_id):
                report = self._run_scoped(
                    request,
                    effective_run_id=effective_run_id,
                    recipient=recipient,
                    effective_tracer=effective_tracer,
                    effective_budget=effective_budget,
                    runtime_warnings=runtime_warnings,
                )

            if effective_tracer is not None:
                duration_ms = max(0.0, (self.clock_fn() - run_start_clk) * 1000.0)
                effective_tracer.record_event(
                    TelemetryEventKind.RUN_FINISHED,
                    component="ResearchOrchestrator",
                    status="succeeded"
                    if report.status is WorkflowStatus.AWAITING_APPROVAL
                    else "failed",
                    span_id=root_span_id,
                    duration_ms=duration_ms,
                    attributes={
                        "terminal_state": report.status.value,
                        "included_count": len(report.included_source_ids),
                        "excluded_count": len(report.excluded_source_ids),
                        "needs_review_count": len(report.needs_review_source_ids),
                        "critic_passed": report.critic_passed,
                        "substantive_validation": report.has_substantive_validation,
                        "validation_scope": report.critic_validation_scope,
                        "revision_count": report.revision_count,
                    },
                )
            return report

    def _run_scoped(
        self,
        request: ResearchRequest,
        *,
        effective_run_id: str,
        recipient: str | None,
        effective_tracer: RunTracer | None,
        effective_budget: BudgetTracker | None,
        runtime_warnings: list[str],
    ) -> ResearchReport:
        machine = WorkflowStateMachine(now_fn=self.now_fn, tracer=effective_tracer)
        registry = EvidenceRegistry()
        retrieval_result: RetrievalResult | None = None
        all_facts: list[ExtractedStudyFacts] = []
        all_decisions: list[EligibilityDecision] = []
        included: list[IncludedStudy] = []
        claims: list[EvidenceClaim] = []
        critic_reports: list[CriticReport] = []
        revision_count = 0
        critic_passed = False

        try:
            # 1. RETRIEVING
            if effective_budget is not None:
                effective_budget.check_deadline()
            machine.transition(
                WorkflowStatus.RETRIEVING,
                reason="Starting retrieval across requested sources.",
            )
            retrieval_result = self.retrieval_agent.retrieve(request)
            validate_retrieval_coverage(request, retrieval_result)

            search_date_utc = (
                str(retrieval_result.query_info["search_date_utc"])
                if retrieval_result.query_info.get("search_date_utc") is not None
                else None
            )
            raw_recent = retrieval_result.query_info.get("recent_definition")
            recent_definition = str(raw_recent) if raw_recent is not None else None

            if retrieval_result.completeness is RetrievalCompleteness.FAILED:
                err_summary = "; ".join(
                    f"{src.value}: {msg}" for src, msg in retrieval_result.source_errors.items()
                )
                machine.transition(
                    WorkflowStatus.FAILED,
                    reason=f"Complete retrieval failure ({err_summary}).",
                )
                disclosures = [
                    f"Retrieval failed for {src.value}: {msg}"
                    for src, msg in retrieval_result.source_errors.items()
                ]
                disclosures.extend(runtime_warnings)
                return ResearchReport(
                    run_id=effective_run_id,
                    request=request,
                    status=machine.status,
                    search_date_utc=search_date_utc,
                    recent_definition=recent_definition,
                    retrieval_completeness=retrieval_result.completeness,
                    source_errors=dict(retrieval_result.source_errors),
                    synthetic_synthesis="Retrieval failed before screening.",
                    pubmed_synthesis="Retrieval failed before screening.",
                    plain_language_summary=(
                        "Workflow failed because retrieval from all requested sources failed: "
                        f"{err_summary}."
                    ),
                    limitations_and_disclosures=list(dict.fromkeys(disclosures)),
                    state_history=list(machine.history),
                    draft_email=None,
                )

            registry.register_records(retrieval_result.records)

            # 2. SCREENING
            if effective_budget is not None:
                effective_budget.check_deadline()
            machine.transition(
                WorkflowStatus.SCREENING,
                reason=(
                    f"Retrieved {len(retrieval_result.records)} record(s) "
                    f"(completeness={retrieval_result.completeness.value})."
                ),
            )
            if effective_tracer is not None:
                with (
                    effective_tracer.span(
                        "EligibilityAgent",
                        parent_span_id=get_active_span_id(),
                        attributes={"candidate_count": len(retrieval_result.records)},
                    ) as screen_span_id,
                    span_context(screen_span_id),
                ):
                    for record in retrieval_result.records:
                        facts = self.eligibility_agent.extract_facts(record, request)
                        decision = self.eligibility_agent.evaluate(record, facts, request)
                        all_facts.append(facts)
                        all_decisions.append(decision)
                        registry.attach_screening_result(facts, decision)
            else:
                for record in retrieval_result.records:
                    facts = self.eligibility_agent.extract_facts(record, request)
                    decision = self.eligibility_agent.evaluate(record, facts, request)
                    all_facts.append(facts)
                    all_decisions.append(decision)
                    registry.attach_screening_result(facts, decision)

            included = registry.included_studies()
            evidence_table = registry.build_evidence_table()
            included_ids = [s.record.source_id for s in included]
            excluded_ids = [d.source_id for d in registry.excluded_decisions()]
            needs_review_ids = [d.source_id for d in registry.needs_review_decisions()]

            if effective_tracer is not None:
                effective_tracer.record_event(
                    TelemetryEventKind.RESEARCH_METRICS,
                    component="ResearchOrchestrator.screening",
                    status="ok",
                    parent_span_id=get_active_span_id(),
                    attributes={
                        "records_screened": len(all_decisions),
                        "included_count": len(included_ids),
                        "excluded_count": len(excluded_ids),
                        "needs_review_count": len(needs_review_ids),
                    },
                )

            # 3. SUMMARIZING <-> CRITIQUING (bounded by max_revisions)
            if effective_budget is not None:
                effective_budget.check_deadline()
            machine.transition(
                WorkflowStatus.SUMMARIZING,
                reason=(
                    f"Screened {len(all_decisions)} record(s): {len(included_ids)} included, "
                    f"{len(excluded_ids)} excluded, {len(needs_review_ids)} needs review."
                ),
            )

            latest_feedback: CriticReport | None = None
            summary_result: SummaryResult | None = None
            all_records = registry.all_records()

            while True:
                if effective_budget is not None:
                    effective_budget.check_deadline()
                if isinstance(self.summarizer_agent, _NarrativeSummarizerProtocol):
                    summary_result = self.summarizer_agent.summarize_with_narrative(
                        request,
                        included,
                        critic_feedback=latest_feedback,
                    )
                    claims = list(summary_result.claims)
                else:
                    summary_result = None
                    if effective_tracer is not None:
                        with (
                            effective_tracer.span(
                                "SummarizerAgent",
                                parent_span_id=get_active_span_id(),
                                attributes={
                                    "included_count": len(included),
                                    "has_critic_feedback": latest_feedback is not None,
                                },
                            ) as sum_span_id,
                            span_context(sum_span_id),
                        ):
                            claims = list(
                                self.summarizer_agent.summarize(
                                    request,
                                    included,
                                    critic_feedback=latest_feedback,
                                )
                            )
                    else:
                        claims = list(
                            self.summarizer_agent.summarize(
                                request,
                                included,
                                critic_feedback=latest_feedback,
                            )
                        )

                if effective_budget is not None:
                    effective_budget.check_deadline()
                machine.transition(
                    WorkflowStatus.CRITIQUING,
                    reason=f"Auditing draft synthesis (revision={revision_count}).",
                )

                if isinstance(self.critic_agent, CriticAgent):
                    critic_report = self.critic_agent.critique(
                        request=request,
                        claims=claims,
                        records=all_records,
                        facts=all_facts,
                        decisions=all_decisions,
                        revision_number=revision_count,
                        summary_text=summary_result.narrative if summary_result else None,
                    )
                elif effective_tracer is not None:
                    with (
                        effective_tracer.span(
                            "CriticAgent",
                            parent_span_id=get_active_span_id(),
                            attributes={
                                "revision_number": revision_count,
                                "claims_checked": len(claims),
                            },
                        ) as crit_span_id,
                        span_context(crit_span_id),
                    ):
                        critic_report = self.critic_agent.critique(
                            request,
                            claims,
                            all_records,
                            all_facts,
                            all_decisions,
                            revision_number=revision_count,
                        )
                else:
                    critic_report = self.critic_agent.critique(
                        request,
                        claims,
                        all_records,
                        all_facts,
                        all_decisions,
                        revision_number=revision_count,
                    )

                # Independent EvidenceRegistry provenance enforcement cannot be bypassed.
                if claims:
                    registry_issues = registry.validate_claims(claims, included_only=True)
                    if registry_issues:
                        combined_issues = list(
                            dict.fromkeys([*critic_report.issues, *registry_issues])
                        )
                        combined_instructions = list(
                            dict.fromkeys(
                                [
                                    *critic_report.revision_instructions,
                                    "Ensure every citation references an INCLUDE study in "
                                    "EvidenceRegistry with valid fields and verbatim quotes.",
                                ]
                            )
                        )
                        critic_report = CriticReport(
                            passed=False,
                            issues=combined_issues,
                            revision_instructions=combined_instructions,
                            revision_number=revision_count,
                        )

                critic_reports.append(critic_report)
                if critic_report.passed:
                    critic_passed = True
                    break
                if revision_count < self.max_revisions:
                    revision_count += 1
                    latest_feedback = critic_report
                    machine.transition(
                        WorkflowStatus.SUMMARIZING,
                        reason=(
                            f"CriticAgent flagged {len(critic_report.issues)} issue(s); "
                            f"starting revision {revision_count}/{self.max_revisions}."
                        ),
                    )
                    continue

                critic_passed = False
                break

            # Guarantee zero invalid/excluded/nonexistent citations remain in final claims.
            safe_claims: list[EvidenceClaim] = []
            withheld_claim_warnings: list[str] = []
            for claim in claims:
                claim_issues = registry.validate_claims([claim], included_only=True)
                if claim_issues:
                    withheld_claim_warnings.extend(claim_issues)
                else:
                    safe_claims.append(claim)

            synthetic_synthesis, pubmed_synthesis, plain_summary = _compose_syntheses(
                request,
                registry=registry,
                claims=safe_claims,
                evidence_table=evidence_table,
                summary_result=summary_result,
            )

            disclosures = self._build_disclosures(
                request=request,
                registry=registry,
                retrieval_result=retrieval_result,
                included=included,
                needs_review_ids=needs_review_ids,
                critic_passed=critic_passed,
                critic_reports=critic_reports,
                revision_count=revision_count,
                withheld_claim_warnings=withheld_claim_warnings,
                runtime_warnings=runtime_warnings,
                summary_result=summary_result,
            )

            # 4. AWAITING_APPROVAL
            machine.transition(
                WorkflowStatus.AWAITING_APPROVAL,
                reason=(
                    "Synthesis passed CriticAgent validation; awaiting human approval."
                    if critic_passed
                    else "Reached maximum CriticAgent revisions; halting at awaiting_approval "
                    "with unresolved issue disclosures."
                ),
            )

            report = ResearchReport(
                run_id=effective_run_id,
                request=request,
                status=machine.status,
                search_date_utc=search_date_utc,
                recent_definition=recent_definition,
                retrieval_completeness=retrieval_result.completeness,
                source_errors=dict(retrieval_result.source_errors),
                evidence_table=evidence_table,
                included_source_ids=included_ids,
                excluded_source_ids=excluded_ids,
                needs_review_source_ids=needs_review_ids,
                synthetic_synthesis=synthetic_synthesis,
                pubmed_synthesis=pubmed_synthesis,
                plain_language_summary=plain_summary,
                claims=safe_claims,
                critic_reports=critic_reports,
                revision_count=revision_count,
                critic_passed=critic_passed,
                limitations_and_disclosures=disclosures,
                state_history=list(machine.history),
                draft_email=None,
            )
            if recipient is not None:
                report.draft_email = _build_draft_email(report, recipient)
            return report

        except InvalidStateTransitionError:
            raise
        except Exception as exc:
            err_type, err_msg = format_sanitized_error(exc)
            if effective_tracer is not None:
                effective_tracer.record_error(
                    "ResearchOrchestrator",
                    exc,
                    parent_span_id=get_active_span_id(),
                    attributes={"active_status": machine.status.value},
                )
            if machine.status is not WorkflowStatus.FAILED:
                machine.transition(
                    WorkflowStatus.FAILED,
                    reason=f"Unhandled workflow error ({err_type}): {err_msg}",
                )
            failure_disclosures = [f"Terminal workflow failure ({err_type}): {err_msg}"]
            failure_disclosures.extend(runtime_warnings)
            return ResearchReport(
                run_id=effective_run_id,
                request=request,
                status=machine.status,
                retrieval_completeness=(
                    retrieval_result.completeness if retrieval_result is not None else None
                ),
                source_errors=(
                    dict(retrieval_result.source_errors) if retrieval_result is not None else {}
                ),
                evidence_table=registry.build_evidence_table(),
                included_source_ids=[s.record.source_id for s in registry.included_studies()],
                excluded_source_ids=[d.source_id for d in registry.excluded_decisions()],
                needs_review_source_ids=[d.source_id for d in registry.needs_review_decisions()],
                synthetic_synthesis="Workflow aborted due to an unexpected runtime error.",
                pubmed_synthesis="Workflow aborted due to an unexpected runtime error.",
                plain_language_summary=f"Workflow failed unexpectedly ({err_type}): {err_msg}",
                claims=[],
                critic_reports=critic_reports,
                revision_count=revision_count,
                critic_passed=False,
                limitations_and_disclosures=list(dict.fromkeys(failure_disclosures)),
                state_history=list(machine.history),
                draft_email=None,
            )

    def _build_disclosures(
        self,
        *,
        request: ResearchRequest,
        registry: EvidenceRegistry,
        retrieval_result: RetrievalResult,
        included: Sequence[IncludedStudy],
        needs_review_ids: Sequence[str],
        critic_passed: bool,
        critic_reports: Sequence[CriticReport],
        revision_count: int,
        withheld_claim_warnings: Sequence[str],
        runtime_warnings: Sequence[str],
        summary_result: SummaryResult | None,
    ) -> list[str]:
        disclosures: list[str] = []

        if registry.synthetic_records():
            disclosures.append(
                "Synthetic test-fixture records (SYN*) are fictional evaluation abstracts "
                "and must not be treated as real clinical evidence."
            )

        if retrieval_result.completeness is RetrievalCompleteness.PARTIAL:
            for src, msg in retrieval_result.source_errors.items():
                disclosures.append(
                    f"Partial retrieval failure: source {src.value!r} failed ({msg})."
                )

        # Surface PubMed skipped/batch warnings even when supplied via custom retrieval doubles.
        pm_meta = (retrieval_result.query_info.get("sources") or {}).get(SourceType.PUBMED.value)
        if isinstance(pm_meta, dict):
            pm_batch_errs = pm_meta.get("batch_errors") or []
            if pm_batch_errs:
                disclosures.append(
                    "PubMed batch warning(s): " + "; ".join(str(e) for e in pm_batch_errs)
                )
            pm_skipped = pm_meta.get("skipped_reasons") or []
            if pm_skipped:
                disclosures.append(
                    f"PubMed skipped {len(pm_skipped)} article(s): "
                    + "; ".join(str(r) for r in pm_skipped)
                )

        if (
            request.publication_date_range is not None
            and request.publication_date_range.start_year == MANDATORY_MIN_PUBLICATION_YEAR
            and request.publication_date_range.end_year is None
        ):
            disclosures.append(
                f"Default publication date window applied: publications from "
                f"{MANDATORY_MIN_PUBLICATION_YEAR} onward (EvidenceFlow's mandatory eligibility "
                "baseline), not a rolling or universally defined 'recent' window."
            )

        if not included:
            disclosures.append("Zero retrieved studies met all deterministic eligibility criteria.")

        missing_stats_ids = [
            study.record.source_id
            for study in included
            if study.facts.confidence_interval is None or study.facts.p_value is None
        ]
        if missing_stats_ids:
            disclosures.append(
                "Confidence intervals and/or p-values were not reported for included study/studies "
                f"{', '.join(missing_stats_ids)}; statistical significance cannot be confirmed."
            )

        if len(included) > 1:
            disclosures.append(
                "Included studies span heterogeneous endpoints/follow-up durations and may show "
                "mixed event counts; findings are summarized per study without pooling."
            )

        if needs_review_ids:
            disclosures.extend(_build_needs_review_disclosures(needs_review_ids, registry))

        if summary_result is not None and summary_result.fallback_reason is not None:
            disclosures.append(summary_result.fallback_reason)

        for warning in runtime_warnings:
            disclosures.append(warning)

        if not critic_passed and critic_reports:
            disclosures.append(
                f"Critic validation did not pass after reaching max_revisions={revision_count}; "
                "human reviewer attention is explicitly required:"
            )
            disclosures.extend(critic_reports[-1].issues)

        for warning in withheld_claim_warnings:
            disclosures.append(f"Withheld ungrounded claim: {warning}")

        if critic_passed and critic_reports and not withheld_claim_warnings:
            pubmed_included = [
                study for study in included if study.record.source_type is SourceType.PUBMED
            ]
            if not included:
                disclosures.append(
                    "Zero evidence claims were generated (0 qualifying studies); Critic validation "
                    "checked 0 claims and does not represent substantive evidence validation."
                )
            elif SourceType.PUBMED in request.requested_sources and not pubmed_included:
                disclosures.append(
                    "Zero live PubMed studies met all deterministic eligibility criteria "
                    "(0 live PubMed claims generated or substantively validated; Critic validation "
                    "covered fictional synthetic fixture claims only)."
                )

        return list(dict.fromkeys(disclosures))
