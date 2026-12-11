"""Validated Pydantic contracts for EvidenceFlow M5 orchestration and reporting."""

from datetime import datetime, timezone

from pydantic import AwareDatetime, Field, StrictBool, model_validator

from evidenceflow.core.evidence_registry import EvidenceTableRow
from evidenceflow.schemas import (
    CriticReport,
    EmailPayload,
    EvidenceClaim,
    ResearchRequest,
    RetrievalCompleteness,
    SourceType,
    StrictSchema,
    WorkflowStatus,
)
from evidenceflow.schemas.models import NonEmptyStr, NonNegativeInt


class StateTransition(StrictSchema):
    """Auditable record of a validated orchestrator state transition."""

    from_status: WorkflowStatus
    to_status: WorkflowStatus
    reason: NonEmptyStr
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ResearchReport(StrictSchema):
    """Complete, provenance-separated screening and synthesis output ready for review."""

    run_id: NonEmptyStr
    request: ResearchRequest
    status: WorkflowStatus
    search_date_utc: NonEmptyStr | None = None
    recent_definition: str | None = None
    retrieval_completeness: RetrievalCompleteness | None = None
    source_errors: dict[SourceType, NonEmptyStr] = Field(default_factory=dict)
    evidence_table: list[EvidenceTableRow] = Field(default_factory=list)
    included_source_ids: list[NonEmptyStr] = Field(default_factory=list)
    excluded_source_ids: list[NonEmptyStr] = Field(default_factory=list)
    needs_review_source_ids: list[NonEmptyStr] = Field(default_factory=list)
    synthetic_synthesis: str
    pubmed_synthesis: str
    plain_language_summary: str
    claims: list[EvidenceClaim] = Field(default_factory=list)
    critic_reports: list[CriticReport] = Field(default_factory=list)
    revision_count: NonNegativeInt = 0
    critic_passed: StrictBool = False
    limitations_and_disclosures: list[NonEmptyStr] = Field(default_factory=list)
    state_history: list[StateTransition] = Field(default_factory=list)
    draft_email: EmailPayload | None = None

    @property
    def claim_provenance_counts(self) -> tuple[int, int]:
        """Return (live_pubmed_claim_count, synthetic_fixture_claim_count)."""
        synthetic_ids = {
            row.source_id
            for row in self.evidence_table
            if row.is_synthetic or row.source_type is SourceType.SYNTHETIC
        }
        pubmed_ids = {
            row.source_id
            for row in self.evidence_table
            if not row.is_synthetic and row.source_type is SourceType.PUBMED
        }
        live_count = 0
        synthetic_count = 0
        for claim in self.claims:
            has_live = False
            has_synthetic = False
            for citation in claim.citations:
                sid = citation.source_id
                if sid in synthetic_ids:
                    has_synthetic = True
                elif sid in pubmed_ids:
                    has_live = True
                elif sid.startswith("SYN"):
                    has_synthetic = True
                else:
                    has_live = True
            if has_live:
                live_count += 1
            if has_synthetic:
                synthetic_count += 1
        return live_count, synthetic_count

    @property
    def has_live_substantive_validation(self) -> bool:
        """True only when CriticAgent passed with >= 1 live PubMed claim validated."""
        live_count, _ = self.claim_provenance_counts
        return bool(self.critic_passed and live_count > 0)

    @property
    def latest_critic_report(self) -> CriticReport | None:
        """Return the latest CriticReport executed in this workflow run, if any."""
        return self.critic_reports[-1] if self.critic_reports else None

    @property
    def semantic_audit_degraded(self) -> bool:
        """True when an optional LLM semantic audit ran or attempted and degraded."""
        latest = self.latest_critic_report
        if (
            latest is not None
            and latest.llm_audit_attempted
            and latest.llm_audit_succeeded is False
        ):
            return True
        degrade_markers = ("degraded", "rate-limit", "rate limit", "skipped", "unavailable")
        return any(
            "optional llm semantic audit" in note.lower()
            and any(kw in note.lower() for kw in degrade_markers)
            for note in self.limitations_and_disclosures
        )

    @property
    def has_substantive_validation(self) -> bool:
        """True only when CriticAgent passed with at least one grounded claim evaluated."""
        return bool(self.critic_passed and self.claims)

    @property
    def critic_validation_scope(self) -> str:
        """Distinguish live vs. synthetic-fixture claim validation from zero-claim passes."""
        if not self.critic_passed:
            return "failed"
        if not self.claims:
            return "no_claims_to_validate"
        live_count, synthetic_count = self.claim_provenance_counts
        if live_count > 0 and synthetic_count > 0:
            return "validated_live_and_synthetic_claims"
        if live_count > 0:
            return "validated_live_claims"
        if SourceType.PUBMED in self.request.requested_sources:
            return "validated_synthetic_fixtures_only_no_live_claims"
        return "validated_synthetic_fixtures_only"

    @model_validator(mode="after")
    def validate_partitioned_source_ids(self) -> "ResearchReport":
        """Ensure included, excluded, and needs-review ID lists are mutually disjoint."""
        inc = set(self.included_source_ids)
        exc = set(self.excluded_source_ids)
        rev = set(self.needs_review_source_ids)
        if inc & exc or inc & rev or exc & rev:
            raise ValueError(
                "included_source_ids, excluded_source_ids, and needs_review_source_ids "
                "must be mutually disjoint."
            )
        return self


__all__ = [
    "EvidenceTableRow",
    "ResearchReport",
    "StateTransition",
]
