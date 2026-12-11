"""Validated Pydantic data contracts for EvidenceFlow."""

import math
import re
from datetime import datetime, timezone
from typing import Annotated, Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StrictBool,
    StrictFloat,
    field_validator,
    model_validator,
)

from evidenceflow.schemas.enums import (
    ApprovalDecision,
    DeliveryStatus,
    EligibilityRuleName,
    EligibilityStatus,
    InterventionRole,
    RetrievalCompleteness,
    RuleOutcome,
    SourceRetrievalStatus,
    SourceType,
    StudyDesign,
    StudyPopulation,
)

NonEmptyStr = Annotated[str, Field(strict=True, min_length=1)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
YearInt = Annotated[int, Field(strict=True, ge=1800, le=2100)]

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BASIC_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_email_format(value: str) -> str:
    """Validate basic email syntax without external dependencies."""
    if not _BASIC_EMAIL_RE.match(value):
        raise ValueError("recipient must be a valid email address.")
    return value


class StrictSchema(BaseModel):
    """Base schema enforcing strict validation, whitespace trimming, and assignment checks."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class PublicationDateRange(StrictSchema):
    """Inclusive publication year bounds for literature retrieval."""

    start_year: YearInt | None = None
    end_year: YearInt | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> "PublicationDateRange":
        """Ensure at least one bound is set and start_year does not exceed end_year."""
        if self.start_year is None and self.end_year is None:
            raise ValueError("At least one of start_year or end_year must be provided.")
        if (
            self.start_year is not None
            and self.end_year is not None
            and self.start_year > self.end_year
        ):
            raise ValueError("start_year must be less than or equal to end_year.")
        return self


class ResearchRequest(StrictSchema):
    """Structured clinical research query and screening criteria."""

    question: NonEmptyStr
    population: NonEmptyStr
    intervention: NonEmptyStr
    outcomes: list[NonEmptyStr] = Field(min_length=1)
    publication_date_range: PublicationDateRange | None = None
    requested_sources: list[SourceType] = Field(min_length=1)

    @field_validator("requested_sources")
    @classmethod
    def validate_unique_sources(cls, value: list[SourceType]) -> list[SourceType]:
        """Reject duplicate source types in a single request."""
        if len(set(value)) != len(value):
            raise ValueError("requested_sources must not contain duplicates.")
        return value


class SourceRecord(StrictSchema):
    """Retrieved untrusted literature record from synthetic or PubMed sources."""

    source_id: NonEmptyStr
    source_type: SourceType
    title: NonEmptyStr
    publication_year: YearInt | None = None
    abstract: NonEmptyStr | None = None
    source_url: HttpUrl | None = None
    retrieved_at: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(StrictSchema):
    """Structured retrieval outcome separating zero-result searches from failures."""

    records: list[SourceRecord] = Field(default_factory=list)
    source_statuses: dict[SourceType, SourceRetrievalStatus] = Field(min_length=1)
    query_info: dict[str, Any] = Field(default_factory=dict)
    completeness: RetrievalCompleteness
    source_errors: dict[SourceType, NonEmptyStr] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_retrieval_consistency(self) -> "RetrievalResult":
        """Ensure completeness, per-source statuses, errors, and records align."""
        failed_sources = {
            source
            for source, status in self.source_statuses.items()
            if status is SourceRetrievalStatus.FAILED
        }
        succeeded_sources = {
            source
            for source, status in self.source_statuses.items()
            if status is SourceRetrievalStatus.SUCCEEDED
        }
        if set(self.source_errors.keys()) != failed_sources:
            raise ValueError("source_errors keys must exactly match sources with FAILED status.")

        if failed_sources and succeeded_sources:
            expected_completeness = RetrievalCompleteness.PARTIAL
        elif failed_sources:
            expected_completeness = RetrievalCompleteness.FAILED
        else:
            expected_completeness = RetrievalCompleteness.COMPLETE

        if self.completeness is not expected_completeness:
            raise ValueError(
                f"completeness must be {expected_completeness.value!r} "
                "for the given source_statuses."
            )

        if any(record.source_type not in succeeded_sources for record in self.records):
            raise ValueError("records may only come from sources with SUCCEEDED status.")

        return self


class ExtractedStudyFacts(StrictSchema):
    """Structured study attributes extracted from an untrusted source abstract."""

    source_id: NonEmptyStr
    study_design: StudyDesign | None = None
    human_or_animal: StudyPopulation | None = None
    population: NonEmptyStr | None = None
    intervention: NonEmptyStr | None = None
    comparator: NonEmptyStr | None = None
    total_sample_size: NonNegativeInt | None = None
    outcome: NonEmptyStr | None = None
    event_counts: dict[NonEmptyStr, NonNegativeInt] | NonEmptyStr | None = None
    follow_up: NonEmptyStr | None = None
    confidence_interval: NonEmptyStr | None = None
    p_value: StrictFloat | NonEmptyStr | None = None
    missing_fields: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("p_value")
    @classmethod
    def validate_numeric_p_value(cls, value: float | str | None) -> float | str | None:
        """Ensure numeric p-values are finite and fall within [0.0, 1.0]."""
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Numeric p_value must be finite (NaN/Inf are not allowed).")
            if not (0.0 <= value <= 1.0):
                raise ValueError("Numeric p_value must be between 0.0 and 1.0.")
        return value


class EligibilityDecision(StrictSchema):
    """Deterministic eligibility ruling produced from extracted study facts."""

    source_id: NonEmptyStr
    decision: EligibilityStatus
    rule_results: dict[EligibilityRuleName, RuleOutcome] = Field(default_factory=dict)
    reasons: list[NonEmptyStr] = Field(default_factory=list)
    evidence_references: list[NonEmptyStr] = Field(default_factory=list)
    intervention_role: InterventionRole | None = None
    intervention_evidence_references: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_decision_consistency(self) -> "EligibilityDecision":
        """Enforce deterministic decision invariants against the canonical rule set."""
        canonical_rules = set(EligibilityRuleName)
        outcomes = list(self.rule_results.values())
        if self.decision is EligibilityStatus.INCLUDE:
            missing_rules = canonical_rules - set(self.rule_results.keys())
            if missing_rules:
                missing_names = ", ".join(sorted(rule.value for rule in missing_rules))
                raise ValueError(f"INCLUDE decision is missing required rules: {missing_names}")
            if any(outcome is not RuleOutcome.PASS for outcome in outcomes):
                raise ValueError("INCLUDE decision is invalid when any rule failed or is unknown.")
        elif self.decision is EligibilityStatus.EXCLUDE:
            if not any(outcome is RuleOutcome.FAIL for outcome in outcomes):
                raise ValueError("EXCLUDE decision requires at least one failed rule.")
        elif self.decision is EligibilityStatus.NEEDS_REVIEW:
            if any(outcome is RuleOutcome.FAIL for outcome in outcomes):
                raise ValueError(
                    "NEEDS_REVIEW decision is invalid when a definite exclusion rule failed."
                )
            has_unresolved = any(
                self.rule_results.get(rule, RuleOutcome.UNKNOWN) is RuleOutcome.UNKNOWN
                for rule in canonical_rules
            )
            if not has_unresolved:
                raise ValueError(
                    "NEEDS_REVIEW decision requires at least one missing or UNKNOWN required rule."
                )
        return self


class IncludedStudy(StrictSchema):
    """Restricted study bundle passed to SummarizerAgent for INCLUDE studies only."""

    record: SourceRecord
    facts: ExtractedStudyFacts
    decision: EligibilityDecision

    @model_validator(mode="after")
    def validate_included_and_matching_ids(self) -> "IncludedStudy":
        """Ensure decision is INCLUDE and source_id matches across all three components."""
        if self.decision.decision is not EligibilityStatus.INCLUDE:
            raise ValueError("IncludedStudy requires an INCLUDE eligibility decision.")
        if not (self.record.source_id == self.facts.source_id == self.decision.source_id):
            raise ValueError("source_id must match across record, facts, and decision.")
        return self


class EvidenceCitation(StrictSchema):
    """Structured citation linking a claim to a source record and evidence span."""

    source_id: NonEmptyStr
    evidence_reference: NonEmptyStr
    quoted_text: NonEmptyStr | None = None


class EvidenceClaim(StrictSchema):
    """Evidence-grounded summary statement linked to structured source citations."""

    claim_id: NonEmptyStr
    claim_text: NonEmptyStr
    citations: list[EvidenceCitation] = Field(min_length=1)


class CriticReport(StrictSchema):
    """Validation report produced by CriticAgent for generated evidence claims."""

    passed: StrictBool
    issues: list[NonEmptyStr] = Field(default_factory=list)
    revision_instructions: list[NonEmptyStr] = Field(default_factory=list)
    revision_number: NonNegativeInt
    llm_audit_attempted: StrictBool = False
    llm_audit_succeeded: StrictBool | None = None
    llm_audit_status: NonEmptyStr | None = None
    llm_audit_note: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_issues_on_failure(self) -> "CriticReport":
        """Require at least one recorded issue when validation fails."""
        if not self.passed and not self.issues:
            raise ValueError("issues must not be empty when passed is False.")
        return self


class EmailPayload(StrictSchema):
    """Complete outbound email payload bound to human approval fingerprinting."""

    recipient: NonEmptyStr
    subject: NonEmptyStr
    body: NonEmptyStr
    html_body: NonEmptyStr | None = None

    @field_validator("recipient")
    @classmethod
    def validate_recipient(cls, value: str) -> str:
        """Validate basic email address format for recipient."""
        return _validate_email_format(value)


class ApprovalRecord(StrictSchema):
    """Explicit human approval audit snapshot bound to a canonical payload fingerprint."""

    recipient: NonEmptyStr
    subject: NonEmptyStr
    content_fingerprint: NonEmptyStr
    decision: ApprovalDecision
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("recipient")
    @classmethod
    def validate_recipient(cls, value: str) -> str:
        """Validate basic email address format for recipient."""
        return _validate_email_format(value)

    @field_validator("content_fingerprint")
    @classmethod
    def validate_content_fingerprint(cls, value: str) -> str:
        """Require a 64-character SHA-256 hex digest and normalize to lowercase."""
        if not _SHA256_HEX_RE.match(value):
            raise ValueError("content_fingerprint must be a 64-character SHA-256 hex digest.")
        return value.lower()


class DeliveryRecord(StrictSchema):
    """Idempotent Gmail delivery status record."""

    delivery_key: NonEmptyStr
    status: DeliveryStatus
    gmail_message_id: NonEmptyStr | None = None
    error: NonEmptyStr | None = None
    attempt_count: NonNegativeInt = 0

    @property
    def allows_auto_retry(self) -> bool:
        """UNKNOWN delivery outcomes must never be automatically retried."""
        return self.status in {DeliveryStatus.PENDING, DeliveryStatus.FAILED}

    @model_validator(mode="after")
    def validate_lifecycle_invariants(self) -> "DeliveryRecord":
        """Enforce status-specific invariants across message ID, error, and attempt count."""
        if self.status is DeliveryStatus.PENDING:
            if self.gmail_message_id is not None:
                raise ValueError("PENDING delivery cannot have a gmail_message_id.")
            if self.error is not None:
                raise ValueError("PENDING delivery cannot have an error.")
            if self.attempt_count != 0:
                raise ValueError("PENDING delivery must have attempt_count == 0.")
        elif self.status is DeliveryStatus.SENDING:
            if self.attempt_count < 1:
                raise ValueError("SENDING delivery requires attempt_count >= 1.")
            if self.gmail_message_id is not None:
                raise ValueError("SENDING delivery cannot already have a gmail_message_id.")
            if self.error is not None:
                raise ValueError("SENDING delivery cannot have a terminal error.")
        elif self.status is DeliveryStatus.SENT:
            if self.gmail_message_id is None:
                raise ValueError("SENT delivery requires a gmail_message_id.")
            if self.error is not None:
                raise ValueError("SENT delivery cannot contain a failure error.")
            if self.attempt_count < 1:
                raise ValueError("SENT delivery requires attempt_count >= 1.")
        elif self.status is DeliveryStatus.FAILED:
            if self.error is None:
                raise ValueError("failed delivery requires an error description.")
            if self.gmail_message_id is not None:
                raise ValueError("FAILED delivery cannot have a gmail_message_id.")
        elif self.status is DeliveryStatus.UNKNOWN:
            if self.error is None:
                raise ValueError("unknown delivery requires an explanation of uncertainty.")
            if self.gmail_message_id is not None:
                raise ValueError("UNKNOWN delivery cannot have a gmail_message_id.")
            if self.attempt_count < 1:
                raise ValueError("UNKNOWN delivery requires attempt_count >= 1.")
        return self
