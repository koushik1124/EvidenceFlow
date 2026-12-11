"""Strict Pydantic telemetry contracts for EvidenceFlow observability."""

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import AwareDatetime, Field, StrictBool, field_validator, model_validator

from evidenceflow.observability.sanitizer import redact_secrets_text, sanitize_attributes
from evidenceflow.schemas import (
    ApprovalDecision,
    DeliveryStatus,
    RetrievalCompleteness,
    StrictSchema,
    WorkflowStatus,
)
from evidenceflow.schemas.models import NonEmptyStr, NonNegativeInt


class TelemetryEventKind(str, Enum):
    """Canonical structured telemetry event types across EvidenceFlow lifecycle."""

    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"
    STATE_TRANSITION = "state_transition"
    AGENT_STARTED = "agent_started"
    AGENT_FINISHED = "agent_finished"
    TOOL_INVOKED = "tool_invoked"
    LLM_CALLED = "llm_called"
    RESEARCH_METRICS = "research_metrics"
    DELIVERY_EVENT = "delivery_event"
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR_RECORDED = "error_recorded"


class TraceEvent(StrictSchema):
    """Validated, secret-sanitized structured telemetry event with span correlation."""

    event_id: NonEmptyStr
    run_id: NonEmptyStr
    correlation_id: NonEmptyStr
    parent_span_id: NonEmptyStr | None = None
    span_id: NonEmptyStr
    kind: TelemetryEventKind
    component: NonEmptyStr
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: float | None = Field(default=None, ge=0.0)
    status: NonEmptyStr
    error_type: NonEmptyStr | None = None
    sanitized_error: NonEmptyStr | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def normalize_utc_timestamp(cls, value: datetime) -> datetime:
        """Normalize aware timestamps strictly to UTC."""
        return value.astimezone(timezone.utc)

    @field_validator("duration_ms", mode="before")
    @classmethod
    def validate_finite_duration(cls, value: object) -> object:
        """Ensure optional duration_ms is finite and non-negative (reject bools)."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("duration_ms cannot be a boolean.")
        if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0.0):
            raise ValueError("duration_ms must be finite and >= 0.0.")
        return value

    @model_validator(mode="after")
    def sanitize_payload(self) -> "TraceEvent":
        """Scrub credentials, raw exception objects, and confidential payloads before storing."""
        sanitized_attrs = sanitize_attributes(self.attributes)
        sanitized_err = (
            redact_secrets_text(self.sanitized_error).strip() or "Unspecified error"
            if self.sanitized_error is not None
            else None
        )
        # Assign via object.__setattr__ to avoid recursive validate_assignment re-entry.
        object.__setattr__(self, "attributes", sanitized_attrs)
        object.__setattr__(self, "sanitized_error", sanitized_err)
        return self


LLMValidationStatus = Literal[
    "valid",
    "invalid_json",
    "schema_error",
    "not_applicable",
    "error",
]


class LLMCallMetadata(StrictSchema):
    """Telemetry snapshot for a single logical LLM completion (including retries)."""

    provider: NonEmptyStr
    model: NonEmptyStr
    duration_ms: float = Field(ge=0.0)
    usage_available: StrictBool
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None
    validation_status: LLMValidationStatus = "not_applicable"
    retry_count: NonNegativeInt = 0
    failure_classification: NonEmptyStr | None = None

    @field_validator("duration_ms", mode="before")
    @classmethod
    def validate_finite_duration(cls, value: object) -> object:
        """Ensure duration_ms is a finite non-negative number (reject bools)."""
        if isinstance(value, bool):
            raise ValueError("duration_ms cannot be a boolean.")
        if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0.0):
            raise ValueError("duration_ms must be finite and >= 0.0.")
        return value

    @model_validator(mode="after")
    def validate_usage_invariants(self) -> "LLMCallMetadata":
        """Never allow estimated/populated token fields when usage_available is False."""
        tokens = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        if not self.usage_available:
            if any(tok is not None for tok in tokens):
                raise ValueError(
                    "Token fields must be None when usage_available is False; never estimate usage."
                )
        elif all(tok is None for tok in tokens):
            raise ValueError(
                "At least one token field must be non-None when usage_available is True."
            )
        return self


class ResearchFunnelMetrics(StrictSchema):
    """Structured counts across retrieval, screening, citation, and critic stages."""

    records_retrieved: NonNegativeInt = 0
    records_screened: NonNegativeInt = 0
    included_count: NonNegativeInt = 0
    excluded_count: NonNegativeInt = 0
    needs_review_count: NonNegativeInt = 0
    citations_validated: NonNegativeInt = 0
    claims_checked: NonNegativeInt = 0
    critic_passed: StrictBool | None = None
    critic_revision_count: NonNegativeInt = 0


class DeliveryTelemetrySummary(StrictSchema):
    """Sanitized summary of approval and Gmail delivery state (no bodies or credentials)."""

    approval_status: ApprovalDecision | None = None
    delivery_status: DeliveryStatus | None = None
    attempt_count: NonNegativeInt = 0
    uncertain_outcome: StrictBool = False
    reconciliation_count: NonNegativeInt = 0


class RunTelemetrySummary(StrictSchema):
    """Aggregated operational telemetry summary for a single EvidenceFlow run."""

    run_id: NonEmptyStr
    correlation_id: NonEmptyStr | None = None
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    duration_ms: float | None = Field(default=None, ge=0.0)
    final_status: WorkflowStatus | NonEmptyStr
    retrieval_completeness: RetrievalCompleteness | None = None
    errors_and_warnings: list[NonEmptyStr] = Field(default_factory=list)
    agent_execution_counts: dict[NonEmptyStr, NonNegativeInt] = Field(default_factory=dict)
    tool_call_counts: dict[NonEmptyStr, NonNegativeInt] = Field(default_factory=dict)
    llm_call_counts: NonNegativeInt = 0
    llm_usage_available: StrictBool = False
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None
    research_funnel: ResearchFunnelMetrics = Field(default_factory=ResearchFunnelMetrics)
    delivery_summary: DeliveryTelemetrySummary = Field(default_factory=DeliveryTelemetrySummary)

    @field_validator("started_at", "finished_at")
    @classmethod
    def normalize_utc(cls, value: datetime | None) -> datetime | None:
        """Normalize timestamps to UTC."""
        return value.astimezone(timezone.utc) if value is not None else None

    @field_validator("duration_ms", mode="before")
    @classmethod
    def validate_finite_duration(cls, value: object) -> object:
        """Ensure optional duration_ms is finite and non-negative (reject bools)."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("duration_ms cannot be a boolean.")
        if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0.0):
            raise ValueError("duration_ms must be finite and >= 0.0.")
        return value

    @model_validator(mode="after")
    def sanitize_and_validate_usage(self) -> "RunTelemetrySummary":
        """Scrub warnings and verify token counts remain None when unavailable."""
        cleaned_warnings = [
            redact_secrets_text(item).strip() or "Sanitized warning"
            for item in self.errors_and_warnings
        ]
        object.__setattr__(self, "errors_and_warnings", cleaned_warnings)

        tokens = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        if not self.llm_usage_available and any(tok is not None for tok in tokens):
            raise ValueError("Summary token totals must be None when llm_usage_available is False.")
        return self
