"""Observability layer: telemetry contracts, correlated trace sinks, and execution budgets."""

from evidenceflow.observability.budget import (
    BudgetCategory,
    BudgetExceededError,
    BudgetSnapshot,
    BudgetTracker,
    ExecutionBudget,
)
from evidenceflow.observability.context import (
    execution_context,
    get_active_budget,
    get_active_span_id,
    get_active_tracer,
    record_runtime_warning,
    span_context,
)
from evidenceflow.observability.models import (
    DeliveryTelemetrySummary,
    LLMCallMetadata,
    LLMValidationStatus,
    ResearchFunnelMetrics,
    RunTelemetrySummary,
    TelemetryEventKind,
    TraceEvent,
)
from evidenceflow.observability.sanitizer import (
    OMITTED_PAYLOAD_PLACEHOLDER,
    REDACTED_PLACEHOLDER,
    collect_env_secrets,
    format_sanitized_error,
    redact_secrets_text,
    sanitize_attributes,
    sanitize_value,
)
from evidenceflow.observability.tracer import (
    InMemoryTraceSink,
    JsonlFileTraceSink,
    RunTracer,
    TraceSink,
)

__all__ = [
    "BudgetCategory",
    "BudgetExceededError",
    "BudgetSnapshot",
    "BudgetTracker",
    "DeliveryTelemetrySummary",
    "ExecutionBudget",
    "InMemoryTraceSink",
    "JsonlFileTraceSink",
    "LLMCallMetadata",
    "LLMValidationStatus",
    "OMITTED_PAYLOAD_PLACEHOLDER",
    "REDACTED_PLACEHOLDER",
    "ResearchFunnelMetrics",
    "RunTelemetrySummary",
    "RunTracer",
    "TelemetryEventKind",
    "TraceEvent",
    "TraceSink",
    "collect_env_secrets",
    "execution_context",
    "format_sanitized_error",
    "get_active_budget",
    "get_active_span_id",
    "get_active_tracer",
    "record_runtime_warning",
    "redact_secrets_text",
    "sanitize_attributes",
    "sanitize_value",
    "span_context",
]
