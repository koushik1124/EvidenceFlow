"""Thread-safe trace sinks and correlated RunTracer for EvidenceFlow."""

import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from evidenceflow.observability.models import (
    DeliveryTelemetrySummary,
    LLMCallMetadata,
    ResearchFunnelMetrics,
    RunTelemetrySummary,
    TelemetryEventKind,
    TraceEvent,
)
from evidenceflow.observability.sanitizer import (
    format_sanitized_error,
    redact_secrets_text,
    sanitize_attributes,
)
from evidenceflow.schemas import RetrievalCompleteness, WorkflowStatus


@runtime_checkable
class TraceSink(Protocol):
    """Protocol for telemetry sinks persisting TraceEvent records."""

    def write(self, event: TraceEvent) -> None:
        """Persist a single validated, sanitized TraceEvent."""
        ...

    def close(self) -> None:
        """Release underlying sink resources cleanly."""
        ...


class InMemoryTraceSink:
    """Thread-safe in-memory trace sink for deterministic tests and aggregation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[TraceEvent] = []

    def write(self, event: TraceEvent) -> None:
        """Append a TraceEvent safely under lock."""
        with self._lock:
            self._events.append(event)

    def events(self) -> list[TraceEvent]:
        """Return a shallow snapshot of all recorded TraceEvent entries."""
        with self._lock:
            return list(self._events)

    def close(self) -> None:
        """No-op close hook matching TraceSink protocol."""


class JsonlFileTraceSink:
    """Thread-safe append-only JSONL trace sink flushing after every event."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._handle: TextIO | None = None
        self._closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_run(
        cls,
        run_id: str,
        *,
        base_dir: Path | str = Path("artifacts/traces"),
    ) -> "JsonlFileTraceSink":
        """Create a per-run JSONL trace sink at <base_dir>/<run_id>.jsonl."""
        cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in run_id.strip())
        safe_run_id = cleaned or "unknown_run"
        return cls(Path(base_dir) / f"{safe_run_id}.jsonl")

    def _ensure_handle(self) -> TextIO:
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8", buffering=1)
        return self._handle

    def write(self, event: TraceEvent) -> None:
        """Serialize one JSON object per line and flush immediately."""
        line = event.model_dump_json() + "\n"
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot write to a closed JsonlFileTraceSink.")
            handle = self._ensure_handle()
            handle.write(line)
            handle.flush()

    def close(self) -> None:
        """Flush and close the underlying JSONL file handle."""
        with self._lock:
            self._closed = True
            if self._handle is not None:
                try:
                    self._handle.flush()
                finally:
                    self._handle.close()
                    self._handle = None


class RunTracer:
    """Correlated, thread-safe run tracer with sink failure isolation and sanitization."""

    def __init__(
        self,
        run_id: str,
        *,
        correlation_id: str | None = None,
        sinks: Sequence[TraceSink] = (),
        extra_secrets: Sequence[str] = (),
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        cleaned_run_id = run_id.strip()
        if not cleaned_run_id:
            raise ValueError("run_id must not be empty.")
        self.run_id = cleaned_run_id
        self.correlation_id = (
            correlation_id.strip() if correlation_id and correlation_id.strip() else cleaned_run_id
        )
        self._sinks: list[TraceSink] = list(sinks)
        self._extra_secrets: tuple[str, ...] = tuple(s for s in extra_secrets if s)
        self._now_fn = now_fn
        self._clock_fn = clock_fn
        self._lock = threading.RLock()
        self._events: list[TraceEvent] = []
        self._sink_errors: list[str] = []
        self._llm_calls: list[LLMCallMetadata] = []
        self._started_at: datetime = self._utc_now()
        self._finished_at: datetime | None = None
        self._start_clock: float = self._clock_fn()

    def _utc_now(self) -> datetime:
        dt = self._now_fn()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def new_span_id() -> str:
        """Generate a unique 16-character span identifier."""
        return uuid.uuid4().hex[:16]

    def events(self) -> list[TraceEvent]:
        """Return a snapshot of trace events captured in memory for this run."""
        with self._lock:
            return list(self._events)

    def sink_errors(self) -> list[str]:
        """Return sanitized diagnostic errors reported by failing sinks."""
        with self._lock:
            return list(self._sink_errors)

    def record_event(
        self,
        kind: TelemetryEventKind,
        *,
        component: str,
        status: str = "ok",
        span_id: str | None = None,
        parent_span_id: str | None = None,
        duration_ms: float | None = None,
        error_type: str | None = None,
        sanitized_error: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> TraceEvent | None:
        """Build, sanitize, and emit a TraceEvent safely across all configured sinks."""
        safe_attrs = (
            sanitize_attributes(attributes, extra_secrets=self._extra_secrets)
            if attributes is not None
            else {}
        )
        safe_error = (
            redact_secrets_text(sanitized_error, extra_secrets=self._extra_secrets).strip()
            or "Unspecified error"
            if sanitized_error is not None
            else None
        )
        try:
            event = TraceEvent(
                event_id=uuid.uuid4().hex,
                run_id=self.run_id,
                correlation_id=self.correlation_id,
                parent_span_id=parent_span_id,
                span_id=span_id or self.new_span_id(),
                kind=kind,
                component=component,
                timestamp=self._utc_now(),
                duration_ms=duration_ms,
                status=status,
                error_type=error_type,
                sanitized_error=safe_error,
                attributes=safe_attrs,
            )
        except Exception as exc:  # noqa: BLE001 — telemetry errors never abort the pipeline
            err_type, err_msg = format_sanitized_error(exc, extra_secrets=self._extra_secrets)
            with self._lock:
                self._sink_errors.append(f"TraceEvent build failure ({err_type}): {err_msg}")
            return None

        with self._lock:
            if kind is TelemetryEventKind.RUN_STARTED:
                self._started_at = event.timestamp
            elif kind is TelemetryEventKind.RUN_FINISHED:
                self._finished_at = event.timestamp
            self._events.append(event)
            sinks_snapshot = list(self._sinks)

        for sink in sinks_snapshot:
            try:
                sink.write(event)
            except Exception as exc:  # noqa: BLE001 — isolate failing sinks from callers
                err_type, err_msg = format_sanitized_error(exc, extra_secrets=self._extra_secrets)
                sink_name = type(sink).__name__
                with self._lock:
                    self._sink_errors.append(f"{sink_name} write failure ({err_type}): {err_msg}")
        return event

    @contextmanager
    def span(
        self,
        component: str,
        *,
        start_kind: TelemetryEventKind = TelemetryEventKind.AGENT_STARTED,
        end_kind: TelemetryEventKind = TelemetryEventKind.AGENT_FINISHED,
        parent_span_id: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[str]:
        """Context manager emitting correlated start and finish events with duration."""
        span_id = self.new_span_id()
        start_clk = self._clock_fn()
        self.record_event(
            start_kind,
            component=component,
            status="started",
            span_id=span_id,
            parent_span_id=parent_span_id,
            attributes=attributes,
        )
        try:
            yield span_id
        except Exception as exc:
            duration_ms = max(0.0, (self._clock_fn() - start_clk) * 1000.0)
            err_type, err_msg = format_sanitized_error(exc, extra_secrets=self._extra_secrets)
            self.record_event(
                end_kind,
                component=component,
                status="failed",
                span_id=span_id,
                parent_span_id=parent_span_id,
                duration_ms=duration_ms,
                error_type=err_type,
                sanitized_error=err_msg,
                attributes=attributes,
            )
            raise
        else:
            duration_ms = max(0.0, (self._clock_fn() - start_clk) * 1000.0)
            self.record_event(
                end_kind,
                component=component,
                status="succeeded",
                span_id=span_id,
                parent_span_id=parent_span_id,
                duration_ms=duration_ms,
                attributes=attributes,
            )

    def record_llm_call(
        self,
        metadata: LLMCallMetadata,
        *,
        component: str = "GroqClient",
        parent_span_id: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> TraceEvent | None:
        """Record an LLM_CALLED telemetry event without estimating unavailable usage."""
        with self._lock:
            self._llm_calls.append(metadata)
        merged_attrs: dict[str, Any] = dict(attributes or {})
        merged_attrs.update(metadata.model_dump())
        status = "failed" if metadata.failure_classification is not None else "succeeded"
        return self.record_event(
            TelemetryEventKind.LLM_CALLED,
            component=component,
            status=status,
            parent_span_id=parent_span_id,
            duration_ms=metadata.duration_ms,
            error_type=metadata.failure_classification,
            attributes=merged_attrs,
        )

    def record_error(
        self,
        component: str,
        exc: BaseException,
        *,
        parent_span_id: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> TraceEvent | None:
        """Record an ERROR_RECORDED event with sanitized exception text."""
        err_type, err_msg = format_sanitized_error(exc, extra_secrets=self._extra_secrets)
        return self.record_event(
            TelemetryEventKind.ERROR_RECORDED,
            component=component,
            status="failed",
            parent_span_id=parent_span_id,
            error_type=err_type,
            sanitized_error=err_msg,
            attributes=attributes,
        )

    def build_summary(
        self,
        *,
        final_status: WorkflowStatus | str,
        retrieval_completeness: RetrievalCompleteness | None = None,
        warnings: Sequence[str] = (),
        research_funnel: ResearchFunnelMetrics | None = None,
        delivery_summary: DeliveryTelemetrySummary | None = None,
    ) -> RunTelemetrySummary:
        """Aggregate operational counters and available LLM token usage across this run."""
        with self._lock:
            events_copy = list(self._events)
            llm_calls_copy = list(self._llm_calls)
            sink_errs = list(self._sink_errors)
            started_at = self._started_at
            finished_at = self._finished_at or self._utc_now()
            total_duration_ms = max(0.0, (self._clock_fn() - self._start_clock) * 1000.0)

        agent_counts: dict[str, int] = {}
        tool_counts: dict[str, int] = {}
        errors_and_warnings: list[str] = [redact_secrets_text(w) for w in warnings if w.strip()]
        errors_and_warnings.extend(sink_errs)

        for ev in events_copy:
            if ev.kind is TelemetryEventKind.AGENT_FINISHED:
                agent_counts[ev.component] = agent_counts.get(ev.component, 0) + 1
            elif ev.kind is TelemetryEventKind.TOOL_INVOKED:
                tool_counts[ev.component] = tool_counts.get(ev.component, 0) + 1
            if ev.sanitized_error is not None:
                errors_and_warnings.append(f"[{ev.component}] {ev.sanitized_error}")

        any_usage = any(call.usage_available for call in llm_calls_copy)
        prompt_vals = [
            call.prompt_tokens for call in llm_calls_copy if call.prompt_tokens is not None
        ]
        comp_vals = [
            call.completion_tokens for call in llm_calls_copy if call.completion_tokens is not None
        ]
        total_vals = [call.total_tokens for call in llm_calls_copy if call.total_tokens is not None]

        return RunTelemetrySummary(
            run_id=self.run_id,
            correlation_id=self.correlation_id,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=total_duration_ms,
            final_status=final_status,
            retrieval_completeness=retrieval_completeness,
            errors_and_warnings=list(dict.fromkeys(errors_and_warnings)),
            agent_execution_counts=agent_counts,
            tool_call_counts=tool_counts,
            llm_call_counts=len(llm_calls_copy),
            llm_usage_available=any_usage,
            prompt_tokens=sum(prompt_vals) if any_usage and prompt_vals else None,
            completion_tokens=sum(comp_vals) if any_usage and comp_vals else None,
            total_tokens=sum(total_vals) if any_usage and total_vals else None,
            research_funnel=research_funnel or ResearchFunnelMetrics(),
            delivery_summary=delivery_summary or DeliveryTelemetrySummary(),
        )

    def close(self) -> None:
        """Close all attached sinks safely without raising into callers."""
        with self._lock:
            sinks_snapshot = list(self._sinks)
        for sink in sinks_snapshot:
            try:
                sink.close()
            except Exception as exc:  # noqa: BLE001 — close failures are diagnostic only
                err_type, err_msg = format_sanitized_error(exc, extra_secrets=self._extra_secrets)
                sink_name = type(sink).__name__
                with self._lock:
                    self._sink_errors.append(f"{sink_name} close failure ({err_type}): {err_msg}")
