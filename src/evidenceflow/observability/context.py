"""Thread-safe, per-run ContextVar scoping for RunTracer, BudgetTracker, and warnings."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from evidenceflow.observability.budget import BudgetTracker
from evidenceflow.observability.sanitizer import redact_secrets_text
from evidenceflow.observability.tracer import RunTracer

_ACTIVE_TRACER: ContextVar[RunTracer | None] = ContextVar("ef_active_tracer", default=None)
_ACTIVE_BUDGET: ContextVar[BudgetTracker | None] = ContextVar("ef_active_budget", default=None)
_ACTIVE_SPAN_ID: ContextVar[str | None] = ContextVar("ef_active_span_id", default=None)
_ACTIVE_WARNINGS: ContextVar[list[str] | None] = ContextVar("ef_active_warnings", default=None)


def get_active_tracer() -> RunTracer | None:
    """Return the RunTracer bound to the current run execution context, if any."""
    return _ACTIVE_TRACER.get()


def get_active_budget() -> BudgetTracker | None:
    """Return the BudgetTracker bound to the current run execution context, if any."""
    return _ACTIVE_BUDGET.get()


def get_active_span_id() -> str | None:
    """Return the active parent span_id for the current execution scope, if any."""
    return _ACTIVE_SPAN_ID.get()


def record_runtime_warning(message: str) -> None:
    """Record a sanitized operational warning on the current run context, if present."""
    cleaned = redact_secrets_text(message).strip()
    if not cleaned:
        return
    warnings = _ACTIVE_WARNINGS.get()
    if warnings is not None and cleaned not in warnings:
        warnings.append(cleaned)


@contextmanager
def execution_context(
    *,
    tracer: RunTracer | None = None,
    budget: BudgetTracker | None = None,
    span_id: str | None = None,
    warnings_sink: list[str] | None = None,
    isolate: bool = False,
) -> Iterator[None]:
    """Bind run-scoped observability and budget instances cleanly per thread/task.

    When ``isolate=True`` (used by ``ResearchOrchestrator.run``), all four
    ContextVars are set unconditionally — including explicit ``None`` values — so
    un-instrumented nested runs never inherit an enclosing caller's run state.
    """
    tok_tracer = _ACTIVE_TRACER.set(tracer) if (isolate or tracer is not None) else None
    tok_budget = _ACTIVE_BUDGET.set(budget) if (isolate or budget is not None) else None
    tok_span = _ACTIVE_SPAN_ID.set(span_id) if (isolate or span_id is not None) else None
    tok_warn = (
        _ACTIVE_WARNINGS.set(warnings_sink) if (isolate or warnings_sink is not None) else None
    )
    try:
        yield
    finally:
        if tok_warn is not None:
            _ACTIVE_WARNINGS.reset(tok_warn)
        if tok_span is not None:
            _ACTIVE_SPAN_ID.reset(tok_span)
        if tok_budget is not None:
            _ACTIVE_BUDGET.reset(tok_budget)
        if tok_tracer is not None:
            _ACTIVE_TRACER.reset(tok_tracer)


@contextmanager
def span_context(span_id: str | None) -> Iterator[None]:
    """Bind an active child parent_span_id inside the current run execution scope."""
    if span_id is None:
        yield
        return
    token = _ACTIVE_SPAN_ID.set(span_id)
    try:
        yield
    finally:
        _ACTIVE_SPAN_ID.reset(token)
