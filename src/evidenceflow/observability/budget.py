"""Thread-safe, run-scoped execution budgets for LLM, PubMed, and runtime limits."""

import math
import threading
import time
from collections.abc import Callable
from enum import Enum
from typing import Annotated

from pydantic import Field, field_validator

from evidenceflow.observability.models import TelemetryEventKind
from evidenceflow.observability.tracer import RunTracer
from evidenceflow.schemas import StrictSchema
from evidenceflow.schemas.models import NonNegativeInt


class BudgetCategory(str, Enum):
    """Distinct operational resource budget categories."""

    LLM_CALLS = "llm_calls"
    TOKENS_PER_CALL = "tokens_per_call"
    PUBMED_REQUESTS = "pubmed_requests"
    RUN_WALL_CLOCK = "run_wall_clock"


class BudgetExceededError(Exception):
    """Raised when an operation would exceed a configured run execution budget."""

    def __init__(
        self,
        *,
        category: BudgetCategory,
        limit: int | float,
        current_or_requested: int | float,
        message: str | None = None,
    ) -> None:
        self.category = category
        self.limit = limit
        self.current_or_requested = current_or_requested
        text = message or (
            f"Execution budget exceeded for {category.value!r}: "
            f"limit={limit}, requested_or_used={current_or_requested}."
        )
        super().__init__(text)


class ExecutionBudget(StrictSchema):
    """Per-run execution limits (`None` explicitly indicates unlimited)."""

    max_llm_calls: NonNegativeInt | None = None
    max_tokens_per_call: Annotated[int, Field(strict=True, ge=1)] | None = None
    max_pubmed_requests: NonNegativeInt | None = None
    max_run_seconds: float | None = Field(default=None, gt=0.0)

    @field_validator("max_run_seconds", mode="before")
    @classmethod
    def validate_finite_run_seconds(cls, value: object) -> object:
        """Reject boolean, zero, negative, NaN, and infinite run deadlines."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("max_run_seconds cannot be a boolean.")
        if isinstance(value, (int, float)) and (not math.isfinite(value) or value <= 0.0):
            raise ValueError("max_run_seconds must be a finite float > 0.")
        return value


class BudgetSnapshot(StrictSchema):
    """Read-only point-in-time snapshot of consumed and remaining run budgets."""

    llm_calls_used: NonNegativeInt
    llm_calls_remaining: NonNegativeInt | None
    pubmed_requests_used: NonNegativeInt
    pubmed_requests_remaining: NonNegativeInt | None
    max_tokens_per_call: Annotated[int, Field(strict=True, ge=1)] | None
    elapsed_seconds: float = Field(ge=0.0)
    run_seconds_remaining: float | None


class BudgetTracker:
    """Thread-safe atomic reservation tracker shared across components of a single run."""

    def __init__(
        self,
        budget: ExecutionBudget | None = None,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        tracer: RunTracer | None = None,
    ) -> None:
        self.budget = budget or ExecutionBudget()
        self._clock_fn = clock_fn
        self._tracer = tracer
        self._started_at: float = self._clock_fn()
        self._lock = threading.Lock()
        self._llm_calls_used: int = 0
        self._pubmed_requests_used: int = 0

    def _emit_exceeded(self, exc: BudgetExceededError) -> None:
        # Local import avoids circular dependency with observability.context at module import time.
        from evidenceflow.observability.context import get_active_span_id, get_active_tracer

        target_tracer = self._tracer if self._tracer is not None else get_active_tracer()
        if target_tracer is not None:
            target_tracer.record_event(
                TelemetryEventKind.BUDGET_EXCEEDED,
                component="BudgetTracker",
                status="blocked",
                parent_span_id=get_active_span_id(),
                error_type=type(exc).__name__,
                sanitized_error=str(exc),
                attributes={
                    "category": exc.category.value,
                    "limit": exc.limit,
                    "requested_or_used": exc.current_or_requested,
                },
            )

    def _check_deadline_unlocked(self) -> float:
        elapsed = max(0.0, float(self._clock_fn() - self._started_at))
        limit = self.budget.max_run_seconds
        if limit is not None and elapsed > limit:
            exc = BudgetExceededError(
                category=BudgetCategory.RUN_WALL_CLOCK,
                limit=limit,
                current_or_requested=round(elapsed, 6),
                message=(
                    f"Run wall-clock deadline exceeded: limit={limit}s, elapsed={elapsed:.3f}s."
                ),
            )
            raise exc
        return elapsed

    def check_deadline(self) -> float:
        """Verify the run wall-clock deadline has not expired; returns elapsed seconds."""
        try:
            with self._lock:
                return self._check_deadline_unlocked()
        except BudgetExceededError as exc:
            self._emit_exceeded(exc)
            raise

    def check_deadline_for_wait(self, wait_seconds: float) -> float:
        """Verify sleeping wait_seconds would remain within the wall-clock run deadline."""
        try:
            with self._lock:
                elapsed = self._check_deadline_unlocked()
                limit = self.budget.max_run_seconds
                projected = elapsed + max(0.0, wait_seconds)
                if limit is not None and projected > limit:
                    raise BudgetExceededError(
                        category=BudgetCategory.RUN_WALL_CLOCK,
                        limit=limit,
                        current_or_requested=round(projected, 6),
                        message=(
                            f"Run wall-clock deadline would be exceeded by {wait_seconds:.2f}s "
                            f"wait: limit={limit}s, elapsed={elapsed:.3f}s."
                        ),
                    )
                return elapsed
        except BudgetExceededError as exc:
            self._emit_exceeded(exc)
            raise

    def reserve_llm_call(self, *, max_tokens: int | None = None) -> int:
        """Atomically reserve one outbound LLM attempt (including retries); never refunds."""
        if max_tokens is not None and (isinstance(max_tokens, bool) or max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer when provided.")

        try:
            with self._lock:
                self._check_deadline_unlocked()

                token_limit = self.budget.max_tokens_per_call
                if token_limit is not None and max_tokens is not None and max_tokens > token_limit:
                    raise BudgetExceededError(
                        category=BudgetCategory.TOKENS_PER_CALL,
                        limit=token_limit,
                        current_or_requested=max_tokens,
                        message=(
                            f"Per-call token limit exceeded for "
                            f"{BudgetCategory.TOKENS_PER_CALL.value!r}: "
                            f"limit={token_limit}, requested={max_tokens}."
                        ),
                    )

                call_limit = self.budget.max_llm_calls
                if call_limit is not None and self._llm_calls_used + 1 > call_limit:
                    raise BudgetExceededError(
                        category=BudgetCategory.LLM_CALLS,
                        limit=call_limit,
                        current_or_requested=self._llm_calls_used + 1,
                        message=(
                            f"Execution budget exceeded for {BudgetCategory.LLM_CALLS.value!r}: "
                            f"limit={call_limit}, used={self._llm_calls_used}."
                        ),
                    )

                self._llm_calls_used += 1
                return self._llm_calls_used
        except BudgetExceededError as exc:
            self._emit_exceeded(exc)
            raise

    def reserve_pubmed_request(self) -> int:
        """Atomically reserve one outbound PubMed HTTP attempt; never refunds."""
        try:
            with self._lock:
                self._check_deadline_unlocked()

                req_limit = self.budget.max_pubmed_requests
                if req_limit is not None and self._pubmed_requests_used + 1 > req_limit:
                    raise BudgetExceededError(
                        category=BudgetCategory.PUBMED_REQUESTS,
                        limit=req_limit,
                        current_or_requested=self._pubmed_requests_used + 1,
                        message=(
                            f"Execution budget exceeded for "
                            f"{BudgetCategory.PUBMED_REQUESTS.value!r}: "
                            f"limit={req_limit}, used={self._pubmed_requests_used}."
                        ),
                    )

                self._pubmed_requests_used += 1
                return self._pubmed_requests_used
        except BudgetExceededError as exc:
            self._emit_exceeded(exc)
            raise

    def snapshot(self) -> BudgetSnapshot:
        """Return a thread-safe read-only snapshot of budget consumption and remaining room."""
        with self._lock:
            elapsed = max(0.0, float(self._clock_fn() - self._started_at))
            llm_used = self._llm_calls_used
            pm_used = self._pubmed_requests_used
            llm_limit = self.budget.max_llm_calls
            pm_limit = self.budget.max_pubmed_requests
            sec_limit = self.budget.max_run_seconds
            return BudgetSnapshot(
                llm_calls_used=llm_used,
                llm_calls_remaining=max(0, llm_limit - llm_used) if llm_limit is not None else None,
                pubmed_requests_used=pm_used,
                pubmed_requests_remaining=(
                    max(0, pm_limit - pm_used) if pm_limit is not None else None
                ),
                max_tokens_per_call=self.budget.max_tokens_per_call,
                elapsed_seconds=elapsed,
                run_seconds_remaining=(
                    max(0.0, sec_limit - elapsed) if sec_limit is not None else None
                ),
            )
