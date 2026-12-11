"""Targeted adversarial regression tests for M7.3 fixes."""

import asyncio
import json
import threading
import urllib.parse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from evidenceflow.agents import SearchRetrievalAgent
from evidenceflow.core import GroqClient, LLMRequestError, LLMTransientError
from evidenceflow.observability import (
    BudgetCategory,
    BudgetExceededError,
    BudgetTracker,
    ExecutionBudget,
    InMemoryTraceSink,
    LLMCallMetadata,
    RunTracer,
    TelemetryEventKind,
    execution_context,
    get_active_budget,
    get_active_span_id,
    get_active_tracer,
    span_context,
)
from evidenceflow.orchestration import ResearchOrchestrator
from evidenceflow.retrieval import (
    PubMedClient,
    PubMedSearchQuery,
    load_synthetic_dataset,
)
from evidenceflow.schemas import (
    ResearchRequest,
    RetrievalCompleteness,
    RetrievalResult,
    SourceRetrievalStatus,
    SourceType,
    WorkflowStatus,
)

SYNTHETIC_DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")

_ESEARCH_TWO_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    "<eSearchResult><Count>2</Count><IdList><Id>920001</Id><Id>920002</Id></IdList>"
    "</eSearchResult>\n"
)

_ESEARCH_PAGE_1_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    "<eSearchResult><Count>2</Count><IdList><Id>920001</Id></IdList></eSearchResult>\n"
)

_ESEARCH_ZERO_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n<eSearchResult><Count>0</Count><IdList />'
    "</eSearchResult>"
)

_EFETCH_920001_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>920001</PMID><Article>"
    "<Journal><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue>"
    "<ISOAbbreviation>Cardio J</ISOAbbreviation></Journal>"
    "<ArticleTitle>Metformin randomized trial for cardiovascular outcomes</ArticleTitle>"
    "<Abstract><AbstractText>This randomized controlled trial enrolled 200 adults with "
    "type 2 diabetes, randomized equally to metformin or placebo. The primary outcome was "
    "cardiovascular events over 24 months (HR 0.74, 95% CI 0.60-0.91, p = 0.01)."
    "</AbstractText></Abstract>"
    "<PublicationTypeList><PublicationType>Randomized Controlled Trial"
    "</PublicationType></PublicationTypeList>"
    "</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>\n"
)


def _fixed_now() -> datetime:
    return datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)


def _default_request(*, sources: list[SourceType] | None = None) -> ResearchRequest:
    return ResearchRequest(
        question=(
            "Does metformin reduce major adverse cardiovascular events "
            "in adults with type 2 diabetes?"
        ),
        population="adults with type 2 diabetes",
        intervention="metformin",
        outcomes=["cardiovascular events"],
        requested_sources=sources or [SourceType.SYNTHETIC],
    )


def _groq_ok(payload: dict[str, Any], *, usage: dict[str, int] | None = None) -> str:
    body: dict[str, Any] = {
        "model": "llama-3.3-70b-versatile",
        "choices": [{"message": {"content": json.dumps(payload)}}],
    }
    if usage is not None:
        body["usage"] = usage
    return json.dumps(body)


# ---------------------------------------------------------------------------
# 1. Groq Retry Telemetry
# ---------------------------------------------------------------------------


def test_groq_two_transient_failures_then_success_emit_three_distinct_attempt_events() -> None:
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-groq-retry-ok", correlation_id="corr-retry-ok", sinks=[sink])
    clock_val = 10.0

    def clock_fn() -> float:
        return clock_val

    def sleep_fn(seconds: float) -> None:
        nonlocal clock_val
        clock_val += seconds

    attempts = 0
    captured_callbacks: list[LLMCallMetadata] = []

    def flaky_transport(_u: str, _h: dict[str, str], _b: bytes, _t: float) -> tuple[int, str]:
        nonlocal attempts, clock_val
        attempts += 1
        clock_val += 0.05 * attempts
        if attempts == 1:
            raise LLMTransientError("socket reset")
        if attempts == 2:
            return 503, '{"error": "service busy"}'
        return 200, _groq_ok({"ok": True}, usage={"prompt_tokens": 20, "total_tokens": 30})

    client = GroqClient(
        api_key="gsk_retry_ok",
        max_retries=2,
        backoff_base_seconds=0.1,
        transport=flaky_transport,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
        call_metadata_callback=captured_callbacks.append,
        tracer=tracer,
    )

    with tracer.span("TestAgent") as parent_id, execution_context(tracer=tracer, span_id=parent_id):
        raw, meta = client.generate_text_with_metadata("sys", "usr")

    assert '"ok"' in raw
    assert attempts == 3
    assert len(captured_callbacks) == 1
    assert meta.retry_count == 2
    assert meta.usage_available is True
    assert meta.prompt_tokens == 20
    assert meta.completion_tokens is None
    assert meta.total_tokens == 30

    llm_events = [ev for ev in sink.events() if ev.kind is TelemetryEventKind.LLM_CALLED]
    assert len(llm_events) == 3
    assert [ev.status for ev in llm_events] == ["retrying", "retrying", "succeeded"]
    assert [ev.attributes.get("attempt") for ev in llm_events] == [1, 2, 3]
    assert all(ev.run_id == "run-groq-retry-ok" for ev in llm_events)
    assert all(ev.correlation_id == "corr-retry-ok" for ev in llm_events)
    assert all(ev.parent_span_id == parent_id for ev in llm_events)
    assert llm_events[0].error_type == "LLMTransientError"
    assert llm_events[1].attributes.get("http_status") == 503
    assert llm_events[0].attributes.get("usage_available") is False
    assert llm_events[1].attributes.get("usage_available") is False
    assert llm_events[2].attributes.get("total_tokens") == 30


def test_groq_terminal_http_failure_and_retry_exhaustion_events() -> None:
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-groq-fail", sinks=[sink])

    def terminal_400(_u: str, _h: dict[str, str], _b: bytes, _t: float) -> tuple[int, str]:
        return 400, '{"error": "bad payload"}'

    c400 = GroqClient(api_key="gsk_400", transport=terminal_400, tracer=tracer)
    with pytest.raises(LLMRequestError):
        c400.generate_text("s", "u")

    events_400 = [ev for ev in sink.events() if ev.kind is TelemetryEventKind.LLM_CALLED]
    assert len(events_400) == 1
    assert events_400[0].status == "failed"
    assert events_400[0].attributes.get("attempt") == 1
    assert events_400[0].error_type == "LLMRequestError"

    # Retry exhaustion: 3 attempts all 503 -> 2 retrying + 1 failed event (no duplicates).
    sink_ex = InMemoryTraceSink()
    tracer_ex = RunTracer("run-groq-exhaust", sinks=[sink_ex])
    c_exhaust = GroqClient(
        api_key="gsk_503",
        max_retries=2,
        backoff_base_seconds=0.0,
        sleep_fn=lambda _s: None,
        transport=lambda _u, _h, _b, _t: (503, '{"error": "down"}'),
        tracer=tracer_ex,
    )
    with pytest.raises(LLMTransientError):
        c_exhaust.generate_text("s", "u")

    events_ex = [ev for ev in sink_ex.events() if ev.kind is TelemetryEventKind.LLM_CALLED]
    assert len(events_ex) == 3
    assert [ev.status for ev in events_ex] == ["retrying", "retrying", "failed"]
    assert [ev.attributes.get("attempt") for ev in events_ex] == [1, 2, 3]


def test_groq_budget_exhaustion_before_retry_does_not_call_transport() -> None:
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-retry-budget-cap", sinks=[sink])
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=2), tracer=tracer)
    transport_calls = 0

    def always_503(_u: str, _h: dict[str, str], _b: bytes, _t: float) -> tuple[int, str]:
        nonlocal transport_calls
        transport_calls += 1
        return 503, '{"error": "unavailable"}'

    client = GroqClient(
        api_key="gsk_cap",
        max_retries=3,
        backoff_base_seconds=0.0,
        sleep_fn=lambda _s: None,
        transport=always_503,
        budget=budget,
        tracer=tracer,
    )

    with pytest.raises(BudgetExceededError) as exc_info:
        client.generate_text("s", "u")

    assert exc_info.value.category is BudgetCategory.LLM_CALLS
    assert transport_calls == 2
    assert budget.snapshot().llm_calls_used == 2
    llm_events = [ev for ev in sink.events() if ev.kind is TelemetryEventKind.LLM_CALLED]
    assert [ev.status for ev in llm_events] == ["retrying", "retrying"]
    assert any(ev.kind is TelemetryEventKind.BUDGET_EXCEEDED for ev in sink.events())


def test_groq_concurrent_runs_and_last_call_metadata_compatibility() -> None:
    """Shared GroqClient keeps returned metadata & RunTracer isolated across concurrent runs."""
    sink_a = InMemoryTraceSink()
    sink_b = InMemoryTraceSink()
    tracer_a = RunTracer("run-llm-A", correlation_id="corr-A", sinks=[sink_a])
    tracer_b = RunTracer("run-llm-B", correlation_id="corr-B", sinks=[sink_b])

    barrier = threading.Barrier(2)
    a_attempts = 0
    b_attempts = 0
    lock = threading.Lock()

    def shared_transport(
        _u: str, _h: dict[str, str], body_bytes: bytes, _t: float
    ) -> tuple[int, str]:
        nonlocal a_attempts, b_attempts
        tag = json.loads(body_bytes.decode("utf-8"))["messages"][1]["content"]
        if tag == "A":
            with lock:
                a_attempts += 1
                n = a_attempts
            if n == 1:
                barrier.wait(timeout=2.0)
                return 503, "retry A"
            return 200, _groq_ok({"tag": "A"}, usage={"prompt_tokens": 11, "total_tokens": 15})
        with lock:
            b_attempts += 1
            n = b_attempts
        if n == 1:
            barrier.wait(timeout=2.0)
            return 503, "retry B"
        return 200, _groq_ok({"tag": "B"})  # No usage -> stays unavailable!

    shared_client = GroqClient(
        api_key="gsk_shared_conc",
        max_retries=1,
        backoff_base_seconds=0.0,
        sleep_fn=lambda _s: None,
        transport=shared_transport,
    )

    out_meta: dict[str, LLMCallMetadata] = {}

    def run_worker(name: str, tracer: RunTracer) -> None:
        with (
            execution_context(tracer=tracer),
            tracer.span(f"Span-{name}") as sid,
            execution_context(span_id=sid),
        ):
            _, meta = shared_client.generate_text_with_metadata("sys", name)
            out_meta[name] = meta

    t_a = threading.Thread(target=run_worker, args=("A", tracer_a))
    t_b = threading.Thread(target=run_worker, args=("B", tracer_b))
    t_a.start()
    t_b.start()
    t_a.join(timeout=3.0)
    t_b.join(timeout=3.0)

    assert out_meta["A"].usage_available is True and out_meta["A"].total_tokens == 15
    assert out_meta["B"].usage_available is False and out_meta["B"].total_tokens is None
    assert shared_client.last_call_metadata is not None

    events_a = [ev for ev in sink_a.events() if ev.kind is TelemetryEventKind.LLM_CALLED]
    events_b = [ev for ev in sink_b.events() if ev.kind is TelemetryEventKind.LLM_CALLED]
    assert [ev.status for ev in events_a] == ["retrying", "succeeded"]
    assert [ev.status for ev in events_b] == ["retrying", "succeeded"]
    assert all(ev.run_id == "run-llm-A" and ev.correlation_id == "corr-A" for ev in events_a)
    assert all(ev.run_id == "run-llm-B" and ev.correlation_id == "corr-B" for ev in events_b)

    sum_a = tracer_a.build_summary(final_status=WorkflowStatus.AWAITING_APPROVAL)
    sum_b = tracer_b.build_summary(final_status=WorkflowStatus.AWAITING_APPROVAL)
    assert sum_a.llm_usage_available is True and sum_a.total_tokens == 15
    assert sum_b.llm_usage_available is False and sum_b.total_tokens is None


# ---------------------------------------------------------------------------
# 2. PubMed Actual Request-Start Pacing & Concurrency
# ---------------------------------------------------------------------------


def test_pubmed_dispatch_gate_prevents_preemption_overtaking_and_response_serialization() -> None:
    """PubMedDispatchTransport keeps FIFO dispatch order even when thread 2 queues mid-wait."""
    clock_lock = threading.Lock()
    current_clock = 100.0
    dispatch_timestamps: list[tuple[str, float]] = []
    # Barrier inside completion thunks proves response reading runs concurrently outside lock!
    response_barrier = threading.Barrier(2)
    req0_sleeping = threading.Event()
    req1_started_after_sleep_entry = threading.Event()
    req0_sleep_calls = 0

    def clock_fn() -> float:
        with clock_lock:
            return current_clock

    class _ConcurrentResponseTransport:
        def begin_dispatch(self, url: str, timeout_seconds: float) -> Callable[[], tuple[int, str]]:
            del timeout_seconds
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("term", [""])[0]
            with clock_lock:
                dispatch_timestamps.append((q, current_clock))

            def _finish() -> tuple[int, str]:
                if q in {"req0", "req1"}:
                    response_barrier.wait(timeout=2.0)
                return 200, _ESEARCH_ZERO_XML

            return _finish

    client = PubMedClient(
        min_request_interval_seconds=0.11,
        transport=_ConcurrentResponseTransport(),
        clock_fn=clock_fn,
    )

    def sleep_fn(seconds: float) -> None:
        nonlocal req0_sleep_calls, current_clock
        is_req0_sleep = False
        with clock_lock:
            req0_sleep_calls += 1
            if req0_sleep_calls == 1:
                is_req0_sleep = True
        if is_req0_sleep:
            # _dispatch_cond is released here; let req1 enter search() and block on wait().
            req0_sleeping.set()
            assert req1_started_after_sleep_entry.wait(timeout=2.0)
            while True:
                with client._dispatch_cond:
                    if client._next_ticket >= 3:
                        break
            # Re-acquiring _dispatch_cond above succeeded only once req1 blocked inside cond.wait().
            # Simulate scheduling preemption delay before req0 resumes to begin_dispatch().
            with clock_lock:
                current_clock += seconds + 0.08
            return
        with clock_lock:
            current_clock += seconds

    client.sleep_fn = sleep_fn

    # Warm up ticket 0 so req0 (ticket 1) enters sleep_fn while req1 (ticket 2) queues.
    client.search(PubMedSearchQuery(query="warmup"))
    assert len(dispatch_timestamps) == 1

    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            if idx == 1:
                assert req0_sleeping.wait(timeout=2.0)
                req1_started_after_sleep_entry.set()
            client.search(PubMedSearchQuery(query=f"req{idx}"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t0 = threading.Thread(target=worker, args=(0,))
    t1 = threading.Thread(target=worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=3.0)
    t1.join(timeout=3.0)

    assert not errors
    assert [tag for tag, _ in dispatch_timestamps] == ["warmup", "req0", "req1"]
    assert dispatch_timestamps[1][1] - dispatch_timestamps[0][1] >= 0.11 - 1e-9
    assert dispatch_timestamps[2][1] - dispatch_timestamps[1][1] >= 0.11 - 1e-9


def test_pubmed_dispatch_exception_unblocks_waiting_threads_and_gate_stays_usable() -> None:
    """Exceptions in begin_dispatch() or clock_fn() still advance _dispatch_turn cleanly."""
    from evidenceflow.retrieval import PubMedTransientError

    clock_lock = threading.Lock()
    current_clock = 10.0
    t0_in_sleep = threading.Event()
    t1_ready = threading.Event()
    seen_queries: list[str] = []

    def clock_fn() -> float:
        with clock_lock:
            return current_clock

    class _FailingFirstDispatchTransport:
        def begin_dispatch(self, url: str, timeout_seconds: float) -> Callable[[], tuple[int, str]]:
            del timeout_seconds
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("term", [""])[0]
            with clock_lock:
                seen_queries.append(q)
            if q == "boom":
                raise PubMedTransientError("simulated connect reset in begin_dispatch")
            return lambda: (200, _ESEARCH_ZERO_XML)

    client = PubMedClient(
        min_request_interval_seconds=0.11,
        max_retries=0,
        transport=_FailingFirstDispatchTransport(),
        clock_fn=clock_fn,
    )

    sleep_num = 0

    def sleep_fn(seconds: float) -> None:
        nonlocal sleep_num, current_clock
        sleep_num += 1
        if sleep_num == 1:
            t0_in_sleep.set()
            assert t1_ready.wait(timeout=2.0)
            while True:
                with client._dispatch_cond:
                    if client._next_ticket >= 3:
                        break
        with clock_lock:
            current_clock += seconds

    client.sleep_fn = sleep_fn
    client.search(PubMedSearchQuery(query="seed"))

    t0_exc: list[Exception] = []
    t1_exc: list[Exception] = []

    def failing_caller() -> None:
        try:
            client.search(PubMedSearchQuery(query="boom"))
        except Exception as exc:  # noqa: BLE001
            t0_exc.append(exc)

    def waiting_caller() -> None:
        try:
            assert t0_in_sleep.wait(timeout=2.0)
            t1_ready.set()
            client.search(PubMedSearchQuery(query="after_boom"))
        except Exception as exc:  # noqa: BLE001
            t1_exc.append(exc)

    t0 = threading.Thread(target=failing_caller)
    t1 = threading.Thread(target=waiting_caller)
    t0.start()
    t1.start()
    t0.join(timeout=3.0)
    t1.join(timeout=3.0)

    assert len(t0_exc) == 1 and isinstance(t0_exc[0], PubMedTransientError)
    assert not t1_exc
    assert seen_queries == ["seed", "boom", "after_boom"]

    # Subsequent call succeeds cleanly; gate remains healthy.
    followup = client.search(PubMedSearchQuery(query="healthy_again"))
    assert followup.total_matching_count == 0
    assert seen_queries == ["seed", "boom", "after_boom", "healthy_again"]

    # Also verify a clock_fn() failure during cleanup does not strand _dispatch_turn.
    fail_clock = {"calls": 0}

    def flaky_clock() -> float:
        fail_clock["calls"] += 1
        # Succeed on initial calls and fail inside try block + cleanup for first post-setup call.
        if fail_clock["calls"] in {3, 4}:
            raise RuntimeError("clock failure")
        return 20.0

    flaky_client = PubMedClient(
        min_request_interval_seconds=0.0,
        max_retries=0,
        transport=_FailingFirstDispatchTransport(),
        clock_fn=flaky_clock,
    )
    with pytest.raises(RuntimeError, match="clock failure"):
        flaky_client.search(PubMedSearchQuery(query="clock_boom"))
    # Next request advances without hanging even though cleanup clock_fn() also failed.
    assert flaky_client.search(PubMedSearchQuery(query="post_clock_boom")).total_matching_count == 0


def test_pubmed_multiple_waiting_threads_and_retry_pacing() -> None:
    """Four concurrent threads plus transient retries strictly maintain FIFO order & spacing."""
    clock_lock = threading.Lock()
    current_clock = 50.0
    dispatches: list[tuple[str, float]] = []
    attempts_per_query: dict[str, int] = {}

    def clock_fn() -> float:
        with clock_lock:
            return current_clock

    def sleep_fn(seconds: float) -> None:
        with clock_lock:
            nonlocal current_clock
            current_clock += seconds

    class _RetryDispatchTransport:
        def begin_dispatch(self, url: str, timeout_seconds: float) -> Callable[[], tuple[int, str]]:
            del timeout_seconds
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("term", [""])[0]
            with clock_lock:
                cnt = attempts_per_query.get(q, 0) + 1
                attempts_per_query[q] = cnt
                dispatches.append((f"{q}#{cnt}", current_clock))

            def _finish() -> tuple[int, str]:
                if q == "w0" and cnt == 1:
                    return 429, "rate limited"
                return 200, _ESEARCH_ZERO_XML

            return _finish

    client = PubMedClient(
        min_request_interval_seconds=0.11,
        max_retries=1,
        backoff_base_seconds=0.05,
        transport=_RetryDispatchTransport(),
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
    )

    start_barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            start_barrier.wait(timeout=2.0)
            client.search(PubMedSearchQuery(query=f"w{idx}"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=4.0)

    assert not errors
    # 4 initial searches + 1 retry on w0 == 5 total dispatches, every gap >= 0.11s.
    assert len(dispatches) == 5
    for idx in range(1, len(dispatches)):
        assert dispatches[idx][1] - dispatches[idx - 1][1] >= 0.11 - 1e-9


# ---------------------------------------------------------------------------
# 3. PubMed Wall-Clock Budget Propagation
# ---------------------------------------------------------------------------


def test_pubmed_wall_clock_expiration_always_propagates_across_search_phases() -> None:
    wall_t = 0.0

    def clock_fn() -> float:
        return wall_t

    client = PubMedClient(
        transport=lambda _u, _t: (200, _ESEARCH_ZERO_XML),
        max_retries=0,
        sleep_fn=lambda _s: None,
    )

    # 3a. Expired before first batch -> raises RUN_WALL_CLOCK.
    wall_t = 0.0
    b_before = BudgetTracker(ExecutionBudget(max_run_seconds=1.0), clock_fn=clock_fn)
    wall_t = 2.0
    with execution_context(budget=b_before), pytest.raises(BudgetExceededError) as exc1:
        client.search(PubMedSearchQuery(query="metformin", page_size=1))
    assert exc1.value.category is BudgetCategory.RUN_WALL_CLOCK

    # 3b. Expired after partial ESearch page 1 -> raises RUN_WALL_CLOCK.
    wall_t = 0.0

    def esearch_expire_transport(url: str, _timeout: float) -> tuple[int, str]:
        nonlocal wall_t
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if qs["retstart"] == ["0"]:
            wall_t = 2.0
            return 200, _ESEARCH_PAGE_1_XML
        raise AssertionError("page 2 transport must not run after deadline")

    c_page = PubMedClient(
        transport=esearch_expire_transport, max_retries=0, sleep_fn=lambda _: None
    )
    b_page = BudgetTracker(ExecutionBudget(max_run_seconds=1.0), clock_fn=clock_fn)
    with execution_context(budget=b_page), pytest.raises(BudgetExceededError) as exc2:
        c_page.search(PubMedSearchQuery(query="metformin", max_results=2, page_size=1))
    assert exc2.value.category is BudgetCategory.RUN_WALL_CLOCK

    # 3c. Expired after partial EFetch batch 1 -> raises RUN_WALL_CLOCK (not swallowed!).
    wall_t = 0.0

    def efetch_expire_transport(url: str, _timeout: float) -> tuple[int, str]:
        nonlocal wall_t
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if parsed.path.endswith("esearch.fcgi"):
            return 200, _ESEARCH_TWO_XML
        if qs["id"][0] == "920001":
            wall_t = 2.0
            return 200, _EFETCH_920001_XML
        raise AssertionError("batch 2 transport must not run after deadline")

    c_ef = PubMedClient(transport=efetch_expire_transport, max_retries=0, sleep_fn=lambda _: None)
    b_ef = BudgetTracker(ExecutionBudget(max_run_seconds=1.0), clock_fn=clock_fn)
    with execution_context(budget=b_ef), pytest.raises(BudgetExceededError) as exc3:
        c_ef.search(PubMedSearchQuery(query="metformin", max_results=2, page_size=1))
    assert exc3.value.category is BudgetCategory.RUN_WALL_CLOCK

    # 3d. Ordinary HTTP 500 batch failure still yields partial report when deadline not expired.
    wall_t = 0.0

    def ordinary_fail_transport(url: str, _timeout: float) -> tuple[int, str]:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if parsed.path.endswith("esearch.fcgi"):
            return 200, _ESEARCH_TWO_XML
        if qs["id"][0] == "920001":
            return 200, _EFETCH_920001_XML
        return 500, "ordinary batch error"

    c_partial = PubMedClient(
        transport=ordinary_fail_transport, max_retries=0, sleep_fn=lambda _: None
    )
    b_ok = BudgetTracker(ExecutionBudget(max_run_seconds=60.0), clock_fn=clock_fn)
    with execution_context(budget=b_ok):
        partial_rep = c_partial.search(
            PubMedSearchQuery(query="metformin", max_results=2, page_size=1)
        )
    assert len(partial_rep.records) == 1
    assert partial_rep.records[0].source_id == "PMID:920001"
    assert len(partial_rep.batch_errors) == 1


# ---------------------------------------------------------------------------
# 4. BudgetExceeded Telemetry Context Resolution
# ---------------------------------------------------------------------------


def test_budget_exceeded_context_tracer_span_precedence_and_concurrency() -> None:
    # 4a. Tracker WITHOUT constructor tracer resolves active run tracer and parent_span_id.
    sink = InMemoryTraceSink()
    run_tracer = RunTracer("run-ctx-budget", correlation_id="corr-ctx", sinks=[sink])
    tracker = BudgetTracker(ExecutionBudget(max_llm_calls=0))

    with (
        execution_context(tracer=run_tracer, budget=tracker, isolate=True),
        run_tracer.span("EligibilityStage") as stage_span,
        span_context(stage_span),
        pytest.raises(BudgetExceededError),
    ):
        tracker.reserve_llm_call()

    exceeded_events = [ev for ev in sink.events() if ev.kind is TelemetryEventKind.BUDGET_EXCEEDED]
    assert len(exceeded_events) == 1
    assert exceeded_events[0].run_id == "run-ctx-budget"
    assert exceeded_events[0].correlation_id == "corr-ctx"
    assert exceeded_events[0].parent_span_id == stage_span

    # 4b. Explicit tracer precedence: emits only once on explicit tracer (no duplicate event).
    explicit_sink = InMemoryTraceSink()
    explicit_tracer = RunTracer("run-explicit", sinks=[explicit_sink])
    other_sink = InMemoryTraceSink()
    other_tracer = RunTracer("run-other", sinks=[other_sink])
    explicit_tracker = BudgetTracker(ExecutionBudget(max_llm_calls=0), tracer=explicit_tracer)

    with (
        execution_context(tracer=other_tracer),
        explicit_tracer.span("StageX") as sx,
        span_context(sx),
        pytest.raises(BudgetExceededError),
    ):
        explicit_tracker.reserve_llm_call()

    assert (
        len([e for e in explicit_sink.events() if e.kind is TelemetryEventKind.BUDGET_EXCEEDED])
        == 1
    )
    assert not other_sink.events()

    # 4c. Outside execution context without tracer -> raises cleanly without error.
    bare_tracker = BudgetTracker(ExecutionBudget(max_pubmed_requests=0))
    with pytest.raises(BudgetExceededError):
        bare_tracker.reserve_pubmed_request()

    # 4d. Concurrent independent runs stay isolated.
    s1, s2 = InMemoryTraceSink(), InMemoryTraceSink()
    t1, t2 = RunTracer("conc-1", sinks=[s1]), RunTracer("conc-2", sinks=[s2])

    def conc_worker(tr: RunTracer) -> None:
        bt = BudgetTracker(ExecutionBudget(max_llm_calls=0))
        with (
            execution_context(tracer=tr, budget=bt, isolate=True),
            pytest.raises(BudgetExceededError),
        ):
            bt.reserve_llm_call()

    th1 = threading.Thread(target=conc_worker, args=(t1,))
    th2 = threading.Thread(target=conc_worker, args=(t2,))
    th1.start()
    th2.start()
    th1.join(timeout=2.0)
    th2.join(timeout=2.0)

    e1 = [e for e in s1.events() if e.kind is TelemetryEventKind.BUDGET_EXCEEDED]
    e2 = [e for e in s2.events() if e.kind is TelemetryEventKind.BUDGET_EXCEEDED]
    assert len(e1) == 1 and e1[0].run_id == "conc-1"
    assert len(e2) == 1 and e2[0].run_id == "conc-2"


# ---------------------------------------------------------------------------
# 5. Nested Execution-Context Isolation, Thread Reuse & Async Tasks
# ---------------------------------------------------------------------------


def test_nested_orchestrator_isolation_thread_reuse_exceptions_and_asyncio() -> None:
    dataset = load_synthetic_dataset(SYNTHETIC_DATASET_PATH).records
    syn001 = [r for r in dataset if r.source_id == "SYN001"]

    class _NestedTriggerRetrievalAgent:
        def __init__(self, on_retrieve: Callable[[], None]) -> None:
            self._on_retrieve = on_retrieve

        def retrieve(self, request: ResearchRequest) -> RetrievalResult:
            del request
            self._on_retrieve()
            return RetrievalResult(
                records=syn001,
                source_statuses={SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED},
                completeness=RetrievalCompleteness.COMPLETE,
                query_info={"search_date_utc": "2026-07-01T12:00:00Z"},
            )

    observed_inner_tracer: list[RunTracer | None] = []
    observed_inner_budget: list[BudgetTracker | None] = []

    class _InspectingInnerRetrieval:
        def retrieve(self, request: ResearchRequest) -> RetrievalResult:
            del request
            observed_inner_tracer.append(get_active_tracer())
            observed_inner_budget.append(get_active_budget())
            return RetrievalResult(
                records=syn001,
                source_statuses={SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED},
                completeness=RetrievalCompleteness.COMPLETE,
                query_info={"search_date_utc": "2026-07-01T12:00:00Z"},
            )

    inner_orch = ResearchOrchestrator(
        retrieval_agent=_InspectingInnerRetrieval(),
        now_fn=_fixed_now,
    )

    # 5a. Instrumented outer run -> uninstrumented nested run inherits NOTHING.
    outer_sink = InMemoryTraceSink()
    outer_tracer = RunTracer("outer-run", sinks=[outer_sink], now_fn=_fixed_now)
    outer_budget = BudgetTracker(ExecutionBudget(max_llm_calls=5), tracer=outer_tracer)

    def invoke_uninstrumented_inner() -> None:
        assert get_active_tracer() is outer_tracer
        assert get_active_budget() is outer_budget
        res = inner_orch.run(_default_request(), run_id="inner-bare")
        assert res.status is WorkflowStatus.AWAITING_APPROVAL
        # Outer context restored immediately after inner run completes.
        assert get_active_tracer() is outer_tracer
        assert get_active_budget() is outer_budget

    outer_orch = ResearchOrchestrator(
        retrieval_agent=_NestedTriggerRetrievalAgent(invoke_uninstrumented_inner),
        now_fn=_fixed_now,
    )
    outer_report = outer_orch.run(
        _default_request(),
        run_id="outer-run",
        tracer=outer_tracer,
        budget=outer_budget,
    )
    assert outer_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert observed_inner_tracer == [None]
    assert observed_inner_budget == [None]
    assert outer_budget.snapshot().llm_calls_used == 0
    assert all(ev.run_id == "outer-run" for ev in outer_sink.events())
    assert get_active_tracer() is None and get_active_budget() is None

    # 5b. Uninstrumented outer run -> instrumented nested run restores None after exit.
    nested_sink = InMemoryTraceSink()
    nested_tracer = RunTracer("nested-inst", sinks=[nested_sink], now_fn=_fixed_now)
    nested_budget = BudgetTracker(ExecutionBudget(max_llm_calls=3), tracer=nested_tracer)

    def invoke_instrumented_inner() -> None:
        assert get_active_tracer() is None
        res = inner_orch.run(
            _default_request(),
            run_id="nested-inst",
            tracer=nested_tracer,
            budget=nested_budget,
        )
        assert res.status is WorkflowStatus.AWAITING_APPROVAL
        assert get_active_tracer() is None
        assert get_active_budget() is None

    bare_outer = ResearchOrchestrator(
        retrieval_agent=_NestedTriggerRetrievalAgent(invoke_instrumented_inner),
        now_fn=_fixed_now,
    )
    bare_outer.run(_default_request(), run_id="bare-outer")
    assert all(ev.run_id == "nested-inst" for ev in nested_sink.events())
    assert len(observed_inner_tracer) == 2 and observed_inner_tracer[-1] is nested_tracer

    # 5c. Exception during nested isolated execution still restores outer context.
    class _ExplodingRetrieval:
        def retrieve(self, request: ResearchRequest) -> RetrievalResult:
            del request
            raise RuntimeError("inner failure")

    # Orchestrator catches unexpected agent exceptions inside _run_scoped and transitions to FAILED,
    # while explicit execution_context(isolate=True) resets even unhandled exceptions.
    with (
        execution_context(tracer=outer_tracer, budget=outer_budget, span_id="out-s"),
        pytest.raises(ValueError),
        execution_context(tracer=None, budget=None, span_id=None, isolate=True),
    ):
        assert get_active_tracer() is None
        assert get_active_budget() is None
        assert get_active_span_id() is None
        raise ValueError("isolated boom")
    assert get_active_tracer() is None
    assert get_active_budget() is None

    failing_inner = ResearchOrchestrator(
        retrieval_agent=_ExplodingRetrieval(), now_fn=_fixed_now
    ).run(_default_request(), run_id="fail-inner")
    assert failing_inner.status is WorkflowStatus.FAILED

    # 5d. ThreadPoolExecutor reuse across instrumented and uninstrumented runs.
    plain_orch = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=SYNTHETIC_DATASET_PATH),
        now_fn=_fixed_now,
    )

    def pool_job(idx: int) -> tuple[str, list[Any]]:
        if idx % 2 == 0:
            s = InMemoryTraceSink()
            tr = RunTracer(f"pool-{idx}", sinks=[s], now_fn=_fixed_now)
            rep = plain_orch.run(_default_request(), run_id=f"pool-{idx}", tracer=tr)
            assert rep.status is WorkflowStatus.AWAITING_APPROVAL
            assert get_active_tracer() is None
            return f"pool-{idx}", s.events()
        rep = plain_orch.run(_default_request(), run_id=f"pool-{idx}")
        assert rep.status is WorkflowStatus.AWAITING_APPROVAL
        assert get_active_tracer() is None
        return f"pool-{idx}", []

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [f.result() for f in [pool.submit(pool_job, i) for i in range(6)]]
    for run_label, evs in results:
        assert all(ev.run_id == run_label for ev in evs)

    # 5e. Asyncio task isolation with nested isolate=True reset.
    async def async_checks() -> None:
        s_a, s_b = InMemoryTraceSink(), InMemoryTraceSink()
        t_a, t_b = RunTracer("async-A", sinks=[s_a]), RunTracer("async-B", sinks=[s_b])

        async def task(tr: RunTracer, nested_bare: bool) -> str | None:
            with execution_context(tracer=tr, isolate=True):
                await asyncio.sleep(0.01)
                if nested_bare:
                    with execution_context(isolate=True):
                        assert get_active_tracer() is None
                active = get_active_tracer()
                assert active is tr
                return active.run_id if active else None

        res = await asyncio.gather(task(t_a, True), task(t_b, False))
        assert list(res) == ["async-A", "async-B"]

    asyncio.run(async_checks())
    assert get_active_tracer() is None
