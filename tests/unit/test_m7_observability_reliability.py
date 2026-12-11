"""Unit tests for M7.2 core telemetry, trace sinks, budgets, sanitization, and Groq usage."""

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from evidenceflow.core import GroqClient, LLMResponseError
from evidenceflow.observability import (
    OMITTED_PAYLOAD_PLACEHOLDER,
    REDACTED_PLACEHOLDER,
    BudgetCategory,
    BudgetExceededError,
    BudgetTracker,
    DeliveryTelemetrySummary,
    ExecutionBudget,
    InMemoryTraceSink,
    JsonlFileTraceSink,
    LLMCallMetadata,
    ResearchFunnelMetrics,
    RunTelemetrySummary,
    RunTracer,
    TelemetryEventKind,
    TraceEvent,
    redact_secrets_text,
    sanitize_attributes,
)
from evidenceflow.schemas import DeliveryStatus, RetrievalCompleteness, StrictSchema, WorkflowStatus

FIXED_UTC = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


class _StructuredProbe(StrictSchema):
    answer: str


# ---------------------------------------------------------------------------
# Telemetry Models
# ---------------------------------------------------------------------------


def test_m7_2_telemetry_models_validation_and_utc_normalization() -> None:
    assert {k.value for k in TelemetryEventKind} == {
        "run_started",
        "run_finished",
        "state_transition",
        "agent_started",
        "agent_finished",
        "tool_invoked",
        "llm_called",
        "research_metrics",
        "delivery_event",
        "budget_exceeded",
        "error_recorded",
    }

    offset_tz = timezone(timedelta(hours=5, minutes=30))
    ev = TraceEvent(
        event_id="ev-1",
        run_id="run-1",
        correlation_id="corr-1",
        parent_span_id="parent-span",
        span_id="span-1",
        kind=TelemetryEventKind.AGENT_FINISHED,
        component="EligibilityAgent",
        timestamp=datetime(2026, 12, 10, 17, 30, tzinfo=offset_tz),
        duration_ms=12.5,
        status="succeeded",
        attributes={"records": 8},
    )
    assert ev.timestamp.tzinfo == timezone.utc
    assert ev.timestamp.hour == 12
    assert ev.duration_ms == 12.5
    assert ev.parent_span_id == "parent-span"

    # Naive datetime, negative/NaN/bool duration, and extra fields rejected
    with pytest.raises(ValidationError):
        TraceEvent(
            event_id="ev-2",
            run_id="run-1",
            correlation_id="corr-1",
            span_id="span-2",
            kind=TelemetryEventKind.RUN_STARTED,
            component="Orchestrator",
            timestamp=datetime(2026, 12, 10, 12, 0),
            status="started",
        )
    for bad_dur in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            TraceEvent(
                event_id="ev-3",
                run_id="run-1",
                correlation_id="corr-1",
                span_id="span-3",
                kind=TelemetryEventKind.RUN_FINISHED,
                component="Orchestrator",
                timestamp=FIXED_UTC,
                duration_ms=bad_dur,
                status="ok",
            )
    with pytest.raises(ValidationError):
        TraceEvent(
            event_id="ev-4",
            run_id="run-1",
            correlation_id="corr-1",
            span_id="span-4",
            kind=TelemetryEventKind.RUN_STARTED,
            component="Orchestrator",
            timestamp=FIXED_UTC,
            status="ok",
            unexpected="forbidden",  # type: ignore[call-arg]
        )

    # LLMCallMetadata enforces usage_available invariants
    no_usage = LLMCallMetadata(
        provider="groq",
        model="llama-3.3-70b-versatile",
        duration_ms=5.0,
        usage_available=False,
    )
    assert no_usage.prompt_tokens is None
    assert no_usage.completion_tokens is None
    assert no_usage.total_tokens is None

    with pytest.raises(ValidationError, match="never estimate usage"):
        LLMCallMetadata(
            provider="groq",
            model="llama-3.3-70b-versatile",
            duration_ms=5.0,
            usage_available=False,
            total_tokens=100,
        )
    with pytest.raises(ValidationError, match="At least one token field"):
        LLMCallMetadata(
            provider="groq",
            model="llama-3.3-70b-versatile",
            duration_ms=5.0,
            usage_available=True,
        )

    summary = RunTelemetrySummary(
        run_id="run-1",
        started_at=FIXED_UTC,
        final_status=WorkflowStatus.AWAITING_APPROVAL,
        retrieval_completeness=RetrievalCompleteness.COMPLETE,
        research_funnel=ResearchFunnelMetrics(records_retrieved=8, records_screened=8),
        delivery_summary=DeliveryTelemetrySummary(delivery_status=DeliveryStatus.PENDING),
    )
    assert summary.llm_usage_available is False
    assert summary.total_tokens is None


# ---------------------------------------------------------------------------
# Trace Sinks & Secret Sanitization
# ---------------------------------------------------------------------------


def test_m7_2_sinks_correlations_flush_concurrency_and_failure_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env_supersecret_999")
    monkeypatch.setenv("NCBI_API_KEY", "ncbi_env_secret_777")
    monkeypatch.setenv("GMAIL_ACCESS_TOKEN", "ya29.env_access_888")
    monkeypatch.setenv("GMAIL_REFRESH_TOKEN", "1//env_refresh_666")
    monkeypatch.setenv("GMAIL_CLIENT_SECRET", "gsecret_env_555")

    mem_sink = InMemoryTraceSink()
    jsonl_sink = JsonlFileTraceSink.for_run("run-m7/2", base_dir=tmp_path / "traces" / "nested")

    class BrokenSink:
        def write(self, event: TraceEvent) -> None:
            del event
            raise OSError("Disk write error with Bearer secret_in_sink_err gsk_env_supersecret_999")

        def close(self) -> None:
            raise RuntimeError("Close failure")

    clk = {"t": 10.0}

    def fake_clock() -> float:
        clk["t"] += 0.025
        return clk["t"]

    tracer = RunTracer(
        run_id="run-m7/2",
        correlation_id="corr-xyz",
        sinks=[mem_sink, BrokenSink(), jsonl_sink],
        extra_secrets=["explicit_pkce_verifier_secret", "auth_code_xyz_987"],
        now_fn=lambda: FIXED_UTC,
        clock_fn=fake_clock,
    )

    tracer.record_event(
        TelemetryEventKind.RUN_STARTED,
        component="ResearchOrchestrator",
        status="started",
    )
    with tracer.span("EligibilityAgent", attributes={"note": "Metformin reduced events"}) as sp_id:
        tracer.record_event(
            TelemetryEventKind.TOOL_INVOKED,
            component="PubMedClient",
            parent_span_id=sp_id,
            status="succeeded",
            attributes={
                "clinical_note": "Metformin and stroke in adults (p = 0.03)",
                "api_key": "inline-key-val",
                "code_verifier": "explicit_pkce_verifier_secret",
                "body": "Full confidential clinical email body must not persist",
                "nested": {
                    "refresh_token": "1//nested_tok",
                    "url": "https://oauth?code=auth_code_xyz_987&password=pw123",
                    "exc_obj": ValueError("Failed Bearer inline_bearer_tok ncbi_env_secret_777"),
                },
            },
        )

    # Incremental flush verification: file is readable on disk BEFORE tracer.close()!
    assert jsonl_sink.path.exists()
    raw_lines = jsonl_sink.path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 4  # RUN_STARTED, AGENT_STARTED, TOOL_INVOKED, AGENT_FINISHED
    parsed_events = [json.loads(line) for line in raw_lines]
    event_ids = [item["event_id"] for item in parsed_events]
    assert len(set(event_ids)) == 4
    assert all(item["correlation_id"] == "corr-xyz" for item in parsed_events)

    tool_ev = parsed_events[2]
    assert tool_ev["parent_span_id"] == parsed_events[1]["span_id"]
    assert tool_ev["attributes"]["clinical_note"] == "Metformin and stroke in adults (p = 0.03)"
    assert tool_ev["attributes"]["api_key"] == REDACTED_PLACEHOLDER
    assert tool_ev["attributes"]["code_verifier"] == REDACTED_PLACEHOLDER
    assert tool_ev["attributes"]["body"] == OMITTED_PAYLOAD_PLACEHOLDER
    assert tool_ev["attributes"]["nested"]["refresh_token"] == REDACTED_PLACEHOLDER
    raw_dump = jsonl_sink.path.read_text(encoding="utf-8")
    for leaked in (
        "gsk_env_supersecret_999",
        "ncbi_env_secret_777",
        "ya29.env_access_888",
        "1//env_refresh_666",
        "gsecret_env_555",
        "explicit_pkce_verifier_secret",
        "auth_code_xyz_987",
        "pw123",
        "inline_bearer_tok",
        "Full confidential clinical email body must not persist",
    ):
        assert leaked not in raw_dump

    # BrokenSink error never stopped execution and was captured safely
    sink_errs = tracer.sink_errors()
    assert len(sink_errs) == 4
    assert "secret_in_sink_err" not in sink_errs[0]
    assert "gsk_env_supersecret_999" not in sink_errs[0]

    # Concurrent trace writes remain valid JSON lines
    def emit_worker(idx: int) -> None:
        for step in range(5):
            tracer.record_event(
                TelemetryEventKind.RESEARCH_METRICS,
                component=f"Worker-{idx}",
                attributes={"step": step},
            )

    threads = [threading.Thread(target=emit_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    final_lines = jsonl_sink.path.read_text(encoding="utf-8").splitlines()
    assert len(final_lines) == 4 + 20
    for line in final_lines:
        assert isinstance(json.loads(line), dict)

    tracer.close()
    assert any("close failure" in msg for msg in tracer.sink_errors())

    # Direct sanitizer helpers don't over-redact ordinary research text
    text = "Adults with type 2 diabetes receiving metformin had HR 0.85 (95% CI 0.72-1.01)."
    assert redact_secrets_text(text) == text
    assert sanitize_attributes({"query": text})["query"] == text


# ---------------------------------------------------------------------------
# Execution Budgets
# ---------------------------------------------------------------------------


def test_m7_2_execution_budgets_limits_races_and_no_refunds() -> None:
    # Invalid budget limits rejected
    for bad_kwargs in (
        {"max_llm_calls": -1},
        {"max_pubmed_requests": -2},
        {"max_tokens_per_call": 0},
        {"max_tokens_per_call": True},
        {"max_run_seconds": 0.0},
        {"max_run_seconds": -1.0},
        {"max_run_seconds": float("nan")},
        {"max_run_seconds": float("inf")},
        {"max_run_seconds": True},
    ):
        with pytest.raises(ValidationError):
            ExecutionBudget(**bad_kwargs)

    # Unlimited budget works safely
    unlimited = BudgetTracker(ExecutionBudget())
    for _ in range(10):
        unlimited.reserve_llm_call(max_tokens=10000)
        unlimited.reserve_pubmed_request()
    snap_unlim = unlimited.snapshot()
    assert snap_unlim.llm_calls_used == 10
    assert snap_unlim.llm_calls_remaining is None
    assert snap_unlim.pubmed_requests_remaining is None

    # Enforce per-call token limit, LLM limit, PubMed limit, and wall-clock deadline
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-budget", sinks=[sink])
    fake_clk = {"now": 100.0}
    tracker = BudgetTracker(
        ExecutionBudget(
            max_llm_calls=2,
            max_tokens_per_call=500,
            max_pubmed_requests=2,
            max_run_seconds=10.0,
        ),
        clock_fn=lambda: fake_clk["now"],
        tracer=tracer,
    )

    with pytest.raises(BudgetExceededError) as tok_err:
        tracker.reserve_llm_call(max_tokens=501)
    assert tok_err.value.category is BudgetCategory.TOKENS_PER_CALL
    assert tok_err.value.limit == 500
    assert tracker.snapshot().llm_calls_used == 0

    # Retries reserve again and failed attempts are NOT refunded
    assert tracker.reserve_llm_call(max_tokens=500) == 1
    assert tracker.reserve_llm_call(max_tokens=200) == 2
    with pytest.raises(BudgetExceededError) as llm_err:
        tracker.reserve_llm_call(max_tokens=100)
    assert llm_err.value.category is BudgetCategory.LLM_CALLS
    assert llm_err.value.limit == 2
    assert tracker.snapshot().llm_calls_remaining == 0

    assert tracker.reserve_pubmed_request() == 1
    assert tracker.reserve_pubmed_request() == 2
    with pytest.raises(BudgetExceededError) as pm_err:
        tracker.reserve_pubmed_request()
    assert pm_err.value.category is BudgetCategory.PUBMED_REQUESTS
    assert pm_err.value.limit == 2

    fake_clk["now"] = 111.0
    with pytest.raises(BudgetExceededError) as clock_err:
        tracker.check_deadline()
    assert clock_err.value.category is BudgetCategory.RUN_WALL_CLOCK
    assert clock_err.value.limit == 10.0
    assert any(e.kind is TelemetryEventKind.BUDGET_EXCEEDED for e in sink.events())

    # Concurrent reservation race: strictly <= max_llm_calls succeed
    race_tracker = BudgetTracker(ExecutionBudget(max_llm_calls=5))
    barrier = threading.Barrier(20)
    success_count = {"n": 0}
    exceeded_count = {"n": 0}
    count_lock = threading.Lock()

    def race_worker() -> None:
        barrier.wait(timeout=5.0)
        try:
            race_tracker.reserve_llm_call()
            with count_lock:
                success_count["n"] += 1
        except BudgetExceededError:
            with count_lock:
                exceeded_count["n"] += 1

    workers = [threading.Thread(target=race_worker) for _ in range(20)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout=5.0)

    assert success_count["n"] == 5
    assert exceeded_count["n"] == 15
    assert race_tracker.snapshot().llm_calls_used == 5
    assert race_tracker.snapshot().llm_calls_remaining == 0


# ---------------------------------------------------------------------------
# Groq Usage Extraction & Summary Aggregation
# ---------------------------------------------------------------------------


def test_m7_2_groq_usage_extraction_and_summary_aggregation() -> None:
    captured_metas: list[LLMCallMetadata] = []
    clk = {"t": 1.0}

    def adv_clock() -> float:
        clk["t"] += 0.01
        return clk["t"]

    # 1. Full actual usage + returned model name
    def full_usage_transport(*_: object) -> tuple[int, str]:
        return 200, json.dumps(
            {
                "model": "llama-3.3-70b-specdec",
                "choices": [{"message": {"content": '{"answer": "grounded"}'}}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 13, "total_tokens": 55},
            }
        )

    client = GroqClient(
        api_key="gsk_test_key_1234",
        transport=full_usage_transport,
        clock_fn=adv_clock,
        call_metadata_callback=captured_metas.append,
    )
    out = client.generate_structured("sys", "usr", _StructuredProbe)
    assert out.answer == "grounded"
    assert client.last_call_metadata is not None
    assert client.last_call_metadata.model == "llama-3.3-70b-specdec"
    assert client.last_call_metadata.usage_available is True
    assert client.last_call_metadata.prompt_tokens == 42
    assert client.last_call_metadata.completion_tokens == 13
    assert client.last_call_metadata.total_tokens == 55
    assert client.last_call_metadata.validation_status == "valid"
    assert client.last_call_metadata.retry_count == 0

    # 2. Missing usage -> usage_available=False, token fields=None
    def no_usage_transport(*_: object) -> tuple[int, str]:
        return 200, json.dumps({"choices": [{"message": {"content": "plain reply"}}]})

    client_no_usage = GroqClient(
        api_key="gsk_test_key_1234",
        transport=no_usage_transport,
        clock_fn=adv_clock,
    )
    text_out, meta_no_usage = client_no_usage.generate_text_with_metadata("sys", "usr")
    assert text_out == "plain reply"
    assert meta_no_usage.usage_available is False
    assert meta_no_usage.prompt_tokens is None
    assert meta_no_usage.completion_tokens is None
    assert meta_no_usage.total_tokens is None
    assert meta_no_usage.validation_status == "not_applicable"

    # 3. Missing individual token fields -> preserves present count without estimating others
    attempts = {"n": 0}

    def partial_usage_retried_transport(*_: object) -> tuple[int, str]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 429, "Rate limit"
        return 200, json.dumps(
            {
                "choices": [{"message": {"content": '{"answer": "ok"}'}}],
                "usage": {"prompt_tokens": 18},
            }
        )

    client_partial = GroqClient(
        api_key="gsk_test_key_1234",
        transport=partial_usage_retried_transport,
        sleep_fn=lambda _: None,
        clock_fn=adv_clock,
    )
    struct_out, meta_partial = client_partial.generate_structured_with_metadata(
        "sys", "usr", _StructuredProbe
    )
    assert struct_out.answer == "ok"
    assert meta_partial.usage_available is True
    assert meta_partial.prompt_tokens == 18
    assert meta_partial.completion_tokens is None
    assert meta_partial.total_tokens is None
    assert meta_partial.retry_count == 1

    # 4. Malformed inner JSON and Pydantic schema errors capture failure metadata
    def bad_inner_json(*_: object) -> tuple[int, str]:
        return 200, json.dumps(
            {
                "choices": [{"message": {"content": "{not json"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
        )

    bad_client = GroqClient(api_key="gsk_test_key_1234", transport=bad_inner_json)
    with pytest.raises(LLMResponseError):
        bad_client.generate_structured("sys", "usr", _StructuredProbe)
    assert bad_client.last_call_metadata is not None
    assert bad_client.last_call_metadata.validation_status == "invalid_json"
    assert bad_client.last_call_metadata.failure_classification == "LLMResponseError"

    # 5. RunTracer summary aggregation reflects real usage cleanly
    tracer = RunTracer("run-summary-agg", now_fn=lambda: FIXED_UTC, clock_fn=adv_clock)
    tracer.record_llm_call(client.last_call_metadata)
    tracer.record_llm_call(meta_no_usage)
    tracer.record_llm_call(meta_partial)
    summary = tracer.build_summary(
        final_status=WorkflowStatus.AWAITING_APPROVAL,
        retrieval_completeness=RetrievalCompleteness.COMPLETE,
    )
    assert summary.llm_call_counts == 3
    assert summary.llm_usage_available is True
    assert summary.prompt_tokens == 60  # 42 + 18 (absent tokens never estimated)
    assert summary.completion_tokens == 13
    assert summary.total_tokens == 55
