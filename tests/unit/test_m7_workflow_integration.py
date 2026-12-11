"""M7.3 tests: workflow instrumentation, shared run budgets, degradation, and concurrency."""

import json
import threading
import urllib.parse
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from evidenceflow.agents import (
    CriticAgent,
    EligibilityAgent,
    SearchRetrievalAgent,
    SummarizerAgent,
)
from evidenceflow.core import (
    GroqClient,
    LLMRequestError,
    LLMResponseError,
)
from evidenceflow.delivery import (
    DeliveryCoordinator,
    DeliveryLedger,
    ReconciliationAction,
    create_approval_record,
)
from evidenceflow.observability import (
    REDACTED_PLACEHOLDER,
    BudgetCategory,
    BudgetExceededError,
    BudgetTracker,
    ExecutionBudget,
    InMemoryTraceSink,
    ResearchFunnelMetrics,
    RunTracer,
    TelemetryEventKind,
    TraceEvent,
)
from evidenceflow.orchestration import ResearchOrchestrator, ResearchReport
from evidenceflow.retrieval import (
    PubMedClient,
    SemanticRetriever,
    SemanticStatus,
    load_synthetic_dataset,
)
from evidenceflow.schemas import (
    ApprovalDecision,
    CriticReport,
    DeliveryStatus,
    EligibilityStatus,
    EmailPayload,
    EvidenceClaim,
    IncludedStudy,
    ResearchRequest,
    RetrievalCompleteness,
    SourceRecord,
    SourceType,
    WorkflowStatus,
)
from evidenceflow.storage import SQLiteEvidenceStore

SYNTHETIC_DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")

_ESEARCH_TWO_PMIDS_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<eSearchResult>
  <Count>2</Count>
  <IdList>
    <Id>900001</Id>
    <Id>900002</Id>
  </IdList>
</eSearchResult>
"""

_ESEARCH_ZERO_XML = """<?xml version="1.0" encoding="UTF-8" ?>
<eSearchResult>
  <Count>0</Count>
  <IdList />
</eSearchResult>
"""

_EFETCH_INCLUDED_ARTICLE_XML = (
    '<?xml version="1.0" encoding="UTF-8" ?>\n'
    "<PubmedArticleSet>\n"
    "  <PubmedArticle>\n"
    "    <MedlineCitation>\n"
    "      <PMID>900001</PMID>\n"
    "      <Article>\n"
    "        <Journal>\n"
    "          <JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue>\n"
    "          <ISOAbbreviation>Diabetes Cardiovasc J</ISOAbbreviation>\n"
    "        </Journal>\n"
    "        <ArticleTitle>Metformin RCT for cardiovascular outcomes in adults</ArticleTitle>\n"
    "        <Abstract>\n"
    "          <AbstractText>In this randomized controlled trial, 240 adults with type 2 "
    "diabetes received metformin versus placebo and experienced reduced MACE "
    "(HR 0.78, 95% CI 0.64-0.95, p = 0.01).</AbstractText>\n"
    "        </Abstract>\n"
    "        <PublicationTypeList>\n"
    "          <PublicationType>Randomized Controlled Trial</PublicationType>\n"
    "        </PublicationTypeList>\n"
    "      </Article>\n"
    "    </MedlineCitation>\n"
    "  </PubmedArticle>\n"
    "</PubmedArticleSet>\n"
)

_EFETCH_WITH_BOOK_ARTICLE_XML = (
    '<?xml version="1.0" encoding="UTF-8" ?>\n'
    "<PubmedArticleSet>\n"
    "  <PubmedArticle>\n"
    "    <MedlineCitation>\n"
    "      <PMID>900001</PMID>\n"
    "      <Article>\n"
    "        <Journal>\n"
    "          <JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue>\n"
    "          <ISOAbbreviation>Diabetes Cardiovasc J</ISOAbbreviation>\n"
    "        </Journal>\n"
    "        <ArticleTitle>Metformin randomized trial on cardiovascular risk</ArticleTitle>\n"
    "        <Abstract>\n"
    "          <AbstractText>This randomized controlled trial enrolled 160 adults with "
    "type 2 diabetes, randomized equally to metformin or placebo. The primary outcome was "
    "cardiovascular events over 24 months (HR 0.75, 95% CI 0.60-0.94, p = 0.02)."
    "</AbstractText>\n"
    "        </Abstract>\n"
    "        <PublicationTypeList>\n"
    "          <PublicationType>Randomized Controlled Trial</PublicationType>\n"
    "        </PublicationTypeList>\n"
    "      </Article>\n"
    "    </MedlineCitation>\n"
    "  </PubmedArticle>\n"
    "  <PubmedBookArticle>\n"
    "    <BookDocument>\n"
    "      <PMID>999000</PMID>\n"
    "    </BookDocument>\n"
    "  </PubmedBookArticle>\n"
    "</PubmedArticleSet>\n"
)


def _default_request(
    *,
    sources: list[SourceType] | None = None,
) -> ResearchRequest:
    return ResearchRequest(
        question=(
            "Does metformin reduce major adverse cardiovascular events "
            "in adults with type 2 diabetes?"
        ),
        population="adults with type 2 diabetes",
        intervention="metformin",
        outcomes=["cardiovascular events", "mortality"],
        requested_sources=sources or [SourceType.SYNTHETIC],
    )


def _groq_json_http_response(payload: dict[str, Any], *, total_tokens: int = 120) -> str:
    return json.dumps(
        {
            "model": "llama-3.3-70b-versatile",
            "choices": [{"message": {"content": json.dumps(payload)}}],
            "usage": {
                "prompt_tokens": 80,
                "completion_tokens": max(0, total_tokens - 80),
                "total_tokens": total_tokens,
            },
        }
    )


def _fixed_now() -> datetime:
    return datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


class _FailingTraceSink:
    def write(self, event: TraceEvent) -> None:
        raise OSError(f"Disk failure writing event {event.event_id} bearer gsk_sinksecret123456789")

    def close(self) -> None:
        pass


class _RecordingEmailSender:
    def __init__(
        self, *, message_id: str = "gmail-msg-m7-001", error: Exception | None = None
    ) -> None:
        self.message_id = message_id
        self.error = error
        self.calls: int = 0

    def send_email(self, payload: EmailPayload) -> str:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.message_id


class _CountingEmbeddingProvider:
    def __init__(
        self,
        *,
        dim: int = 4,
        barrier: threading.Barrier | None = None,
    ) -> None:
        self._dim = dim
        self._barrier = barrier
        self._lock = threading.Lock()
        self.encode_calls = 0

    @property
    def model_name(self) -> str:
        return "test/counting-minilm"

    def status(self) -> SemanticStatus:
        return SemanticStatus(
            available=True,
            model_name=self.model_name,
            reason=None,
        )

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        with self._lock:
            self.encode_calls += 1
        if self._barrier is not None:
            self._barrier.wait(timeout=3.0)
        rows: list[list[float]] = []
        for idx, text in enumerate(texts):
            base = float((sum(ord(ch) for ch in text) % 17) + 1)
            vec = [base + float((j + idx) % 5) for j in range(self._dim)]
            rows.append(vec)
        return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Dependency Propagation & Correlated Telemetry
# ---------------------------------------------------------------------------


def test_run_scoped_tracer_and_budget_propagate_without_default_trace_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    sink = InMemoryTraceSink()
    tracer = RunTracer(
        run_id="run-m7-corr",
        correlation_id="corr-m7-001",
        sinks=[sink],
        now_fn=_fixed_now,
    )
    budget = BudgetTracker(
        ExecutionBudget(max_llm_calls=20, max_pubmed_requests=10, max_tokens_per_call=2048),
        tracer=tracer,
    )

    def pubmed_transport(url: str, _timeout: float) -> tuple[int, str]:
        if "esearch.fcgi" in url:
            return 200, _ESEARCH_ZERO_XML
        raise AssertionError(f"Unexpected PubMed URL: {url}")

    def groq_transport(
        _url: str,
        _headers: dict[str, str],
        body_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        body = json.loads(body_bytes.decode("utf-8"))
        user_content = body["messages"][1]["content"]
        if "<untrusted_title>" in user_content:
            return 200, _groq_json_http_response(
                {
                    "population": "adults with type 2 diabetes",
                    "intervention": "metformin",
                    "outcome": "cardiovascular events",
                }
            )
        if "Draft concise grounded claims" in user_content:
            return 200, _groq_json_http_response(
                {
                    "claims": [
                        {
                            "claim_id": "CLM-1",
                            "claim_text": "SYN001 showed reduced MACE with metformin.",
                            "citations": [
                                {
                                    "source_id": "SYN001",
                                    "evidence_reference": "abstract",
                                    "quoted_text": "metformin",
                                }
                            ],
                        }
                    ]
                }
            )
        return 200, _groq_json_http_response({"issues": [], "revision_instructions": ""})

    groq = GroqClient(
        api_key="gsk_testsecret_corr",
        transport=groq_transport,
        sleep_fn=lambda _s: None,
    )
    pubmed = PubMedClient(
        transport=pubmed_transport,
        sleep_fn=lambda _s: None,
    )

    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path(__file__).resolve().parents[2]
            / "data"
            / "synthetic_clinical_abstracts.json",
            pubmed_client=pubmed,
        ),
        eligibility_agent=EligibilityAgent(llm=groq),
        summarizer_agent=SummarizerAgent(llm=groq),
        critic_agent=CriticAgent(llm=groq),
        now_fn=_fixed_now,
    )

    report = orchestrator.run(
        _default_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED]),
        recipient="reviewer@example.org",
        run_id="run-m7-corr",
        tracer=tracer,
        budget=budget,
    )

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert report.draft_email is not None
    assert budget.snapshot().pubmed_requests_used == 1
    assert budget.snapshot().llm_calls_used >= 2

    events = sink.events()
    assert events
    assert all(ev.run_id == "run-m7-corr" for ev in events)
    assert all(ev.correlation_id == "corr-m7-001" for ev in events)

    root_events = [ev for ev in events if ev.kind is TelemetryEventKind.RUN_STARTED]
    assert len(root_events) == 1
    root_span_id = root_events[0].span_id

    all_span_ids = {ev.span_id for ev in events}
    child_events = [ev for ev in events if ev.parent_span_id is not None]
    assert child_events
    assert all(ev.parent_span_id in all_span_ids for ev in child_events)
    assert any(
        ev.kind is TelemetryEventKind.AGENT_STARTED and ev.parent_span_id == root_span_id
        for ev in events
    )
    assert any(ev.kind is TelemetryEventKind.LLM_CALLED for ev in events)
    assert any(
        ev.kind is TelemetryEventKind.TOOL_INVOKED and ev.component.startswith("PubMedClient")
        for ev in events
    )
    assert not (tmp_path / "artifacts" / "traces").exists()

    summary = tracer.build_summary(
        final_status=report.status,
        retrieval_completeness=report.retrieval_completeness,
        research_funnel=ResearchFunnelMetrics(
            records_retrieved=len(report.evidence_table),
            records_screened=len(report.evidence_table),
            included_count=len(report.included_source_ids),
            excluded_count=len(report.excluded_source_ids),
            needs_review_count=len(report.needs_review_source_ids),
        ),
    )
    assert summary.llm_call_counts == budget.snapshot().llm_calls_used
    assert summary.total_tokens == budget.snapshot().llm_calls_used * 120


def test_default_orchestrator_without_tracer_or_budget_creates_no_trace_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path(__file__).resolve().parents[2]
            / "data"
            / "synthetic_clinical_abstracts.json"
        ),
        now_fn=_fixed_now,
    )
    report = orchestrator.run(_default_request())
    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert not (tmp_path / "artifacts" / "traces").exists()


# ---------------------------------------------------------------------------
# 2. Execution Budgets: Pre-call, Mid-run, Retries, Concurrency, Per-call Tokens
# ---------------------------------------------------------------------------


def test_zero_llm_budget_prevents_outbound_call_before_transport() -> None:
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-zero-budget", sinks=[sink], now_fn=_fixed_now)
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=0), tracer=tracer)
    transport_calls = 0

    def failing_if_called(
        _url: str,
        _headers: dict[str, str],
        _body: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        nonlocal transport_calls
        transport_calls += 1
        return 200, _groq_json_http_response({"ok": True})

    client = GroqClient(
        api_key="gsk_zero_test",
        transport=failing_if_called,
        budget=budget,
        tracer=tracer,
    )

    with pytest.raises(BudgetExceededError) as exc_info:
        client.generate_text(system_prompt="s", user_prompt="u")

    assert exc_info.value.category is BudgetCategory.LLM_CALLS
    assert transport_calls == 0
    assert budget.snapshot().llm_calls_used == 0
    assert any(ev.kind is TelemetryEventKind.BUDGET_EXCEEDED for ev in sink.events())


def test_groq_retries_consume_budget_and_failures_are_not_refunded() -> None:
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=2))
    attempts = 0

    def flaky_transport(
        _url: str,
        _headers: dict[str, str],
        _body: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 503, '{"error": "temporarily unavailable"}'
        return 200, _groq_json_http_response({"status": "ok"})

    client = GroqClient(
        api_key="gsk_retry_test",
        max_retries=2,
        backoff_base_seconds=0.0,
        transport=flaky_transport,
        sleep_fn=lambda _s: None,
        budget=budget,
    )
    out = client.generate_text(system_prompt="s", user_prompt="u")
    assert '"ok"' in out
    assert attempts == 2
    assert budget.snapshot().llm_calls_used == 2
    assert budget.snapshot().llm_calls_remaining == 0

    with pytest.raises(BudgetExceededError):
        client.generate_text(system_prompt="s", user_prompt="u")
    assert attempts == 2


def test_groq_failed_400_request_does_not_refund_consumed_budget() -> None:
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=1))

    def bad_request_transport(
        _url: str,
        _headers: dict[str, str],
        _body: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        return 400, '{"error": "bad request"}'

    client = GroqClient(
        api_key="gsk_400_test",
        transport=bad_request_transport,
        budget=budget,
    )
    with pytest.raises(LLMRequestError):
        client.generate_text(system_prompt="s", user_prompt="u")

    assert budget.snapshot().llm_calls_used == 1
    assert budget.snapshot().llm_calls_remaining == 0


def test_concurrent_llm_budget_reservations_never_exceed_limit() -> None:
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=3))
    barrier = threading.Barrier(6)
    transport_count = 0
    count_lock = threading.Lock()

    def fast_transport(
        _url: str,
        _headers: dict[str, str],
        _body: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        nonlocal transport_count
        with count_lock:
            transport_count += 1
        return 200, _groq_json_http_response({"ok": True})

    client = GroqClient(
        api_key="gsk_concurrent_budget",
        max_retries=0,
        transport=fast_transport,
        budget=budget,
    )

    successes = 0
    budget_failures = 0
    results_lock = threading.Lock()

    def worker() -> None:
        nonlocal successes, budget_failures
        barrier.wait(timeout=3.0)
        try:
            client.generate_text(system_prompt="s", user_prompt="u")
            with results_lock:
                successes += 1
        except BudgetExceededError:
            with results_lock:
                budget_failures += 1

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert successes == 3
    assert budget_failures == 3
    assert transport_count == 3
    assert budget.snapshot().llm_calls_used == 3


def test_max_tokens_per_call_enforced_per_request_not_cumulatively() -> None:
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=5, max_tokens_per_call=100))
    seen_max_tokens: list[int | None] = []

    def inspect_transport(
        _url: str,
        _headers: dict[str, str],
        body_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        payload = json.loads(body_bytes.decode("utf-8"))
        seen_max_tokens.append(payload.get("max_tokens"))
        return 200, _groq_json_http_response({"ok": True}, total_tokens=90)

    client = GroqClient(
        api_key="gsk_tokens_test",
        transport=inspect_transport,
        budget=budget,
    )

    # Multiple calls of 80 tokens each succeed even though cumulative 240 > 100.
    for _ in range(3):
        client.generate_text(system_prompt="s", user_prompt="u", max_tokens=80)
    assert seen_max_tokens == [80, 80, 80]

    # Single call requesting 150 tokens fails pre-dispatch.
    with pytest.raises(BudgetExceededError) as exc_info:
        client.generate_text(system_prompt="s", user_prompt="u", max_tokens=150)
    assert exc_info.value.category is BudgetCategory.TOKENS_PER_CALL
    assert len(seen_max_tokens) == 3

    # Default max_tokens=None clamps cleanly to budget's max_tokens_per_call.
    client.generate_text(system_prompt="s", user_prompt="u")
    assert seen_max_tokens[-1] == 100


# ---------------------------------------------------------------------------
# 3. Safe Budget Degradation During Screening, Synthesis & Critique
# ---------------------------------------------------------------------------


def test_eligibility_degrades_safely_when_llm_budget_exhausted_mid_screening(
    tmp_path: Path,
) -> None:
    del tmp_path
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-elg-degrade", sinks=[sink], now_fn=_fixed_now)
    # Allow exactly 1 LLM call across the entire screening + synthesis + critique flow.
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=1), tracer=tracer)

    transport_calls = 0

    def one_call_transport(
        _url: str,
        _headers: dict[str, str],
        _body: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        nonlocal transport_calls
        transport_calls += 1
        return 200, _groq_json_http_response(
            {
                "population": "adults with type 2 diabetes",
                "intervention": "metformin",
                "outcome": "cardiovascular events",
            }
        )

    groq = GroqClient(
        api_key="gsk_degrade_test",
        transport=one_call_transport,
        max_retries=0,
    )

    dataset_report = load_synthetic_dataset(
        Path(__file__).resolve().parents[2] / "data" / "synthetic_clinical_abstracts.json"
    )
    # Select SYN001 (include), SYN003 (needs_review), and SYN005 (exclude).
    selected = [
        rec for rec in dataset_report.records if rec.source_id in {"SYN001", "SYN003", "SYN005"}
    ]

    class _SubsetRetrievalAgent:
        def retrieve(self, request: ResearchRequest) -> Any:
            from evidenceflow.schemas import RetrievalResult, SourceRetrievalStatus

            return RetrievalResult(
                records=selected,
                source_statuses={SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED},
                completeness=RetrievalCompleteness.COMPLETE,
                query_info={"search_date_utc": "2026-06-01T12:00:00Z"},
            )

    orchestrator = ResearchOrchestrator(
        retrieval_agent=_SubsetRetrievalAgent(),
        eligibility_agent=EligibilityAgent(llm=groq),
        summarizer_agent=SummarizerAgent(llm=groq),
        critic_agent=CriticAgent(llm=groq),
        now_fn=_fixed_now,
    )

    report: ResearchReport = orchestrator.run(
        _default_request(),
        recipient="reviewer@example.org",
        tracer=tracer,
        budget=budget,
    )

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    # Only the single permitted LLM call occurred; later screening/synthesis/critique degraded.
    assert transport_calls == 1
    assert "SYN003" in report.needs_review_source_ids
    assert "SYN005" in report.excluded_source_ids
    assert "SYN001" in report.included_source_ids

    syn003_row = next(row for row in report.evidence_table if row.source_id == "SYN003")
    assert syn003_row.total_sample_size is None
    assert "total_sample_size" in syn003_row.missing_fields
    assert syn003_row.decision is EligibilityStatus.NEEDS_REVIEW

    disclosures_text = " ".join(report.limitations_and_disclosures).lower()
    assert "budget" in disclosures_text or "degraded" in disclosures_text

    degraded_events = [
        ev
        for ev in sink.events()
        if ev.kind is TelemetryEventKind.AGENT_FINISHED and ev.status == "degraded"
    ]
    assert degraded_events


# ---------------------------------------------------------------------------
# 4. Retrieval Reliability: Partial Batch Errors, Skipped Reasons, Zero Results, Budget
# ---------------------------------------------------------------------------


def test_pubmed_partial_batch_failure_and_skipped_reasons_surfaced() -> None:
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-pubmed-partial", sinks=[sink], now_fn=_fixed_now)
    budget = BudgetTracker(ExecutionBudget(max_pubmed_requests=10), tracer=tracer)

    def transport(url: str, _timeout: float) -> tuple[int, str]:
        parsed = urllib.parse.urlparse(url)
        params = urllib.parse.parse_qs(parsed.query)
        if parsed.path.endswith("esearch.fcgi"):
            return 200, _ESEARCH_TWO_PMIDS_XML
        ids = params.get("id", [""])[0]
        if ids == "900001":
            return 200, _EFETCH_WITH_BOOK_ARTICLE_XML
        return 500, "Internal PubMed batch failure"

    pubmed = PubMedClient(
        transport=transport,
        max_retries=1,
        backoff_base_seconds=0.0,
        sleep_fn=lambda _s: None,
    )
    agent = SearchRetrievalAgent(
        pubmed_client=pubmed,
        pubmed_page_size=1,
    )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=agent,
        now_fn=_fixed_now,
    )

    report = orchestrator.run(
        _default_request(sources=[SourceType.PUBMED]),
        run_id="run-pubmed-partial",
        tracer=tracer,
        budget=budget,
    )

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert "PMID:900001" in report.included_source_ids
    joined_disclosures = "\n".join(report.limitations_and_disclosures)
    assert "PubmedBookArticle" in joined_disclosures
    assert "partial" in joined_disclosures.lower()

    retriever_events = [
        ev
        for ev in sink.events()
        if ev.kind is TelemetryEventKind.TOOL_INVOKED and ev.component == "PubMedRetriever"
    ]
    assert any(
        ev.status == "degraded"
        and ev.attributes.get("skipped_article_count") == 1
        and len(ev.attributes.get("batch_errors") or []) == 1
        for ev in retriever_events
    )


def test_pubmed_zero_results_and_budget_exhaustion_outcomes() -> None:
    sink_zero = InMemoryTraceSink()
    tracer_zero = RunTracer("run-pubmed-zero", sinks=[sink_zero], now_fn=_fixed_now)

    def zero_transport(url: str, _timeout: float) -> tuple[int, str]:
        if "esearch.fcgi" in url:
            return 200, _ESEARCH_ZERO_XML
        raise AssertionError("efetch must not run for 0 PMIDs")

    pubmed_zero = PubMedClient(
        transport=zero_transport,
        sleep_fn=lambda _s: None,
        tracer=tracer_zero,
    )
    zero_agent = SearchRetrievalAgent(pubmed_client=pubmed_zero)
    zero_orch = ResearchOrchestrator(retrieval_agent=zero_agent, now_fn=_fixed_now)
    zero_report = zero_orch.run(
        _default_request(sources=[SourceType.PUBMED]),
        run_id="run-pubmed-zero",
        tracer=tracer_zero,
    )
    assert zero_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert zero_report.included_source_ids == []
    assert any(
        ev.kind is TelemetryEventKind.TOOL_INVOKED
        and ev.component == "PubMedRetriever"
        and ev.attributes.get("zero_results") is True
        for ev in sink_zero.events()
    )

    # PubMed request budget exhausted during mixed-source search -> PARTIAL with synthetic intact.
    pubmed_budget = BudgetTracker(ExecutionBudget(max_pubmed_requests=0))
    agent = SearchRetrievalAgent(
        synthetic_dataset_path=Path(__file__).resolve().parents[2]
        / "data"
        / "synthetic_clinical_abstracts.json",
        pubmed_client=PubMedClient(transport=zero_transport, sleep_fn=lambda _s: None),
    )
    orchestrator = ResearchOrchestrator(retrieval_agent=agent, now_fn=_fixed_now)
    mixed_report = orchestrator.run(
        _default_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED]),
        budget=pubmed_budget,
    )
    assert mixed_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert mixed_report.retrieval_completeness is RetrievalCompleteness.PARTIAL
    assert SourceType.PUBMED in mixed_report.source_errors
    assert len(mixed_report.included_source_ids) == 3


# ---------------------------------------------------------------------------
# 5. Concurrency Safety: SQLiteEvidenceStore, SemanticRetriever, PubMedClient
# ---------------------------------------------------------------------------


def test_sqlite_evidence_store_concurrent_writes_across_instances(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrent_evidence.db"
    records = load_synthetic_dataset(
        Path(__file__).resolve().parents[2] / "data" / "synthetic_clinical_abstracts.json"
    ).records
    left_records = records[:4]
    right_records = records[4:]

    # Initialize schema cleanly first, then open two independent connections concurrently.
    init_store = SQLiteEvidenceStore(db_file, timeout_seconds=5.0)
    init_store.close()

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def writer(subset: list[SourceRecord]) -> None:
        store = SQLiteEvidenceStore(db_file, timeout_seconds=5.0)
        try:
            barrier.wait(timeout=3.0)
            for _ in range(3):
                store.upsert_records(subset)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            store.close()

    t1 = threading.Thread(target=writer, args=(left_records,))
    t2 = threading.Thread(target=writer, args=(right_records,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    verify_store = SQLiteEvidenceStore(db_file, timeout_seconds=5.0)
    try:
        assert verify_store.count_records() == len(records)
    finally:
        verify_store.close()


def test_semantic_retriever_concurrent_encoding_preserves_cache_and_dimensions() -> None:
    records = load_synthetic_dataset(
        Path(__file__).resolve().parents[2] / "data" / "synthetic_clinical_abstracts.json"
    ).records
    barrier = threading.Barrier(2)
    provider = _CountingEmbeddingProvider(dim=4, barrier=barrier)
    retriever = SemanticRetriever(provider=provider)

    results: list[list[tuple[SourceRecord, float]]] = []
    errors: list[Exception] = []
    res_lock = threading.Lock()

    def search_worker(query: str) -> None:
        try:
            hits, status = retriever.search(query, records, limit=3)
            assert status.available is True
            with res_lock:
                results.append(hits)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=search_worker, args=("metformin cardiovascular events",))
    t2 = threading.Thread(target=search_worker, args=("type 2 diabetes randomized trial",))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert len(results) == 2
    assert all(len(hits) == 3 for hits in results)
    assert retriever.cache_size == len(records)

    # Clear barrier and verify follow-up query reuses cached record embeddings (1 encode call).
    provider._barrier = None
    before_calls = provider.encode_calls
    followup_hits, followup_status = retriever.search("heart failure mortality", records, limit=3)
    assert followup_status.available is True
    assert len(followup_hits) == 3
    assert provider.encode_calls == before_calls + 1


def test_pubmed_client_concurrent_rate_limiting_does_not_hold_lock_over_sleep() -> None:
    clock_lock = threading.Lock()
    current_clock = 100.0
    sleep_durations: list[float] = []
    inside_sleep = threading.Event()
    other_entered_transport = threading.Event()

    def clock_fn() -> float:
        with clock_lock:
            return current_clock

    def sleep_fn(seconds: float) -> None:
        with clock_lock:
            sleep_durations.append(seconds)
            nonlocal current_clock
            current_clock += seconds
        inside_sleep.set()
        other_entered_transport.wait(timeout=1.0)

    call_index = 0
    call_lock = threading.Lock()

    def slow_transport(url: str, _timeout: float) -> tuple[int, str]:
        nonlocal call_index
        with call_lock:
            idx = call_index
            call_index += 1
        if idx == 0:
            # Let thread 2 reach sleep_fn, proving lock wasn't held across transport or sleep.
            inside_sleep.wait(timeout=1.0)
            other_entered_transport.set()
        else:
            other_entered_transport.set()
        assert "esearch.fcgi" in url
        return 200, _ESEARCH_ZERO_XML

    client = PubMedClient(
        transport=slow_transport,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
    )

    from evidenceflow.retrieval import PubMedSearchQuery

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=3.0)
            client.search(PubMedSearchQuery(query="metformin diabetes"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert call_index == 2
    assert len(sleep_durations) == 1
    assert sleep_durations[0] > 0.0


# ---------------------------------------------------------------------------
# 6. Failure Isolation, Secret Sanitization & Delivery Telemetry
# ---------------------------------------------------------------------------


def test_failing_trace_sink_never_crashes_workflow_and_errors_are_sanitized() -> None:
    tracer = RunTracer(
        run_id="run-sink-fail",
        sinks=[_FailingTraceSink()],
        extra_secrets=["gsk_sinksecret123456789"],
        now_fn=_fixed_now,
    )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path(__file__).resolve().parents[2]
            / "data"
            / "synthetic_clinical_abstracts.json"
        ),
        now_fn=_fixed_now,
    )

    report = orchestrator.run(
        _default_request(),
        recipient="reviewer@example.org",
        run_id="run-sink-fail",
        tracer=tracer,
    )

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    sink_errors = tracer.sink_errors()
    assert sink_errors
    assert all("gsk_sinksecret123456789" not in err for err in sink_errors)
    assert all(REDACTED_PLACEHOLDER in err for err in sink_errors)


def test_unexpected_stage_crash_redacts_secrets_in_report_and_telemetry() -> None:
    secret_token = "gsk_crashtoken_999888777"
    sink = InMemoryTraceSink()
    tracer = RunTracer(
        run_id="run-stage-crash",
        sinks=[sink],
        extra_secrets=[secret_token],
        now_fn=_fixed_now,
    )

    class _CrashingSummarizer:
        def summarize(
            self,
            request: ResearchRequest,
            included_studies: Sequence[IncludedStudy],
            critic_feedback: CriticReport | None = None,
        ) -> Any:
            del request, included_studies, critic_feedback
            raise RuntimeError(f"Unexpected Groq failure with key={secret_token}")

    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path(__file__).resolve().parents[2]
            / "data"
            / "synthetic_clinical_abstracts.json"
        ),
        summarizer_agent=_CrashingSummarizer(),
        now_fn=_fixed_now,
    )

    report = orchestrator.run(
        _default_request(),
        run_id="run-stage-crash",
        tracer=tracer,
    )

    assert report.status is WorkflowStatus.FAILED
    assert secret_token not in report.plain_language_summary
    assert all(secret_token not in item for item in report.limitations_and_disclosures)

    err_events = [ev for ev in sink.events() if ev.kind is TelemetryEventKind.ERROR_RECORDED]
    assert err_events
    assert err_events[0].sanitized_error is not None
    assert secret_token not in err_events[0].sanitized_error
    assert REDACTED_PLACEHOLDER in err_events[0].sanitized_error

    # Distinguish LLMResponseError vs BudgetExceededError explicitly on GroqClient.
    bad_json_client = GroqClient(
        api_key="gsk_badjson",
        transport=lambda _u, _h, _b, _t: (
            200,
            json.dumps({"choices": [{"message": {"content": "not-json"}}]}),
        ),
    )
    with pytest.raises(LLMResponseError):
        bad_json_client.generate_structured(
            system_prompt="s",
            user_prompt="u",
            response_model=EvidenceClaim,
        )


def test_delivery_and_reconciliation_emit_sanitized_telemetry_without_email_body(
    tmp_path: Path,
) -> None:
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-delivery-tel", sinks=[sink], now_fn=_fixed_now)
    ledger = DeliveryLedger(tmp_path / "delivery.db", now_fn=_fixed_now, tracer=tracer)
    try:
        secret_body = "CONFIDENTIAL REPORT BODY: Metformin reduced MACE by 22%."
        recipient = "private-reviewer@hospital.org"
        payload = EmailPayload(
            recipient=recipient,
            subject="EvidenceFlow Summary",
            body=secret_body,
        )
        approval = create_approval_record(
            payload,
            ApprovalDecision.APPROVED,
            timestamp=_fixed_now(),
        )
        report = ResearchReport(
            run_id="run-delivery-tel",
            request=_default_request(),
            status=WorkflowStatus.AWAITING_APPROVAL,
            synthetic_synthesis="ok",
            pubmed_synthesis="not requested",
            plain_language_summary="ok",
            draft_email=payload,
        )

        # Simulate uncertain outcome first, then manual reconciliation to SENT.
        from evidenceflow.delivery import GmailUncertainSendError

        uncertain_coord = DeliveryCoordinator(
            ledger=ledger,
            sender=_RecordingEmailSender(error=GmailUncertainSendError("timeout after POST")),
            now_fn=_fixed_now,
            tracer=tracer,
        )
        uncertain_outcome = uncertain_coord.deliver(report, payload, approval)
        assert uncertain_outcome.workflow_status is WorkflowStatus.FAILED
        assert uncertain_outcome.delivery_record is not None
        assert uncertain_outcome.delivery_record.status is DeliveryStatus.UNKNOWN

        reconciled = ledger.reconcile_unknown(
            uncertain_outcome.delivery_record.delivery_key,
            action=ReconciliationAction.CONFIRM_SENT,
            operator_id="op-1",
            reason="Verified Sent folder",
            gmail_message_id="gmail-confirmed-123",
        )
        assert reconciled.new_status is DeliveryStatus.SENT

        serialized = "\n".join(ev.model_dump_json() for ev in sink.events())
        assert secret_body not in serialized
        assert recipient not in serialized
        delivery_events = [
            ev for ev in sink.events() if ev.kind is TelemetryEventKind.DELIVERY_EVENT
        ]
        stages = {ev.attributes.get("stage") for ev in delivery_events}
        assert {
            "approval_verification",
            "attempt_started",
            "attempt_finished",
            "manual_reconciliation",
        } <= stages
    finally:
        ledger.close()
