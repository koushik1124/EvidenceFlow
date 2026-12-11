"""Offline unit tests for M4 deterministic eligibility engine, GroqClient, and four agents."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from evidenceflow.agents import (
    CriticAgent,
    EligibilityAgent,
    SearchRetrievalAgent,
    SummarizerAgent,
)
from evidenceflow.core import (
    GroqClient,
    LLMRequestError,
    LLMTransientError,
    validate_claim_citations,
)
from evidenceflow.retrieval import PubMedClient, load_synthetic_dataset
from evidenceflow.schemas import (
    EligibilityRuleName,
    EligibilityStatus,
    EvidenceCitation,
    EvidenceClaim,
    IncludedStudy,
    ResearchRequest,
    RetrievalCompleteness,
    RuleOutcome,
    SourceRecord,
    SourceRetrievalStatus,
    SourceType,
    StudyDesign,
    StudyPopulation,
)

TModel = TypeVar("TModel", bound=BaseModel)

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


def _metformin_request(
    *,
    sources: list[SourceType] | None = None,
) -> ResearchRequest:
    return ResearchRequest(
        question="Does metformin reduce cardiovascular events in adults with type 2 diabetes?",
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Cardiovascular events"],
        requested_sources=sources or [SourceType.SYNTHETIC],
    )


class StubLLMCompleter:
    """Deterministic stub implementing LLMCompleter for offline unit tests."""

    def __init__(self, structured_payload: dict[str, object]) -> None:
        self.structured_payload = structured_payload
        self.calls: list[tuple[str, str]] = []

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        del temperature, max_tokens
        self.calls.append((system_prompt, user_prompt))
        return json.dumps(self.structured_payload)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> TModel:
        del temperature, max_tokens
        self.calls.append((system_prompt, user_prompt))
        return response_model.model_validate(self.structured_payload)


def test_groq_client_retries_transient_and_fails_fast_on_auth_with_redaction() -> None:
    missing_key_client = GroqClient(api_key=None, transport=lambda *_: (200, "{}"))
    with pytest.raises(LLMRequestError, match="GROQ_API_KEY"):
        missing_key_client.generate_text("sys", "usr")

    attempts = {"n": 0}
    sleeps: list[float] = []

    def flaky_transport(
        url: str,
        headers: dict[str, str],
        payload: bytes,
        timeout: float,
    ) -> tuple[int, str]:
        del url, payload, timeout
        assert headers["Authorization"] == "Bearer gsk_secret_123"
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 429, "Rate limited"
        if attempts["n"] == 2:
            raise TimeoutError("Timed out")
        return 200, json.dumps({"choices": [{"message": {"content": "Grounded output"}}]})

    client = GroqClient(
        api_key="gsk_secret_123",
        transport=flaky_transport,
        sleep_fn=sleeps.append,
        max_retries=2,
        backoff_base_seconds=0.5,
    )
    assert client.generate_text("sys", "usr") == "Grounded output"
    assert sleeps == [0.5, 1.0]

    auth_calls = {"n": 0}

    def unauthorized_transport(
        url: str,
        headers: dict[str, str],
        payload: bytes,
        timeout: float,
    ) -> tuple[int, str]:
        del url, payload, timeout
        auth_calls["n"] += 1
        return 401, f"Invalid key: {headers['Authorization']} (gsk_secret_123)"

    bad_client = GroqClient(
        api_key="gsk_secret_123",
        transport=unauthorized_transport,
        sleep_fn=lambda _: None,
        max_retries=2,
    )
    with pytest.raises(LLMRequestError) as exc_info:
        bad_client.generate_text("sys", "usr")
    assert auth_calls["n"] == 1
    assert "gsk_secret_123" not in str(exc_info.value)
    assert "REDACTED" in str(exc_info.value)

    def always_503(*_: object) -> tuple[int, str]:
        return 503, "Service Unavailable"

    exhausted_client = GroqClient(
        api_key="gsk_secret_123",
        transport=always_503,
        sleep_fn=lambda _: None,
        max_retries=1,
    )
    with pytest.raises(LLMTransientError):
        exhausted_client.generate_text("sys", "usr")


def test_eligibility_agent_screens_all_eight_synthetic_records_accurately() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    agent = EligibilityAgent()
    request = _metformin_request()

    facts_list, decisions, included = agent.screen_studies(report.records, request)
    assert len(facts_list) == 8
    assert len(decisions) == 8

    decisions_by_id = {d.source_id: d for d in decisions}
    assert decisions_by_id["SYN001"].decision is EligibilityStatus.INCLUDE
    assert decisions_by_id["SYN002"].decision is EligibilityStatus.INCLUDE
    assert decisions_by_id["SYN008"].decision is EligibilityStatus.INCLUDE

    assert decisions_by_id["SYN003"].decision is EligibilityStatus.NEEDS_REVIEW
    assert (
        decisions_by_id["SYN003"].rule_results[EligibilityRuleName.SAMPLE_SIZE]
        is RuleOutcome.UNKNOWN
    )

    assert decisions_by_id["SYN004"].decision is EligibilityStatus.EXCLUDE
    assert (
        decisions_by_id["SYN004"].rule_results[EligibilityRuleName.PUBLICATION_YEAR]
        is RuleOutcome.FAIL
    )

    assert decisions_by_id["SYN005"].decision is EligibilityStatus.EXCLUDE
    assert (
        decisions_by_id["SYN005"].rule_results[EligibilityRuleName.HUMAN_POPULATION]
        is RuleOutcome.FAIL
    )

    assert decisions_by_id["SYN006"].decision is EligibilityStatus.EXCLUDE
    assert (
        decisions_by_id["SYN006"].rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.FAIL
    )

    assert decisions_by_id["SYN007"].decision is EligibilityStatus.EXCLUDE
    assert (
        decisions_by_id["SYN007"].rule_results[EligibilityRuleName.RANDOMIZED_TRIAL]
        is RuleOutcome.FAIL
    )

    assert [s.record.source_id for s in included] == ["SYN001", "SYN002", "SYN008"]


def test_eligibility_agent_llm_fallback_cannot_override_deterministic_thresholds() -> None:
    request = _metformin_request()

    # Unstructured abstract where deterministic regex leaves fields None;
    # LLM extracts sample_size=50, which deterministic rules must still reject.
    unstructured_n50 = SourceRecord(
        source_id="PMID:40000001",
        source_type=SourceType.PUBMED,
        title="Unstructured metformin study",
        publication_year=2023,
        abstract="We studied metformin versus control in type 2 diabetes for MACE outcomes.",
        metadata={"is_synthetic": False, "original": {"publication_types": []}},
    )
    stub_n50 = StubLLMCompleter(
        {
            "study_design": StudyDesign.RANDOMIZED_TRIAL.value,
            "human_or_animal": StudyPopulation.HUMAN.value,
            "population": "Adults with type 2 diabetes",
            "intervention": "Metformin",
            "comparator": "Control",
            "total_sample_size": 50,
            "outcome": "Major adverse cardiovascular events",
        }
    )
    agent_n50 = EligibilityAgent(llm=stub_n50)
    facts_n50 = agent_n50.extract_facts(unstructured_n50, request)
    assert len(stub_n50.calls) == 1
    assert "<untrusted_abstract>" in stub_n50.calls[0][1]
    assert facts_n50.total_sample_size == 50
    decision_n50 = agent_n50.evaluate(unstructured_n50, facts_n50, request)
    assert decision_n50.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.FAIL
    assert decision_n50.decision is EligibilityStatus.EXCLUDE

    # Even if LLM extracts valid sample_size=200, year=2014 still fails deterministically.
    unstructured_2014 = SourceRecord(
        source_id="PMID:40000002",
        source_type=SourceType.PUBMED,
        title="Earlier unstructured metformin study",
        publication_year=2014,
        abstract="Metformin vs control in diabetes for stroke.",
        metadata={"is_synthetic": False, "original": {"publication_types": []}},
    )
    stub_200 = StubLLMCompleter(
        {
            "study_design": StudyDesign.RANDOMIZED_TRIAL.value,
            "human_or_animal": StudyPopulation.HUMAN.value,
            "population": "Adults with type 2 diabetes",
            "intervention": "Metformin",
            "comparator": "Control",
            "total_sample_size": 200,
            "outcome": "Stroke",
        }
    )
    agent_2014 = EligibilityAgent(llm=stub_200)
    facts_2014 = agent_2014.extract_facts(unstructured_2014, request)
    decision_2014 = agent_2014.evaluate(unstructured_2014, facts_2014, request)
    assert decision_2014.rule_results[EligibilityRuleName.PUBLICATION_YEAR] is RuleOutcome.FAIL
    assert decision_2014.decision is EligibilityStatus.EXCLUDE


def test_search_retrieval_agent_complete_partial_and_failed_states(tmp_path: Path) -> None:
    esearch_xml = (
        "<eSearchResult><Count>1</Count><IdList><Id>38001001</Id></IdList></eSearchResult>"
    )
    efetch_xml = """<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID>38001001</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Live PubMed metformin trial</ArticleTitle>
            <Abstract>
              <AbstractText>
                This randomized trial enrolled 200 adults with type 2 diabetes.
              </AbstractText>
            </Abstract>
            <PublicationTypeList>
              <PublicationType>Randomized Controlled Trial</PublicationType>
            </PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    def ok_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        return (200, esearch_xml) if "esearch.fcgi" in url else (200, efetch_xml)

    fixed_now = datetime(2026, 12, 9, 17, 0, tzinfo=timezone.utc)
    both_agent = SearchRetrievalAgent(
        synthetic_dataset_path=DATASET_PATH,
        pubmed_client=PubMedClient(
            transport=ok_transport,
            min_request_interval_seconds=0.0,
            now_fn=lambda: fixed_now,
        ),
        pubmed_recent_days=3650,
        now_fn=lambda: fixed_now,
    )
    complete_res = both_agent.retrieve(
        _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    )
    assert complete_res.completeness is RetrievalCompleteness.COMPLETE
    assert len(complete_res.records) == 9
    assert complete_res.source_statuses == {
        SourceType.SYNTHETIC: SourceRetrievalStatus.SUCCEEDED,
        SourceType.PUBMED: SourceRetrievalStatus.SUCCEEDED,
    }
    assert complete_res.query_info["recent_definition"] == "pdat:reldate=3650_days"
    assert complete_res.query_info["search_date_utc"] == "2026-12-09T17:00:00+00:00"

    # PubMed fails while synthetic succeeds -> PARTIAL
    def fail_transport(url: str, timeout: float) -> tuple[int, str]:
        del url, timeout
        return 503, "PubMed unavailable"

    partial_agent = SearchRetrievalAgent(
        synthetic_dataset_path=DATASET_PATH,
        pubmed_client=PubMedClient(
            transport=fail_transport,
            sleep_fn=lambda _: None,
            min_request_interval_seconds=0.0,
            max_retries=1,
        ),
    )
    partial_res = partial_agent.retrieve(
        _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    )
    assert partial_res.completeness is RetrievalCompleteness.PARTIAL
    assert len(partial_res.records) == 8
    assert partial_res.source_statuses[SourceType.SYNTHETIC] is SourceRetrievalStatus.SUCCEEDED
    assert partial_res.source_statuses[SourceType.PUBMED] is SourceRetrievalStatus.FAILED
    assert SourceType.PUBMED in partial_res.source_errors

    # All requested sources fail -> FAILED
    missing_dataset = tmp_path / "does_not_exist.json"
    all_fail_agent = SearchRetrievalAgent(
        synthetic_dataset_path=missing_dataset,
        pubmed_client=PubMedClient(
            transport=fail_transport,
            sleep_fn=lambda _: None,
            min_request_interval_seconds=0.0,
            max_retries=0,
        ),
    )
    failed_res = all_fail_agent.retrieve(
        _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    )
    assert failed_res.completeness is RetrievalCompleteness.FAILED
    assert failed_res.records == []
    assert set(failed_res.source_errors.keys()) == {SourceType.SYNTHETIC, SourceType.PUBMED}


def test_summarizer_agent_outputs_grounded_claims_and_separates_provenance() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    request = _metformin_request(sources=[SourceType.SYNTHETIC, SourceType.PUBMED])
    eligibility_agent = EligibilityAgent()
    _, _, included_syn = eligibility_agent.screen_studies(report.records, request)

    pubmed_record = SourceRecord(
        source_id="PMID:38001099",
        source_type=SourceType.PUBMED,
        title="Live PubMed trial of metformin in type 2 diabetes",
        publication_year=2023,
        abstract=(
            "This randomized controlled trial enrolled 400 adults with type 2 diabetes "
            "and compared metformin with placebo for cardiovascular death over 24 months."
        ),
        source_url="https://pubmed.ncbi.nlm.nih.gov/38001099/",
        metadata={
            "pmid": "38001099",
            "is_synthetic": False,
            "original": {"publication_types": ["Randomized Controlled Trial"]},
        },
    )
    _, _, included_pm = eligibility_agent.screen_studies([pubmed_record], request)
    all_included: list[IncludedStudy] = [*included_pm, *included_syn]

    summarizer = SummarizerAgent()
    result = summarizer.summarize_with_narrative(request, all_included)

    assert result.pubmed_source_ids == ["PMID:38001099"]
    assert result.synthetic_source_ids == ["SYN001", "SYN002", "SYN008"]
    assert len(result.claims) == 4
    assert validate_claim_citations(result.claims, records=[s.record for s in all_included]) == []

    claims_by_source = {c.citations[0].source_id: c.claim_text for c in result.claims}
    assert "12/120" in claims_by_source["SYN001"]
    assert "20/120" in claims_by_source["SYN001"]
    assert "24/160" in claims_by_source["SYN002"]
    assert "16/160" in claims_by_source["SYN002"]
    assert "6/80" in claims_by_source["SYN008"]
    assert "7/80" in claims_by_source["SYN008"]
    assert "confidence interval not reported" in claims_by_source["SYN001"]
    assert "p-value not reported" in claims_by_source["SYN001"]

    assert "## Live PubMed Evidence" in result.narrative
    assert "## Synthetic Test-Fixture Evidence" in result.narrative


def test_critic_agent_catches_excluded_fabricated_provenance_and_significance_errors() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    request = _metformin_request()
    eligibility_agent = EligibilityAgent()
    facts_list, decisions, included = eligibility_agent.screen_studies(report.records, request)

    critic = CriticAgent()

    # (a) Excluded study SYN004 cited
    excluded_claim = EvidenceClaim(
        claim_id="bad-excluded",
        claim_text="SYN004 reported fewer events with metformin.",
        citations=[
            EvidenceCitation(
                source_id="SYN004",
                evidence_reference="SYN004:abstract",
                quoted_text="This synthetic randomized trial enrolled 180 adults",
            )
        ],
    )
    res_a = critic.critique(request, [excluded_claim], report.records, facts_list, decisions)
    assert res_a.passed is False
    assert any("SYN004" in issue for issue in res_a.issues)

    # (b) Fabricated PMID citation
    fabricated_claim = EvidenceClaim(
        claim_id="bad-fabricated",
        claim_text="PMID:99999999 showed cardiovascular protection.",
        citations=[
            EvidenceCitation(
                source_id="PMID:99999999",
                evidence_reference="PMID:99999999:abstract",
            )
        ],
    )
    res_b = critic.critique(request, [fabricated_claim], report.records, facts_list, decisions)
    assert res_b.passed is False
    assert any("PMID:99999999" in issue for issue in res_b.issues)

    # (c) Synthetic study described as a real PubMed trial
    conflated_claim = EvidenceClaim(
        claim_id="bad-conflation",
        claim_text="SYN001 is a real PubMed trial demonstrating cardiovascular outcomes.",
        citations=[
            EvidenceCitation(
                source_id="SYN001",
                evidence_reference="SYN001:abstract",
                quoted_text="enrolled 240 adults",
            )
        ],
    )
    res_c = critic.critique(request, [conflated_claim], report.records, facts_list, decisions)
    assert res_c.passed is False
    assert any("synthetic" in issue.lower() for issue in res_c.issues)

    # (d) Unsupported statistical significance claim when CIs and p-values are missing
    exaggerated_claim = EvidenceClaim(
        claim_id="bad-stats",
        claim_text=("SYN001 showed a statistically significant benefit (p < 0.01) for metformin."),
        citations=[
            EvidenceCitation(
                source_id="SYN001",
                evidence_reference="SYN001:abstract",
                quoted_text="enrolled 240 adults",
            )
        ],
    )
    res_d = critic.critique(
        request,
        [exaggerated_claim],
        report.records,
        facts_list,
        decisions,
        revision_number=0,
    )
    assert res_d.passed is False
    assert res_d.revision_instructions

    # Grounded summary claims pass revision 1 cleanly
    summarizer = SummarizerAgent()
    revised_summary = summarizer.summarize_with_narrative(request, included, critic_feedback=res_d)
    passed_report = critic.critique(
        request,
        revised_summary.claims,
        report.records,
        facts_list,
        decisions,
        revision_number=1,
        summary_text=revised_summary.narrative,
    )
    assert passed_report.passed is True
    assert passed_report.issues == []
    assert passed_report.revision_number == 1


def test_groq_client_response_model_resolution_and_missing_model_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GroqClient prefers response.model, falls back to configured model, else fails safely."""
    from evidenceflow.observability import InMemoryTraceSink, RunTracer, TelemetryEventKind
    from evidenceflow.schemas import StrictSchema
    from evidenceflow.schemas.models import NonEmptyStr

    class _Ping(StrictSchema):
        status: NonEmptyStr

    monkeypatch.setenv("GROQ_MODEL", "configured/model-from-env")

    # 1. Response model is None -> falls back to configured GROQ_MODEL; preserves usage/retries.
    attempts = {"n": 0}

    def none_model_transport(
        _url: str,
        _headers: dict[str, str],
        payload_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        req = json.loads(payload_bytes.decode("utf-8"))
        assert req["model"] == "configured/model-from-env"
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 503, "busy"
        return 200, json.dumps(
            {
                "model": None,
                "choices": [{"message": {"content": '{"status": "ok"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )

    sink = InMemoryTraceSink()
    tracer = RunTracer("run-model-fallback", sinks=[sink])
    client = GroqClient(
        api_key="gsk_secret_model_test",
        transport=none_model_transport,
        sleep_fn=lambda _: None,
        max_retries=1,
        tracer=tracer,
    )
    parsed, meta = client.generate_structured_with_metadata("sys", "usr", _Ping)
    assert parsed.status == "ok"
    assert meta.model == "configured/model-from-env"
    assert meta.retry_count == 1
    assert meta.usage_available is True
    assert meta.total_tokens == 15
    assert client.last_call_metadata is not None
    assert client.last_call_metadata.model == "configured/model-from-env"
    llm_events = [e for e in sink.events() if e.kind is TelemetryEventKind.LLM_CALLED]
    assert len(llm_events) == 2
    assert llm_events[1].attributes["model"] == "configured/model-from-env"

    # 2. API response includes actual model -> prefers response.model over configured model.
    def explicit_model_transport(*_: object) -> tuple[int, str]:
        return 200, json.dumps(
            {
                "model": "provider/actual-model",
                "choices": [{"message": {"content": "hello"}}],
            }
        )

    client_explicit = GroqClient(
        api_key="gsk_secret_model_test",
        model="configured/fallback-model",
        transport=explicit_model_transport,
        sleep_fn=lambda _: None,
    )
    text, text_meta = client_explicit.generate_text_with_metadata("sys", "usr")
    assert text == "hello"
    assert text_meta.model == "provider/actual-model"

    # 3. Both response.model and configured model unavailable -> raises sanitized LLMRequestError
    # (never Pydantic ValidationError) on both HTTP 200 (model=None) and HTTP 400 error paths.
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    for status_code, body in (
        (200, json.dumps({"model": None, "choices": [{"message": {"content": "ok"}}]})),
        (400, "Bad request involving gsk_secret_model_test"),
    ):

        def _failing_transport(
            _u: str,
            _h: dict[str, str],
            _p: bytes,
            _t: float,
            sc: int = status_code,
            b: str = body,
        ) -> tuple[int, str]:
            return sc, b

        no_model_client = GroqClient(
            api_key="gsk_secret_model_test",
            model="",
            transport=_failing_transport,
            sleep_fn=lambda _: None,
            max_retries=0,
        )
        with pytest.raises(LLMRequestError) as exc_info:
            no_model_client.generate_text("sys", "usr")
        assert "gsk_secret_model_test" not in str(exc_info.value)
        assert "model" in str(exc_info.value).lower()


def test_groq_json_mode_always_includes_json_instruction() -> None:
    """Every JSON-mode Groq request must include 'json' in messages per Groq API contract."""
    from evidenceflow.schemas import StrictSchema
    from evidenceflow.schemas.models import NonEmptyStr

    class _Probe(StrictSchema):
        status: NonEmptyStr

    captured_payloads: list[dict[str, object]] = []

    def inspecting_transport(
        _url: str,
        _headers: dict[str, str],
        payload_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        req = json.loads(payload_bytes.decode("utf-8"))
        assert isinstance(req, dict)
        captured_payloads.append(req)
        content = '{"status": "ok"}' if "response_format" in req else "plain response"
        return 200, json.dumps(
            {
                "model": "test/model",
                "choices": [{"message": {"content": content}}],
            }
        )

    client = GroqClient(
        api_key="gsk_json_mode_test",
        model="test/model",
        transport=inspecting_transport,
        sleep_fn=lambda _: None,
    )

    # 1. Caller omits 'json' -> GroqClient guarantees 'json' is present in system message.
    parsed = client.generate_structured("Audit input cleanly.", "Check items.", _Probe)
    assert parsed.status == "ok"
    req_injected = captured_payloads[0]
    assert req_injected["response_format"] == {"type": "json_object"}
    messages_injected = req_injected["messages"]
    assert isinstance(messages_injected, list)
    joined_injected = " ".join(str(msg.get("content", "")) for msg in messages_injected)
    assert "json" in joined_injected.lower()

    # 2. Caller already includes 'json' -> prompt is preserved without duplication.
    client.generate_structured("Return valid JSON.", "Provide status.", _Probe)
    req_explicit = captured_payloads[1]
    assert req_explicit["response_format"] == {"type": "json_object"}
    messages_explicit = req_explicit["messages"]
    assert isinstance(messages_explicit, list)
    assert messages_explicit[0]["content"] == "Return valid JSON."

    # 3. Plain-text generation does not enable response_format or alter messages.
    plain = client.generate_text("Plain prompt.", "Plain query.")
    assert plain == "plain response"
    req_plain = captured_payloads[2]
    assert "response_format" not in req_plain
    messages_plain = req_plain["messages"]
    assert isinstance(messages_plain, list)
    assert messages_plain[0]["content"] == "Plain prompt."


def test_critic_agent_llm_audit_includes_json_instruction_and_preserves_determinism() -> None:
    """CriticAgent LLM audit requests JSON and preserves deterministic rules."""
    request = _metformin_request(sources=[SourceType.SYNTHETIC])
    retrieval_agent = SearchRetrievalAgent(synthetic_dataset_path=DATASET_PATH)
    retrieval_report = retrieval_agent.retrieve(request)
    eligibility_agent = EligibilityAgent()
    facts_list, decisions, included = eligibility_agent.screen_studies(
        retrieval_report.records, request
    )

    summarizer = SummarizerAgent()
    summary = summarizer.summarize_with_narrative(request, included)

    captured_payloads: list[dict[str, object]] = []

    def critic_transport(
        _url: str,
        _headers: dict[str, str],
        payload_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        req = json.loads(payload_bytes.decode("utf-8"))
        assert isinstance(req, dict)
        captured_payloads.append(req)
        return 200, json.dumps(
            {
                "model": "test/critic-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "issues": [],
                                    "revision_instructions": [],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
            }
        )

    groq = GroqClient(
        api_key="gsk_critic_json_test",
        model="test/critic-model",
        transport=critic_transport,
        sleep_fn=lambda _: None,
    )
    critic = CriticAgent(llm=groq)
    report = critic.critique(
        request,
        summary.claims,
        retrieval_report.records,
        facts_list,
        decisions,
        summary_text=summary.narrative,
    )
    assert report.passed is True
    assert len(captured_payloads) == 1
    req = captured_payloads[0]
    assert req["response_format"] == {"type": "json_object"}
    messages = req["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 2
    assert "json" in str(messages[0]["content"]).lower()
    assert "json" in str(messages[1]["content"]).lower()

    # Deterministic failure (citing excluded SYN004) must still fail even when LLM approves.
    excluded_claim = EvidenceClaim(
        claim_id="bad-excluded",
        claim_text="SYN004 reported fewer events with metformin.",
        citations=[
            EvidenceCitation(
                source_id="SYN004",
                evidence_reference="SYN004:abstract",
                quoted_text="This synthetic randomized trial enrolled 180 adults",
            )
        ],
    )
    failed_report = critic.critique(
        request,
        [excluded_claim],
        retrieval_report.records,
        facts_list,
        decisions,
    )
    assert failed_report.passed is False
    assert any("SYN004" in issue for issue in failed_report.issues)
    assert len(captured_payloads) == 2


def test_eligibility_agent_normalizes_llm_enums_and_confidence_interval_without_inference() -> None:
    """_LLMExtractedFields normalizes real Groq enum/CI variants cleanly without guessing."""
    from evidenceflow.agents.eligibility import _LLMExtractedFields

    # Case-normalized human/animal/mixed/unknown, RCT, observational, sys-review->other,
    # unrecognized->unknown, and dict/list confidence_interval preservation.
    rct_payload = _LLMExtractedFields.model_validate(
        {
            "study_design": "Double-Blind Randomized Placebo-Controlled Trial",
            "human_or_animal": "Human",
            "population": "Adults with type 2 diabetes",
            "intervention": "Metformin",
            "comparator": "Placebo",
            "total_sample_size": 240,
            "outcome": "Major adverse cardiovascular events",
            "confidence_interval": {"level": "95%", "lower": 0.65, "upper": 0.94},
            "follow_up": "24 months",
            "p_value": 0.02,
        }
    )
    assert rct_payload.study_design is StudyDesign.RANDOMIZED_TRIAL
    assert rct_payload.human_or_animal is StudyPopulation.HUMAN
    assert rct_payload.confidence_interval is not None
    assert "0.65" in rct_payload.confidence_interval
    assert "0.94" in rct_payload.confidence_interval
    assert "95%" in rct_payload.confidence_interval

    sys_review = _LLMExtractedFields.model_validate(
        {
            "study_design": "Systematic review and meta-analysis of randomized controlled trials",
            "human_or_animal": "HUMAN",
            "confidence_interval": [0.61, 0.92],
        }
    )
    assert sys_review.study_design is StudyDesign.OTHER
    assert sys_review.human_or_animal is StudyPopulation.HUMAN
    assert sys_review.confidence_interval == "[0.61, 0.92]"

    observational = _LLMExtractedFields.model_validate(
        {
            "study_design": "Retrospective Cohort Study",
            "human_or_animal": "Mixed",
            "comparator": "Not reported",
            "confidence_interval": {"lower": None, "upper": None},
        }
    )
    assert observational.study_design is StudyDesign.OBSERVATIONAL
    assert observational.human_or_animal is StudyPopulation.MIXED
    assert observational.comparator is None
    assert observational.confidence_interval is None

    ambiguous = _LLMExtractedFields.model_validate(
        {
            "study_design": "Exploratory pilot clinical report",
            "human_or_animal": "unspecified subjects",
        }
    )
    assert ambiguous.study_design is StudyDesign.UNKNOWN
    assert ambiguous.human_or_animal is StudyPopulation.UNKNOWN

    animal = _LLMExtractedFields.model_validate(
        {"study_design": "Preclinical murine experiment", "human_or_animal": "Animal"}
    )
    assert animal.study_design is StudyDesign.ANIMAL_EXPERIMENT
    assert animal.human_or_animal is StudyPopulation.ANIMAL

    # End-to-end EligibilityAgent: ambiguous normalized facts stay NEEDS_REVIEW, never INCLUDE.
    record = SourceRecord(
        source_id="PMID:60000001",
        source_type=SourceType.PUBMED,
        title="Exploratory diabetes pilot",
        publication_year=2023,
        abstract="We explored metformin outcomes in outpatient clinics.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/60000001/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={"is_synthetic": False, "pmid": "60000001"},
    )
    agent = EligibilityAgent(
        llm=StubLLMCompleter(
            {
                "study_design": "Exploratory pilot clinical report",
                "human_or_animal": "Human",
                "population": "Adults with type 2 diabetes",
                "intervention": "Metformin",
                "outcome": "Cardiovascular events",
                "total_sample_size": None,
                "confidence_interval": {"estimate": "0.80", "lower": 0.62, "upper": 1.03},
            }
        )
    )
    facts = agent.extract_facts(record, _metformin_request())
    decision = agent.evaluate(record, facts, _metformin_request())
    assert facts.study_design is StudyDesign.UNKNOWN
    assert facts.human_or_animal is StudyPopulation.HUMAN
    assert facts.confidence_interval is not None
    assert "0.62" in facts.confidence_interval
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW


def test_groq_client_429_respects_retry_after_budget_and_eligibility_degrades() -> None:
    """HTTP 429 uses bounded Retry-After, honors wall-clock budget, and degrades safely."""
    from evidenceflow.observability import (
        BudgetCategory,
        BudgetExceededError,
        BudgetTracker,
        ExecutionBudget,
        InMemoryTraceSink,
        RunTracer,
        TelemetryEventKind,
    )

    sleeps: list[float] = []
    attempts = {"n": 0}
    sink = InMemoryTraceSink()
    tracer = RunTracer("run-429-retry-after", sinks=[sink])

    def retry_after_transport(
        _u: str,
        _h: dict[str, str],
        _b: bytes,
        _t: float,
    ) -> tuple[int, str, dict[str, str]]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 429, "Rate limit reached OTPM", {"Retry-After": "1.5"}
        return (
            200,
            json.dumps(
                {
                    "model": "configured/test-model",
                    "choices": [{"message": {"content": "Recovered after 429"}}],
                }
            ),
            {},
        )

    client = GroqClient(
        api_key="gsk_429_test",
        model="configured/test-model",
        max_retries=2,
        backoff_base_seconds=0.5,
        max_retry_wait_seconds=10.0,
        transport=retry_after_transport,
        sleep_fn=sleeps.append,
        tracer=tracer,
    )
    content, meta = client.generate_text_with_metadata("sys", "usr")
    assert content == "Recovered after 429"
    assert sleeps == [1.5]
    assert meta.retry_count == 1
    llm_events = [e for e in sink.events() if e.kind is TelemetryEventKind.LLM_CALLED]
    assert [e.status for e in llm_events] == ["retrying", "succeeded"]
    assert llm_events[0].attributes["http_status"] == 429
    assert llm_events[0].attributes["retry_after_seconds"] == 1.5
    assert llm_events[0].attributes["retry_delay_seconds"] == 1.5

    # Body-hint fallback when Retry-After header is absent
    hint_sleeps: list[float] = []
    hint_attempts = {"n": 0}

    def body_hint_transport(*_: object) -> tuple[int, str]:
        hint_attempts["n"] += 1
        if hint_attempts["n"] == 1:
            return 429, "Rate limit reached. Please try again in 750ms."
        return 200, json.dumps({"model": "m", "choices": [{"message": {"content": "ok"}}]})

    hint_client = GroqClient(
        api_key="gsk_hint",
        model="m",
        max_retries=1,
        backoff_base_seconds=0.1,
        transport=body_hint_transport,
        sleep_fn=hint_sleeps.append,
    )
    assert hint_client.generate_text("sys", "usr") == "ok"
    assert hint_sleeps == [0.75]

    # Retry-After larger than max_retry_wait_seconds aborts immediately without sleeping
    over_cap_sleeps: list[float] = []
    over_cap_client = GroqClient(
        api_key="gsk_cap",
        model="m",
        max_retries=2,
        max_retry_wait_seconds=5.0,
        transport=lambda *_: (429, "Rate limit", {"Retry-After": "120"}),
        sleep_fn=over_cap_sleeps.append,
    )
    with pytest.raises(LLMTransientError, match="exceeds bounded wait"):
        over_cap_client.generate_text("sys", "usr")
    assert over_cap_sleeps == []

    # Shared wall-clock deadline rejects Retry-After wait exceeding remaining budget
    now_clk = {"t": 0.0}
    budget_sleeps: list[float] = []
    budget = BudgetTracker(
        ExecutionBudget(max_run_seconds=2.0, max_llm_calls=5),
        clock_fn=lambda: now_clk["t"],
    )
    budget_client = GroqClient(
        api_key="gsk_deadline",
        model="m",
        max_retries=2,
        max_retry_wait_seconds=30.0,
        transport=lambda *_: (429, "OTPM limit", {"Retry-After": "5"}),
        sleep_fn=budget_sleeps.append,
        budget=budget,
    )
    with pytest.raises(BudgetExceededError) as exc_info:
        budget_client.generate_text("sys", "usr")
    assert exc_info.value.category is BudgetCategory.RUN_WALL_CLOCK
    assert budget_sleeps == []

    # Exhausted 429 on EligibilityAgent leaves unresolved fields UNKNOWN -> NEEDS_REVIEW
    pub_rec = SourceRecord(
        source_id="PMID:60000002",
        source_type=SourceType.PUBMED,
        title="Metformin heart trial",
        publication_year=2023,
        abstract="Randomized controlled trial of metformin in type 2 diabetes.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/60000002/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={"is_synthetic": False, "pmid": "60000002"},
    )
    degraded_client = GroqClient(
        api_key="gsk_429_fail",
        model="configured/model",
        max_retries=1,
        backoff_base_seconds=0.0,
        sleep_fn=lambda _: None,
        transport=lambda *_: (429, "OTPM rate limit"),
    )
    elig_agent = EligibilityAgent(llm=degraded_client)
    degraded_facts = elig_agent.extract_facts(pub_rec, _metformin_request())
    degraded_decision = elig_agent.evaluate(pub_rec, degraded_facts, _metformin_request())
    assert degraded_facts.total_sample_size is None
    assert degraded_decision.decision is EligibilityStatus.NEEDS_REVIEW


def test_intervention_role_classification_and_observed_pubmed_pmids() -> None:
    """Verify target, active comparator, background therapy, and unclear intervention roles."""
    from evidenceflow.core import EvidenceRegistry, classify_intervention_role
    from evidenceflow.schemas import InterventionRole

    request = _metformin_request(sources=[SourceType.PUBMED])
    agent = EligibilityAgent(llm=None)

    def _pm_record(
        source_id: str,
        *,
        year: int,
        title: str,
        abstract: str | None,
        pub_types: list[str] | None = None,
    ) -> SourceRecord:
        return SourceRecord(
            source_id=source_id,
            source_type=SourceType.PUBMED,
            title=title,
            publication_year=year,
            abstract=abstract,
            source_url=f"https://pubmed.ncbi.nlm.nih.gov/{source_id.split(':')[-1]}/",
            retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
            metadata={
                "is_synthetic": False,
                "pmid": source_id.split(":")[-1],
                "original": {
                    "publication_types": pub_types or ["Randomized Controlled Trial"],
                },
            },
        )

    # 1. Observed PMID:34672967 (SURPASS-4): Tirzepatide vs glargine + background metformin
    surpass4 = _pm_record(
        "PMID:34672967",
        year=2021,
        title=(
            "Tirzepatide versus insulin glargine in type 2 diabetes and increased "
            "cardiovascular risk (SURPASS-4): a randomised, open-label, parallel-group, "
            "multicentre, phase 3 trial."
        ),
        abstract=(
            "This randomized trial enrolled 2002 adults with type 2 diabetes receiving background "
            "antihyperglycemic medications including metformin. Participants were randomized to "
            "tirzepatide versus insulin glargine."
        ),
    )
    f_surpass = agent.extract_facts(surpass4, request)
    d_surpass = agent.evaluate(surpass4, f_surpass, request)
    assert d_surpass.intervention_role is InterventionRole.BACKGROUND_THERAPY
    assert d_surpass.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.FAIL
    assert d_surpass.decision is EligibilityStatus.EXCLUDE
    assert any("PMID:34672967" in ref for ref in d_surpass.intervention_evidence_references)

    # 2. Observed PMID:28344112 (SUSTAIN 4): Semaglutide vs glargine as add-on to metformin
    # Also prove a malicious/mistaken LLM cannot override background role to INCLUDE.
    sustain4 = _pm_record(
        "PMID:28344112",
        year=2017,
        title=(
            "Efficacy and safety of once-weekly semaglutide versus once-daily insulin glargine "
            "as add-on to metformin (with or without sulfonylureas) in insulin-naive patients "
            "with type 2 diabetes (SUSTAIN 4): a randomised, open-label, parallel-group, "
            "multicentre, multinational, phase 3a trial."
        ),
        abstract=(
            "This randomized controlled trial enrolled 1089 adults with type 2 diabetes on "
            "background metformin. Patients were allocated to once-weekly semaglutide versus "
            "once-daily insulin glargine as add-on to metformin."
        ),
    )
    adverse_llm_agent = EligibilityAgent(
        llm=StubLLMCompleter(
            {
                "study_design": "randomized_trial",
                "human_or_animal": "human",
                "population": "adults with type 2 diabetes",
                "intervention": "metformin",
                "comparator": "insulin glargine",
                "total_sample_size": 1089,
                "outcome": "cardiovascular events",
            }
        )
    )
    f_sustain = adverse_llm_agent.extract_facts(sustain4, request)
    d_sustain = adverse_llm_agent.evaluate(sustain4, f_sustain, request)
    assert d_sustain.intervention_role is InterventionRole.BACKGROUND_THERAPY
    assert d_sustain.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.FAIL
    assert d_sustain.decision is EligibilityStatus.EXCLUDE
    assert "PMID:28344112:title" in d_sustain.intervention_evidence_references

    # 3. Metformin as primary randomized intervention -> TARGET_INTERVENTION (PASS / INCLUDE)
    metformin_rct = _pm_record(
        "PMID:70000001",
        year=2022,
        title="Metformin versus placebo for cardiovascular events in adults with type 2 diabetes",
        abstract=(
            "This randomized, placebo-controlled trial enrolled 260 adults with type 2 diabetes. "
            "Participants were randomized to metformin or placebo. The primary outcome was "
            "cardiovascular events over 18 months."
        ),
    )
    f_met = agent.extract_facts(metformin_rct, request)
    d_met = agent.evaluate(metformin_rct, f_met, request)
    assert d_met.intervention_role is InterventionRole.TARGET_INTERVENTION
    assert d_met.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.PASS
    assert d_met.decision is EligibilityStatus.INCLUDE
    assert d_met.intervention_evidence_references

    # 4. Metformin as active comparator vs another active medication -> ACTIVE_COMPARATOR
    comparator_rct = _pm_record(
        "PMID:70000002",
        year=2022,
        title=(
            "Empagliflozin versus metformin for cardiovascular events in adults "
            "with type 2 diabetes"
        ),
        abstract=(
            "This randomized trial enrolled 300 adults with type 2 diabetes comparing "
            "empagliflozin with metformin for major adverse cardiovascular events."
        ),
    )
    f_comp = agent.extract_facts(comparator_rct, request)
    d_comp = agent.evaluate(comparator_rct, f_comp, request)
    assert d_comp.intervention_role is InterventionRole.ACTIVE_COMPARATOR
    assert d_comp.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.UNKNOWN
    assert d_comp.decision is EligibilityStatus.NEEDS_REVIEW
    assert "PMID:70000002:title" in d_comp.intervention_evidence_references

    # 5. Balanced add-on across both arms -> BACKGROUND_THERAPY (EXCLUDE)
    both_arms_bg = _pm_record(
        "PMID:70000003",
        year=2021,
        title="Sitagliptin plus metformin versus placebo plus metformin in type 2 diabetes",
        abstract=(
            "This randomized trial enrolled 220 adults with type 2 diabetes randomized to "
            "sitagliptin plus metformin or placebo plus metformin for cardiovascular events."
        ),
    )
    f_bg = agent.extract_facts(both_arms_bg, request)
    d_bg = agent.evaluate(both_arms_bg, f_bg, request)
    assert d_bg.intervention_role is InterventionRole.BACKGROUND_THERAPY
    assert d_bg.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.FAIL
    assert d_bg.decision is EligibilityStatus.EXCLUDE

    # 6. Multiple diabetes medications: ambiguous listing -> UNCLEAR (NEEDS_REVIEW)
    multi_unclear = _pm_record(
        "PMID:70000004",
        year=2021,
        title="Diabetes medications and cardiovascular risk in outpatient clinics",
        abstract=(
            "This randomized trial enrolled 210 adults with type 2 diabetes receiving "
            "metformin, sulfonylureas, or insulin without drug-arm allocation details."
        ),
    )
    multi_agent = EligibilityAgent(
        llm=StubLLMCompleter(
            {
                "study_design": "randomized_trial",
                "human_or_animal": "human",
                "population": "adults with type 2 diabetes",
                "intervention": "metformin, sulfonylureas, or insulin",
                "total_sample_size": 210,
                "outcome": "cardiovascular events",
            }
        )
    )
    f_multi = multi_agent.extract_facts(multi_unclear, request)
    d_multi = multi_agent.evaluate(multi_unclear, f_multi, request)
    assert d_multi.intervention_role is InterventionRole.UNCLEAR
    assert d_multi.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.UNKNOWN
    assert d_multi.decision is EligibilityStatus.NEEDS_REVIEW

    # 7. Ambiguous or missing intervention information -> UNCLEAR (NEEDS_REVIEW)
    missing_abs = _pm_record(
        "PMID:70000005",
        year=2021,
        title="Cardiovascular outcomes in adult type 2 diabetes",
        abstract=None,
    )
    f_miss = agent.extract_facts(missing_abs, request)
    d_miss = agent.evaluate(missing_abs, f_miss, request)
    role_miss = classify_intervention_role(missing_abs, f_miss, request)
    assert role_miss.role is InterventionRole.UNCLEAR
    assert d_miss.intervention_role is InterventionRole.UNCLEAR
    assert d_miss.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.UNKNOWN
    assert d_miss.decision is EligibilityStatus.NEEDS_REVIEW

    # Verify EvidenceTableRow propagates intervention_role cleanly without provenance mix-up
    reg = EvidenceRegistry()
    reg.register_records([surpass4, metformin_rct, comparator_rct])
    for f_obj, d_obj in ((f_surpass, d_surpass), (f_met, d_met), (f_comp, d_comp)):
        reg.attach_screening_result(f_obj, d_obj)
    rows_by_id = {row.source_id: row for row in reg.build_evidence_table()}
    assert rows_by_id["PMID:34672967"].intervention_role is InterventionRole.BACKGROUND_THERAPY
    assert rows_by_id["PMID:70000001"].intervention_role is InterventionRole.TARGET_INTERVENTION
    assert rows_by_id["PMID:70000002"].intervention_role is InterventionRole.ACTIVE_COMPARATOR


def test_observational_posthoc_and_existing_background_metformin_regressions() -> None:
    """Verify parent-RCT observational post-hoc exposure and existing-metformin background cues."""
    from evidenceflow.schemas import InterventionRole

    request = _metformin_request(sources=[SourceType.PUBMED])

    # 1. Parent RCT publication type tag must not override observational propensity analysis
    # (PMID:30672083 structural pattern: baseline metformin users vs non-users inside TREAT)
    nested_obs = SourceRecord(
        source_id="PMID:30672083",
        source_type=SourceType.PUBMED,
        title="Metformin use and cardiovascular events in patients with type 2 diabetes and CKD.",
        publication_year=2019,
        abstract=(
            "Cardiovascular death, myocardial infarction, and stroke were compared in metformin "
            "users and non-users with diabetes and CKD enrolled in the Trial to Reduce "
            "Cardiovascular Events with Aranesp Therapy (TREAT). Outcomes were compared after "
            "propensity matching of users and non-users and in multivariable proportional hazards "
            "models. There were 591 individuals who used metformin at baseline and 3447 non-users."
        ),
        source_url="https://pubmed.ncbi.nlm.nih.gov/30672083/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={
            "is_synthetic": False,
            "pmid": "30672083",
            "original": {"publication_types": ["Journal Article", "Randomized Controlled Trial"]},
        },
    )
    obs_llm_agent = EligibilityAgent(
        llm=StubLLMCompleter(
            {
                "study_design": "randomized_trial",
                "human_or_animal": "human",
                "population": "adults with type 2 diabetes and CKD",
                "intervention": "metformin",
                "comparator": "non-users",
                "total_sample_size": 4038,
                "outcome": "cardiovascular death, myocardial infarction, stroke",
            }
        )
    )
    f_obs = obs_llm_agent.extract_facts(nested_obs, request)
    d_obs = obs_llm_agent.evaluate(nested_obs, f_obs, request)
    assert f_obs.study_design is StudyDesign.OBSERVATIONAL
    assert d_obs.rule_results[EligibilityRuleName.RANDOMIZED_TRIAL] is RuleOutcome.FAIL
    assert d_obs.intervention_role is InterventionRole.UNCLEAR
    assert (
        d_obs.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE] is RuleOutcome.PASS
    )
    assert d_obs.decision is EligibilityStatus.EXCLUDE
    assert "PMID:30672083:title" in d_obs.evidence_references
    assert "PMID:30672083:abstract" in d_obs.evidence_references

    # 2. Background metformin with another active drug randomized (PMID:27687032 pattern)
    bg_bromocriptine = SourceRecord(
        source_id="PMID:27687032",
        source_type=SourceType.PUBMED,
        title=(
            "Impact of bromocriptine-QR therapy on cardiovascular outcomes in type 2 diabetes "
            "mellitus subjects on metformin."
        ),
        publication_year=2016,
        abstract=(
            "This randomized placebo-controlled clinical study assessed the impact of B-QR "
            "addition to existing metformin therapy on cardiovascular events in T2DM subjects. "
            "1791 subjects (1208 B-QR; 583 placebo) on metformin at baseline derived from the "
            "Cycloset Safety Trial were included."
        ),
        source_url="https://pubmed.ncbi.nlm.nih.gov/27687032/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={
            "is_synthetic": False,
            "pmid": "27687032",
            "original": {"publication_types": ["Randomized Controlled Trial"]},
        },
    )
    for agent_candidate in (
        EligibilityAgent(llm=None),
        EligibilityAgent(
            llm=StubLLMCompleter(
                {
                    "study_design": "randomized_trial",
                    "human_or_animal": "human",
                    "population": "adults with type 2 diabetes",
                    "intervention": "bromocriptine-QR",
                    "comparator": "placebo",
                    "total_sample_size": 1791,
                    "outcome": "cardiovascular events",
                }
            )
        ),
    ):
        f_bg = agent_candidate.extract_facts(bg_bromocriptine, request)
        d_bg = agent_candidate.evaluate(bg_bromocriptine, f_bg, request)
        assert d_bg.intervention_role is InterventionRole.BACKGROUND_THERAPY
        assert d_bg.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.FAIL
        assert d_bg.decision is EligibilityStatus.EXCLUDE
        assert d_bg.intervention_evidence_references

    # 3. Genuine post-2015 randomized metformin vs placebo RCT -> TARGET_INTERVENTION
    genuine_rct = SourceRecord(
        source_id="PMID:70000099",
        source_type=SourceType.PUBMED,
        title="Metformin versus placebo for cardiovascular events in adults with type 2 diabetes",
        publication_year=2023,
        abstract=(
            "This randomized controlled trial enrolled 240 adults with type 2 diabetes. "
            "Participants were randomized to metformin or placebo. The primary outcome was "
            "cardiovascular death and myocardial infarction over 24 months."
        ),
        source_url="https://pubmed.ncbi.nlm.nih.gov/70000099/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={
            "is_synthetic": False,
            "pmid": "70000099",
            "original": {"publication_types": ["Randomized Controlled Trial"]},
        },
    )
    det_agent = EligibilityAgent(llm=None)
    f_gen = det_agent.extract_facts(genuine_rct, request)
    d_gen = det_agent.evaluate(genuine_rct, f_gen, request)
    assert f_gen.study_design is StudyDesign.RANDOMIZED_TRIAL
    assert d_gen.intervention_role is InterventionRole.TARGET_INTERVENTION
    assert d_gen.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.PASS
    assert d_gen.decision is EligibilityStatus.INCLUDE


def test_numeric_arm_rejection_and_alpha_numeric_treatment_preservation() -> None:
    """Reject pure-numeric count pairs like (4347 vs 3161) while preserving drug codes."""
    from evidenceflow.core.eligibility import _extract_head_to_head_arms
    from evidenceflow.schemas import InterventionRole

    # Legitimate treatment names containing digits + letters must remain extractable.
    assert ("GLP-1", "SGLT2") in _extract_head_to_head_arms("GLP-1 versus SGLT2 in adults.")
    assert ("insulin 300", "placebo") in _extract_head_to_head_arms(
        "insulin 300 versus placebo in adults."
    )
    assert (
        _extract_head_to_head_arms("Non-severe hypoglycaemic episodes (4347 vs 3161, p<0.001).")
        == []
    )

    # PMID:26916684 regression: metformin vs placebo factorial arm with surrogate IMT outcome.
    request = _metformin_request(sources=[SourceType.PUBMED])
    cimt_metformin = SourceRecord(
        source_id="PMID:26916684",
        source_type=SourceType.PUBMED,
        title=(
            "Metformin versus placebo in combination with insulin analogues in patients with "
            "type 2 diabetes mellitus-the randomised, blinded Copenhagen Insulin and Metformin "
            "Therapy (CIMT) trial."
        ),
        publication_year=2016,
        abstract=(
            "In a 2 x 3 factorial design, 412 participants with type 2 diabetes were in addition "
            "to open-labelled insulin treatment randomly assigned 1:1 to 18 months blinded "
            "metformin (1 g twice daily) versus placebo. The primary outcome was change in the "
            "mean carotid IMT (a marker of subclinical cardiovascular disease). The metformin "
            "group had more non-severe hypoglycaemic episodes (4347 vs 3161, p<0.001)."
        ),
        source_url="https://pubmed.ncbi.nlm.nih.gov/26916684/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={
            "is_synthetic": False,
            "pmid": "26916684",
            "original": {
                "publication_types": ["Journal Article", "Randomized Controlled Trial"],
                "total_sample_size": 412,
            },
        },
    )
    agent = EligibilityAgent(llm=None)
    facts = agent.extract_facts(cimt_metformin, request)
    decision = agent.evaluate(cimt_metformin, facts, request)

    assert facts.intervention is not None
    assert "4347" not in facts.intervention
    assert facts.comparator is None or "3161" not in facts.comparator
    assert "metformin" in facts.intervention.lower()
    assert decision.intervention_role is InterventionRole.TARGET_INTERVENTION
    assert decision.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.PASS
    assert (
        decision.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
        is RuleOutcome.UNKNOWN
    )
    assert decision.decision is EligibilityStatus.NEEDS_REVIEW


def test_factorial_companion_publication_vs_background_therapy() -> None:
    """Distinguish factorial co-randomized arms (PMID:26916685) from background add-on therapy."""
    from evidenceflow.schemas import InterventionRole

    request = _metformin_request(sources=[SourceType.PUBMED])
    cimt_insulin = SourceRecord(
        source_id="PMID:26916685",
        source_type=SourceType.PUBMED,
        title=(
            "Effects of biphasic, basal-bolus or basal insulin analogue treatments on carotid "
            "intima-media thickness in patients with type 2 diabetes mellitus: the randomised "
            "Copenhagen Insulin and Metformin Therapy (CIMT) trial."
        ),
        publication_year=2016,
        abstract=(
            "In a 2 x 3 factorial design, participants with type 2 diabetes were, in addition to "
            "metformin versus placebo, randomised to 18 months open-label biphasic insulin aspart "
            "1-3 times daily (n=137) versus insulin aspart 3 times daily in combination with "
            "insulin detemir once daily (n=138) versus insulin detemir alone once daily (n=137). "
            "Primary outcome was change in mean carotid IMT (a marker of subclinical "
            "cardiovascular disease)."
        ),
        source_url="https://pubmed.ncbi.nlm.nih.gov/26916685/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={
            "is_synthetic": False,
            "pmid": "26916685",
            "original": {
                "publication_types": ["Journal Article", "Randomized Controlled Trial"],
                "total_sample_size": 412,
            },
        },
    )
    for candidate_agent in (
        EligibilityAgent(llm=None),
        EligibilityAgent(
            llm=StubLLMCompleter(
                {
                    "study_design": "randomized_trial",
                    "human_or_animal": "human",
                    "population": "adults with type 2 diabetes",
                    "intervention": "biphasic, basal-bolus, or basal insulin analogues",
                    "comparator": "insulin regimens",
                    "total_sample_size": 412,
                    "outcome": "change in mean carotid IMT",
                }
            )
        ),
    ):
        facts = candidate_agent.extract_facts(cimt_insulin, request)
        decision = candidate_agent.evaluate(cimt_insulin, facts, request)
        assert decision.intervention_role is not InterventionRole.BACKGROUND_THERAPY
        assert decision.intervention_role is InterventionRole.UNCLEAR
        assert (
            decision.rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] is RuleOutcome.UNKNOWN
        )
        assert any("factorial" in reason.lower() for reason in decision.reasons)
        assert (
            decision.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
            is RuleOutcome.UNKNOWN
        )
        assert decision.decision is EligibilityStatus.NEEDS_REVIEW


def test_abstract_vs_verified_fulltext_sample_size_boundary_pmid_39761379() -> None:
    """Keep abstract-only missing N as NEEDS_REVIEW, and exclude when verified N=16 < 51."""
    from evidenceflow.schemas import InterventionRole

    request = _metformin_request(sources=[SourceType.PUBMED])
    base_title = (
        "Effects of Metformin on Postprandial Blood Pressure, Heart Rate, Gastric Emptying, "
        "GLP-1, and Prevalence of Postprandial Hypotension in Type 2 Diabetes: A Double-Blind "
        "Placebo-Controlled Crossover Study."
    )
    base_abstract = (
        "This double-blind, placebo-controlled crossover randomized trial evaluated metformin "
        "versus placebo on postprandial blood pressure, postprandial hypotension events, heart "
        "rate, gastric emptying, and GLP-1 in individuals with type 2 diabetes."
    )
    abstract_only = SourceRecord(
        source_id="PMID:39761379",
        source_type=SourceType.PUBMED,
        title=base_title,
        publication_year=2025,
        abstract=base_abstract,
        source_url="https://pubmed.ncbi.nlm.nih.gov/39761379/",
        retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        metadata={
            "is_synthetic": False,
            "pmid": "39761379",
            "original": {"publication_types": ["Randomized Controlled Trial"]},
        },
    )
    llm_abstract = EligibilityAgent(
        llm=StubLLMCompleter(
            {
                "study_design": "randomized_trial",
                "human_or_animal": "human",
                "population": "individuals with type 2 diabetes",
                "intervention": "metformin",
                "comparator": "placebo",
                "total_sample_size": None,
                "outcome": "postprandial blood pressure, heart rate, gastric emptying, GLP-1",
            }
        )
    )
    facts_abs = llm_abstract.extract_facts(abstract_only, request)
    decision_abs = llm_abstract.evaluate(abstract_only, facts_abs, request)
    assert facts_abs.total_sample_size is None
    assert decision_abs.intervention_role is InterventionRole.TARGET_INTERVENTION
    assert decision_abs.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.UNKNOWN
    assert (
        decision_abs.rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE]
        is RuleOutcome.UNKNOWN
    )
    assert decision_abs.decision is EligibilityStatus.NEEDS_REVIEW

    # With verified structured full-text sample size N=16 (< 51), deterministic rule excludes.
    verified_fulltext = abstract_only.model_copy(
        update={
            "metadata": {
                "is_synthetic": False,
                "pmid": "39761379",
                "original": {"publication_types": ["Randomized Controlled Trial"]},
                "derived": {
                    "study_design": "randomized_trial",
                    "human_or_animal": "human",
                    "total_sample_size": 16,
                },
            }
        }
    )
    facts_ft = llm_abstract.extract_facts(verified_fulltext, request)
    decision_ft = llm_abstract.evaluate(verified_fulltext, facts_ft, request)
    assert facts_ft.total_sample_size == 16
    assert decision_ft.rule_results[EligibilityRuleName.SAMPLE_SIZE] is RuleOutcome.FAIL
    assert decision_ft.decision is EligibilityStatus.EXCLUDE
