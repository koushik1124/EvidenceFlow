"""End-to-end integration tests for EvidenceFlow M7.5 workflow and CLI readiness."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from evidenceflow.agents import (
    CriticAgent,
    EligibilityAgent,
    SearchRetrievalAgent,
    SummarizerAgent,
)
from evidenceflow.cli import main as cli_main
from evidenceflow.delivery import (
    ApprovalVerificationError,
    DeliveryCoordinator,
    DeliveryLedger,
    GmailUncertainSendError,
    ReconciliationAction,
    UncertainDeliveryError,
    create_approval_record,
)
from evidenceflow.observability.budget import BudgetTracker, ExecutionBudget
from evidenceflow.observability.tracer import InMemoryTraceSink, RunTracer
from evidenceflow.orchestration import ResearchOrchestrator
from evidenceflow.retrieval.models import PubMedRetrievalReport, PubMedSearchQuery
from evidenceflow.schemas import (
    ApprovalDecision,
    DeliveryStatus,
    EmailPayload,
    EvidenceCitation,
    EvidenceClaim,
    IncludedStudy,
    PublicationDateRange,
    ResearchRequest,
    SourceRecord,
    SourceType,
    WorkflowStatus,
)


class _FakePubMedClient:
    """Offline mock PubMedClient returning one deterministic live-style record."""

    def search(self, query: PubMedSearchQuery) -> PubMedRetrievalReport:
        del query
        now_iso = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc).isoformat()
        record = SourceRecord(
            source_id="PMID:40100001",
            source_type=SourceType.PUBMED,
            title=(
                "Randomized trial of metformin on cardiovascular events "
                "in adults with type 2 diabetes"
            ),
            publication_year=2023,
            abstract=(
                "This randomized, placebo-controlled trial enrolled 180 adults aged 40 to 75 "
                "years with type 2 diabetes. Participants were randomized to metformin (90 "
                "participants) or placebo (90 participants) in addition to usual care. The "
                "primary outcome was cardiovascular death, myocardial infarction and stroke "
                "over 24 months, occurring in 10 metformin participants and 18 placebo "
                "participants. No confidence interval or p value is reported in this abstract."
            ),
            source_url="https://pubmed.ncbi.nlm.nih.gov/40100001/",
            retrieved_at=datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc),
            metadata={
                "is_synthetic": False,
                "pmid": "40100001",
                "publication_types": ["Randomized Controlled Trial"],
                "search_date_utc": now_iso,
                "recent_definition": "all_years",
                "derived": {
                    "study_design": "randomized_trial",
                    "human_or_animal": "human",
                    "total_sample_size": 180,
                },
            },
        )
        return PubMedRetrievalReport(
            query="metformin cardiovascular events",
            effective_query="metformin cardiovascular events",
            search_date_utc=now_iso,
            recent_definition="all_years",
            total_matching_count=1,
            fetched_pmid_count=1,
            deduplicated_pmid_count=1,
            parsed_record_count=1,
            skipped_article_count=0,
            records=[record],
        )


class _RecordingEmailSender:
    """In-memory mock EmailSender recording exact dispatched payloads."""

    def __init__(self, *, fail_uncertain: bool = False) -> None:
        self.calls: list[EmailPayload] = []
        self.fail_uncertain = fail_uncertain

    def send_email(self, payload: EmailPayload) -> str:
        self.calls.append(payload)
        if self.fail_uncertain:
            raise GmailUncertainSendError("Simulated post-dispatch transport timeout.")
        return f"gmail-msg-{len(self.calls):03d}"


def _sample_request(*, include_pubmed: bool = True) -> ResearchRequest:
    sources = [SourceType.SYNTHETIC]
    if include_pubmed:
        sources.append(SourceType.PUBMED)
    return ResearchRequest(
        question=(
            "What is the effect of metformin on cardiovascular outcomes "
            "in adults with type 2 diabetes mellitus?"
        ),
        population="adults with type 2 diabetes mellitus",
        intervention="metformin",
        outcomes=["cardiovascular events", "cardiovascular mortality"],
        requested_sources=sources,
    )


def test_e2e_workflow_provenance_approval_binding_and_delivery_safety(tmp_path: Path) -> None:
    """Exercise full pipeline from ResearchRequest through approval-bound Gmail delivery."""
    sink = InMemoryTraceSink()
    tracer = RunTracer(run_id="e2e-run-001", sinks=[sink])
    budget = BudgetTracker(ExecutionBudget(), tracer=tracer)

    retrieval = SearchRetrievalAgent(
        synthetic_dataset_path=Path("data/synthetic_clinical_abstracts.json"),
        pubmed_client=_FakePubMedClient(),  # type: ignore[arg-type]
    )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=retrieval,
        eligibility_agent=EligibilityAgent(llm=None),
        summarizer_agent=SummarizerAgent(llm=None),
        critic_agent=CriticAgent(llm=None),
    )

    report = orchestrator.run(
        _sample_request(include_pubmed=True),
        recipient="reviewer@example.org",
        run_id="e2e-run-001",
        tracer=tracer,
        budget=budget,
    )

    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert report.critic_passed is True
    assert report.draft_email is not None
    assert set(report.included_source_ids) == {"SYN001", "SYN002", "SYN008", "PMID:40100001"}
    assert "SYN003" in report.needs_review_source_ids
    assert set(report.excluded_source_ids) == {"SYN004", "SYN005", "SYN006", "SYN007"}

    # Provenance remains strictly separated across evidence table & syntheses.
    syn_rows = [row for row in report.evidence_table if row.source_type is SourceType.SYNTHETIC]
    pm_rows = [row for row in report.evidence_table if row.source_type is SourceType.PUBMED]
    assert len(syn_rows) == 8
    assert len(pm_rows) == 1
    assert all(row.is_synthetic is True and row.pmid is None for row in syn_rows)
    assert all(row.is_synthetic is False and row.pmid == "40100001" for row in pm_rows)
    assert (
        "SYN001" in report.synthetic_synthesis and "PMID:40100001" not in report.synthetic_synthesis
    )
    assert "PMID:40100001" in report.pubmed_synthesis and "SYN001" not in report.pubmed_synthesis

    ledger = DeliveryLedger(db_path=tmp_path / "delivery.db")
    sender = _RecordingEmailSender()
    coordinator = DeliveryCoordinator(ledger=ledger, sender=sender, tracer=tracer)
    draft = report.draft_email

    # 1. Missing, non-approved, or payload-tampered approvals raise ApprovalVerificationError.
    rejected_approval = create_approval_record(draft, decision=ApprovalDecision.REJECTED)
    with pytest.raises(ApprovalVerificationError):
        coordinator.deliver(report.model_copy(deep=True), draft, rejected_approval)
    rejected_outcome = coordinator.process_decision(
        report.model_copy(deep=True), draft, rejected_approval
    )
    assert rejected_outcome.workflow_status is WorkflowStatus.REJECTED
    assert len(sender.calls) == 0

    approved = create_approval_record(draft, decision=ApprovalDecision.APPROVED)
    for tampered in (
        EmailPayload(recipient="other@example.org", subject=draft.subject, body=draft.body),
        EmailPayload(
            recipient=draft.recipient, subject=f"{draft.subject} [edited]", body=draft.body
        ),
        EmailPayload(recipient=draft.recipient, subject=draft.subject, body=f"{draft.body}\nextra"),
    ):
        with pytest.raises(ApprovalVerificationError):
            coordinator.deliver(report.model_copy(deep=True), tampered, approved)
        assert len(sender.calls) == 0

    # 2. Exact approved payload sends once and subsequent identical deliver reuses ledger record.
    retry_report = report.model_copy(deep=True)
    first_outcome = coordinator.deliver(report, draft, approved)
    assert first_outcome.workflow_status is WorkflowStatus.COMPLETED
    assert first_outcome.delivery_record is not None
    assert first_outcome.delivery_record.status is DeliveryStatus.SENT
    assert first_outcome.delivery_record.gmail_message_id == "gmail-msg-001"
    assert len(sender.calls) == 1

    duplicate_outcome = coordinator.deliver(retry_report, draft, approved)
    assert duplicate_outcome.workflow_status is WorkflowStatus.COMPLETED
    assert duplicate_outcome.reused_sent_record is True
    assert len(sender.calls) == 1


def test_e2e_rejects_fabricated_claims_and_fails_closed() -> None:
    """Unsupported claims and fabricated citations must fail CriticAgent and orchestrator."""

    from evidenceflow.agents.summarizer import SummaryResult

    class _FabricatingSummarizer(SummarizerAgent):
        def summarize(
            self,
            request: ResearchRequest,
            included_studies: Any,
            critic_feedback: Any = None,
        ) -> list[EvidenceClaim]:
            del request, included_studies, critic_feedback
            return [
                EvidenceClaim(
                    claim_id="bad-1",
                    claim_text="Live PMID:99999999 proved clinical benefit (p=0.001).",
                    citations=[
                        EvidenceCitation(
                            source_id="PMID:99999999",
                            evidence_reference="PMID:99999999:abstract",
                            quoted_text="fabricated quote",
                        )
                    ],
                )
            ]

        def summarize_with_narrative(
            self,
            request: ResearchRequest,
            included_studies: Any,
            critic_feedback: Any = None,
        ) -> SummaryResult:
            claims = self.summarize(request, included_studies, critic_feedback)
            return SummaryResult(
                claims=claims,
                narrative="Live PMID:99999999 proved clinical benefit (p=0.001).",
            )

    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path("data/synthetic_clinical_abstracts.json")
        ),
        summarizer_agent=_FabricatingSummarizer(llm=None),
        critic_agent=CriticAgent(llm=None),
        max_revisions=1,
    )
    report = orchestrator.run(
        _sample_request(include_pubmed=False),
        recipient="reviewer@example.org",
        run_id="e2e-fail-closed",
    )

    assert report.critic_passed is False
    assert report.claims == []
    assert report.critic_reports
    assert any("PMID:99999999" in issue for issue in report.critic_reports[-1].issues)
    assert any("Withheld ungrounded claim" in note for note in report.limitations_and_disclosures)

    # Also verify direct CriticAgent check catches non-included citation & p-value claim.
    direct_report = CriticAgent(llm=None).critique_included(
        _sample_request(include_pubmed=False),
        [
            EvidenceClaim(
                claim_id="bad-excluded",
                claim_text="SYN004 demonstrated significant benefit (p<0.01).",
                citations=[
                    EvidenceCitation(
                        source_id="SYN004",
                        evidence_reference="SYN004:abstract",
                    )
                ],
            )
        ],
        included_studies=[],
        revision_number=0,
    )
    assert direct_report.passed is False
    assert direct_report.issues


def test_e2e_zero_qualifying_studies_disclosed_explicitly() -> None:
    """Zero qualifying studies must produce explicit disclosures and empty claims without error."""
    request = ResearchRequest(
        question="What is the effect of rivaroxaban on cardiovascular outcomes?",
        population="adults with type 2 diabetes mellitus",
        intervention="rivaroxaban",
        outcomes=["cardiovascular events"],
        publication_date_range=PublicationDateRange(start_year=2024, end_year=2025),
        requested_sources=[SourceType.SYNTHETIC],
    )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path("data/synthetic_clinical_abstracts.json")
        ),
        eligibility_agent=EligibilityAgent(llm=None),
        summarizer_agent=SummarizerAgent(llm=None),
        critic_agent=CriticAgent(llm=None),
    )

    report = orchestrator.run(request, recipient="reviewer@example.org", run_id="e2e-zero-included")
    assert report.status is WorkflowStatus.AWAITING_APPROVAL
    assert report.included_source_ids == []
    assert report.claims == []
    assert report.critic_passed is True
    assert report.has_substantive_validation is False
    assert report.critic_validation_scope == "no_claims_to_validate"
    assert report.draft_email is not None
    assert "NOT APPLICABLE - ZERO CLAIMS" in report.draft_email.body
    assert "Critic Validation: PASSED" not in report.draft_email.body
    assert any("Zero" in note or "zero" in note for note in report.limitations_and_disclosures)
    assert any(
        "substantive evidence validation" in note for note in report.limitations_and_disclosures
    )
    assert "Zero" in report.synthetic_synthesis


def test_e2e_uncertain_gmail_send_never_auto_retries(tmp_path: Path) -> None:
    """Uncertain Gmail failure leaves ledger UNKNOWN and blocks automatic resend."""
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path("data/synthetic_clinical_abstracts.json")
        )
    )
    report = orchestrator.run(
        _sample_request(include_pubmed=False),
        recipient="reviewer@example.org",
        run_id="e2e-uncertain-gmail",
    )
    assert report.draft_email is not None

    ledger = DeliveryLedger(db_path=tmp_path / "delivery_uncertain.db")
    sender = _RecordingEmailSender(fail_uncertain=True)
    coordinator = DeliveryCoordinator(ledger=ledger, sender=sender)
    approved = create_approval_record(report.draft_email, decision=ApprovalDecision.APPROVED)
    retry_report = report.model_copy(deep=True)

    first = coordinator.deliver(report, report.draft_email, approved)
    assert first.workflow_status is WorkflowStatus.FAILED
    assert first.retry_permitted is False
    assert first.delivery_record is not None
    assert first.delivery_record.status is DeliveryStatus.UNKNOWN
    assert len(sender.calls) == 1

    # Second attempt must block blind retry explicitly with UncertainDeliveryError.
    assert retry_report.draft_email is not None
    with pytest.raises(UncertainDeliveryError):
        coordinator.deliver(retry_report, retry_report.draft_email, approved)
    assert len(sender.calls) == 1

    reconciled = ledger.reconcile_unknown(
        first.delivery_record.delivery_key,
        action=ReconciliationAction.CONFIRM_SENT,
        operator_id="ops-reviewer",
        reason="Verified in Gmail Sent folder",
        gmail_message_id="gmail-confirmed-999",
    )
    assert reconciled.new_status is DeliveryStatus.SENT
    assert reconciled.gmail_message_id == "gmail-confirmed-999"


def test_cli_offline_and_missing_credential_smoke_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline CLI succeeds and smoke checks report missing config safely."""
    trace_file = tmp_path / "trace.jsonl"
    report_file = tmp_path / "report.json"

    rc = cli_main(
        [
            "run-offline",
            "--recipient",
            "reviewer@example.org",
            "--trace-jsonl",
            str(trace_file),
            "--output-json",
            str(report_file),
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["status"] == "awaiting_approval"
    assert captured["included_source_ids"] == ["SYN001", "SYN002", "SYN008"]
    assert captured["critic_passed"] is True
    assert captured["has_draft_email"] is True
    assert trace_file.is_file()
    assert report_file.is_file()

    # Clear live credentials and confirm crisp non-secret configuration errors.
    for var in (
        "GROQ_API_KEY",
        "GMAIL_ACCESS_TOKEN",
        "GMAIL_CLIENT_ID",
        "GMAIL_CLIENT_SECRET",
        "GMAIL_REFRESH_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    missing_env = tmp_path / "nonexistent.env"

    groq_rc = cli_main(["smoke-groq", "--env-file", str(missing_env)])
    groq_err = capsys.readouterr().err
    assert groq_rc == 2
    assert "GROQ_API_KEY" in groq_err

    gmail_rc = cli_main(
        [
            "gmail-verify",
            "--env-file",
            str(missing_env),
            "--credentials-path",
            str(tmp_path / "missing_creds.json"),
            "--token-path",
            str(tmp_path / "missing_token.json"),
        ]
    )
    gmail_err = capsys.readouterr().err
    assert gmail_rc == 2
    assert "No Gmail OAuth credentials available" in gmail_err


def test_included_study_contract_preserved_in_orchestration() -> None:
    """IncludedStudy guardrails enforce INCLUDE decisions and aligned source IDs."""
    report = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=Path("data/synthetic_clinical_abstracts.json")
        )
    ).run(_sample_request(include_pubmed=False), run_id="e2e-included-guard")
    assert all(
        row.decision.value == "include"
        for row in report.evidence_table
        if row.source_id in report.included_source_ids
    )
    assert IncludedStudy is not None


def test_cli_smoke_groq_respects_env_model_and_response_model_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """smoke-groq must not overwrite GROQ_MODEL with None and handles response.model=None."""
    import evidenceflow.core.llm as llm_mod

    monkeypatch.setenv("GROQ_API_KEY", "gsk_cli_smoke_secret")
    monkeypatch.setenv("GROQ_MODEL", "env/configured-groq-model")
    captured_payloads: list[dict[str, Any]] = []

    def fake_transport(
        _url: str,
        _headers: dict[str, str],
        payload_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        payload = json.loads(payload_bytes.decode("utf-8"))
        captured_payloads.append(payload)
        return 200, json.dumps(
            {
                "model": None,
                "choices": [{"message": {"content": '{"status": "ok", "note": "connected"}'}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            }
        )

    monkeypatch.setattr(llm_mod, "_default_groq_transport", fake_transport)
    missing_env = tmp_path / "missing.env"

    rc = cli_main(["smoke-groq", "--env-file", str(missing_env)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert captured_payloads[0]["model"] == "env/configured-groq-model"
    assert out["ok"] is True
    assert out["model"] == "env/configured-groq-model"
    assert out["total_tokens"] == 12
    assert "gsk_cli_smoke_secret" not in json.dumps(out)

    # Non-200 HTTP error returns clean CLI exit code 1 without ValidationError or secret leakage.
    monkeypatch.setattr(
        llm_mod,
        "_default_groq_transport",
        lambda *_args: (400, "Bad request with gsk_cli_smoke_secret"),
    )
    err_rc = cli_main(["smoke-groq", "--env-file", str(missing_env)])
    err_json = json.loads(capsys.readouterr().err)
    assert err_rc == 1
    assert err_json["ok"] is False
    assert "gsk_cli_smoke_secret" not in err_json["error"]


def test_cli_run_live_pubmed_groq_workflow_stops_at_awaiting_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run-live runs PubMed + Groq end-to-end, preserves provenance, and never sends email."""
    import evidenceflow.cli as cli_mod
    import evidenceflow.core.llm as llm_mod
    from evidenceflow.delivery import GmailApiSender
    from evidenceflow.retrieval import PubMedClient

    esearch_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<eSearchResult><Count>1</Count><IdList><Id>50100001</Id></IdList></eSearchResult>\n"
    )
    efetch_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>50100001</PMID><Article>"
        "<Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>"
        "<ISOAbbreviation>Diabetes Cardiol</ISOAbbreviation></Journal>"
        "<ArticleTitle>Metformin randomized trial for cardiovascular outcomes</ArticleTitle>"
        "<Abstract><AbstractText>This randomized, placebo-controlled trial enrolled 200 adults "
        "with type 2 diabetes assigned equally to metformin or placebo over 24 months. The primary "
        "outcome of cardiovascular events occurred in 11 participants receiving metformin and 19 "
        "receiving placebo. No confidence interval or p value is reported in this abstract."
        "</AbstractText></Abstract>"
        "<PublicationTypeList><PublicationType>Randomized Controlled Trial"
        "</PublicationType></PublicationTypeList>"
        "</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>\n"
    )

    def fake_pubmed_transport(
        url: str,
        _timeout: float,
    ) -> tuple[int, str]:
        if "esearch.fcgi" in url:
            return 200, esearch_xml
        return 200, efetch_xml

    groq_models_sent: list[str] = []

    def fake_groq_transport(
        _url: str,
        _headers: dict[str, str],
        payload_bytes: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        payload = json.loads(payload_bytes.decode("utf-8"))
        groq_models_sent.append(payload["model"])
        sys_msg = payload["messages"][0]["content"].lower()
        if "extract structured clinical study facts" in sys_msg:
            content = json.dumps(
                {
                    "study_design": "randomized_trial",
                    "human_or_animal": "human",
                    "population": "adults with type 2 diabetes",
                    "intervention": "metformin",
                    "comparator": "placebo",
                    "total_sample_size": 200,
                    "outcome": "cardiovascular events",
                    "event_counts": "11 metformin vs 19 placebo",
                    "follow_up": "24 months",
                    "confidence_interval": None,
                    "p_value": None,
                }
            )
        elif "synthesiz" in sys_msg or "summarizer" in sys_msg:
            content = json.dumps(
                {
                    "claims": [
                        {
                            "claim_id": "live-claim-1",
                            "claim_text": (
                                "In live PubMed study PMID:50100001 (N=200), cardiovascular "
                                "events were reported for metformin vs placebo without "
                                "reported confidence intervals or p-values."
                            ),
                            "citations": [
                                {
                                    "source_id": "PMID:50100001",
                                    "evidence_reference": "PMID:50100001:abstract",
                                    "quoted_text": "enrolled 200 adults with type 2 diabetes",
                                }
                            ],
                        }
                    ],
                    "narrative": (
                        "Live PubMed record PMID:50100001 enrolled 200 adults with type 2 "
                        "diabetes; no confidence interval or p value was reported."
                    ),
                }
            )
        else:
            content = json.dumps({"issues": [], "revision_instructions": []})
        return 200, json.dumps(
            {
                "model": payload["model"],
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            }
        )

    def fail_if_gmail_called(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("run-live must never invoke GmailApiSender.send_email")

    monkeypatch.setenv("GROQ_API_KEY", "gsk_live_test_secret")
    monkeypatch.setenv("GROQ_MODEL", "live/configured-groq-model")
    monkeypatch.setattr(
        cli_mod,
        "PubMedClient",
        lambda: PubMedClient(transport=fake_pubmed_transport, sleep_fn=lambda _: None),
    )
    monkeypatch.setattr(llm_mod, "_default_groq_transport", fake_groq_transport)
    monkeypatch.setattr(GmailApiSender, "send_email", fail_if_gmail_called)

    trace_path = tmp_path / "live_trace.jsonl"
    report_path = tmp_path / "live_report.json"
    missing_env = tmp_path / "missing.env"

    rc = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--query",
            "Does metformin reduce cardiovascular events in adults with type 2 diabetes?",
            "--max-results",
            "3",
            "--recipient",
            "reviewer@example.org",
            "--trace-jsonl",
            str(trace_path),
            "--output-json",
            str(report_path),
        ]
    )
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert out["ok"] is True
    assert out["status"] == "awaiting_approval"
    assert out["model"] == "live/configured-groq-model"
    assert groq_models_sent
    assert all(m == "live/configured-groq-model" for m in groq_models_sent)
    assert out["retrieval_completeness"] == "complete"
    assert out["synthetic_source_ids"] == []
    assert out["pubmed_source_ids"] == ["PMID:50100001"]
    assert out["included_source_ids"] == ["PMID:50100001"]
    assert out["critic_passed"] is True
    assert out["has_draft_email"] is True
    assert out["draft_recipient"] == "reviewer@example.org"
    assert len(out["draft_fingerprint"]) == 64
    assert out["email_sent"] is False
    assert trace_path.is_file()
    assert report_path.is_file()
    report_payload = report_path.read_text(encoding="utf-8")
    assert "PMID:50100001" in report_payload
    assert "SYN001" not in report_payload
    assert "gsk_live_test_secret" not in report_payload


def test_cli_run_live_reports_failures_honestly_without_synthetic_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run-live reports missing config or failed PubMed/Groq honestly without synthetic fallback."""
    import evidenceflow.cli as cli_mod
    from evidenceflow.retrieval import PubMedClient

    missing_env = tmp_path / "missing.env"
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    rc_missing = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--recipient",
            "reviewer@example.org",
        ]
    )
    err_missing = json.loads(capsys.readouterr().err)
    assert rc_missing == 2
    assert err_missing["ok"] is False
    assert "GROQ_API_KEY" in err_missing["error"]

    # Simulate total PubMed outage -> must fail cleanly with zero synthetic substitution.
    monkeypatch.setenv("GROQ_API_KEY", "gsk_live_test_secret")
    monkeypatch.setenv("GROQ_MODEL", "live/configured-groq-model")
    monkeypatch.setattr(
        cli_mod,
        "PubMedClient",
        lambda: PubMedClient(
            transport=lambda *_args: (503, "PubMed unavailable"),
            sleep_fn=lambda _: None,
            max_retries=0,
        ),
    )
    rc_failed = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--max-results",
            "2",
            "--recipient",
            "reviewer@example.org",
        ]
    )
    failed_out = json.loads(capsys.readouterr().out)
    assert rc_failed == 1
    assert failed_out["ok"] is False
    assert failed_out["status"] == "failed"
    assert failed_out["retrieval_completeness"] == "failed"
    assert failed_out["synthetic_source_ids"] == []
    assert failed_out["pubmed_source_ids"] == []
    assert "pubmed" in failed_out["source_errors"]
    assert failed_out["has_draft_email"] is False
    assert failed_out["email_sent"] is False
    assert "gsk_live_test_secret" not in json.dumps(failed_out)


def test_cli_run_live_explicit_publication_date_window_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run-live defaults to 2015 onward with explicit disclosure and honors overrides."""
    import evidenceflow.cli as cli_mod
    from evidenceflow.retrieval import PubMedClient

    captured_urls: list[str] = []
    empty_esearch = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<eSearchResult><Count>0</Count><IdList /></eSearchResult>\n"
    )

    def capture_pubmed_transport(url: str, _timeout: float) -> tuple[int, str]:
        captured_urls.append(url)
        return 200, empty_esearch

    monkeypatch.setenv("GROQ_API_KEY", "gsk_window_test")
    monkeypatch.setenv("GROQ_MODEL", "live/window-model")
    monkeypatch.setattr(
        cli_mod,
        "PubMedClient",
        lambda: PubMedClient(transport=capture_pubmed_transport, sleep_fn=lambda _: None),
    )
    missing_env = tmp_path / "missing.env"

    # 1. Default run-live -> 2015 onward propagated to PubMed, report, disclosures, & draft email.
    default_report = tmp_path / "default_report.json"
    rc_def = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--query",
            "Which recent PubMed trials test metformin?",
            "--recipient",
            "reviewer@example.org",
            "--output-json",
            str(default_report),
        ]
    )
    out_def = json.loads(capsys.readouterr().out)
    assert rc_def == 0
    assert "mindate=2015%2F01%2F01" in captured_urls[-1]
    assert out_def["publication_date_range"] == {"start_year": 2015, "end_year": None}
    assert out_def["recent_definition"] is not None
    assert out_def["recent_definition"].startswith("pdat:2015-01-01..")
    assert any(
        "2015 onward" in note and "not a rolling" in note
        for note in out_def["limitations_and_disclosures"]
    )
    saved_default = json.loads(default_report.read_text(encoding="utf-8"))
    assert "Recent Window Definition: Not specified" not in saved_default["draft_email"]["body"]
    assert out_def["recent_definition"] in saved_default["draft_email"]["body"]

    # 2. Explicit --recent-days 365 preserves reldate window.
    captured_urls.clear()
    rc_rel = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--recent-days",
            "365",
            "--recipient",
            "reviewer@example.org",
        ]
    )
    out_rel = json.loads(capsys.readouterr().out)
    assert rc_rel == 0
    assert "reldate=365" in captured_urls[-1]
    assert out_rel["publication_date_range"] is None
    assert out_rel["recent_definition"] == "pdat:reldate=365_days"

    # 3. Explicit --min-year / --max-year range preserved.
    captured_urls.clear()
    rc_bounds = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--min-year",
            "2020",
            "--max-year",
            "2024",
            "--recipient",
            "reviewer@example.org",
        ]
    )
    out_bounds = json.loads(capsys.readouterr().out)
    assert rc_bounds == 0
    assert "mindate=2020%2F01%2F01" in captured_urls[-1]
    assert "maxdate=2024%2F12%2F31" in captured_urls[-1]
    assert out_bounds["publication_date_range"] == {"start_year": 2020, "end_year": 2024}
    assert out_bounds["recent_definition"] == "pdat:2020-01-01..2024-12-31"

    # 4. --all-years opt-out uses unrestricted retrieval and rejects conflicting date args.
    captured_urls.clear()
    rc_all = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--all-years",
            "--recipient",
            "reviewer@example.org",
        ]
    )
    out_all = json.loads(capsys.readouterr().out)
    assert rc_all == 0
    assert "mindate" not in captured_urls[-1]
    assert "reldate" not in captured_urls[-1]
    assert out_all["publication_date_range"] is None
    assert out_all["recent_definition"] is None

    rc_conflict = cli_main(
        [
            "run-live",
            "--env-file",
            str(missing_env),
            "--all-years",
            "--min-year",
            "2020",
            "--recipient",
            "reviewer@example.org",
        ]
    )
    err_conflict = json.loads(capsys.readouterr().err)
    assert rc_conflict == 2
    assert "--all-years" in err_conflict["error"]


def test_gmail_demo_consistency_critic_scope_and_approval_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify workflow parity, honest critic validation scope, and fail-closed approval."""
    import evidenceflow.cli as cli_mod
    from evidenceflow.delivery import GmailApiSender
    from evidenceflow.retrieval.pubmed import PubMedClient

    esearch_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        "<eSearchResult><Count>1</Count><IdList><Id>90000101</Id></IdList></eSearchResult>"
    )
    non_qualifying_xml = """<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">90000101</PMID>
      <Article PubModel="Print">
        <Journal>
          <JournalIssue>
            <PubDate><Year>2024</Year></PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>
          Pioglitazone add-on to existing metformin therapy for carotid IMT.
        </ArticleTitle>
        <Abstract>
          <AbstractText>
            This randomized trial enrolled 200 adults with type 2 diabetes on metformin
            at baseline and measured carotid IMT.
          </AbstractText>
        </Abstract>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""
    captured_pubmed_urls: list[str] = []

    def mock_pubmed_transport(url: str, _timeout: float) -> tuple[int, str]:
        captured_pubmed_urls.append(url)
        if "esearch.fcgi" in url:
            return 200, esearch_xml
        return 200, non_qualifying_xml

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GMAIL_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(
        cli_mod,
        "PubMedClient",
        lambda: PubMedClient(transport=mock_pubmed_transport, sleep_fn=lambda _: None),
    )

    send_calls: list[EmailPayload] = []

    def fake_send_email(self: GmailApiSender, payload: EmailPayload) -> str:
        del self
        send_calls.append(payload)
        return "gmail-msg-mock-001"

    monkeypatch.setattr(GmailApiSender, "send_email", fake_send_email)

    # 1. Parity across run-offline with both DEFAULT_OUTCOMES and "Cardiovascular outcomes".
    offline_default = tmp_path / "offline_default.json"
    offline_outcomes_phrase = tmp_path / "offline_outcomes.json"
    assert (
        cli_main(
            [
                "run-offline",
                "--recipient",
                "reviewer@example.org",
                "--output-json",
                str(offline_default),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli_main(
            [
                "run-offline",
                "--outcome",
                "Cardiovascular outcomes",
                "--recipient",
                "reviewer@example.org",
                "--output-json",
                str(offline_outcomes_phrase),
            ]
        )
        == 0
    )
    capsys.readouterr()
    off_def_data = json.loads(offline_default.read_text(encoding="utf-8"))
    off_phr_data = json.loads(offline_outcomes_phrase.read_text(encoding="utf-8"))
    expected_included = ["SYN001", "SYN002", "SYN008"]
    expected_excluded = ["SYN004", "SYN005", "SYN006", "SYN007"]
    expected_review = ["SYN003"]
    assert off_def_data["included_source_ids"] == expected_included
    assert off_phr_data["included_source_ids"] == expected_included
    assert off_def_data["excluded_source_ids"] == expected_excluded
    assert off_phr_data["excluded_source_ids"] == expected_excluded
    assert off_def_data["needs_review_source_ids"] == expected_review
    assert off_phr_data["needs_review_source_ids"] == expected_review

    # 2. gmail-send-demo --include-pubmed: reject at approval gate -> zero emails sent.
    missing_env = tmp_path / "missing.env"
    demo_report_path = tmp_path / "gmail_demo_reject.json"
    demo_db_path = tmp_path / "demo_delivery.db"
    from evidenceflow.delivery.coordinator import DeliveryCoordinator

    orig_deliver_via_cli = DeliveryCoordinator.deliver_via_cli
    monkeypatch.setattr(
        DeliveryCoordinator,
        "deliver_via_cli",
        lambda self, report, payload: orig_deliver_via_cli(
            self,
            report,
            payload,
            input_fn=lambda _prompt: "r",
        ),
    )
    rc_reject = cli_main(
        [
            "gmail-send-demo",
            "--env-file",
            str(missing_env),
            "--recipient",
            "reviewer@example.org",
            "--outcome",
            "Cardiovascular outcomes",
            "--include-pubmed",
            "--max-results",
            "15",
            "--delivery-db",
            str(demo_db_path),
            "--output-json",
            str(demo_report_path),
        ]
    )
    reject_raw = capsys.readouterr().out
    assert rc_reject == 0
    assert send_calls == []
    assert any("mindate=2015%2F01%2F01" in u for u in captured_pubmed_urls)
    assert any("retmax=15" in u for u in captured_pubmed_urls)

    # Interactive review screen must display recipient, subject, body, and separated critic scope.
    assert "Recipient: reviewer@example.org" in reject_raw
    assert "Critic Execution Succeeded: YES" in reject_raw
    assert "Substantive Live Validation: NO (0 live PubMed claim(s) validated)" in reject_raw
    assert "Validation Scope: validated_synthetic_fixtures_only_no_live_claims" in reject_raw
    assert "--- EXACT EMAIL BODY TO BE SENT ---" in reject_raw

    saved_demo = json.loads(demo_report_path.read_text(encoding="utf-8"))
    assert saved_demo["included_source_ids"] == expected_included
    assert saved_demo["needs_review_source_ids"] == expected_review
    assert set(saved_demo["excluded_source_ids"]) == {*expected_excluded, "PMID:90000101"}
    assert len(saved_demo["evidence_table"]) == 9
    assert (
        "Screening Overview: 3 included, 5 excluded, 1 needs review (out of 9 screened record(s))."
        in saved_demo["plain_language_summary"]
    )
    email_body = saved_demo["draft_email"]["body"]
    assert "Critic Validation: PASSED (substantive claims validated)" not in email_body
    assert "SYNTHETIC FIXTURES ONLY - ZERO LIVE PUBMED CLAIMS" in email_body
    assert "3 total (0 live PubMed, 3 fictional synthetic)" in email_body
    assert "Zero live PubMed studies met all deterministic eligibility criteria" in "\n".join(
        saved_demo["limitations_and_disclosures"]
    )

    # 3. Explicit approval dispatches once; identical payload reuse never re-sends.
    monkeypatch.setattr(
        DeliveryCoordinator,
        "deliver_via_cli",
        lambda self, report, payload: orig_deliver_via_cli(
            self,
            report,
            payload,
            input_fn=lambda _prompt: "a",
        ),
    )
    demo_send_path = tmp_path / "gmail_demo_approve.json"
    rc_send = cli_main(
        [
            "gmail-send-demo",
            "--env-file",
            str(missing_env),
            "--recipient",
            "reviewer@example.org",
            "--include-pubmed",
            "--delivery-db",
            str(demo_db_path),
            "--output-json",
            str(demo_send_path),
        ]
    )
    approve_stdout = capsys.readouterr().out
    assert rc_send == 0
    assert len(send_calls) == 1
    assert send_calls[0].recipient == "reviewer@example.org"
    assert '"workflow_status": "completed"' in approve_stdout
    assert '"delivery_status": "sent"' in approve_stdout
    assert '"gmail_message_id": "gmail-msg-mock-001"' in approve_stdout

    # Verify DeliveryLedger blocks automatic duplicate send for the same approved payload/run.
    sent_report = json.loads(demo_send_path.read_text(encoding="utf-8"))
    from evidenceflow.orchestration import ResearchReport

    report_obj = ResearchReport.model_validate(sent_report)
    assert report_obj.draft_email is not None
    coord = DeliveryCoordinator(
        ledger=DeliveryLedger(db_path=demo_db_path),
        sender=GmailApiSender(),
    )
    dup_outcome = coord.deliver(
        report_obj,
        report_obj.draft_email,
        create_approval_record(report_obj.draft_email, ApprovalDecision.APPROVED),
    )
    assert dup_outcome.reused_sent_record is True
    assert len(send_calls) == 1
