"""Focused tests for HTML/multipart email rendering, sanitization, and approval integrity."""

import base64
import email
import email.policy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evidenceflow.agents import CriticAgent, EligibilityAgent, SearchRetrievalAgent, SummarizerAgent
from evidenceflow.core import GroqClient
from evidenceflow.delivery import (
    ApprovalVerificationError,
    DeliveryCoordinator,
    DeliveryLedger,
    GmailApiSender,
    build_mime_email_message,
    compute_payload_fingerprint,
    create_approval_record,
    encode_gmail_raw_message,
    review_and_approve_cli,
    verify_approval,
)
from evidenceflow.observability import InMemoryTraceSink, RunTracer, TelemetryEventKind
from evidenceflow.orchestration import ResearchOrchestrator
from evidenceflow.retrieval import PubMedClient
from evidenceflow.schemas import (
    ApprovalDecision,
    DeliveryStatus,
    EmailPayload,
    ResearchRequest,
    SourceType,
    WorkflowStatus,
)

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")
FIXED_NOW = datetime(2026, 12, 11, 5, 30, tzinfo=timezone.utc)


def _pubmed_transport_with_html_payload_and_trial() -> tuple[str, str]:
    esearch_xml = (
        "<eSearchResult><Count>2</Count><IdList>"
        "<Id>41000001</Id><Id>41000002</Id>"
        "</IdList></eSearchResult>"
    )
    efetch_xml = """<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID>41000001</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Metformin &amp; &lt;script&gt;alert('xss')&lt;/script&gt;</ArticleTitle>
            <Abstract>
              <AbstractText>
                This randomized controlled trial enrolled 220 adults with type 2 diabetes
                comparing metformin versus placebo for myocardial infarction and cardiovascular
                death over 24 months. Events were 10 in metformin vs 18 in placebo.
              </AbstractText>
            </Abstract>
            <PublicationTypeList>
              <PublicationType>Randomized Controlled Trial</PublicationType>
            </PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
      <PubmedArticle>
        <MedlineCitation><PMID>41000002</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Observational cohort &lt;img src=x onerror=alert(1)&gt;</ArticleTitle>
            <Abstract>
              <AbstractText>
                This retrospective cohort study observed 300 patients taking metformin.
              </AbstractText>
            </Abstract>
            <PublicationTypeList>
              <PublicationType>Journal Article</PublicationType>
            </PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""
    return esearch_xml, efetch_xml


def _request(*, include_pubmed: bool, include_synthetic: bool) -> ResearchRequest:
    sources: list[SourceType] = []
    if include_pubmed:
        sources.append(SourceType.PUBMED)
    if include_synthetic:
        sources.append(SourceType.SYNTHETIC)
    return ResearchRequest(
        question="What is the effect of metformin on cardiovascular outcomes in type 2 diabetes?",
        population="Human adults with type 2 diabetes mellitus",
        intervention="Metformin",
        outcomes=["Cardiovascular outcomes"],
        requested_sources=sources,
    )


def test_html_escaping_multipart_mime_dynamic_counts_links_and_separation() -> None:
    """Draft email renders safe inline-CSS HTML + plain-text MIME with separated provenance."""
    esearch_xml, efetch_xml = _pubmed_transport_with_html_payload_and_trial()

    def ok_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        return (200, esearch_xml) if "esearch.fcgi" in url else (200, efetch_xml)

    retrieval = SearchRetrievalAgent(
        synthetic_dataset_path=DATASET_PATH,
        pubmed_client=PubMedClient(
            transport=ok_transport,
            min_request_interval_seconds=0.0,
            now_fn=lambda: FIXED_NOW,
        ),
        now_fn=lambda: FIXED_NOW,
    )
    orchestrator = ResearchOrchestrator(retrieval_agent=retrieval, now_fn=lambda: FIXED_NOW)
    report = orchestrator.run(
        _request(include_pubmed=True, include_synthetic=True),
        recipient="clinician@example.org",
        run_id="run-html-e2e-001",
    )
    assert report.draft_email is not None
    draft = report.draft_email

    # Neutral title/subject with zero 'Awaiting Human Approval' leakage.
    assert "Awaiting Human Approval" not in draft.subject
    assert "Awaiting Human Approval" not in draft.body
    assert draft.html_body is not None
    assert "Awaiting Human Approval" not in draft.html_body
    assert "Clinical Literature Screening Report" in draft.subject
    assert "Clinical Literature Screening Report" in draft.html_body
    assert "EvidenceFlow" in draft.html_body
    assert "run-html-e2e-001" in draft.html_body
    assert "run-html-e2e-001" in draft.body

    # Untrusted HTML/script tags are escaped properly.
    assert "<script>" not in draft.html_body
    assert "<img " not in draft.html_body
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in draft.html_body
    assert "&lt;img src=x onerror=alert(1)&gt;" in draft.html_body

    # Dynamic screening counts match validated counts cleanly (8 synthetic + 2 PubMed = 10).
    assert len(report.evidence_table) == 10
    assert len(report.included_source_ids) == 4  # SYN001, SYN002, SYN008, PMID:41000001
    assert "Total Screened" in draft.html_body
    assert "Total Screened: 10 | Included: 4 | Excluded: 5 | Needs Review: 1" in draft.body

    # Clickable PubMed links for PMIDs only; synthetic fixtures are separated and never linked.
    assert 'href="https://pubmed.ncbi.nlm.nih.gov/41000001/"' in draft.html_body
    assert 'href="https://pubmed.ncbi.nlm.nih.gov/41000002/"' in draft.html_body
    assert "pubmed.ncbi.nlm.nih.gov/SYN001" not in draft.html_body
    assert "FICTIONAL EVALUATION FIXTURES ONLY" in draft.html_body

    # Included-study table exposes structured year, N, outcomes, follow-up, and citations.
    assert "Included-Study Findings" in draft.html_body
    assert "24 months" in draft.html_body
    assert "41000001:abstract" in draft.html_body

    # Multipart/alternative MIME construction + Gmail transport encoding.
    mime_msg = build_mime_email_message(draft)
    assert mime_msg.get_content_type() == "multipart/alternative"
    plain_part = mime_msg.get_body(preferencelist=("plain",))
    html_part = mime_msg.get_body(preferencelist=("html",))
    assert plain_part is not None and html_part is not None
    assert "clinical literature screening report" in plain_part.get_content().lower()
    assert "Clinical Literature Screening Report" in html_part.get_content()

    raw_b64 = encode_gmail_raw_message(draft)
    reparsed = email.message_from_bytes(
        base64.urlsafe_b64decode(raw_b64.encode("ascii")),
        policy=email.policy.SMTP,
    )
    assert reparsed.get_content_type() == "multipart/alternative"


def test_zero_live_evidence_disclosure_and_non_proof_wording() -> None:
    """Zero qualifying live PubMed studies renders clear disclosure without claiming inefficacy."""
    empty_esearch = (
        "<eSearchResult><Count>1</Count><IdList><Id>41000002</Id></IdList></eSearchResult>"
    )
    cohort_efetch = """<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID>41000002</PMID>
          <Article>
            <Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Observational cohort of metformin therapy</ArticleTitle>
            <Abstract>
              <AbstractText>
                This retrospective cohort study observed 300 patients taking metformin.
              </AbstractText>
            </Abstract>
            <PublicationTypeList>
              <PublicationType>Journal Article</PublicationType>
            </PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    def ok_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        return (200, empty_esearch) if "esearch.fcgi" in url else (200, cohort_efetch)

    retrieval = SearchRetrievalAgent(
        synthetic_dataset_path=DATASET_PATH,
        pubmed_client=PubMedClient(
            transport=ok_transport,
            min_request_interval_seconds=0.0,
            now_fn=lambda: FIXED_NOW,
        ),
        now_fn=lambda: FIXED_NOW,
    )
    orchestrator = ResearchOrchestrator(retrieval_agent=retrieval, now_fn=lambda: FIXED_NOW)
    report = orchestrator.run(
        _request(include_pubmed=True, include_synthetic=False),
        recipient="clinician@example.org",
        run_id="run-zero-live-001",
    )
    assert report.included_source_ids == []
    assert report.draft_email is not None
    assert report.draft_email.html_body is not None

    for content in (report.draft_email.body, report.draft_email.html_body):
        assert "does not prove the intervention is ineffective" in content or (
            "does not prove the treatment is ineffective" in content
        )
        assert "Zero of 1 live PubMed record(s)" in content


def test_degraded_critic_429_sanitization_never_claims_semantic_pass_and_preserves_trace() -> None:
    """HTTP 429 rate-limit during critic audit sanitizes org/raw API dumps and marks QA degraded."""

    def rate_limited_transport(
        _url: str,
        _headers: dict[str, str],
        _payload: bytes,
        _timeout: float,
    ) -> tuple[int, str]:
        return 429, json.dumps(
            {
                "error": {
                    "message": (
                        "Rate limit reached for model llama in org_secretorg123abc "
                        "req_9876543210; key gsk_supersecretkeyvalue"
                    ),
                    "type": "tokens",
                    "code": "rate_limit_exceeded",
                }
            }
        )

    sink = InMemoryTraceSink()
    tracer = RunTracer("run-critic-429-email", sinks=[sink])
    groq = GroqClient(
        api_key="gsk_supersecretkeyvalue",
        model="llama-3.3-70b-versatile",
        transport=rate_limited_transport,
        max_retries=0,
        tracer=tracer,
    )

    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=DATASET_PATH),
        eligibility_agent=EligibilityAgent(llm=None),
        summarizer_agent=SummarizerAgent(llm=None),
        critic_agent=CriticAgent(llm=groq, tracer=tracer),
        now_fn=lambda: FIXED_NOW,
    )
    report = orchestrator.run(
        _request(include_pubmed=False, include_synthetic=True),
        recipient="reviewer@example.org",
        run_id="run-critic-429-email",
        tracer=tracer,
    )
    assert report.semantic_audit_degraded is True
    assert report.draft_email is not None
    assert report.draft_email.html_body is not None

    combined_email = "\n".join(
        [report.draft_email.subject, report.draft_email.body, report.draft_email.html_body]
    )
    # Never expose org IDs, request IDs, credentials, JSON errors, or claim semantic pass.
    assert "org_secretorg123abc" not in combined_email
    assert "req_9876543210" not in combined_email
    assert "gsk_supersecretkeyvalue" not in combined_email
    assert "rate_limit_exceeded" not in combined_email
    assert "Semantic Audit Complete" not in combined_email
    assert "Degraded" in report.draft_email.body
    assert "Rate Limit" in report.draft_email.html_body

    # Trace artifacts preserve sanitized technical diagnostics for debugging.
    err_events = [ev for ev in sink.events() if ev.kind is TelemetryEventKind.ERROR_RECORDED]
    assert err_events
    assert any("429" in (ev.sanitized_error or "") for ev in err_events)
    assert all("gsk_supersecretkeyvalue" not in (ev.sanitized_error or "") for ev in err_events)


def test_html_and_plain_text_approval_fingerprint_and_edit_protection(tmp_path: Path) -> None:
    """Approval binds both plain-text body and html_body, blocks tampering, and prevents resend."""
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=DATASET_PATH),
        now_fn=lambda: FIXED_NOW,
    )
    report = orchestrator.run(
        _request(include_pubmed=False, include_synthetic=True),
        recipient="reviewer@example.org",
        run_id="run-approval-html-001",
    )
    assert report.draft_email is not None
    draft = report.draft_email
    assert draft.html_body is not None

    approval = create_approval_record(draft, ApprovalDecision.APPROVED)

    # Modifying HTML body alone MUST break fingerprint and fail approval verification.
    tampered_html = EmailPayload(
        recipient=draft.recipient,
        subject=draft.subject,
        body=draft.body,
        html_body=draft.html_body.replace("Included", "Modified"),
    )
    assert compute_payload_fingerprint(tampered_html) != compute_payload_fingerprint(draft)
    with pytest.raises(ApprovalVerificationError):
        verify_approval(tampered_html, approval)

    # Editing plain-text body interactively clears stale html_body and forces re-approval.
    rendered_outputs: list[str] = []
    answers = iter(["e", "b", "Edited plain-text screening summary.", "a"])
    edited_payload, edited_approval = review_and_approve_cli(
        report,
        draft,
        input_fn=lambda _prompt: next(answers),
        output_fn=rendered_outputs.append,
    )
    assert edited_payload.body == "Edited plain-text screening summary."
    assert edited_payload.html_body is None
    assert edited_approval.content_fingerprint == compute_payload_fingerprint(edited_payload)
    assert "HTML ALTERNATIVE PART STATUS" in rendered_outputs[0]
    assert "Edited plain-text screening summary." in rendered_outputs[-1]
    assert "HTML ALTERNATIVE PART STATUS" not in rendered_outputs[-1]

    # Exact approved multipart payload sends once via GmailApiSender and never resends.
    sent_raw: list[str] = []

    def fake_gmail_transport(
        _url: str, _headers: dict[str, str], body_bytes: bytes, _timeout: float
    ) -> tuple[int, str]:
        data = json.loads(body_bytes.decode("utf-8"))
        sent_raw.append(str(data["raw"]))
        return 200, json.dumps({"id": "gmail-msg-html-1", "labelIds": ["SENT"]})

    ledger = DeliveryLedger(db_path=tmp_path / "html_delivery.db")
    sender = GmailApiSender(access_token="ya29.test_html_tok", http_transport=fake_gmail_transport)
    coordinator = DeliveryCoordinator(ledger=ledger, sender=sender)

    with pytest.raises(ApprovalVerificationError):
        coordinator.deliver(report.model_copy(deep=True), tampered_html, approval)
    assert len(sent_raw) == 0

    outcome_1 = coordinator.deliver(report.model_copy(deep=True), draft, approval)
    assert outcome_1.workflow_status is WorkflowStatus.COMPLETED
    assert outcome_1.delivery_record is not None
    assert outcome_1.delivery_record.status is DeliveryStatus.SENT
    assert len(sent_raw) == 1

    decoded_msg = email.message_from_bytes(
        base64.urlsafe_b64decode(sent_raw[0].encode("ascii")),
        policy=email.policy.SMTP,
    )
    assert decoded_msg.get_content_type() == "multipart/alternative"

    outcome_2 = coordinator.deliver(report.model_copy(deep=True), draft, approval)
    assert outcome_2.reused_sent_record is True
    assert len(sent_raw) == 1


@pytest.mark.parametrize(
    ("raw_p", "expected_rendered", "forbidden_rendered"),
    [
        (0.032, "p=0.032", None),
        ("p < 0.0001", "p < 0.0001", "p=0.0001"),
        ("p > 0.05", "p > 0.05", "p=0.05"),
        ("p = 0.001", "p = 0.001", "p=p ="),
        (None, "p-value not reported", None),
    ],
)
def test_evidence_table_and_email_preserve_numeric_and_textual_statistics(
    raw_p: float | str | None,
    expected_rendered: str,
    forbidden_rendered: str | None,
) -> None:
    """EvidenceRegistry and email renderers preserve textual/numeric p-values & event_counts."""
    import html

    from pydantic import ValidationError

    from evidenceflow.core.evidence_registry import EvidenceRegistry, EvidenceTableRow
    from evidenceflow.orchestration.email_renderer import render_draft_email
    from evidenceflow.orchestration.models import ResearchReport
    from evidenceflow.schemas import (
        CriticReport,
        EligibilityDecision,
        EligibilityRuleName,
        EligibilityStatus,
        ExtractedStudyFacts,
        RuleOutcome,
        SourceRecord,
        StudyDesign,
        StudyPopulation,
    )

    pmid = "42000001"
    source_id = f"PMID:{pmid}"
    record = SourceRecord(
        source_id=source_id,
        source_type=SourceType.PUBMED,
        title="Randomized trial of metformin vs placebo for cardiovascular death",
        publication_year=2024,
        abstract="Randomized controlled trial enrolling 250 adults over 36 months.",
        source_url="https://pubmed.ncbi.nlm.nih.gov/42000001/",
        retrieved_at=FIXED_NOW,
        metadata={"is_synthetic": False, "pmid": pmid},
    )
    facts = ExtractedStudyFacts(
        source_id=source_id,
        study_design=StudyDesign.RANDOMIZED_TRIAL,
        human_or_animal=StudyPopulation.HUMAN,
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        comparator="Placebo",
        total_sample_size=250,
        outcome="Cardiovascular death",
        event_counts="14/125 metformin vs 38/125 placebo",
        follow_up="36 months",
        confidence_interval="HR 0.36 (95% CI 0.20-0.67)",
        p_value=raw_p,
        missing_fields=[],
    )
    decision = EligibilityDecision(
        source_id=source_id,
        decision=EligibilityStatus.INCLUDE,
        rule_results={rule: RuleOutcome.PASS for rule in EligibilityRuleName},
        reasons=["All eligibility criteria passed"],
        evidence_references=[f"{source_id}:abstract"],
    )

    registry = EvidenceRegistry([record])
    registry.attach_screening_result(facts, decision)
    table = registry.build_evidence_table()
    assert len(table) == 1
    row = table[0]
    assert row.p_value == raw_p
    assert row.event_counts == "14/125 metformin vs 38/125 placebo"
    assert row.confidence_interval == "HR 0.36 (95% CI 0.20-0.67)"
    assert row.follow_up == "36 months"
    assert row.intervention == "Metformin"
    assert row.comparator == "Placebo"
    assert row.outcome == "Cardiovascular death"

    report = ResearchReport(
        run_id="run-stat-align-001",
        request=_request(include_pubmed=True, include_synthetic=False),
        status=WorkflowStatus.AWAITING_APPROVAL,
        evidence_table=table,
        included_source_ids=[source_id],
        excluded_source_ids=[],
        needs_review_source_ids=[],
        synthetic_synthesis="Not requested.",
        pubmed_synthesis="Included 1 live PubMed study.",
        plain_language_summary="Included 1 live PubMed study.",
        claims=[],
        critic_reports=[CriticReport(passed=True, revision_number=0)],
        critic_passed=True,
    )
    draft = render_draft_email(report, "clinician@example.org")
    assert expected_rendered in draft.body
    assert draft.html_body is not None
    assert html.escape(expected_rendered, quote=True) in draft.html_body
    assert "14/125 metformin vs 38/125 placebo" in draft.body
    assert "14/125 metformin vs 38/125 placebo" in draft.html_body
    if forbidden_rendered is not None:
        assert forbidden_rendered not in draft.body
        assert html.escape(forbidden_rendered, quote=True) not in draft.html_body

    with pytest.raises(ValidationError):
        EvidenceTableRow(
            source_id=source_id,
            source_type=SourceType.PUBMED,
            is_synthetic=False,
            title="Invalid p-value range probe",
            decision=EligibilityStatus.INCLUDE,
            p_value=1.5,
        )
