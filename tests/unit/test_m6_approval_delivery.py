"""Offline unit tests for M6 approval gate, delivery ledger, Gmail OAuth2, and workflow."""

import base64
import email
import email.policy
import hashlib
import json
import socket
import sqlite3
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evidenceflow.agents import SearchRetrievalAgent
from evidenceflow.delivery import (
    GMAIL_SEND_ENDPOINT,
    GMAIL_SEND_SCOPE,
    ApprovalVerificationError,
    DeliveryAlreadyClaimedError,
    DeliveryCoordinator,
    DeliveryLedger,
    GmailApiSender,
    GmailAuthError,
    GmailConfigError,
    GmailRejectedError,
    GmailUncertainSendError,
    ReconciliationAction,
    UncertainDeliveryError,
    authorize_gmail_desktop,
    build_desktop_auth_url,
    compute_delivery_key,
    compute_email_fingerprint,
    compute_payload_fingerprint,
    create_approval_record,
    encode_gmail_raw_message,
    redact_secrets,
    refresh_access_token,
    review_and_approve_cli,
    verify_approval,
    verify_approval_for_payload,
)
from evidenceflow.orchestration import (
    EvidenceTableRow,
    InvalidStateTransitionError,
    ResearchOrchestrator,
    ResearchReport,
    StateTransition,
    WorkflowStateMachine,
    validate_state_transition,
)
from evidenceflow.schemas import (
    ApprovalDecision,
    CriticReport,
    DeliveryStatus,
    EligibilityStatus,
    EmailPayload,
    PublicationDateRange,
    ResearchRequest,
    RetrievalCompleteness,
    SourceType,
    StudyDesign,
    StudyPopulation,
    WorkflowStatus,
)

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")
FIXED_NOW = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)


def _sample_payload(
    *,
    recipient: str = "reviewer@example.org",
    subject: str = "EvidenceFlow Report: Metformin",
    body: str = "Clinical screening summary — Unicode β check.\nSee attached table.",
) -> EmailPayload:
    return EmailPayload(recipient=recipient, subject=subject, body=body)


def _sample_report(
    *,
    status: WorkflowStatus = WorkflowStatus.AWAITING_APPROVAL,
    critic_passed: bool = True,
    recipient: str = "reviewer@example.org",
) -> ResearchReport:
    req = ResearchRequest(
        question="Does metformin reduce cardiovascular events in adults with type 2 diabetes?",
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Cardiovascular events"],
        publication_date_range=PublicationDateRange(start_year=2015, end_year=2026),
        requested_sources=[SourceType.SYNTHETIC, SourceType.PUBMED],
    )
    critic_reports = [
        CriticReport(
            passed=critic_passed,
            issues=[] if critic_passed else ["SYN001 missing p-value disclosure check"],
            revision_instructions=[] if critic_passed else ["Disclose missing p-value."],
            revision_number=0,
        )
    ]
    return ResearchReport(
        run_id="run-m6-001",
        request=req,
        status=status,
        search_date_utc="2026-12-10T10:00:00+00:00",
        recent_definition="pdat:2015..2026",
        retrieval_completeness=RetrievalCompleteness.PARTIAL,
        source_errors={SourceType.PUBMED: "Simulated partial PubMed timeout"},
        evidence_table=[
            EvidenceTableRow(
                source_id="SYN001",
                source_type=SourceType.SYNTHETIC,
                is_synthetic=True,
                pmid=None,
                title="Synthetic Metformin RCT",
                publication_year=2019,
                study_design=StudyDesign.RANDOMIZED_TRIAL,
                human_or_animal=StudyPopulation.HUMAN,
                total_sample_size=240,
                decision=EligibilityStatus.INCLUDE,
                reasons=["All required criteria passed."],
                missing_fields=["confidence_interval", "p_value"],
                evidence_references=["SYN001:abstract"],
            )
        ],
        included_source_ids=["SYN001"],
        excluded_source_ids=["SYN004"],
        needs_review_source_ids=["SYN003"],
        synthetic_synthesis="SYN001 reported 12/120 vs 20/120 events.",
        pubmed_synthesis="No live PubMed studies retrieved due to partial failure.",
        plain_language_summary="Grounded summary from synthetic test fixture SYN001.",
        critic_reports=critic_reports,
        revision_count=0,
        critic_passed=critic_passed,
        limitations_and_disclosures=["Synthetic fixtures are not real clinical evidence."],
        state_history=[
            StateTransition(
                from_status=WorkflowStatus.CRITIQUING,
                to_status=WorkflowStatus.AWAITING_APPROVAL,
                reason="Ready for review.",
                timestamp=FIXED_NOW,
            )
        ],
        draft_email=_sample_payload(recipient=recipient),
    )


class RecordingSender:
    """Thread-safe fake EmailSender recording calls and optionally returning/raising."""

    def __init__(
        self,
        *,
        message_id: str = "gmail-msg-001",
        exc: Exception | None = None,
        on_call: Any = None,
    ) -> None:
        self.message_id = message_id
        self.exc = exc
        self.on_call = on_call
        self.calls: list[EmailPayload] = []
        self._lock = threading.Lock()

    def send_email(self, payload: EmailPayload) -> str:
        with self._lock:
            self.calls.append(payload)
        if self.on_call is not None:
            self.on_call(payload)
        if self.exc is not None:
            raise self.exc
        return self.message_id


# ---------------------------------------------------------------------------
# Test Group A — Approval Fingerprint Integrity
# ---------------------------------------------------------------------------


def test_m6_group_a_approval_fingerprint_integrity(tmp_path: Path) -> None:
    payload = _sample_payload()
    fp = compute_payload_fingerprint(payload)
    assert fp == compute_email_fingerprint(payload)
    assert len(fp) == 64

    approval = create_approval_record(payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW)
    verify_approval(payload, approval)
    assert verify_approval_for_payload(approval, payload) is True

    # 2. One character body mutation invalidates
    mutated_body = _sample_payload(body=payload.body[:-1] + "!")
    assert compute_payload_fingerprint(mutated_body) != fp
    with pytest.raises(ApprovalVerificationError, match="fingerprint mismatch"):
        verify_approval(mutated_body, approval)

    # 3. Subject mutation invalidates
    mutated_subject = _sample_payload(subject="Different Subject")
    with pytest.raises(ApprovalVerificationError, match="subject"):
        verify_approval(mutated_subject, approval)

    # 4. Recipient mutation invalidates
    mutated_recipient = _sample_payload(recipient="other@example.org")
    with pytest.raises(ApprovalVerificationError, match="recipient"):
        verify_approval(mutated_recipient, approval)

    # 5. Recipient case/whitespace normalization produces identical fingerprint
    noisy_recipient_payload = EmailPayload(
        recipient="  Reviewer@Example.ORG  ",
        subject=f"  {payload.subject}  ",
        body=payload.body,
    )
    assert compute_payload_fingerprint(noisy_recipient_payload) == fp
    verify_approval(noisy_recipient_payload, approval)

    # 6. Missing approval fails
    with pytest.raises(ApprovalVerificationError, match="missing"):
        verify_approval(payload, None)

    # 7. Rejected approval fails
    rejected = create_approval_record(payload, ApprovalDecision.REJECTED, timestamp=FIXED_NOW)
    with pytest.raises(ApprovalVerificationError, match="rejected"):
        verify_approval(payload, rejected)

    # 8. CHANGES_REQUESTED cannot authorize sending
    changes_req = create_approval_record(
        payload,
        ApprovalDecision.CHANGES_REQUESTED,
        timestamp=FIXED_NOW,
    )
    with pytest.raises(ApprovalVerificationError, match="changes_requested"):
        verify_approval(payload, changes_req)

    # 9. Invalid/malformed payload fails safely
    with pytest.raises(ValidationError):
        EmailPayload(recipient="not-an-email", subject="Sub", body="Body")
    bad_payload_bypass = EmailPayload.model_construct(
        recipient="invalid",
        subject="Sub",
        body="Body",
    )
    with pytest.raises(ApprovalVerificationError, match="Invalid email payload"):
        verify_approval(bad_payload_bypass, approval)

    # 10. Verification failure never invokes sender
    ledger = DeliveryLedger(tmp_path / "group_a.db")
    sender = RecordingSender()
    coordinator = DeliveryCoordinator(ledger=ledger, sender=sender)
    report = _sample_report()
    with pytest.raises(ApprovalVerificationError):
        coordinator.deliver(report, mutated_body, approval)
    assert sender.calls == []
    ledger.close()


# ---------------------------------------------------------------------------
# Test Group B — Interactive Review
# ---------------------------------------------------------------------------


def test_m6_group_b_interactive_review() -> None:
    report_with_warning = _sample_report(critic_passed=False)
    initial = _sample_payload()

    # 1. Approve unchanged + verify all 12 display fields including critic warnings
    outputs: list[str] = []
    inputs_approve = iter(["a"])
    final_p, final_a = review_and_approve_cli(
        report_with_warning,
        initial,
        input_fn=lambda _: next(inputs_approve),
        output_fn=outputs.append,
    )
    assert final_p == initial
    assert final_a.decision is ApprovalDecision.APPROVED
    verify_approval(final_p, final_a)
    screen = "\n".join(outputs)
    for expected_snippet in (
        report_with_warning.request.question,
        initial.recipient,
        initial.subject,
        initial.body,
        report_with_warning.plain_language_summary,
        report_with_warning.synthetic_synthesis,
        report_with_warning.pubmed_synthesis,
        "SYN001",
        "SYN004",
        "SYN003",
        "Simulated partial PubMed timeout",
        "Synthetic fixtures are not real clinical evidence",
        "CRITIC WARNING",
    ):
        assert expected_snippet in screen

    # 2. Reject payload
    inputs_reject = iter(["r"])
    rej_p, rej_a = review_and_approve_cli(
        _sample_report(),
        initial,
        input_fn=lambda _: next(inputs_reject),
        output_fn=lambda _: None,
    )
    assert rej_p == initial
    assert rej_a.decision is ApprovalDecision.REJECTED

    # 3-7. Multiple edits (subject, body, recipient) + invalidation + invalid edit re-prompt
    earlier_approval = create_approval_record(initial, ApprovalDecision.APPROVED)
    edit_outputs: list[str] = []
    inputs_multi = iter(
        [
            "invalid-cmd",  # invalid main choice -> re-prompted
            "e",
            "unknown-field",  # invalid edit field -> re-prompted
            "s",
            "",  # invalid empty subject -> rejected and re-prompted
            "Updated Clinical Subject",
            "e",
            "b",
            "Updated plain body content.",
            "e",
            "r",
            "not-an-email",  # invalid recipient -> rejected and re-prompted
            "Clinician@Hospital.ORG",
            "a",
        ]
    )
    edited_p, edited_a = review_and_approve_cli(
        _sample_report(),
        initial,
        input_fn=lambda _: next(inputs_multi),
        output_fn=edit_outputs.append,
    )
    assert edited_p.recipient == "Clinician@Hospital.ORG"
    assert edited_p.subject == "Updated Clinical Subject"
    assert edited_p.body == "Updated plain body content."
    assert edited_a.decision is ApprovalDecision.APPROVED
    # Earlier approval cannot match edited payload
    with pytest.raises(ApprovalVerificationError):
        verify_approval(edited_p, earlier_approval)
    # Final approval matches final payload strictly
    verify_approval(edited_p, edited_a)
    # Last displayed screen before approval matches the final edited payload
    assert "Clinician@Hospital.ORG" in edit_outputs[-1]
    assert "Updated Clinical Subject" in edit_outputs[-1]
    assert "Updated plain body content." in edit_outputs[-1]


# ---------------------------------------------------------------------------
# Test Group C — Delivery Ledger
# ---------------------------------------------------------------------------


def test_m6_group_c_delivery_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "ledger.db"
    payload = _sample_payload()
    approval = create_approval_record(payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW)
    run_id = "run-c-001"
    dkey = compute_delivery_key(run_id, approval)

    # 1 & 2. SENDING is committed before sender runs; SENT saves Gmail message ID
    observed_mid_send: list[DeliveryStatus] = []

    def inspect_during_send(_: EmailPayload) -> None:
        with DeliveryLedger(db_path) as probe:
            rec = probe.get_delivery(dkey)
            assert rec is not None
            observed_mid_send.append(rec.status)

    ledger = DeliveryLedger(db_path, now_fn=lambda: FIXED_NOW)
    coordinator = DeliveryCoordinator(
        ledger=ledger,
        sender=RecordingSender(message_id="msg-confirmed-1", on_call=inspect_during_send),
        now_fn=lambda: FIXED_NOW,
    )
    report1 = _sample_report()
    report1.run_id = run_id
    out1 = coordinator.deliver(report1, payload, approval)
    assert observed_mid_send == [DeliveryStatus.SENDING]
    assert out1.delivery_record is not None
    assert out1.delivery_record.status is DeliveryStatus.SENT
    assert out1.delivery_record.gmail_message_id == "msg-confirmed-1"

    # 3. Repeated delivery returns existing SENT without incrementing attempt or calling sender
    second_sender = RecordingSender(message_id="msg-should-never-happen")
    coordinator2 = DeliveryCoordinator(
        ledger=ledger, sender=second_sender, now_fn=lambda: FIXED_NOW
    )
    report2 = _sample_report()
    report2.run_id = run_id
    out2 = coordinator2.deliver(report2, payload, approval)
    assert out2.reused_sent_record is True
    assert out2.delivery_record == out1.delivery_record
    assert second_sender.calls == []
    assert out2.delivery_record is not None
    assert out2.delivery_record.attempt_count == 1

    # 4 & 5 & 11 & 12. FAILED preserves attempt count, scrubs secrets, permitted retry increments
    run_fail = "run-c-fail"
    approval_fail = create_approval_record(payload, ApprovalDecision.APPROVED)
    fail_key = compute_delivery_key(run_fail, approval_fail)
    claim_fail = ledger.claim_delivery(run_id=run_fail, payload=payload, approval=approval_fail)
    failed_rec = ledger.record_failed(
        delivery_key=claim_fail.delivery_key,
        claim_token=claim_fail.claim_token,
        error="HTTP 429 Bearer top_secret_tok refresh_token=rt_secret client_secret=cs_secret",
        retryable=True,
    )
    assert failed_rec.status is DeliveryStatus.FAILED
    assert failed_rec.attempt_count == 1
    assert failed_rec.error is not None
    for secret in ("top_secret_tok", "rt_secret", "cs_secret"):
        assert secret not in failed_rec.error
    assert "REDACTED" in failed_rec.error

    retry_claim = ledger.claim_delivery(run_id=run_fail, payload=payload, approval=approval_fail)
    assert retry_claim.record.attempt_count == 2
    assert retry_claim.record.status is DeliveryStatus.SENDING
    ledger.record_sent(
        delivery_key=retry_claim.delivery_key,
        claim_token=retry_claim.claim_token,
        gmail_message_id="msg-retry-ok",
    )
    history = ledger.get_attempt_history(fail_key)
    assert [h.status for h in history] == [
        DeliveryStatus.SENDING,
        DeliveryStatus.FAILED,
        DeliveryStatus.SENDING,
        DeliveryStatus.SENT,
    ]
    assert [h.attempt_number for h in history] == [1, 1, 2, 2]

    # 6 & 7. Simulated restart while SENDING -> UNKNOWN; subsequent UNKNOWN cannot auto-retry
    run_crash = "run-c-crash"
    approval_crash = create_approval_record(payload, ApprovalDecision.APPROVED)
    crashed_claim = ledger.claim_delivery(
        run_id=run_crash, payload=payload, approval=approval_crash
    )
    assert crashed_claim.record.status is DeliveryStatus.SENDING
    ledger.close()

    with DeliveryLedger(db_path, now_fn=lambda: FIXED_NOW) as restarted:
        with pytest.raises(UncertainDeliveryError) as exc_info:
            restarted.claim_delivery(run_id=run_crash, payload=payload, approval=approval_crash)
        assert exc_info.value.delivery_record is not None
        assert exc_info.value.delivery_record.status is DeliveryStatus.UNKNOWN
        # Repeated attempt on UNKNOWN also rejected without sending
        with pytest.raises(UncertainDeliveryError):
            restarted.claim_delivery(run_id=run_crash, payload=payload, approval=approval_crash)

    # 8. DB-level UNIQUE constraint enforces unique delivery_key
    with sqlite3.connect(db_path) as raw_conn, pytest.raises(sqlite3.IntegrityError):
        raw_conn.execute(
            """
            INSERT INTO deliveries (
                delivery_key, run_id, approval_id, content_fingerprint, recipient,
                status, gmail_message_id, error, attempt_count, retryable,
                active_claim_token, created_at, updated_at
            ) VALUES (?, ?, 1, 'fp', 'a@b.com', 'pending', NULL, NULL, 0, 0, NULL, 't', 't')
            """,
            (dkey, run_id),
        )

    # 9. Concurrent requests cannot both claim the same delivery
    run_concurrent = "run-c-race"
    approval_race = create_approval_record(payload, ApprovalDecision.APPROVED)
    entered_sender = threading.Event()
    release_sender = threading.Event()
    race_sender_calls = {"count": 0}
    race_errors: list[Exception] = []
    race_outcomes: list[WorkflowStatus] = []

    def blocking_send(_: EmailPayload) -> None:
        race_sender_calls["count"] += 1
        entered_sender.set()
        release_sender.wait(timeout=5.0)

    def worker_one() -> None:
        with DeliveryLedger(db_path) as l1:
            c1 = DeliveryCoordinator(
                ledger=l1,
                sender=RecordingSender(message_id="msg-race", on_call=blocking_send),
            )
            r1 = _sample_report()
            r1.run_id = run_concurrent
            res = c1.deliver(r1, payload, approval_race)
            race_outcomes.append(res.workflow_status)

    def worker_two() -> None:
        entered_sender.wait(timeout=5.0)
        with DeliveryLedger(db_path) as l2:
            c2 = DeliveryCoordinator(
                ledger=l2,
                sender=RecordingSender(message_id="msg-race-2", on_call=blocking_send),
            )
            r2 = _sample_report()
            r2.run_id = run_concurrent
            try:
                c2.deliver(r2, payload, approval_race)
            except DeliveryAlreadyClaimedError as err:
                race_errors.append(err)

    t1 = threading.Thread(target=worker_one)
    t2 = threading.Thread(target=worker_two)
    t1.start()
    t2.start()
    assert entered_sender.wait(timeout=5.0)
    t2.join(timeout=5.0)
    release_sender.set()
    t1.join(timeout=5.0)

    assert len(race_errors) == 1
    assert race_outcomes == [WorkflowStatus.COMPLETED]
    assert race_sender_calls["count"] == 1

    # 10. Rollback preserves consistency on mid-transaction failure
    with DeliveryLedger(db_path) as rollback_ledger:
        run_rb = "run-c-rollback"
        approval_rb = create_approval_record(payload, ApprovalDecision.APPROVED)
        rb_key = compute_delivery_key(run_rb, approval_rb)
        monkeypatch.setattr(
            rollback_ledger,
            "_upsert_approval_unlocked",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Simulated disk error")),
        )
        with pytest.raises(RuntimeError, match="Simulated disk error"):
            rollback_ledger.claim_delivery(run_id=run_rb, payload=payload, approval=approval_rb)
        assert rollback_ledger.get_delivery(rb_key) is None


# ---------------------------------------------------------------------------
# Test Group D — Uncertain Outcome and Recovery
# ---------------------------------------------------------------------------


def test_m6_group_d_uncertain_outcome_and_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "recovery.db"
    payload = _sample_payload()
    approval_timeout = create_approval_record(
        payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW
    )
    approval_reset = create_approval_record(
        payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW + timedelta(seconds=1)
    )

    with DeliveryLedger(db_path, now_fn=lambda: FIXED_NOW) as ledger:
        # 1. Timeout after dispatch -> UNKNOWN
        r_timeout = _sample_report()
        r_timeout.run_id = "run-d-timeout"
        coord_timeout = DeliveryCoordinator(
            ledger=ledger,
            sender=RecordingSender(exc=GmailUncertainSendError("Read timed out after dispatch")),
            now_fn=lambda: FIXED_NOW,
        )
        out_t = coord_timeout.deliver(r_timeout, payload, approval_timeout)
        assert out_t.workflow_status is WorkflowStatus.FAILED
        assert out_t.retry_permitted is False
        assert out_t.delivery_record is not None
        assert out_t.delivery_record.status is DeliveryStatus.UNKNOWN

        # 2. Connection reset -> UNKNOWN
        r_reset = _sample_report()
        r_reset.run_id = "run-d-reset"
        coord_reset = DeliveryCoordinator(
            ledger=ledger,
            sender=RecordingSender(exc=ConnectionResetError("Connection reset by peer")),
            now_fn=lambda: FIXED_NOW,
        )
        out_r = coord_reset.deliver(r_reset, payload, approval_reset)
        assert out_r.workflow_status is WorkflowStatus.FAILED
        assert out_r.delivery_record is not None
        assert out_r.delivery_record.status is DeliveryStatus.UNKNOWN

        # 3 & 4 & 9. Startup never auto-reconciles; repeated call does not invoke Gmail
        t_key = out_t.delivery_record.delivery_key

    with DeliveryLedger(db_path, now_fn=lambda: FIXED_NOW) as reopened:
        assert reopened.get_delivery(t_key) is not None
        assert reopened.get_delivery(t_key).status is DeliveryStatus.UNKNOWN  # type: ignore[union-attr]
        assert reopened.get_reconciliation_history(t_key) == []

        guard_sender = RecordingSender()
        coord_guard = DeliveryCoordinator(ledger=reopened, sender=guard_sender)
        r_again = _sample_report()
        r_again.run_id = "run-d-timeout"
        with pytest.raises(UncertainDeliveryError):
            coord_guard.deliver(r_again, payload, approval_timeout)
        assert guard_sender.calls == []

        # 5 & 6. Manual CONFIRM_SENT requires non-empty operator & reason & msg ID
        with pytest.raises(ValueError, match="operator_id"):
            reopened.reconcile_unknown(
                t_key,
                action=ReconciliationAction.CONFIRM_SENT,
                operator_id="  ",
                reason="Checked sent folder",
                gmail_message_id="msg-1",
            )
        rec_confirm = reopened.reconcile_unknown(
            t_key,
            action=ReconciliationAction.CONFIRM_SENT,
            operator_id="alice.ops",
            reason="Verified in Gmail Sent mailbox",
            gmail_message_id="msg-confirmed-out-of-band",
        )
        assert rec_confirm.previous_status is DeliveryStatus.UNKNOWN
        assert rec_confirm.new_status is DeliveryStatus.SENT
        assert rec_confirm.operator_id == "alice.ops"
        persisted_after_confirm = reopened.get_delivery(t_key)
        assert persisted_after_confirm is not None
        assert persisted_after_confirm.status is DeliveryStatus.SENT
        assert persisted_after_confirm.gmail_message_id == "msg-confirmed-out-of-band"

        # 7 & 8. KEEP_UNKNOWN remains UNKNOWN; AUTHORIZE_RETRY permits explicit retry
        r_key = out_r.delivery_record.delivery_key
        rec_keep = reopened.reconcile_unknown(
            r_key,
            action=ReconciliationAction.KEEP_UNKNOWN,
            operator_id="bob.ops",
            reason="Mailbox inaccessible; defer decision",
        )
        assert rec_keep.new_status is DeliveryStatus.UNKNOWN
        with pytest.raises(UncertainDeliveryError):
            reopened.claim_delivery(run_id="run-d-reset", payload=payload, approval=approval_reset)

        rec_auth = reopened.reconcile_unknown(
            r_key,
            action=ReconciliationAction.AUTHORIZE_RETRY,
            operator_id="bob.ops",
            reason="Confirmed Sent folder has no copy; operator approves retry",
        )
        assert rec_auth.new_status is DeliveryStatus.FAILED
        assert reopened.is_retryable(r_key) is True

        coord_retry = DeliveryCoordinator(
            ledger=reopened,
            sender=RecordingSender(message_id="msg-after-reconcile"),
            now_fn=lambda: FIXED_NOW,
        )
        r_retry_report = _sample_report()
        r_retry_report.run_id = "run-d-reset"
        out_retry = coord_retry.deliver(r_retry_report, payload, approval_reset)
        assert out_retry.workflow_status is WorkflowStatus.COMPLETED
        assert out_retry.delivery_record is not None
        assert out_retry.delivery_record.attempt_count == 2
        assert len(reopened.get_attempt_history(r_key)) >= 4


# ---------------------------------------------------------------------------
# Test Group E — Gmail MIME and API
# ---------------------------------------------------------------------------


def test_m6_group_e_gmail_mime_and_api() -> None:
    utf8_payload = EmailPayload(
        recipient="clinician@example.org",
        subject="Résultats Métformine — β-cell summary",
        body="Line 1: café & β-hydroxybutyrate.\nLine 2: end.",
    )
    raw_b64 = encode_gmail_raw_message(utf8_payload)
    decoded_bytes = base64.urlsafe_b64decode(raw_b64.encode("ascii"))
    parsed_msg = email.message_from_bytes(decoded_bytes, policy=email.policy.SMTP)
    assert parsed_msg["To"] == "clinician@example.org"
    assert "Métformine" in str(parsed_msg["Subject"])
    assert "text/plain" in parsed_msg.get_content_type()
    assert "café" in parsed_msg.get_content()

    # Successful Gmail API call
    captured: dict[str, Any] = {}

    def ok_transport(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, str]:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json.loads(body.decode("utf-8"))
        captured["timeout"] = timeout
        return 200, json.dumps({"id": "18f0abc999", "labelIds": ["SENT"]})

    sender = GmailApiSender(access_token="ya29.test_access_token", http_transport=ok_transport)
    msg_id = sender.send_email(utf8_payload)
    assert msg_id == "18f0abc999"
    assert captured["url"] == GMAIL_SEND_ENDPOINT
    assert captured["headers"]["Authorization"] == "Bearer ya29.test_access_token"
    assert captured["json"]["raw"] == raw_b64

    # 6. Malformed 200 response -> uncertain
    for bad_200 in ("not-json", json.dumps({"labelIds": ["SENT"]}), json.dumps([1, 2])):
        malformed_sender = GmailApiSender(
            access_token="tok-1234",
            http_transport=lambda *_, b=bad_200: (200, b),
        )
        with pytest.raises(GmailUncertainSendError):
            malformed_sender.send_email(utf8_payload)

    # 7-10. Error code classification
    for code, expect_retry in ((400, False), (401, False), (403, False), (429, True)):
        rej_sender = GmailApiSender(
            access_token="tok-secret-val",
            http_transport=lambda *_, c=code: (c, f"Error Bearer tok-secret-val code={c}"),
        )
        with pytest.raises(GmailRejectedError) as exc_info:
            rej_sender.send_email(utf8_payload)
        assert exc_info.value.status_code == code
        assert exc_info.value.retryable is expect_retry
        assert "tok-secret-val" not in str(exc_info.value)

    for code in (500, 502, 503):
        ambiguous_sender = GmailApiSender(
            access_token="tok-1234",
            http_transport=lambda *_, c=code: (c, "Gateway error"),
        )
        with pytest.raises(GmailUncertainSendError):
            ambiguous_sender.send_email(utf8_payload)

    # 11. Pre-dispatch auth error is GmailAuthError (subclass of GmailRejectedError, NOT uncertain)
    no_cred_sender = GmailApiSender(
        access_token=None,
        client_id=None,
        client_secret=None,
        refresh_token=None,
        token_path=Path("nonexistent_token.json"),
        credentials_path=Path("nonexistent_creds.json"),
    )
    with pytest.raises(GmailAuthError):
        no_cred_sender.send_email(utf8_payload)

    # 12. Post-dispatch timeout -> GmailUncertainSendError
    def timeout_transport(*_: object) -> tuple[int, str]:
        raise TimeoutError("Socket read timed out")

    timeout_sender = GmailApiSender(access_token="tok-1234", http_transport=timeout_transport)
    with pytest.raises(GmailUncertainSendError):
        timeout_sender.send_email(utf8_payload)


# ---------------------------------------------------------------------------
# Test Group F — OAuth Security
# ---------------------------------------------------------------------------


def test_m6_group_f_oauth_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token_path = tmp_path / ".secrets" / "gmail_token.json"
    creds_path = tmp_path / ".secrets" / "credentials.json"
    creds_path.parent.mkdir(parents=True, exist_ok=True)
    creds_path.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "cid-secret-123",
                    "client_secret": "csecret-xyz-789",
                    "redirect_uris": ["http://127.0.0.1"],
                }
            }
        ),
        encoding="utf-8",
    )

    # 1. Environment GMAIL_ACCESS_TOKEN
    monkeypatch.setenv("GMAIL_ACCESS_TOKEN", "ya29.env_token_val")
    env_sender = GmailApiSender(
        token_path=token_path,
        credentials_path=creds_path,
        http_transport=lambda url, hdrs, body, to: (200, json.dumps({"id": "env-ok"})),
    )
    assert env_sender.send_email(_sample_payload()) == "env-ok"
    monkeypatch.delenv("GMAIL_ACCESS_TOKEN", raising=False)

    # 2 & 4. Refresh-token form encoding & invalid_grant redaction
    captured_form: dict[str, list[str]] = {}

    def refresh_transport(
        url: str, hdrs: dict[str, str], body: bytes, to: float
    ) -> tuple[int, str]:
        del url, to
        assert hdrs["Content-Type"] == "application/x-www-form-urlencoded"
        captured_form.update(urllib.parse.parse_qs(body.decode("utf-8")))
        return 200, json.dumps({"access_token": "ya29.refreshed_999", "expires_in": 3600})

    refreshed = refresh_access_token(
        client_id="cid-secret-123",
        client_secret="csecret-xyz-789",
        refresh_token="1//refresh-secret-abc",
        http_transport=refresh_transport,
        token_path=token_path,
        now_fn=lambda: FIXED_NOW,
    )
    assert captured_form["grant_type"] == ["refresh_token"]
    assert captured_form["client_secret"] == ["csecret-xyz-789"]
    assert refreshed["access_token"] == "ya29.refreshed_999"
    assert token_path.exists()

    def invalid_grant_transport(*_: object) -> tuple[int, str]:
        return 400, json.dumps(
            {
                "error": "invalid_grant",
                "debug": "refresh_token=1//refresh-secret-abc client_secret=csecret-xyz-789",
            }
        )

    with pytest.raises(GmailAuthError) as auth_err:
        refresh_access_token(
            client_id="cid-secret-123",
            client_secret="csecret-xyz-789",
            refresh_token="1//refresh-secret-abc",
            http_transport=invalid_grant_transport,
        )
    assert "1//refresh-secret-abc" not in str(auth_err.value)
    assert "csecret-xyz-789" not in str(auth_err.value)
    assert "invalid_grant" in str(auth_err.value)

    # 3, 5, 6. Valid token file works; expired token file triggers refresh and persists
    valid_token_sender = GmailApiSender(
        token_path=token_path,
        credentials_path=creds_path,
        http_transport=lambda *_: (200, json.dumps({"id": "file-ok"})),
        now_fn=lambda: FIXED_NOW,
    )
    assert valid_token_sender.send_email(_sample_payload()) == "file-ok"

    # Write expired token file; verify sender refreshes & writes new expiry/token
    expired_payload = json.loads(token_path.read_text(encoding="utf-8"))
    expired_payload["expires_at"] = (FIXED_NOW - timedelta(minutes=5)).isoformat()
    expired_payload["access_token"] = "ya29.expired_old"
    token_path.write_text(json.dumps(expired_payload), encoding="utf-8")

    def sender_or_refresh_transport(
        url: str, hdrs: dict[str, str], body: bytes, to: float
    ) -> tuple[int, str]:
        del body, to
        if "oauth2" in url:
            return 200, json.dumps({"access_token": "ya29.new_fresh_tok", "expires_in": 3600})
        assert hdrs["Authorization"] == "Bearer ya29.new_fresh_tok"
        return 200, json.dumps({"id": "refreshed-send-ok"})

    expired_sender = GmailApiSender(
        token_path=token_path,
        credentials_path=creds_path,
        http_transport=sender_or_refresh_transport,
        now_fn=lambda: FIXED_NOW,
    )
    assert expired_sender.send_email(_sample_payload()) == "refreshed-send-ok"
    updated_file = json.loads(token_path.read_text(encoding="utf-8"))
    assert updated_file["access_token"] == "ya29.new_fresh_tok"

    # 7. Auth URL strictly requests gmail.send scope and S256 PKCE
    auth_url = build_desktop_auth_url(
        client_id="cid-secret-123",
        redirect_uri="http://127.0.0.1:54321/callback",
        state="state-val",
        code_challenge="challenge-val",
    )
    parsed_q = urllib.parse.parse_qs(urllib.parse.urlparse(auth_url).query)
    assert parsed_q["scope"] == [GMAIL_SEND_SCOPE]
    assert parsed_q["state"] == ["state-val"]
    assert parsed_q["code_challenge_method"] == ["S256"]

    # 8, 9, 10, 11. Desktop OAuth callback validation + non-loopback rejection + shutdown
    with pytest.raises(GmailConfigError, match="loopback"):
        authorize_gmail_desktop(credentials_path=creds_path, bind_host="0.0.0.0")

    desktop_token_path = tmp_path / ".secrets" / "desktop_token.json"
    opened_urls: list[str] = []

    def bad_state_browser(url: str) -> None:
        opened_urls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        redir = q["redirect_uri"][0]
        try:
            urllib.request.urlopen(f"{redir}?code=auth_code_secret&state=wrong-state", timeout=3.0)
        except urllib.error.HTTPError as err:
            assert err.code == 400

    token_exchange_called = {"flag": False}

    def forbid_token_exchange(*_: object) -> tuple[int, str]:
        token_exchange_called["flag"] = True
        return 200, "{}"

    with pytest.raises(GmailAuthError, match="state"):
        authorize_gmail_desktop(
            credentials_path=creds_path,
            token_path=desktop_token_path,
            open_browser_fn=bad_state_browser,
            http_transport=forbid_token_exchange,
        )
    assert token_exchange_called["flag"] is False

    captured_port: dict[str, int] = {}

    def good_browser(url: str) -> None:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        redir = q["redirect_uri"][0]
        state = q["state"][0]
        captured_port["port"] = int(urllib.parse.urlparse(redir).port or 0)
        with urllib.request.urlopen(
            f"{redir}?code=auth_code_secret&state={state}", timeout=3.0
        ) as r:
            assert r.status == 200

    desktop_tokens = authorize_gmail_desktop(
        credentials_path=creds_path,
        token_path=desktop_token_path,
        open_browser_fn=good_browser,
        http_transport=lambda *_: (
            200,
            json.dumps(
                {
                    "access_token": "ya29.desktop_ok",
                    "refresh_token": "1//desktop_rt",
                    "expires_in": 3600,
                }
            ),
        ),
        now_fn=lambda: FIXED_NOW,
    )
    assert desktop_tokens["access_token"] == "ya29.desktop_ok"
    # Verify loopback server closed cleanly
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        assert probe_sock.connect_ex(("127.0.0.1", captured_port["port"])) != 0

    # 12. redact_secrets scrubs codes, secrets, tokens
    scrubbed = redact_secrets(
        "Bearer tok123 code=auth_code_secret client_secret=csecret-xyz-789",
        extra_secrets=["auth_code_secret", "csecret-xyz-789"],
    )
    for sensitive in ("tok123", "auth_code_secret", "csecret-xyz-789"):
        assert sensitive not in scrubbed


# ---------------------------------------------------------------------------
# Test Group G — Workflow Integration
# ---------------------------------------------------------------------------


def test_m6_group_g_workflow_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "workflow.db"
    payload = _sample_payload()
    approval = create_approval_record(payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW)

    with DeliveryLedger(db_path, now_fn=lambda: FIXED_NOW) as ledger:
        # 1 & 7. Valid approval -> DELIVERING -> COMPLETED; repeat does not resend
        sender_ok = RecordingSender(message_id="gmail-wf-1")
        coord_ok = DeliveryCoordinator(ledger=ledger, sender=sender_ok, now_fn=lambda: FIXED_NOW)
        report_ok = _sample_report()
        outcome_ok = coord_ok.deliver(report_ok, payload, approval)
        assert outcome_ok.workflow_status is WorkflowStatus.COMPLETED
        assert report_ok.status is WorkflowStatus.COMPLETED
        assert [(t.from_status, t.to_status) for t in outcome_ok.state_history] == [
            (WorkflowStatus.AWAITING_APPROVAL, WorkflowStatus.DELIVERING),
            (WorkflowStatus.DELIVERING, WorkflowStatus.COMPLETED),
        ]

        report_repeat = _sample_report()
        outcome_repeat = coord_ok.deliver(report_repeat, payload, approval)
        assert outcome_repeat.reused_sent_record is True
        assert len(sender_ok.calls) == 1

        # 2. Rejection -> REJECTED without calling sender
        sender_rej = RecordingSender()
        coord_rej = DeliveryCoordinator(ledger=ledger, sender=sender_rej, now_fn=lambda: FIXED_NOW)
        report_rej = _sample_report()
        report_rej.run_id = "run-g-rej"
        rejected_snap = create_approval_record(
            payload, ApprovalDecision.REJECTED, timestamp=FIXED_NOW
        )
        out_rej = coord_rej.process_decision(report_rej, payload, rejected_snap)
        assert out_rej.workflow_status is WorkflowStatus.REJECTED
        assert report_rej.status is WorkflowStatus.REJECTED
        assert sender_rej.calls == []

        # 3. CHANGES_REQUESTED keeps AWAITING_APPROVAL without calling sender
        report_chg = _sample_report()
        report_chg.run_id = "run-g-chg"
        chg_snap = create_approval_record(
            payload, ApprovalDecision.CHANGES_REQUESTED, timestamp=FIXED_NOW
        )
        out_chg = coord_rej.process_decision(report_chg, payload, chg_snap)
        assert out_chg.workflow_status is WorkflowStatus.AWAITING_APPROVAL
        assert report_chg.status is WorkflowStatus.AWAITING_APPROVAL
        assert sender_rej.calls == []

        # 4. Modified payload never reaches DELIVERING or sender
        report_tamper = _sample_report()
        report_tamper.run_id = "run-g-tamper"
        with pytest.raises(ApprovalVerificationError):
            coord_rej.deliver(report_tamper, _sample_payload(body="Tampered body!"), approval)
        assert report_tamper.status is WorkflowStatus.AWAITING_APPROVAL
        assert sender_rej.calls == []

        # 5. Confirmed Gmail rejection -> DELIVERING -> FAILED
        report_403 = _sample_report()
        report_403.run_id = "run-g-403"
        approval_403 = create_approval_record(payload, ApprovalDecision.APPROVED)
        coord_403 = DeliveryCoordinator(
            ledger=ledger,
            sender=RecordingSender(exc=GmailRejectedError("Forbidden", status_code=403)),
            now_fn=lambda: FIXED_NOW,
        )
        out_403 = coord_403.deliver(report_403, payload, approval_403)
        assert out_403.workflow_status is WorkflowStatus.FAILED
        assert report_403.status is WorkflowStatus.FAILED
        assert out_403.delivery_record is not None
        assert out_403.delivery_record.status is DeliveryStatus.FAILED

        # 6. Uncertain send -> FAILED with UNKNOWN preserved
        report_unc = _sample_report()
        report_unc.run_id = "run-g-unc"
        approval_unc = create_approval_record(payload, ApprovalDecision.APPROVED)
        coord_unc = DeliveryCoordinator(
            ledger=ledger,
            sender=RecordingSender(exc=GmailUncertainSendError("Socket reset after POST")),
            now_fn=lambda: FIXED_NOW,
        )
        out_unc = coord_unc.deliver(report_unc, payload, approval_unc)
        assert out_unc.workflow_status is WorkflowStatus.FAILED
        assert report_unc.status is WorkflowStatus.FAILED
        assert out_unc.delivery_record is not None
        assert out_unc.delivery_record.status is DeliveryStatus.UNKNOWN
        assert out_unc.retry_permitted is False

    # 8. Generic FAILED -> DELIVERING transition is strictly rejected
    with pytest.raises(InvalidStateTransitionError):
        validate_state_transition(WorkflowStatus.FAILED, WorkflowStatus.DELIVERING)
    failed_machine = WorkflowStateMachine(initial_status=WorkflowStatus.FAILED)
    with pytest.raises(InvalidStateTransitionError):
        failed_machine.transition(WorkflowStatus.DELIVERING, reason="disallowed")

    # 9. M5 orchestrator still ends at AWAITING_APPROVAL with zero Gmail credentials configured
    for var in (
        "GMAIL_ACCESS_TOKEN",
        "GMAIL_CLIENT_ID",
        "GMAIL_CLIENT_SECRET",
        "GMAIL_REFRESH_TOKEN",
        "GMAIL_TOKEN_PATH",
        "GMAIL_CREDENTIALS_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    orch = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=DATASET_PATH)
    )
    m5_report = orch.run(
        ResearchRequest(
            question="Metformin and cardiovascular outcomes in adults with Type 2 diabetes",
            population="Adults with type 2 diabetes",
            intervention="Metformin",
            outcomes=["Cardiovascular events"],
            requested_sources=[SourceType.SYNTHETIC],
        ),
        recipient="reviewer@example.org",
    )
    assert m5_report.status is WorkflowStatus.AWAITING_APPROVAL
    assert m5_report.draft_email is not None


# ---------------------------------------------------------------------------
# M6.7 Adversarial Regression Suite (Phases 2-9)
# ---------------------------------------------------------------------------


def test_m6_7_phase2_approval_replay_and_mutation_boundaries(tmp_path: Path) -> None:
    payload = _sample_payload(subject="Report Title")
    approval_run_a = create_approval_record(payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW)

    # Internal subject whitespace change invalidates fingerprint even after edge trimming
    spaced_subject = _sample_payload(subject="Report  Title")
    with pytest.raises(ApprovalVerificationError, match="subject"):
        verify_approval(spaced_subject, approval_run_a)

    # Modify payload between verify_approval and claim_delivery
    mutated_after_check = EmailPayload.model_construct(
        recipient=payload.recipient,
        subject=payload.subject,
        body="Swapped body after initial verify",
    )
    with DeliveryLedger(tmp_path / "phase2.db", now_fn=lambda: FIXED_NOW) as ledger:
        sender = RecordingSender()
        coord = DeliveryCoordinator(ledger=ledger, sender=sender, now_fn=lambda: FIXED_NOW)

        report_a = _sample_report()
        report_a.run_id = "run-phase2-a"
        out_a = coord.deliver(report_a, payload, approval_run_a)
        assert out_a.workflow_status is WorkflowStatus.COMPLETED
        assert len(sender.calls) == 1

        # Cross-run replay using approval bound to run-phase2-a onto run-phase2-b must fail
        report_b = _sample_report()
        report_b.run_id = "run-phase2-b"
        with pytest.raises(ApprovalVerificationError, match="already bound"):
            coord.deliver(report_b, payload, approval_run_a)
        assert len(sender.calls) == 1

        # Verification happens inside claim_delivery even if caller skips coordinator
        with pytest.raises(ApprovalVerificationError):
            ledger.claim_delivery(
                run_id="run-phase2-direct",
                payload=mutated_after_check,
                approval=approval_run_a,
            )


def test_m6_7_phase3_delivery_key_unambiguous_and_legacy_migration(tmp_path: Path) -> None:
    payload = _sample_payload(recipient="a:b@example.org")
    approval = create_approval_record(payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW)

    # Delimiter collision resistance via canonical JSON delivery key
    key_colon_1 = compute_delivery_key("run:one", approval)
    key_colon_2 = compute_delivery_key("run", approval)
    assert key_colon_1 != key_colon_2
    assert compute_delivery_key("run:one", approval) == key_colon_1

    # Different fingerprint / normalized recipient produce distinct keys
    other_payload = _sample_payload(recipient="other@example.org")
    other_approval = create_approval_record(
        other_payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW
    )
    assert compute_delivery_key("run:one", other_approval) != key_colon_1

    # Legacy DB without owner_pid/lease_updated_at migrates cleanly on open
    legacy_db = tmp_path / "legacy_deliveries.db"
    with sqlite3.connect(legacy_db) as raw:
        raw.execute(
            """
            CREATE TABLE approvals (
                approval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                recipient TEXT NOT NULL,
                subject TEXT NOT NULL,
                content_fingerprint TEXT NOT NULL,
                decision TEXT NOT NULL,
                approved_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        raw.execute(
            """
            CREATE TABLE deliveries (
                delivery_key TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                approval_id INTEGER NOT NULL REFERENCES approvals(approval_id),
                content_fingerprint TEXT NOT NULL,
                recipient TEXT NOT NULL,
                status TEXT NOT NULL,
                gmail_message_id TEXT,
                error TEXT,
                attempt_count INTEGER NOT NULL,
                retryable INTEGER NOT NULL DEFAULT 0,
                active_claim_token TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

    with DeliveryLedger(legacy_db) as migrated:
        claim = migrated.claim_delivery(run_id="run-migrated", payload=payload, approval=approval)
        assert claim.record.status is DeliveryStatus.SENDING
        cols = {
            str(r[1])
            for r in sqlite3.connect(legacy_db).execute("PRAGMA table_info(deliveries)").fetchall()
        }
        assert {"owner_pid", "lease_updated_at"}.issubset(cols)


def test_m6_7_phase4_cross_process_active_and_abandoned_ownership(tmp_path: Path) -> None:
    db_path = tmp_path / "cross_proc.db"
    payload = _sample_payload()

    # Scenario A & B: Subprocess A owns SENDING during a delayed network call;
    # Process B must reject with DeliveryAlreadyClaimedError and NEVER overwrite A to UNKNOWN.
    approval_active = create_approval_record(
        payload, ApprovalDecision.APPROVED, timestamp=FIXED_NOW
    )
    ready_flag = tmp_path / "active_ready.flag"
    release_flag = tmp_path / "active_release.flag"
    child_script = f"""
import time
from datetime import datetime, timezone
from pathlib import Path
from evidenceflow.delivery import DeliveryLedger, create_approval_record
from evidenceflow.schemas import ApprovalDecision, EmailPayload

payload = EmailPayload(
    recipient={payload.recipient!r},
    subject={payload.subject!r},
    body={payload.body!r},
)
approval = create_approval_record(
    payload,
    ApprovalDecision.APPROVED,
    timestamp=datetime.fromisoformat({approval_active.timestamp.isoformat()!r}),
)
with DeliveryLedger(Path({str(db_path)!r})) as ledger:
    claim = ledger.claim_delivery(run_id="run-xproc-active", payload=payload, approval=approval)
    Path({str(ready_flag)!r}).write_text(claim.claim_token, encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not Path({str(release_flag)!r}).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    ledger.record_sent(
        delivery_key=claim.delivery_key,
        claim_token=claim.claim_token,
        gmail_message_id="msg-xproc-ok",
    )
"""
    proc = subprocess.Popen([sys.executable, "-c", child_script])
    try:
        deadline = datetime.now(timezone.utc) + timedelta(seconds=10)
        while not ready_flag.exists() and datetime.now(timezone.utc) < deadline:
            threading.Event().wait(0.05)
        assert ready_flag.exists(), "Subprocess A did not claim delivery in time"

        with DeliveryLedger(db_path) as ledger_b:
            with pytest.raises(DeliveryAlreadyClaimedError) as claimed_err:
                ledger_b.claim_delivery(
                    run_id="run-xproc-active",
                    payload=payload,
                    approval=approval_active,
                )
            assert claimed_err.value.delivery_record is not None
            # Must NOT clobber Process A's active SENDING claim to UNKNOWN!
            assert claimed_err.value.delivery_record.status is DeliveryStatus.SENDING
            persisted = ledger_b.get_delivery(
                compute_delivery_key("run-xproc-active", approval_active)
            )
            assert persisted is not None
            assert persisted.status is DeliveryStatus.SENDING

        release_flag.write_text("go", encoding="utf-8")
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    with DeliveryLedger(db_path) as verify_ledger:
        final_rec = verify_ledger.get_delivery(
            compute_delivery_key("run-xproc-active", approval_active)
        )
        assert final_rec is not None
        assert final_rec.status is DeliveryStatus.SENT
        assert final_rec.gmail_message_id == "msg-xproc-ok"
        assert final_rec.attempt_count == 1

    # Scenario C: Subprocess A killed after SENDING -> next caller recovers to UNKNOWN
    approval_dead = create_approval_record(payload, ApprovalDecision.APPROVED)
    dead_flag = tmp_path / "dead_ready.flag"
    dead_script = f"""
import time
from datetime import datetime
from pathlib import Path
from evidenceflow.delivery import DeliveryLedger, create_approval_record
from evidenceflow.schemas import ApprovalDecision, EmailPayload

payload = EmailPayload(
    recipient={payload.recipient!r},
    subject={payload.subject!r},
    body={payload.body!r},
)
approval = create_approval_record(
    payload,
    ApprovalDecision.APPROVED,
    timestamp=datetime.fromisoformat({approval_dead.timestamp.isoformat()!r}),
)
with DeliveryLedger(Path({str(db_path)!r})) as ledger:
    ledger.claim_delivery(run_id="run-xproc-dead", payload=payload, approval=approval)
    Path({str(dead_flag)!r}).write_text("claimed", encoding="utf-8")
    time.sleep(30.0)
"""
    dead_proc = subprocess.Popen([sys.executable, "-c", dead_script])
    try:
        deadline = datetime.now(timezone.utc) + timedelta(seconds=10)
        while not dead_flag.exists() and datetime.now(timezone.utc) < deadline:
            threading.Event().wait(0.05)
        assert dead_flag.exists()
        dead_proc.kill()
        dead_proc.wait(timeout=5)
    finally:
        if dead_proc.poll() is None:
            dead_proc.kill()

    with DeliveryLedger(db_path) as recovery_ledger:
        with pytest.raises(UncertainDeliveryError) as dead_err:
            recovery_ledger.claim_delivery(
                run_id="run-xproc-dead",
                payload=payload,
                approval=approval_dead,
            )
        assert dead_err.value.delivery_record is not None
        assert dead_err.value.delivery_record.status is DeliveryStatus.UNKNOWN


def test_m6_7_phase5_and_6_crash_recovery_and_reconciliation_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "crash_reconcile.db"
    payload = _sample_payload()

    with DeliveryLedger(db_path, now_fn=lambda: FIXED_NOW) as ledger:
        # 1. Pre-claim check
        app_unclaimed = create_approval_record(payload, ApprovalDecision.APPROVED)
        assert ledger.get_delivery(compute_delivery_key("run-unclaimed", app_unclaimed)) is None

        # 6 & 7. Crash during record_sent after Gmail already returned message ID -> UNKNOWN/FAILED
        app_db_fail = create_approval_record(payload, ApprovalDecision.APPROVED)
        report_sent_fail = _sample_report()
        report_sent_fail.run_id = "run-sent-db-fail"
        monkeypatch.setattr(
            ledger,
            "record_sent",
            lambda **kwargs: (_ for _ in ()).throw(sqlite3.OperationalError("Disk full")),
        )
        coord = DeliveryCoordinator(
            ledger=ledger,
            sender=RecordingSender(message_id="gmail-accepted-999"),
            now_fn=lambda: FIXED_NOW,
        )
        out = coord.deliver(report_sent_fail, payload, app_db_fail)
        assert out.workflow_status is WorkflowStatus.FAILED
        assert out.retry_permitted is False
        assert out.delivery_record is not None
        assert out.delivery_record.status is DeliveryStatus.UNKNOWN
        monkeypatch.undo()

        dkey = out.delivery_record.delivery_key

        # Reconcile edge validations
        with pytest.raises(ValueError, match="reason"):
            ledger.reconcile_unknown(
                dkey,
                action=ReconciliationAction.KEEP_UNKNOWN,
                operator_id="alice",
                reason="   ",
            )
        with pytest.raises(ValueError, match="gmail_message_id"):
            ledger.reconcile_unknown(
                dkey,
                action=ReconciliationAction.CONFIRM_SENT,
                operator_id="alice",
                reason="Checked sent mail",
                gmail_message_id=None,
            )
        with pytest.raises(ValueError, match="only applies to UNKNOWN"):
            # Reconciling SENT must fail cleanly
            app_sent = create_approval_record(payload, ApprovalDecision.APPROVED)
            r_sent = _sample_report()
            r_sent.run_id = "run-non-unknown"
            DeliveryCoordinator(ledger=ledger, sender=RecordingSender(message_id="ok-1")).deliver(
                r_sent, payload, app_sent
            )
            ledger.reconcile_unknown(
                compute_delivery_key("run-non-unknown", app_sent),
                action=ReconciliationAction.AUTHORIZE_RETRY,
                operator_id="alice",
                reason="Invalid target status",
            )

        # Simulated DB error during reconciliation rolls back atomically (no partial entry)
        before_history = ledger.get_reconciliation_history(dkey)
        original_tx = ledger._write_tx

        def failing_tx_after_write() -> Any:
            raise sqlite3.OperationalError("Simulated IO error during reconciliation")

        monkeypatch.setattr(ledger, "_write_tx", failing_tx_after_write)
        with pytest.raises(sqlite3.OperationalError):
            ledger.reconcile_unknown(
                dkey,
                action=ReconciliationAction.CONFIRM_SENT,
                operator_id="alice",
                reason="Retry reconcile",
                gmail_message_id="gmail-accepted-999",
            )
        monkeypatch.setattr(ledger, "_write_tx", original_tx)
        assert ledger.get_reconciliation_history(dkey) == before_history
        persisted = ledger.get_delivery(dkey)
        assert persisted is not None and persisted.status is DeliveryStatus.UNKNOWN

        # Concurrent reconciliations: only ONE wins
        results_ok: list[DeliveryStatus] = []
        results_err: list[Exception] = []
        barrier = threading.Barrier(2)

        def racer(action: ReconciliationAction, msg_id: str | None) -> None:
            barrier.wait(timeout=5.0)
            try:
                rec = ledger.reconcile_unknown(
                    dkey,
                    action=action,
                    operator_id="racer",
                    reason="Concurrent test",
                    gmail_message_id=msg_id,
                )
                results_ok.append(rec.new_status)
            except Exception as exc:
                results_err.append(exc)

        th1 = threading.Thread(
            target=racer, args=(ReconciliationAction.CONFIRM_SENT, "gmail-accepted-999")
        )
        th2 = threading.Thread(target=racer, args=(ReconciliationAction.AUTHORIZE_RETRY, None))
        th1.start()
        th2.start()
        th1.join(timeout=5.0)
        th2.join(timeout=5.0)
        assert len(results_ok) == 1
        assert len(results_err) == 1
        assert len(ledger.get_reconciliation_history(dkey)) == 1


def test_m6_7_phase7_and_8_gmail_errors_oauth_atomic_writes_and_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _sample_payload()

    # Phase 7: 404 & 422 explicit rejection, unexpected sender exception -> UNKNOWN
    for code in (404, 422):
        sender = GmailApiSender(
            access_token="tok-1234",
            http_transport=lambda *_, c=code: (c, f"Client error {c}"),
        )
        with pytest.raises(GmailRejectedError) as exc_info:
            sender.send_email(payload)
        assert exc_info.value.status_code == code
        assert exc_info.value.retryable is False

    with DeliveryLedger(tmp_path / "unexpected_sender.db") as ledger:
        app = create_approval_record(payload, ApprovalDecision.APPROVED)
        rep = _sample_report()
        rep.run_id = "run-unexpected-exc"
        outcome = DeliveryCoordinator(
            ledger=ledger,
            sender=RecordingSender(exc=RuntimeError("Unexpected JSON decoder crash")),
        ).deliver(rep, payload, app)
        assert outcome.workflow_status is WorkflowStatus.FAILED
        assert outcome.delivery_record is not None
        assert outcome.delivery_record.status is DeliveryStatus.UNKNOWN
        assert outcome.retry_permitted is False

    # Phase 8: Malformed saved token file -> pre-dispatch rejection
    bad_token_path = tmp_path / ".secrets" / "bad_token.json"
    bad_token_path.parent.mkdir(parents=True, exist_ok=True)
    bad_token_path.write_text("{corrupt json", encoding="utf-8")
    bad_file_sender = GmailApiSender(
        access_token=None,
        client_id=None,
        client_secret=None,
        refresh_token=None,
        token_path=bad_token_path,
        credentials_path=tmp_path / "missing_creds.json",
    )
    with pytest.raises(GmailRejectedError):
        bad_file_sender.send_email(payload)

    # Refresh network error -> GmailAuthError (pre-dispatch), never GmailUncertainSendError
    with pytest.raises(GmailAuthError):
        refresh_access_token(
            client_id="cid-1",
            client_secret="csec-super-secret",
            refresh_token="rt-super-secret",
            http_transport=lambda *_: (_ for _ in ()).throw(TimeoutError("Token endpoint timeout")),
        )

    # File-loaded client_secret & refresh_token are scrubbed on HTTP 500 error
    valid_token_path = tmp_path / ".secrets" / "valid_token.json"
    valid_token_path.write_text(
        json.dumps(
            {
                "access_token": "ya29.file_tok_secret",
                "refresh_token": "1//file_rt_secret",
                "client_secret": "cs_file_secret",
                "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    leaky_500_sender = GmailApiSender(
        access_token=None,
        client_id=None,
        client_secret=None,
        refresh_token=None,
        token_path=valid_token_path,
        http_transport=lambda *_: (
            500,
            "Echo ya29.file_tok_secret 1//file_rt_secret cs_file_secret",
        ),
    )
    with pytest.raises(GmailUncertainSendError) as unc_err:
        leaky_500_sender.send_email(payload)
    for secret in ("ya29.file_tok_secret", "1//file_rt_secret", "cs_file_secret"):
        assert secret not in str(unc_err.value)

    # Atomic token write cleanup on failed os.replace leaves prior token intact and zero .tmp files
    original_content = valid_token_path.read_text(encoding="utf-8")
    monkeypatch.setattr(
        "os.replace",
        lambda src, dst: (_ for _ in ()).throw(OSError("Simulated atomic rename failure")),
    )
    with pytest.raises(OSError, match="Simulated atomic rename failure"):
        refresh_access_token(
            client_id="cid-1",
            client_secret="csec-1",
            refresh_token="rt-1",
            http_transport=lambda *_: (
                200,
                json.dumps({"access_token": "new-tok", "expires_in": 60}),
            ),
            token_path=valid_token_path,
        )
    monkeypatch.undo()
    assert valid_token_path.read_text(encoding="utf-8") == original_content
    assert list(valid_token_path.parent.glob("*.tmp")) == []

    # PKCE S256 verifier/challenge consistency and non-/callback 404 handling
    creds_file = tmp_path / ".secrets" / "creds.json"
    creds_file.write_text(
        json.dumps({"installed": {"client_id": "cid-pkce", "client_secret": "csec-pkce"}}),
        encoding="utf-8",
    )
    observed_pkce: dict[str, str] = {}

    def pkce_browser(url: str) -> None:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        observed_pkce["challenge"] = q["code_challenge"][0]
        redir = q["redirect_uri"][0]
        base_root = redir.rsplit("/callback", 1)[0]
        # Non-callback path returns 404 without terminating valid callback flow
        try:
            urllib.request.urlopen(f"{base_root}/favicon.ico", timeout=2.0)
        except urllib.error.HTTPError as err:
            assert err.code == 404
        with urllib.request.urlopen(
            f"{redir}?code=pkce_code&state={q['state'][0]}", timeout=2.0
        ) as r:
            assert r.status == 200

    def pkce_token_transport(
        url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, str]:
        del url, headers, timeout
        form = urllib.parse.parse_qs(body.decode("utf-8"))
        observed_pkce["verifier"] = form["code_verifier"][0]
        return 200, json.dumps({"access_token": "ya29.pkce_ok", "expires_in": 3600})

    authorize_gmail_desktop(
        credentials_path=creds_file,
        token_path=tmp_path / ".secrets" / "pkce_token.json",
        open_browser_fn=pkce_browser,
        http_transport=pkce_token_transport,
    )
    expected_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(observed_pkce["verifier"].encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert observed_pkce["challenge"] == expected_challenge
