"""Canonical email payload fingerprinting, human approval verification, and CLI review."""

import hashlib
import hmac
import json
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from evidenceflow.orchestration.models import ResearchReport
from evidenceflow.schemas import ApprovalDecision, ApprovalRecord, EmailPayload

_TS_LOCK = threading.Lock()
_LAST_AUTO_APPROVAL_TS: datetime | None = None


def _next_unique_utc_now() -> datetime:
    """Return a strictly monotonic UTC timestamp so successive approvals never collide."""
    global _LAST_AUTO_APPROVAL_TS
    now = datetime.now(timezone.utc)
    with _TS_LOCK:
        if _LAST_AUTO_APPROVAL_TS is not None and now <= _LAST_AUTO_APPROVAL_TS:
            now = _LAST_AUTO_APPROVAL_TS + timedelta(microseconds=1)
        _LAST_AUTO_APPROVAL_TS = now
    return now


class ApprovalVerificationError(Exception):
    """Raised when an email payload lacks valid, matching explicit human approval."""


def _normalize_recipient(recipient: str) -> str:
    return recipient.strip().casefold()


def _normalize_subject(subject: str) -> str:
    return subject.strip()


def _validate_payload_strict(payload: EmailPayload) -> EmailPayload:
    """Re-validate EmailPayload to ensure all payload content fields are structurally valid."""
    try:
        return EmailPayload.model_validate(
            {
                "recipient": payload.recipient,
                "subject": payload.subject,
                "body": payload.body,
                "html_body": payload.html_body,
            }
        )
    except ValidationError as exc:
        raise ApprovalVerificationError(f"Invalid email payload: {exc}") from exc


def compute_payload_fingerprint(payload: EmailPayload) -> str:
    """Compute a deterministic SHA-256 hex digest over the canonical EmailPayload.

    Binds normalized recipient (strip + casefold), trimmed subject, exact plain-text body,
    and exact html_body (when present) using canonical UTF-8 JSON.
    """
    validated = _validate_payload_strict(payload)
    canonical_data: dict[str, object] = {
        "recipient": _normalize_recipient(validated.recipient),
        "subject": _normalize_subject(validated.subject),
        "body": validated.body,
    }
    if validated.html_body is not None:
        canonical_data["html_body"] = validated.html_body
    canonical_json = json.dumps(
        canonical_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical_json).hexdigest()


# Preserve existing M1–M5 public symbol.
compute_email_fingerprint = compute_payload_fingerprint


def create_approval_record(
    payload: EmailPayload,
    decision: ApprovalDecision,
    *,
    timestamp: datetime | None = None,
) -> ApprovalRecord:
    """Create an ApprovalRecord snapshot bound to the payload's canonical fingerprint."""
    validated = _validate_payload_strict(payload)
    if timestamp is not None:
        effective_timestamp = (
            timestamp.astimezone(timezone.utc) if timestamp.tzinfo is not None else timestamp
        )
    else:
        effective_timestamp = _next_unique_utc_now()

    return ApprovalRecord(
        recipient=_normalize_recipient(validated.recipient),
        subject=_normalize_subject(validated.subject),
        content_fingerprint=compute_payload_fingerprint(validated),
        decision=decision,
        timestamp=effective_timestamp,
    )


def verify_approval(payload: EmailPayload, approval: ApprovalRecord | None) -> None:
    """Verify explicit APPROVED binding against the exact EmailPayload or raise."""
    validated = _validate_payload_strict(payload)
    if approval is None:
        raise ApprovalVerificationError("Approval record is missing; cannot authorize delivery.")

    if approval.decision is not ApprovalDecision.APPROVED:
        raise ApprovalVerificationError(
            f"Approval decision is {approval.decision.value!r}; explicit 'approved' is required."
        )

    try:
        verified_approval = ApprovalRecord.model_validate(approval.model_dump())
    except ValidationError as exc:
        raise ApprovalVerificationError(f"Approval record is invalid: {exc}") from exc

    if _normalize_recipient(verified_approval.recipient) != _normalize_recipient(
        validated.recipient
    ):
        raise ApprovalVerificationError(
            "Approved recipient does not match the current email payload recipient."
        )

    if _normalize_subject(verified_approval.subject) != _normalize_subject(validated.subject):
        raise ApprovalVerificationError(
            "Approved subject does not match the current email payload subject."
        )

    expected_fingerprint = compute_payload_fingerprint(validated)
    if not hmac.compare_digest(
        verified_approval.content_fingerprint.lower(),
        expected_fingerprint,
    ):
        raise ApprovalVerificationError(
            "Email payload fingerprint mismatch; previous approval no longer matches draft content."
        )


def verify_approval_for_payload(approval: ApprovalRecord, payload: EmailPayload) -> bool:
    """Boolean wrapper verifying immediately before delivery that approval matches payload."""
    try:
        verify_approval(payload, approval)
        return True
    except ApprovalVerificationError:
        return False


def _render_review_screen(
    report: ResearchReport,
    payload: EmailPayload,
    output_fn: Callable[[str], None],
) -> None:
    """Display the complete research report and exact email draft for human inspection."""
    lines: list[str] = [
        "=" * 72,
        "EVIDENCEFLOW HUMAN APPROVAL GATE",
        "=" * 72,
        f"Research Question: {report.request.question}",
        f"Recipient: {payload.recipient}",
        f"Subject: {payload.subject}",
        (
            "MIME Format: multipart/alternative (text/plain + text/html)"
            if payload.html_body is not None
            else "MIME Format: text/plain"
        ),
        f"Payload SHA-256 Fingerprint: {compute_payload_fingerprint(payload)}",
        "",
        "--- CRITIC VALIDATION STATUS ---",
    ]
    live_claims, synthetic_claims = report.claim_provenance_counts
    lines.append(f"Critic Execution Succeeded: {'YES' if report.critic_reports else 'NO'}")
    if report.critic_passed:
        lines.append("Critic Passed: YES")
    else:
        lines.append(
            f"WARNING: Critic validation DID NOT PASS (revisions={report.revision_count})."
        )
        if report.critic_reports and report.critic_reports[-1].issues:
            for issue in report.critic_reports[-1].issues:
                lines.append(f"  * CRITIC WARNING: {issue}")
    if report.semantic_audit_degraded:
        latest_critic = report.latest_critic_report
        sem_note = (
            latest_critic.llm_audit_note
            if latest_critic is not None and latest_critic.llm_audit_note
            else "Optional LLM semantic audit did not complete; deterministic checks enforced."
        )
        lines.append(f"Semantic LLM Audit Status: DEGRADED ({sem_note})")
    lines.append(
        f"Substantive Live Validation: {'YES' if report.has_live_substantive_validation else 'NO'} "
        f"({live_claims} live PubMed claim(s) validated)"
    )
    lines.append(
        f"Claims Validated: {len(report.claims)} total "
        f"({live_claims} live PubMed, {synthetic_claims} fictional synthetic)"
    )
    lines.append(f"Validation Scope: {report.critic_validation_scope}")

    lines.extend(
        [
            "",
            "--- PLAIN-LANGUAGE SUMMARY ---",
            report.plain_language_summary,
            "",
            "--- LIVE PUBMED FINDINGS ---",
            report.pubmed_synthesis,
            "",
            "--- SYNTHETIC FINDINGS (FICTIONAL TEST FIXTURES) ---",
            report.synthetic_synthesis,
            "",
            "--- SCREENING DISPOSITION ---",
            f"Included studies ({len(report.included_source_ids)}): "
            + (", ".join(report.included_source_ids) or "None"),
            f"Excluded studies ({len(report.excluded_source_ids)}): "
            + (", ".join(report.excluded_source_ids) or "None"),
            f"Needs Review studies ({len(report.needs_review_source_ids)}): "
            + (", ".join(report.needs_review_source_ids) or "None"),
            "",
            "--- CITED EVIDENCE TABLE & SCREENING REASONS ---",
        ]
    )
    if report.evidence_table:
        for row in report.evidence_table:
            provenance = "SYNTHETIC" if row.is_synthetic else f"PUBMED PMID:{row.pmid or 'N/A'}"
            year_label = str(row.publication_year) if row.publication_year is not None else "NR"
            n_label = f"n={row.total_sample_size}" if row.total_sample_size is not None else "n=NR"
            reasons_text = "; ".join(row.reasons) if row.reasons else "All rules passed"
            refs_text = ", ".join(row.evidence_references) or "none"
            lines.append(
                f"  - {row.source_id} [{provenance}] ({year_label}, {n_label}) "
                f"-> {row.decision.value.upper()} | Refs: {refs_text} | Reasons: {reasons_text}"
            )
    else:
        lines.append("  - No screened records.")

    lines.extend(["", "--- RETRIEVAL ERRORS ---"])
    if report.source_errors:
        for src, err in report.source_errors.items():
            lines.append(f"  - {src.value}: {err}")
    else:
        lines.append("  - None.")

    lines.extend(["", "--- LIMITATIONS & DISCLOSURES ---"])
    if report.limitations_and_disclosures:
        for item in report.limitations_and_disclosures:
            lines.append(f"  - {item}")
    else:
        lines.append("  - None.")

    lines.extend(
        [
            "",
            "--- EXACT EMAIL BODY TO BE SENT ---",
            payload.body,
            *(
                [
                    "",
                    "--- HTML ALTERNATIVE PART STATUS ---",
                    f"Styled HTML counterpart attached ({len(payload.html_body)} chars; bound to "
                    "the exact SHA-256 fingerprint shown above and rendered from the identical "
                    "validated report).",
                ]
                if payload.html_body is not None
                else []
            ),
            "=" * 72,
        ]
    )
    output_fn("\n".join(lines))


def _prompt_edited_payload(
    current: EmailPayload,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> EmailPayload | None:
    """Prompt the user to edit recipient, subject, or body cleanly and validate."""
    while True:
        choice = input_fn("Edit field ([r]ecipient / [s]ubject / [b]ody / [c]ancel): ")
        normalized = choice.strip().lower()
        if normalized in {"c", "cancel"}:
            return None
        if normalized in {"r", "recipient"}:
            field_name = "recipient"
        elif normalized in {"s", "subject"}:
            field_name = "subject"
        elif normalized in {"b", "body"}:
            field_name = "body"
        else:
            output_fn("Invalid edit option. Choose 'r', 's', 'b', or 'c'.")
            continue

        while True:
            new_value = input_fn(f"Enter new {field_name} (or 'cancel' to abort): ")
            if new_value.strip().lower() == "cancel":
                return None
            candidate_data: dict[str, object] = {
                "recipient": current.recipient,
                "subject": current.subject,
                "body": current.body,
                "html_body": current.html_body,
            }
            candidate_data[field_name] = new_value
            if field_name == "body" and current.html_body is not None:
                candidate_data["html_body"] = None
                output_fn(
                    "Plain-text body edited; cleared prior HTML counterpart so the delivered "
                    "email matches your exact edited content."
                )
            try:
                return EmailPayload.model_validate(candidate_data)
            except ValidationError as exc:
                output_fn(f"Invalid {field_name}: {exc}")


def review_and_approve_cli(
    report: ResearchReport,
    payload: EmailPayload,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[EmailPayload, ApprovalRecord]:
    """Interactively display the report/draft and require explicit approve or reject.

    Any edit discards prior approvals, re-displays the complete updated draft,
    and requires fresh explicit approval over the final payload.
    """
    current_payload = EmailPayload.model_validate(payload.model_dump())

    while True:
        _render_review_screen(report, current_payload, output_fn)
        decision_input = (
            input_fn("Decision ([a] Approve / [r] Reject / [e] Edit): ").strip().lower()
        )

        if decision_input in {"a", "approve"}:
            return current_payload, create_approval_record(
                current_payload,
                ApprovalDecision.APPROVED,
            )

        if decision_input in {"r", "reject"}:
            return current_payload, create_approval_record(
                current_payload,
                ApprovalDecision.REJECTED,
            )

        if decision_input in {"e", "edit"}:
            edited = _prompt_edited_payload(current_payload, input_fn, output_fn)
            if edited is not None:
                current_payload = edited
                output_fn(
                    "Draft edited; any previous approval has been invalidated. "
                    "Please review and approve the updated draft."
                )
            continue

        output_fn("Unrecognized choice. Enter 'a' to approve, 'r' to reject, or 'e' to edit.")
