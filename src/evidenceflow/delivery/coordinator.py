"""Coordinated approval verification, ledger claiming, and safe Gmail delivery."""

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from pydantic import Field, StrictBool

from evidenceflow.delivery.approval import (
    ApprovalVerificationError,
    create_approval_record,
    review_and_approve_cli,
    verify_approval,
)
from evidenceflow.delivery.gmail import (
    EmailSender,
    GmailRejectedError,
    GmailUncertainSendError,
)
from evidenceflow.delivery.store import DeliveryLedger
from evidenceflow.observability.context import get_active_span_id, get_active_tracer
from evidenceflow.observability.models import TelemetryEventKind
from evidenceflow.observability.sanitizer import format_sanitized_error
from evidenceflow.observability.tracer import RunTracer
from evidenceflow.orchestration.models import ResearchReport, StateTransition
from evidenceflow.orchestration.workflow import WorkflowStateMachine
from evidenceflow.schemas import (
    ApprovalDecision,
    ApprovalRecord,
    DeliveryRecord,
    EmailPayload,
    StrictSchema,
    WorkflowStatus,
)
from evidenceflow.schemas.models import NonEmptyStr


class DeliveryOutcome(StrictSchema):
    """Auditable outcome of a DeliveryCoordinator approval or send operation."""

    workflow_status: WorkflowStatus
    delivery_record: DeliveryRecord | None = None
    approval_record: ApprovalRecord | None = None
    retry_permitted: StrictBool = False
    reused_sent_record: StrictBool = False
    error: NonEmptyStr | None = None
    state_history: list[StateTransition] = Field(default_factory=list)


class DeliveryCoordinator:
    """Single authorized path connecting human approval, DeliveryLedger, and EmailSender."""

    def __init__(
        self,
        *,
        ledger: DeliveryLedger,
        sender: EmailSender,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        tracer: RunTracer | None = None,
    ) -> None:
        self.ledger = ledger
        self.sender = sender
        self.now_fn = now_fn
        self.tracer = tracer

    def _effective_tracer(self) -> RunTracer | None:
        return get_active_tracer() or self.tracer

    def _emit_delivery_event(
        self,
        *,
        stage: str,
        status: str,
        run_id: str,
        delivery_key: str | None = None,
        attempt_count: int | None = None,
        error_type: str | None = None,
        sanitized_error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        active_tracer = self._effective_tracer()
        if active_tracer is None:
            return
        attrs: dict[str, Any] = {
            "stage": stage,
            "target_run_id": run_id,
        }
        if delivery_key is not None:
            attrs["delivery_key"] = delivery_key
        if attempt_count is not None:
            attrs["attempt_count"] = attempt_count
        if extra:
            attrs.update(extra)
        active_tracer.record_event(
            TelemetryEventKind.DELIVERY_EVENT,
            component="DeliveryCoordinator",
            status=status,
            parent_span_id=get_active_span_id(),
            error_type=error_type,
            sanitized_error=sanitized_error,
            attributes=attrs,
        )

    def _sync_report_state(
        self,
        report: ResearchReport,
        machine: WorkflowStateMachine,
    ) -> None:
        report.status = machine.status
        report.state_history = list(machine.history)

    def deliver(
        self,
        report: ResearchReport,
        payload: EmailPayload,
        approval: ApprovalRecord | None,
    ) -> DeliveryOutcome:
        """Verify approval, claim SENDING atomically, invoke sender, and persist outcome."""
        active_tracer = self._effective_tracer()
        machine = WorkflowStateMachine(
            initial_status=report.status,
            now_fn=self.now_fn,
            tracer=active_tracer,
        )
        # Validate workflow preconditions and explicit approval before touching ledger/sender.
        if report.status is not WorkflowStatus.AWAITING_APPROVAL:
            machine.transition(
                WorkflowStatus.DELIVERING,
                reason="Attempting delivery outside AWAITING_APPROVAL.",
            )
        try:
            verify_approval(payload, approval)
        except ApprovalVerificationError as exc:
            err_type, err_msg = format_sanitized_error(exc)
            self._emit_delivery_event(
                stage="approval_verification",
                status="rejected",
                run_id=report.run_id,
                error_type=err_type,
                sanitized_error=err_msg,
            )
            raise

        assert approval is not None
        self._emit_delivery_event(
            stage="approval_verification",
            status="verified",
            run_id=report.run_id,
            extra={"approval_decision": approval.decision.value},
        )

        try:
            claim = self.ledger.claim_delivery(
                run_id=report.run_id,
                payload=payload,
                approval=approval,
            )
        except Exception as exc:
            err_type, err_msg = format_sanitized_error(exc)
            self._emit_delivery_event(
                stage="claim_delivery",
                status="blocked",
                run_id=report.run_id,
                error_type=err_type,
                sanitized_error=err_msg,
            )
            raise

        if claim.already_sent:
            machine.transition(
                WorkflowStatus.DELIVERING,
                reason=f"Existing SENT delivery verified for key {claim.delivery_key}.",
            )
            machine.transition(
                WorkflowStatus.COMPLETED,
                reason=(
                    f"Reused prior confirmed SENT delivery (message_id="
                    f"{claim.record.gmail_message_id}); Gmail sender was not called again."
                ),
            )
            self._sync_report_state(report, machine)
            self._emit_delivery_event(
                stage="delivery_reused_sent",
                status="sent",
                run_id=report.run_id,
                delivery_key=claim.delivery_key,
                attempt_count=claim.record.attempt_count,
                extra={"gmail_message_id": claim.record.gmail_message_id},
            )
            return DeliveryOutcome(
                workflow_status=machine.status,
                delivery_record=claim.record,
                approval_record=approval,
                retry_permitted=False,
                reused_sent_record=True,
                state_history=list(machine.history),
            )

        machine.transition(
            WorkflowStatus.DELIVERING,
            reason=(
                f"Committed SENDING claim for key {claim.delivery_key} "
                f"(attempt={claim.record.attempt_count})."
            ),
        )
        self._sync_report_state(report, machine)
        self._emit_delivery_event(
            stage="attempt_started",
            status="sending",
            run_id=report.run_id,
            delivery_key=claim.delivery_key,
            attempt_count=claim.record.attempt_count,
        )

        try:
            with self.ledger.inflight_lease(claim.claim_token):
                message_id = self.sender.send_email(payload)
            if not isinstance(message_id, str) or not message_id.strip():
                raise GmailUncertainSendError(
                    "EmailSender returned empty Gmail message ID after submission."
                )
        except GmailRejectedError as exc:
            failed_record = self.ledger.record_failed(
                delivery_key=claim.delivery_key,
                claim_token=claim.claim_token,
                error=str(exc),
                retryable=exc.retryable,
            )
            machine.transition(
                WorkflowStatus.FAILED,
                reason=f"Gmail delivery definitively rejected: {failed_record.error}",
            )
            self._sync_report_state(report, machine)
            self._emit_delivery_event(
                stage="attempt_finished",
                status="failed",
                run_id=report.run_id,
                delivery_key=claim.delivery_key,
                attempt_count=failed_record.attempt_count,
                error_type=type(exc).__name__,
                sanitized_error=failed_record.error,
                extra={"retry_permitted": exc.retryable},
            )
            return DeliveryOutcome(
                workflow_status=machine.status,
                delivery_record=failed_record,
                approval_record=approval,
                retry_permitted=exc.retryable,
                error=failed_record.error,
                state_history=list(machine.history),
            )
        except GmailUncertainSendError as exc:
            unknown_record = self.ledger.record_unknown(
                delivery_key=claim.delivery_key,
                claim_token=claim.claim_token,
                error=str(exc),
            )
            machine.transition(
                WorkflowStatus.FAILED,
                reason=f"Gmail delivery outcome uncertain (UNKNOWN): {unknown_record.error}",
            )
            self._sync_report_state(report, machine)
            self._emit_delivery_event(
                stage="attempt_finished",
                status="unknown",
                run_id=report.run_id,
                delivery_key=claim.delivery_key,
                attempt_count=unknown_record.attempt_count,
                error_type=type(exc).__name__,
                sanitized_error=unknown_record.error,
                extra={"uncertain_outcome": True, "retry_permitted": False},
            )
            return DeliveryOutcome(
                workflow_status=machine.status,
                delivery_record=unknown_record,
                approval_record=approval,
                retry_permitted=False,
                error=unknown_record.error,
                state_history=list(machine.history),
            )
        except Exception as exc:
            err_type, err_msg = format_sanitized_error(exc)
            unknown_record = self.ledger.record_unknown(
                delivery_key=claim.delivery_key,
                claim_token=claim.claim_token,
                error=f"Unexpected exception after claim ({err_type}): {err_msg}",
            )
            machine.transition(
                WorkflowStatus.FAILED,
                reason=(
                    "Delivery outcome uncertain after unexpected transport exception: "
                    f"{unknown_record.error}"
                ),
            )
            self._sync_report_state(report, machine)
            self._emit_delivery_event(
                stage="attempt_finished",
                status="unknown",
                run_id=report.run_id,
                delivery_key=claim.delivery_key,
                attempt_count=unknown_record.attempt_count,
                error_type=err_type,
                sanitized_error=unknown_record.error,
                extra={"uncertain_outcome": True, "retry_permitted": False},
            )
            return DeliveryOutcome(
                workflow_status=machine.status,
                delivery_record=unknown_record,
                approval_record=approval,
                retry_permitted=False,
                error=unknown_record.error,
                state_history=list(machine.history),
            )

        try:
            sent_record = self.ledger.record_sent(
                delivery_key=claim.delivery_key,
                claim_token=claim.claim_token,
                gmail_message_id=message_id,
            )
        except Exception as exc:
            err_type, err_msg = format_sanitized_error(exc)
            fallback_msg = (
                f"Gmail accepted message ({message_id}) but recording SENT failed "
                f"({err_type}: {err_msg})."
            )
            try:
                unknown_record = self.ledger.record_unknown(
                    delivery_key=claim.delivery_key,
                    claim_token=claim.claim_token,
                    error=fallback_msg,
                )
            except Exception:
                unknown_record = claim.record
            machine.transition(
                WorkflowStatus.FAILED,
                reason=f"Local ledger failure recording SENT: {fallback_msg}",
            )
            self._sync_report_state(report, machine)
            self._emit_delivery_event(
                stage="attempt_finished",
                status="unknown",
                run_id=report.run_id,
                delivery_key=claim.delivery_key,
                attempt_count=unknown_record.attempt_count,
                error_type=err_type,
                sanitized_error=fallback_msg,
                extra={"uncertain_outcome": True, "retry_permitted": False},
            )
            return DeliveryOutcome(
                workflow_status=machine.status,
                delivery_record=unknown_record,
                approval_record=approval,
                retry_permitted=False,
                error=fallback_msg,
                state_history=list(machine.history),
            )
        machine.transition(
            WorkflowStatus.COMPLETED,
            reason=f"Gmail delivery confirmed (message_id={sent_record.gmail_message_id}).",
        )
        self._sync_report_state(report, machine)
        self._emit_delivery_event(
            stage="attempt_finished",
            status="sent",
            run_id=report.run_id,
            delivery_key=claim.delivery_key,
            attempt_count=sent_record.attempt_count,
            extra={"gmail_message_id": sent_record.gmail_message_id},
        )
        return DeliveryOutcome(
            workflow_status=machine.status,
            delivery_record=sent_record,
            approval_record=approval,
            retry_permitted=False,
            state_history=list(machine.history),
        )

    def reject(
        self,
        report: ResearchReport,
        payload: EmailPayload,
        *,
        timestamp: datetime | None = None,
    ) -> DeliveryOutcome:
        """Persist human rejection and transition AWAITING_APPROVAL -> REJECTED without sending."""
        active_tracer = self._effective_tracer()
        machine = WorkflowStateMachine(
            initial_status=report.status,
            now_fn=self.now_fn,
            tracer=active_tracer,
        )
        rejected_approval = create_approval_record(
            payload,
            ApprovalDecision.REJECTED,
            timestamp=timestamp,
        )
        self.ledger.record_approval_decision(report.run_id, rejected_approval)
        machine.transition(
            WorkflowStatus.REJECTED,
            reason="Human reviewer rejected draft email payload.",
        )
        report.draft_email = payload
        self._sync_report_state(report, machine)
        self._emit_delivery_event(
            stage="human_decision",
            status="rejected",
            run_id=report.run_id,
            extra={"approval_decision": ApprovalDecision.REJECTED.value},
        )
        return DeliveryOutcome(
            workflow_status=machine.status,
            delivery_record=None,
            approval_record=rejected_approval,
            retry_permitted=False,
            state_history=list(machine.history),
        )

    def request_changes(
        self,
        report: ResearchReport,
        payload: EmailPayload,
        *,
        timestamp: datetime | None = None,
    ) -> DeliveryOutcome:
        """Persist CHANGES_REQUESTED without sending and keep workflow at AWAITING_APPROVAL."""
        active_tracer = self._effective_tracer()
        machine = WorkflowStateMachine(
            initial_status=report.status,
            now_fn=self.now_fn,
            tracer=active_tracer,
        )
        changes_approval = create_approval_record(
            payload,
            ApprovalDecision.CHANGES_REQUESTED,
            timestamp=timestamp,
        )
        self.ledger.record_approval_decision(report.run_id, changes_approval)
        machine.transition(
            WorkflowStatus.AWAITING_APPROVAL,
            reason="Human reviewer requested draft changes; keeping workflow awaiting approval.",
        )
        report.draft_email = payload
        self._sync_report_state(report, machine)
        self._emit_delivery_event(
            stage="human_decision",
            status="changes_requested",
            run_id=report.run_id,
            extra={"approval_decision": ApprovalDecision.CHANGES_REQUESTED.value},
        )
        return DeliveryOutcome(
            workflow_status=machine.status,
            delivery_record=None,
            approval_record=changes_approval,
            retry_permitted=False,
            state_history=list(machine.history),
        )

    def process_decision(
        self,
        report: ResearchReport,
        payload: EmailPayload,
        approval: ApprovalRecord | None,
    ) -> DeliveryOutcome:
        """Route an ApprovalRecord decision safely to deliver, reject, or request_changes."""
        if approval is None:
            raise ApprovalVerificationError("Approval record is missing; cannot proceed.")
        if approval.decision is ApprovalDecision.REJECTED:
            return self.reject(report, payload, timestamp=approval.timestamp)
        if approval.decision is ApprovalDecision.CHANGES_REQUESTED:
            return self.request_changes(report, payload, timestamp=approval.timestamp)
        return self.deliver(report, payload, approval)

    def deliver_via_cli(
        self,
        report: ResearchReport,
        payload: EmailPayload,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> DeliveryOutcome:
        """Run interactive CLI review and apply the resulting human approval/rejection."""
        final_payload, final_approval = review_and_approve_cli(
            report,
            payload,
            input_fn=input_fn,
            output_fn=output_fn,
        )
        return self.process_decision(report, final_payload, final_approval)
