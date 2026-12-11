"""Persistent SQLite delivery ledger with atomic claims and manual recovery."""

import ctypes
import hashlib
import json
import os
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import AwareDatetime, StrictBool

from evidenceflow.delivery.approval import ApprovalVerificationError, verify_approval
from evidenceflow.observability.context import get_active_span_id, get_active_tracer
from evidenceflow.observability.models import TelemetryEventKind
from evidenceflow.observability.sanitizer import redact_secrets_text
from evidenceflow.observability.tracer import RunTracer
from evidenceflow.schemas import (
    ApprovalRecord,
    DeliveryRecord,
    DeliveryStatus,
    EmailPayload,
    StrictSchema,
)
from evidenceflow.schemas.models import NonEmptyStr, NonNegativeInt

_ACTIVE_LEASE_LOCK = threading.Lock()
_ACTIVE_INFLIGHT_LEASES: set[str] = set()


def _sanitize_error_message(message: str) -> str:
    """Scrub OAuth credential patterns before persisting failure reasons."""
    return redact_secrets_text(message).strip() or "Unspecified delivery error"


class UncertainDeliveryError(Exception):
    """Raised when delivery outcome is ambiguous or interrupted and cannot auto-retry."""

    def __init__(
        self,
        message: str,
        *,
        delivery_record: DeliveryRecord | None = None,
    ) -> None:
        super().__init__(message)
        self.delivery_record = delivery_record


class DeliveryAlreadyClaimedError(UncertainDeliveryError):
    """Raised when another active caller already holds an in-flight SENDING claim."""


class DeliveryNotRetryableError(ValueError):
    """Raised when a FAILED delivery cannot be retried without operator intervention."""


class ReconciliationAction(str, Enum):
    """Explicit operator reconciliation actions for UNKNOWN deliveries."""

    CONFIRM_SENT = "confirm_sent"
    AUTHORIZE_RETRY = "authorize_retry"
    KEEP_UNKNOWN = "keep_unknown"


class DeliveryAttemptRecord(StrictSchema):
    """Historical audit snapshot of a delivery lifecycle transition or attempt."""

    attempt_id: int | None = None
    delivery_key: NonEmptyStr
    attempt_number: NonNegativeInt
    status: DeliveryStatus
    gmail_message_id: NonEmptyStr | None = None
    error: NonEmptyStr | None = None
    retryable: StrictBool = False
    recorded_at: AwareDatetime


class ManualReconciliationRecord(StrictSchema):
    """Audited manual operator resolution of an UNKNOWN delivery."""

    reconciliation_id: int | None = None
    delivery_key: NonEmptyStr
    previous_status: DeliveryStatus
    new_status: DeliveryStatus
    action: ReconciliationAction
    operator_id: NonEmptyStr
    reason: NonEmptyStr
    gmail_message_id: NonEmptyStr | None = None
    timestamp: AwareDatetime


class DeliveryClaim(StrictSchema):
    """Atomic ledger claim authorizing at most one transport call per attempt."""

    delivery_key: NonEmptyStr
    claim_token: str
    record: DeliveryRecord
    already_sent: StrictBool = False


def compute_delivery_key(run_id: str, approval: ApprovalRecord) -> str:
    """Compute unambiguous SHA-256 delivery key using canonical JSON serialization."""
    normalized_run_id = run_id.strip()
    if not normalized_run_id:
        raise ValueError("run_id must not be empty.")
    normalized_recipient = approval.recipient.strip().casefold()
    canonical = json.dumps(
        {
            "run_id": normalized_run_id,
            "content_fingerprint": approval.content_fingerprint.lower(),
            "recipient": normalized_recipient,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _is_process_alive(pid: int | None) -> bool:
    """Conservatively check whether an OS process owning a SENDING claim is still alive.

    Returns True on permission/access errors or unknown platforms so an active
    sender in another process is never falsely declared abandoned.
    """
    if pid is None or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return True
        kernel32 = windll.kernel32
        process_query_limited_info = 0x1000
        still_active = 259
        error_access_denied = 5
        handle = kernel32.OpenProcess(process_query_limited_info, False, int(pid))
        if not handle:
            last_error = int(kernel32.GetLastError())
            return last_error == error_access_denied
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True
            return int(exit_code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def _restrict_file_permissions(path: Path) -> None:
    """Apply restrictive file permissions on platforms supporting POSIX modes."""
    if os.name != "nt" and path.exists():
        os.chmod(path, 0o600)


class DeliveryLedger:
    """Authoritative SQLite persistence ledger for approvals, deliveries, and recovery."""

    def __init__(
        self,
        db_path: Path | str = "data/evidenceflow_delivery.db",
        *,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        tracer: RunTracer | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._now_fn = now_fn
        self.tracer = tracer
        self._lock = threading.RLock()

        if self.db_path != ":memory:":
            path = Path(self.db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 30000")
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            _restrict_file_permissions(Path(self.db_path))
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "DeliveryLedger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _current_iso(self) -> str:
        dt = self._now_fn()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Execute an explicit BEGIN IMMEDIATE transaction and close before returning."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _init_schema(self) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS deliveries (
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
                    owner_pid INTEGER,
                    lease_updated_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                str(col["name"]) for col in conn.execute("PRAGMA table_info(deliveries)").fetchall()
            }
            if "owner_pid" not in existing_cols:
                conn.execute("ALTER TABLE deliveries ADD COLUMN owner_pid INTEGER")
            if "lease_updated_at" not in existing_cols:
                conn.execute("ALTER TABLE deliveries ADD COLUMN lease_updated_at TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS delivery_attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    delivery_key TEXT NOT NULL REFERENCES deliveries(delivery_key),
                    attempt_number INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    gmail_message_id TEXT,
                    error TEXT,
                    retryable INTEGER NOT NULL DEFAULT 0,
                    recorded_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS delivery_reconciliations (
                    reconciliation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    delivery_key TEXT NOT NULL REFERENCES deliveries(delivery_key),
                    previous_status TEXT NOT NULL,
                    new_status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    gmail_message_id TEXT,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_approvals_run_fp
                ON approvals (run_id, content_fingerprint)
                """
            )

    @staticmethod
    def _row_to_delivery_record(row: sqlite3.Row) -> DeliveryRecord:
        return DeliveryRecord(
            delivery_key=str(row["delivery_key"]),
            status=DeliveryStatus(str(row["status"])),
            gmail_message_id=row["gmail_message_id"],
            error=row["error"],
            attempt_count=int(row["attempt_count"]),
        )

    @contextmanager
    def inflight_lease(self, claim_token: str) -> Iterator[None]:
        """Track an active in-process Gmail send so concurrent callers do not clobber SENDING."""
        if not claim_token:
            yield
            return
        with _ACTIVE_LEASE_LOCK:
            _ACTIVE_INFLIGHT_LEASES.add(claim_token)
        try:
            yield
        finally:
            with _ACTIVE_LEASE_LOCK:
                _ACTIVE_INFLIGHT_LEASES.discard(claim_token)

    def _upsert_approval_unlocked(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        approval: ApprovalRecord,
        now_iso: str,
    ) -> int:
        norm_recipient = approval.recipient.strip().casefold()
        norm_subject = approval.subject.strip()
        approved_at_iso = approval.timestamp.astimezone(timezone.utc).isoformat()
        cross_run = conn.execute(
            """
            SELECT approval_id, run_id FROM approvals
            WHERE recipient = ?
              AND subject = ?
              AND content_fingerprint = ?
              AND decision = ?
              AND approved_at = ?
            LIMIT 1
            """,
            (
                norm_recipient,
                norm_subject,
                approval.content_fingerprint.lower(),
                approval.decision.value,
                approved_at_iso,
            ),
        ).fetchone()
        if cross_run is not None:
            bound_run = str(cross_run["run_id"])
            if bound_run != run_id:
                raise ApprovalVerificationError(
                    f"Approval snapshot is already bound to workflow run {bound_run!r} "
                    f"and cannot be reused for run {run_id!r}."
                )
            return int(cross_run["approval_id"])

        cursor = conn.execute(
            """
            INSERT INTO approvals (
                run_id,
                recipient,
                subject,
                content_fingerprint,
                decision,
                approved_at,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                norm_recipient,
                norm_subject,
                approval.content_fingerprint.lower(),
                approval.decision.value,
                approved_at_iso,
                now_iso,
            ),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("Failed to obtain persisted approval_id.")
        return int(cursor.lastrowid)

    def record_approval_decision(self, run_id: str, approval: ApprovalRecord) -> int:
        """Persist an auditable approval/rejection/changes-requested snapshot."""
        normalized_run_id = run_id.strip()
        if not normalized_run_id:
            raise ValueError("run_id must not be empty.")
        now_iso = self._current_iso()
        with self._write_tx() as conn:
            return self._upsert_approval_unlocked(conn, normalized_run_id, approval, now_iso)

    def get_delivery(self, delivery_key: str) -> DeliveryRecord | None:
        """Return the current persisted DeliveryRecord for delivery_key, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()
        return self._row_to_delivery_record(row) if row is not None else None

    def get_attempt_history(self, delivery_key: str) -> list[DeliveryAttemptRecord]:
        """Return chronological attempt snapshots persisted for delivery_key."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM delivery_attempts
                WHERE delivery_key = ?
                ORDER BY attempt_id ASC
                """,
                (delivery_key,),
            ).fetchall()
        return [
            DeliveryAttemptRecord(
                attempt_id=int(row["attempt_id"]),
                delivery_key=str(row["delivery_key"]),
                attempt_number=int(row["attempt_number"]),
                status=DeliveryStatus(str(row["status"])),
                gmail_message_id=row["gmail_message_id"],
                error=row["error"],
                retryable=bool(row["retryable"]),
                recorded_at=datetime.fromisoformat(str(row["recorded_at"])),
            )
            for row in rows
        ]

    def get_reconciliation_history(self, delivery_key: str) -> list[ManualReconciliationRecord]:
        """Return audited manual recovery entries for delivery_key."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM delivery_reconciliations
                WHERE delivery_key = ?
                ORDER BY reconciliation_id ASC
                """,
                (delivery_key,),
            ).fetchall()
        return [
            ManualReconciliationRecord(
                reconciliation_id=int(row["reconciliation_id"]),
                delivery_key=str(row["delivery_key"]),
                previous_status=DeliveryStatus(str(row["previous_status"])),
                new_status=DeliveryStatus(str(row["new_status"])),
                action=ReconciliationAction(str(row["action"])),
                operator_id=str(row["operator_id"]),
                reason=str(row["reason"]),
                gmail_message_id=row["gmail_message_id"],
                timestamp=datetime.fromisoformat(str(row["timestamp"])),
            )
            for row in rows
        ]

    def claim_delivery(
        self,
        *,
        run_id: str,
        payload: EmailPayload,
        approval: ApprovalRecord | None,
    ) -> DeliveryClaim:
        """Verify approval and atomically claim SENDING before any Gmail transport call.

        Commits SENDING + incremented attempt_count before returning. If SENT already
        exists, returns already_sent=True without incrementing attempts. Never
        permits concurrent double-claims or automatic retries of UNKNOWN records.
        """
        verify_approval(payload, approval)
        assert approval is not None  # Satisfy strict type narrowing after verify_approval.
        delivery_key = compute_delivery_key(run_id, approval)
        now_iso = self._current_iso()

        with self._write_tx() as conn:
            approval_id = self._upsert_approval_unlocked(conn, run_id.strip(), approval, now_iso)
            row = conn.execute(
                "SELECT * FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()

            if row is None:
                claim_token = secrets.token_hex(16)
                owner_pid = os.getpid()
                conn.execute(
                    """
                    INSERT INTO deliveries (
                        delivery_key,
                        run_id,
                        approval_id,
                        content_fingerprint,
                        recipient,
                        status,
                        gmail_message_id,
                        error,
                        attempt_count,
                        retryable,
                        active_claim_token,
                        owner_pid,
                        lease_updated_at,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        delivery_key,
                        run_id.strip(),
                        approval_id,
                        approval.content_fingerprint.lower(),
                        approval.recipient.strip().casefold(),
                        DeliveryStatus.SENDING.value,
                        None,
                        None,
                        1,
                        0,
                        claim_token,
                        owner_pid,
                        now_iso,
                        now_iso,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO delivery_attempts (
                        delivery_key,
                        attempt_number,
                        status,
                        gmail_message_id,
                        error,
                        retryable,
                        recorded_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        delivery_key,
                        1,
                        DeliveryStatus.SENDING.value,
                        None,
                        None,
                        0,
                        now_iso,
                    ),
                )
                record = DeliveryRecord(
                    delivery_key=delivery_key,
                    status=DeliveryStatus.SENDING,
                    attempt_count=1,
                )
                return DeliveryClaim(
                    delivery_key=delivery_key,
                    claim_token=claim_token,
                    record=record,
                    already_sent=False,
                )

            existing_status = DeliveryStatus(str(row["status"]))
            if existing_status is DeliveryStatus.SENT:
                return DeliveryClaim(
                    delivery_key=delivery_key,
                    claim_token="",
                    record=self._row_to_delivery_record(row),
                    already_sent=True,
                )

            if existing_status is DeliveryStatus.UNKNOWN:
                raise UncertainDeliveryError(
                    f"Delivery {delivery_key} is in UNKNOWN state and cannot be "
                    "automatically retried; explicit manual reconciliation is required.",
                    delivery_record=self._row_to_delivery_record(row),
                )

            if existing_status is DeliveryStatus.SENDING:
                existing_token = str(row["active_claim_token"] or "")
                raw_owner_pid = row["owner_pid"]
                owner_pid_val = int(raw_owner_pid) if raw_owner_pid is not None else None
                with _ACTIVE_LEASE_LOCK:
                    same_proc_active = bool(
                        existing_token and existing_token in _ACTIVE_INFLIGHT_LEASES
                    )
                other_proc_active = (
                    owner_pid_val is not None
                    and owner_pid_val != os.getpid()
                    and _is_process_alive(owner_pid_val)
                )
                if same_proc_active or other_proc_active:
                    raise DeliveryAlreadyClaimedError(
                        f"Delivery {delivery_key} is already claimed by an active in-flight send "
                        f"(owner_pid={owner_pid_val}).",
                        delivery_record=self._row_to_delivery_record(row),
                    )
                interrupted_msg = (
                    "Interrupted delivery encountered in SENDING state; transitioned to UNKNOWN "
                    "to prevent blind duplicate sending."
                )
                updated = conn.execute(
                    """
                    UPDATE deliveries
                    SET status = ?,
                        error = ?,
                        retryable = 0,
                        active_claim_token = NULL,
                        owner_pid = NULL,
                        lease_updated_at = NULL,
                        updated_at = ?
                    WHERE delivery_key = ? AND status = ?
                    """,
                    (
                        DeliveryStatus.UNKNOWN.value,
                        interrupted_msg,
                        now_iso,
                        delivery_key,
                        DeliveryStatus.SENDING.value,
                    ),
                )
                if updated.rowcount != 1:
                    raise UncertainDeliveryError(
                        f"Failed to transition interrupted delivery {delivery_key} to UNKNOWN."
                    )
                conn.execute(
                    """
                    INSERT INTO delivery_attempts (
                        delivery_key,
                        attempt_number,
                        status,
                        gmail_message_id,
                        error,
                        retryable,
                        recorded_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        delivery_key,
                        int(row["attempt_count"]),
                        DeliveryStatus.UNKNOWN.value,
                        None,
                        interrupted_msg,
                        0,
                        now_iso,
                    ),
                )
                refreshed = conn.execute(
                    "SELECT * FROM deliveries WHERE delivery_key = ?",
                    (delivery_key,),
                ).fetchone()
                unknown_record = self._row_to_delivery_record(refreshed)
                raise UncertainDeliveryError(
                    interrupted_msg,
                    delivery_record=unknown_record,
                )

            # existing_status is FAILED (or PENDING if pre-populated externally)
            if existing_status is DeliveryStatus.FAILED and not bool(row["retryable"]):
                raise DeliveryNotRetryableError(
                    f"Delivery {delivery_key} failed and is not marked retryable: {row['error']}"
                )

            new_attempt = int(row["attempt_count"]) + 1
            new_token = secrets.token_hex(16)
            owner_pid = os.getpid()
            claimed = conn.execute(
                """
                UPDATE deliveries
                SET status = ?,
                    gmail_message_id = NULL,
                    error = NULL,
                    attempt_count = ?,
                    retryable = 0,
                    active_claim_token = ?,
                    owner_pid = ?,
                    lease_updated_at = ?,
                    updated_at = ?
                WHERE delivery_key = ? AND status = ?
                """,
                (
                    DeliveryStatus.SENDING.value,
                    new_attempt,
                    new_token,
                    owner_pid,
                    now_iso,
                    now_iso,
                    delivery_key,
                    existing_status.value,
                ),
            )
            if claimed.rowcount != 1:
                raise DeliveryAlreadyClaimedError(
                    f"Concurrent claim modified delivery {delivery_key} before claim succeeded."
                )
            conn.execute(
                """
                INSERT INTO delivery_attempts (
                    delivery_key,
                    attempt_number,
                    status,
                    gmail_message_id,
                    error,
                    retryable,
                    recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_key,
                    new_attempt,
                    DeliveryStatus.SENDING.value,
                    None,
                    None,
                    0,
                    now_iso,
                ),
            )
            return DeliveryClaim(
                delivery_key=delivery_key,
                claim_token=new_token,
                record=DeliveryRecord(
                    delivery_key=delivery_key,
                    status=DeliveryStatus.SENDING,
                    attempt_count=new_attempt,
                ),
                already_sent=False,
            )

    def record_sent(
        self,
        *,
        delivery_key: str,
        claim_token: str,
        gmail_message_id: str,
    ) -> DeliveryRecord:
        """Transition an active SENDING claim to SENT with confirmed Gmail message ID."""
        cleaned_msg_id = gmail_message_id.strip()
        if not cleaned_msg_id:
            raise ValueError("gmail_message_id must not be empty when confirming SENT.")
        now_iso = self._current_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE deliveries
                SET status = ?,
                    gmail_message_id = ?,
                    error = NULL,
                    retryable = 0,
                    active_claim_token = NULL,
                    owner_pid = NULL,
                    lease_updated_at = NULL,
                    updated_at = ?
                WHERE delivery_key = ?
                  AND status = ?
                  AND active_claim_token = ?
                """,
                (
                    DeliveryStatus.SENT.value,
                    cleaned_msg_id,
                    now_iso,
                    delivery_key,
                    DeliveryStatus.SENDING.value,
                    claim_token,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Cannot mark {delivery_key} as SENT: claim token is missing or stale."
                )
            row = conn.execute(
                "SELECT * FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()
            assert row is not None
            conn.execute(
                """
                INSERT INTO delivery_attempts (
                    delivery_key,
                    attempt_number,
                    status,
                    gmail_message_id,
                    error,
                    retryable,
                    recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_key,
                    int(row["attempt_count"]),
                    DeliveryStatus.SENT.value,
                    cleaned_msg_id,
                    None,
                    0,
                    now_iso,
                ),
            )
            return self._row_to_delivery_record(row)

    def record_failed(
        self,
        *,
        delivery_key: str,
        claim_token: str,
        error: str,
        retryable: bool = False,
    ) -> DeliveryRecord:
        """Transition an active SENDING claim to FAILED with sanitized error text."""
        safe_error = _sanitize_error_message(error)
        now_iso = self._current_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE deliveries
                SET status = ?,
                    gmail_message_id = NULL,
                    error = ?,
                    retryable = ?,
                    active_claim_token = NULL,
                    owner_pid = NULL,
                    lease_updated_at = NULL,
                    updated_at = ?
                WHERE delivery_key = ?
                  AND status = ?
                  AND active_claim_token = ?
                """,
                (
                    DeliveryStatus.FAILED.value,
                    safe_error,
                    1 if retryable else 0,
                    now_iso,
                    delivery_key,
                    DeliveryStatus.SENDING.value,
                    claim_token,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Cannot mark {delivery_key} as FAILED: claim token is missing or stale."
                )
            row = conn.execute(
                "SELECT * FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()
            assert row is not None
            conn.execute(
                """
                INSERT INTO delivery_attempts (
                    delivery_key,
                    attempt_number,
                    status,
                    gmail_message_id,
                    error,
                    retryable,
                    recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_key,
                    int(row["attempt_count"]),
                    DeliveryStatus.FAILED.value,
                    None,
                    safe_error,
                    1 if retryable else 0,
                    now_iso,
                ),
            )
            return self._row_to_delivery_record(row)

    def record_unknown(
        self,
        *,
        delivery_key: str,
        claim_token: str,
        error: str,
    ) -> DeliveryRecord:
        """Transition an active SENDING claim to UNKNOWN when outcome cannot be established."""
        safe_error = _sanitize_error_message(error)
        now_iso = self._current_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE deliveries
                SET status = ?,
                    gmail_message_id = NULL,
                    error = ?,
                    retryable = 0,
                    active_claim_token = NULL,
                    owner_pid = NULL,
                    lease_updated_at = NULL,
                    updated_at = ?
                WHERE delivery_key = ?
                  AND status = ?
                  AND active_claim_token = ?
                """,
                (
                    DeliveryStatus.UNKNOWN.value,
                    safe_error,
                    now_iso,
                    delivery_key,
                    DeliveryStatus.SENDING.value,
                    claim_token,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Cannot mark {delivery_key} as UNKNOWN: claim token is missing or stale."
                )
            row = conn.execute(
                "SELECT * FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()
            assert row is not None
            conn.execute(
                """
                INSERT INTO delivery_attempts (
                    delivery_key,
                    attempt_number,
                    status,
                    gmail_message_id,
                    error,
                    retryable,
                    recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_key,
                    int(row["attempt_count"]),
                    DeliveryStatus.UNKNOWN.value,
                    None,
                    safe_error,
                    0,
                    now_iso,
                ),
            )
            return self._row_to_delivery_record(row)

    def is_retryable(self, delivery_key: str) -> bool:
        """Report whether a persisted FAILED delivery explicitly permits retry."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status, retryable FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()
        if row is None:
            return False
        return DeliveryStatus(str(row["status"])) is DeliveryStatus.FAILED and bool(
            row["retryable"]
        )

    def reconcile_unknown(
        self,
        delivery_key: str,
        *,
        action: ReconciliationAction,
        operator_id: str,
        reason: str,
        gmail_message_id: str | None = None,
    ) -> ManualReconciliationRecord:
        """Explicitly reconcile an UNKNOWN delivery after out-of-band mailbox inspection.

        Never called automatically; records full operator audit metadata while
        preserving original attempt history.
        """
        cleaned_operator = operator_id.strip()
        cleaned_reason = _sanitize_error_message(reason)
        if not cleaned_operator:
            raise ValueError("operator_id must not be empty for manual reconciliation.")
        if not reason.strip():
            raise ValueError("reason must not be empty for manual reconciliation.")

        cleaned_msg_id = gmail_message_id.strip() if gmail_message_id else None
        if action is ReconciliationAction.CONFIRM_SENT and not cleaned_msg_id:
            raise ValueError(
                "CONFIRM_SENT reconciliation requires an explicit confirmed gmail_message_id."
            )
        if action is not ReconciliationAction.CONFIRM_SENT and cleaned_msg_id is not None:
            raise ValueError(
                "gmail_message_id may only be supplied for CONFIRM_SENT reconciliation."
            )

        now_iso = self._current_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM deliveries WHERE delivery_key = ?",
                (delivery_key,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown delivery_key {delivery_key!r}.")

            previous_status = DeliveryStatus(str(row["status"]))
            if previous_status is not DeliveryStatus.UNKNOWN:
                raise ValueError(
                    f"Manual reconciliation only applies to UNKNOWN deliveries "
                    f"(found {previous_status.value!r})."
                )

            attempt_count = int(row["attempt_count"])
            if action is ReconciliationAction.CONFIRM_SENT:
                assert cleaned_msg_id is not None
                new_status = DeliveryStatus.SENT
                new_error: str | None = None
                new_retryable = 0
                out_msg_id: str | None = cleaned_msg_id
            elif action is ReconciliationAction.AUTHORIZE_RETRY:
                new_status = DeliveryStatus.FAILED
                new_error = (
                    f"Manual retry authorized by {cleaned_operator} after check: {cleaned_reason}"
                )
                new_retryable = 1
                out_msg_id = None
            else:
                new_status = DeliveryStatus.UNKNOWN
                new_error = f"{row['error']} (Operator {cleaned_operator}: {cleaned_reason})"
                new_retryable = 0
                out_msg_id = None

            rec_updated = conn.execute(
                """
                UPDATE deliveries
                SET status = ?,
                    gmail_message_id = ?,
                    error = ?,
                    retryable = ?,
                    active_claim_token = NULL,
                    owner_pid = NULL,
                    lease_updated_at = NULL,
                    updated_at = ?
                WHERE delivery_key = ? AND status = ?
                """,
                (
                    new_status.value,
                    out_msg_id,
                    new_error,
                    new_retryable,
                    now_iso,
                    delivery_key,
                    DeliveryStatus.UNKNOWN.value,
                ),
            )
            if rec_updated.rowcount != 1:
                raise ValueError(
                    f"Concurrent reconciliation modified delivery {delivery_key} "
                    "before update completed."
                )
            conn.execute(
                """
                INSERT INTO delivery_attempts (
                    delivery_key,
                    attempt_number,
                    status,
                    gmail_message_id,
                    error,
                    retryable,
                    recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_key,
                    attempt_count,
                    new_status.value,
                    out_msg_id,
                    new_error,
                    new_retryable,
                    now_iso,
                ),
            )
            rec_cursor = conn.execute(
                """
                INSERT INTO delivery_reconciliations (
                    delivery_key,
                    previous_status,
                    new_status,
                    action,
                    operator_id,
                    reason,
                    gmail_message_id,
                    timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery_key,
                    previous_status.value,
                    new_status.value,
                    action.value,
                    cleaned_operator,
                    cleaned_reason,
                    out_msg_id,
                    now_iso,
                ),
            )
            rec_id = int(rec_cursor.lastrowid) if rec_cursor.lastrowid is not None else None
            record = ManualReconciliationRecord(
                reconciliation_id=rec_id,
                delivery_key=delivery_key,
                previous_status=previous_status,
                new_status=new_status,
                action=action,
                operator_id=cleaned_operator,
                reason=cleaned_reason,
                gmail_message_id=out_msg_id,
                timestamp=datetime.fromisoformat(now_iso),
            )
        active_tracer = get_active_tracer() or self.tracer
        if active_tracer is not None:
            active_tracer.record_event(
                TelemetryEventKind.DELIVERY_EVENT,
                component="DeliveryLedger",
                status="ok",
                parent_span_id=get_active_span_id(),
                attributes={
                    "stage": "manual_reconciliation",
                    "delivery_key": delivery_key,
                    "previous_status": previous_status.value,
                    "new_status": new_status.value,
                    "action": action.value,
                    "has_gmail_message_id": out_msg_id is not None,
                },
            )
        return record
