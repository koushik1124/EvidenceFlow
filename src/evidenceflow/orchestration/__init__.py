"""Explicit state-machine orchestration and synthesis report contracts."""

from evidenceflow.core.evidence_registry import EvidenceRegistry
from evidenceflow.orchestration.models import (
    EvidenceTableRow,
    ResearchReport,
    StateTransition,
)
from evidenceflow.orchestration.workflow import (
    ALLOWED_STATE_TRANSITIONS,
    InvalidStateTransitionError,
    ResearchOrchestrator,
    WorkflowStateMachine,
    validate_state_transition,
)

__all__ = [
    "ALLOWED_STATE_TRANSITIONS",
    "EvidenceRegistry",
    "EvidenceTableRow",
    "InvalidStateTransitionError",
    "ResearchOrchestrator",
    "ResearchReport",
    "StateTransition",
    "WorkflowStateMachine",
    "validate_state_transition",
]
