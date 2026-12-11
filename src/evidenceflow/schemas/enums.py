"""Enumerated status and category values for EvidenceFlow contracts."""

from enum import Enum


class SourceType(str, Enum):
    """Supported literature source origins."""

    SYNTHETIC = "synthetic"
    PUBMED = "pubmed"


class StudyDesign(str, Enum):
    """Controlled study design classification values."""

    RANDOMIZED_TRIAL = "randomized_trial"
    NON_RANDOMIZED = "non_randomized"
    OBSERVATIONAL = "observational"
    ANIMAL_EXPERIMENT = "animal_experiment"
    OTHER = "other"
    UNKNOWN = "unknown"


class StudyPopulation(str, Enum):
    """Controlled study subject population classification values."""

    HUMAN = "human"
    ANIMAL = "animal"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class EligibilityRuleName(str, Enum):
    """Canonical deterministic eligibility rule identifiers."""

    HUMAN_POPULATION = "human_population"
    RANDOMIZED_TRIAL = "randomized_trial"
    PUBLICATION_YEAR = "publication_year"
    SAMPLE_SIZE = "sample_size"
    POPULATION_RELEVANCE = "population_relevance"
    INTERVENTION_RELEVANCE = "intervention_relevance"
    CARDIOVASCULAR_OUTCOME_RELEVANCE = "cardiovascular_outcome_relevance"


class EligibilityStatus(str, Enum):
    """Deterministic eligibility screening outcomes."""

    INCLUDE = "include"
    EXCLUDE = "exclude"
    NEEDS_REVIEW = "needs_review"


class RuleOutcome(str, Enum):
    """Evaluation outcome for an individual eligibility rule."""

    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class InterventionRole(str, Enum):
    """Deterministic role of the target intervention within a candidate study."""

    TARGET_INTERVENTION = "target_intervention"
    ACTIVE_COMPARATOR = "active_comparator"
    BACKGROUND_THERAPY = "background_therapy"
    UNCLEAR = "unclear"


class SourceRetrievalStatus(str, Enum):
    """Per-source execution status for a literature retrieval operation."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


class RetrievalCompleteness(str, Enum):
    """Overall completeness of a retrieval run across requested sources."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class ApprovalDecision(str, Enum):
    """Human-in-the-loop review decisions before delivery."""

    APPROVED = "approved"
    REJECTED = "rejected"
    CHANGES_REQUESTED = "changes_requested"


class DeliveryStatus(str, Enum):
    """Idempotent email delivery lifecycle states."""

    PENDING = "pending"
    SENDING = "sending"
    SENT = "sent"
    FAILED = "failed"
    UNKNOWN = "unknown"


class WorkflowStatus(str, Enum):
    """Explicit orchestrator state machine phases."""

    INITIALIZED = "initialized"
    RETRIEVING = "retrieving"
    SCREENING = "screening"
    SUMMARIZING = "summarizing"
    CRITIQUING = "critiquing"
    AWAITING_APPROVAL = "awaiting_approval"
    DELIVERING = "delivering"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"
