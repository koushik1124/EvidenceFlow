"""Core orchestration contracts, deterministic eligibility, citations, and LLM clients."""

from evidenceflow.core.citations import (
    SUPPORTED_REFERENCE_FIELDS,
    EvidenceRegistryProtocol,
    parse_evidence_reference,
    validate_claim_citations,
)
from evidenceflow.core.eligibility import (
    MANDATORY_MIN_PUBLICATION_YEAR,
    MANDATORY_MIN_SAMPLE_SIZE,
    REQUIRED_ELIGIBILITY_RULES,
    DeterministicEligibilityEvaluator,
    InterventionRoleAssessment,
    classify_intervention_role,
    compute_missing_fact_fields,
    evaluate_eligibility,
    extract_study_facts_deterministic,
    resolve_eligibility_decision,
)
from evidenceflow.core.evidence_registry import EvidenceRegistry, EvidenceTableRow
from evidenceflow.core.llm import (
    DEFAULT_GROQ_ENDPOINT,
    DEFAULT_GROQ_MODEL,
    GroqClient,
    LLMCompleter,
    LLMError,
    LLMProvider,
    LLMRequestError,
    LLMResponseError,
    LLMTransientError,
)
from evidenceflow.core.retrieval import validate_retrieval_coverage

__all__ = [
    "DEFAULT_GROQ_ENDPOINT",
    "DEFAULT_GROQ_MODEL",
    "DeterministicEligibilityEvaluator",
    "EvidenceRegistry",
    "EvidenceRegistryProtocol",
    "EvidenceTableRow",
    "GroqClient",
    "InterventionRoleAssessment",
    "LLMCompleter",
    "LLMError",
    "LLMProvider",
    "LLMRequestError",
    "LLMResponseError",
    "LLMTransientError",
    "MANDATORY_MIN_PUBLICATION_YEAR",
    "MANDATORY_MIN_SAMPLE_SIZE",
    "REQUIRED_ELIGIBILITY_RULES",
    "SUPPORTED_REFERENCE_FIELDS",
    "classify_intervention_role",
    "compute_missing_fact_fields",
    "evaluate_eligibility",
    "extract_study_facts_deterministic",
    "parse_evidence_reference",
    "resolve_eligibility_decision",
    "validate_claim_citations",
    "validate_retrieval_coverage",
]
