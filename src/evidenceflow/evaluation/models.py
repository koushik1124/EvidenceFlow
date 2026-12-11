"""Strict Pydantic evaluation contracts for EvidenceFlow M7.4."""

from enum import Enum
from typing import Any, Literal

from pydantic import AwareDatetime, Field, StrictBool, model_validator

from evidenceflow.schemas import (
    EligibilityStatus,
    StrictSchema,
    WorkflowStatus,
)
from evidenceflow.schemas.models import NonEmptyStr, NonNegativeInt


class EvaluationMetricOrigin(str, Enum):
    """Distinguishes ground-truth, heuristic, operational, and human-reviewed metrics."""

    GROUND_TRUTH = "ground_truth"
    HEURISTIC = "heuristic"
    OPERATIONAL = "operational"
    HUMAN_REVIEWED = "human_reviewed"


class RetrievalRankingMetrics(StrictSchema):
    """Ranked retrieval quality at cut-off K (zero-denominator safe)."""

    k: int = Field(strict=True, ge=1)
    retrieved_ids: list[NonEmptyStr] = Field(default_factory=list)
    expected_relevant_ids: list[NonEmptyStr] = Field(default_factory=list)
    hits_at_k: NonNegativeInt = 0
    precision_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    relevant_document_coverage: float | None = Field(default=None, ge=0.0, le=1.0)


class MetadataFilterMetrics(StrictSchema):
    """Deterministic metadata-filter accuracy against expected filtered source IDs."""

    expected_ids: list[NonEmptyStr] = Field(default_factory=list)
    matched_ids: list[NonEmptyStr] = Field(default_factory=list)
    true_positives: NonNegativeInt = 0
    false_positives: NonNegativeInt = 0
    false_negatives: NonNegativeInt = 0
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)


class ProvenanceSeparationResult(StrictSchema):
    """Verification that synthetic records and live PubMed records never mix."""

    synthetic_count: NonNegativeInt = 0
    pubmed_count: NonNegativeInt = 0
    synthetic_without_pmid: StrictBool = True
    synthetic_tagged_correctly: StrictBool = True
    pubmed_tagged_correctly: StrictBool = True
    no_mixed_ids: StrictBool = True
    passed: StrictBool = True
    violations: list[NonEmptyStr] = Field(default_factory=list)


class RetrievalEvaluationReport(StrictSchema):
    """Offline evaluation of topic search ranking, filtering, and provenance separation."""

    query: NonEmptyStr
    topic_ranking: list[RetrievalRankingMetrics] = Field(default_factory=list)
    exhaustive_relevant_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    semantic_status_note: NonEmptyStr
    metadata_filter: MetadataFilterMetrics
    provenance_separation: ProvenanceSeparationResult
    dataset_empty: StrictBool = False
    notes: list[NonEmptyStr] = Field(default_factory=list)


class ClassMetrics(StrictSchema):
    """Per-class precision, recall, and F1 with support count."""

    label: EligibilityStatus
    support: NonNegativeInt = 0
    predicted_count: NonNegativeInt = 0
    true_positives: NonNegativeInt = 0
    false_positives: NonNegativeInt = 0
    false_negatives: NonNegativeInt = 0
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)


class ScreeningRecordComparison(StrictSchema):
    """Per-record expected vs actual screening outcome and deterministic rule audit."""

    source_id: NonEmptyStr
    expected: EligibilityStatus
    actual: EligibilityStatus
    correct: StrictBool
    rule_compliant: StrictBool
    reasons: list[NonEmptyStr] = Field(default_factory=list)


class ScreeningBenchmarkReport(StrictSchema):
    """Classification metrics, confusion matrix, and deterministic rule-compliance report."""

    total_records: NonNegativeInt = 0
    correct_count: NonNegativeInt = 0
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    per_class: dict[EligibilityStatus, ClassMetrics] = Field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, NonNegativeInt]] = Field(default_factory=dict)
    needs_review_expected_count: NonNegativeInt = 0
    needs_review_preserved_count: NonNegativeInt = 0
    needs_review_preservation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    deterministic_rule_compliance_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    rule_violations: list[NonEmptyStr] = Field(default_factory=list)
    per_record: list[ScreeningRecordComparison] = Field(default_factory=list)


class GroundingProbeResult(StrictSchema):
    """Outcome of a single adversarial evidence-grounding validation check."""

    case_id: NonEmptyStr
    description: NonEmptyStr
    detected: StrictBool
    passed: StrictBool
    detected_issues: list[NonEmptyStr] = Field(default_factory=list)
    critic_passed: StrictBool | None = None
    workflow_status: WorkflowStatus | None = None
    notes: NonEmptyStr | None = None


class EvidenceGroundingReport(StrictSchema):
    """Aggregated results of deterministic adversarial evidence-grounding probes."""

    total_cases: NonNegativeInt = 0
    passed_cases: NonNegativeInt = 0
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    cases: list[GroundingProbeResult] = Field(default_factory=list)


class OperationalEvaluationReport(StrictSchema):
    """Measured telemetry and budget metrics without invented or estimated values."""

    runs_observed: NonNegativeInt = 0
    terminal_statuses: dict[str, NonNegativeInt] = Field(default_factory=dict)
    total_duration_ms: float | None = Field(default=None, ge=0.0)
    latency_available: StrictBool = False
    llm_logical_calls: NonNegativeInt = 0
    llm_outbound_attempts: NonNegativeInt = 0
    llm_retries: NonNegativeInt = 0
    llm_failures: NonNegativeInt = 0
    llm_usage_available: StrictBool = False
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None
    pubmed_outbound_attempts: NonNegativeInt = 0
    pubmed_retries: NonNegativeInt = 0
    pubmed_failures: NonNegativeInt = 0
    budget_configured: StrictBool = False
    budget_usage_available: StrictBool = False
    budget_llm_calls_used: NonNegativeInt | None = None
    budget_llm_calls_limit: NonNegativeInt | None = None
    budget_pubmed_requests_used: NonNegativeInt | None = None
    budget_pubmed_requests_limit: NonNegativeInt | None = None
    fallback_degradation_count: NonNegativeInt = 0
    partial_result_disclosure_count: NonNegativeInt = 0
    errors_and_warnings: list[NonEmptyStr] = Field(default_factory=list)
    unavailable_metrics: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_no_invented_tokens(self) -> "OperationalEvaluationReport":
        """Ensure missing token usage never populates non-None token counts."""
        tokens = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        if not self.llm_usage_available and any(tok is not None for tok in tokens):
            raise ValueError("Token counts must remain None when llm_usage_available is False.")
        if not self.latency_available and self.total_duration_ms is not None:
            raise ValueError("total_duration_ms must remain None when latency_available is False.")
        return self


class HumanReviewCriterion(StrictSchema):
    """Single criterion inside a human review rubric (unscored until a human reviews)."""

    criterion_id: NonEmptyStr
    title: NonEmptyStr
    description: NonEmptyStr
    scale_min: int = Field(default=1, strict=True, ge=1)
    scale_max: int = Field(default=5, strict=True, ge=2)
    scoring_anchors: dict[int, NonEmptyStr] = Field(min_length=1)
    score: int | None = Field(default=None, strict=True, ge=1, le=5)
    reviewer_notes: NonEmptyStr | None = None


class HumanReviewRubricTemplate(StrictSchema):
    """Structured human-assessment rubric; never populated by LLMs or auto-scorers."""

    rubric_version: NonEmptyStr
    metric_origin: Literal["human_reviewed"] = "human_reviewed"
    instructions: NonEmptyStr
    criteria: list[HumanReviewCriterion] = Field(min_length=1)


class EvaluationSuiteReport(StrictSchema):
    """Top-level deterministic benchmark output serialized to JSON and Markdown."""

    benchmark_version: NonEmptyStr
    generated_at_utc: AwareDatetime
    dataset_identity: dict[str, Any]
    metric_taxonomy: dict[EvaluationMetricOrigin, list[NonEmptyStr]]
    retrieval: RetrievalEvaluationReport
    screening: ScreeningBenchmarkReport
    grounding: EvidenceGroundingReport
    operational: OperationalEvaluationReport
    human_review_rubric: HumanReviewRubricTemplate
    end_to_end_summary: dict[str, Any]
    limitations: list[NonEmptyStr] = Field(default_factory=list)
