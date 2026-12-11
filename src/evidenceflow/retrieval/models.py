"""M2 local retrieval contracts reusing canonical M1 SourceRecord schemas."""

from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import Field, StrictBool, model_validator

from evidenceflow.schemas import (
    SourceRecord,
    SourceType,
    StrictSchema,
    StudyDesign,
    StudyPopulation,
)
from evidenceflow.schemas.models import NonEmptyStr, NonNegativeInt, YearInt


class RetrievalMethod(str, Enum):
    """Method used to retrieve or score an evidence record."""

    EXHAUSTIVE_SCAN = "exhaustive_scan"
    EXACT_ID = "exact_id"
    LEXICAL_FTS5 = "lexical_fts5"
    SEMANTIC_COSINE = "semantic_cosine"
    HYBRID_RRF = "hybrid_rrf"


class RetrievalMode(str, Enum):
    """Explicit local retrieval operating modes."""

    EXHAUSTIVE_SCREENING = "exhaustive_screening"
    EXACT_ID_LOOKUP = "exact_id_lookup"
    TOPIC_SEARCH = "topic_search"


class MetadataFilter(StrictSchema):
    """Deterministic metadata filter criteria independent of semantic similarity."""

    min_publication_year: YearInt | None = None
    max_publication_year: YearInt | None = None
    study_design: StudyDesign | None = None
    human_or_animal: StudyPopulation | None = None
    min_sample_size: NonNegativeInt | None = None
    max_sample_size: NonNegativeInt | None = None
    source_type: SourceType | None = None
    include_missing: StrictBool = False

    @model_validator(mode="after")
    def validate_filter_ranges(self) -> "MetadataFilter":
        """Ensure lower bounds do not exceed upper bounds."""
        if (
            self.min_publication_year is not None
            and self.max_publication_year is not None
            and self.min_publication_year > self.max_publication_year
        ):
            raise ValueError("min_publication_year must be <= max_publication_year.")
        if (
            self.min_sample_size is not None
            and self.max_sample_size is not None
            and self.min_sample_size > self.max_sample_size
        ):
            raise ValueError("min_sample_size must be <= max_sample_size.")
        return self


class IngestionReport(StrictSchema):
    """Accounting report produced by deterministic dataset ingestion."""

    dataset_path: NonEmptyStr
    total_loaded: NonNegativeInt
    accepted_count: NonNegativeInt
    rejected_count: NonNegativeInt
    rejected_records: list[dict[str, Any]] = Field(default_factory=list)
    records: list[SourceRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_counts(self) -> "IngestionReport":
        """Verify accepted + rejected equals total_loaded and matches list lengths."""
        if self.accepted_count != len(self.records):
            raise ValueError("accepted_count must equal len(records).")
        if self.rejected_count != len(self.rejected_records):
            raise ValueError("rejected_count must equal len(rejected_records).")
        if self.accepted_count + self.rejected_count != self.total_loaded:
            raise ValueError("accepted_count + rejected_count must equal total_loaded.")
        return self


class SemanticStatus(StrictSchema):
    """Explicit availability status of the local semantic embedding model."""

    available: StrictBool
    model_name: NonEmptyStr
    reason: str | None = None

    @model_validator(mode="after")
    def validate_reason_when_unavailable(self) -> "SemanticStatus":
        """Require an explicit reason whenever semantic retrieval is unavailable."""
        if not self.available and not self.reason:
            raise ValueError("Unavailable SemanticStatus must include an explicit reason.")
        return self


class RetrievedHit(StrictSchema):
    """Retrieved study record with preserved provenance and method-specific scores."""

    record: SourceRecord
    evidence_reference: NonEmptyStr
    evidence_text: NonEmptyStr
    retrieval_method: RetrievalMethod
    retrieval_score: float | None = None
    lexical_score: float | None = None
    semantic_score: float | None = None
    rank: Annotated[int, Field(strict=True, ge=1)] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LocalRetrievalResponse(StrictSchema):
    """Structured local retrieval output separating exhaustive screening from ranked search."""

    mode: RetrievalMode
    query: str | None = None
    hits: list[RetrievedHit] = Field(default_factory=list)
    total_corpus_records: NonNegativeInt
    inspected_records: NonNegativeInt
    coverage_label: NonEmptyStr
    is_exhaustive: StrictBool
    is_complete_coverage: StrictBool
    result_limit: Annotated[int, Field(strict=True, ge=1)] | None = None
    fts5_active: StrictBool
    semantic_status: SemanticStatus | None = None
    applied_filter: MetadataFilter | None = None
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_mode_invariants(self) -> "LocalRetrievalResponse":
        """Enforce consistency across mode, corpus/inspected counts, and coverage claims."""
        if self.inspected_records > self.total_corpus_records:
            raise ValueError("inspected_records cannot exceed total_corpus_records.")
        if len(self.hits) > self.inspected_records:
            raise ValueError("Returned hits count cannot exceed inspected_records.")

        if self.mode is RetrievalMode.EXHAUSTIVE_SCREENING:
            if not self.is_exhaustive:
                raise ValueError("EXHAUSTIVE_SCREENING must have is_exhaustive=True.")
            if self.result_limit is not None:
                raise ValueError("EXHAUSTIVE_SCREENING must not set a top-k result_limit.")
            if self.applied_filter is None and len(self.hits) != self.inspected_records:
                raise ValueError(
                    "Unfiltered EXHAUSTIVE_SCREENING must return one hit per inspected record."
                )
            expected_complete = (
                self.total_corpus_records > 0
                and self.inspected_records == self.total_corpus_records
            )
            if self.is_complete_coverage is not expected_complete:
                raise ValueError(
                    "EXHAUSTIVE_SCREENING is_complete_coverage must match "
                    "(total_corpus_records > 0 and inspected_records == total_corpus_records)."
                )
        elif self.mode is RetrievalMode.TOPIC_SEARCH:
            if self.is_exhaustive:
                raise ValueError("TOPIC_SEARCH cannot claim is_exhaustive=True.")
            if self.is_complete_coverage:
                raise ValueError("TOPIC_SEARCH cannot claim is_complete_coverage=True.")
            if self.result_limit is None:
                raise ValueError("TOPIC_SEARCH must declare an explicit result_limit.")
            if len(self.hits) > self.result_limit:
                raise ValueError("TOPIC_SEARCH returned hits exceed result_limit.")
        elif self.mode is RetrievalMode.EXACT_ID_LOOKUP:
            if self.is_exhaustive:
                raise ValueError("EXACT_ID_LOOKUP cannot claim is_exhaustive=True.")
            if self.is_complete_coverage:
                raise ValueError("EXACT_ID_LOOKUP cannot claim is_complete_coverage=True.")
            if self.inspected_records not in (0, 1):
                raise ValueError("EXACT_ID_LOOKUP inspected_records must be 0 or 1.")
            if self.inspected_records == 0 and self.hits:
                raise ValueError("EXACT_ID_LOOKUP with 0 inspected records must not return a hit.")
            if self.inspected_records == 1 and len(self.hits) != 1:
                raise ValueError(
                    "EXACT_ID_LOOKUP with 1 inspected record must return exactly 1 hit."
                )
        return self


class PubMedSearchQuery(StrictSchema):
    """Validated query parameters for live PubMed E-utilities retrieval."""

    query: NonEmptyStr
    max_results: Annotated[int, Field(strict=True, ge=1, le=200)] = 20
    page_size: Annotated[int, Field(strict=True, ge=1, le=100)] = 20
    recent_days: Annotated[int, Field(strict=True, ge=1, le=36500)] | None = None
    min_year: YearInt | None = None
    max_year: YearInt | None = None
    sort: Literal["relevance", "pub_date"] = "relevance"

    @model_validator(mode="after")
    def validate_date_filters(self) -> "PubMedSearchQuery":
        """Reject inverted year bounds and conflicting relative/absolute date filters."""
        if (
            self.min_year is not None
            and self.max_year is not None
            and self.min_year > self.max_year
        ):
            raise ValueError("min_year must be <= max_year.")
        if self.recent_days is not None and (
            self.min_year is not None or self.max_year is not None
        ):
            raise ValueError("recent_days cannot be combined with min_year or max_year.")
        return self


class PubMedRetrievalReport(StrictSchema):
    """Auditable retrieval report for a live PubMed ESearch + EFetch execution."""

    query: NonEmptyStr
    effective_query: NonEmptyStr
    search_date_utc: NonEmptyStr
    recent_definition: str | None = None
    total_matching_count: NonNegativeInt
    fetched_pmid_count: NonNegativeInt
    deduplicated_pmid_count: NonNegativeInt
    duplicate_pmids_removed: list[NonEmptyStr] = Field(default_factory=list)
    parsed_record_count: NonNegativeInt
    skipped_article_count: NonNegativeInt = 0
    skipped_reasons: list[NonEmptyStr] = Field(default_factory=list)
    batch_errors: list[NonEmptyStr] = Field(default_factory=list)
    records: list[SourceRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_report_consistency(self) -> "PubMedRetrievalReport":
        """Verify counts and enforce live PubMed provenance invariants on every record."""
        if self.parsed_record_count != len(self.records):
            raise ValueError("parsed_record_count must equal len(records).")
        if self.skipped_article_count != len(self.skipped_reasons):
            raise ValueError("skipped_article_count must equal len(skipped_reasons).")
        if (
            self.deduplicated_pmid_count + len(self.duplicate_pmids_removed)
            != self.fetched_pmid_count
        ):
            raise ValueError(
                "deduplicated_pmid_count + len(duplicate_pmids_removed) "
                "must equal fetched_pmid_count."
            )
        for record in self.records:
            if record.source_type is not SourceType.PUBMED:
                raise ValueError(
                    f"PubMedRetrievalReport record {record.source_id!r} "
                    "must have source_type=PUBMED."
                )
            if record.metadata.get("is_synthetic") is not False:
                raise ValueError(
                    f"PubMedRetrievalReport record {record.source_id!r} "
                    "must have metadata['is_synthetic'] == False."
                )
        return self
