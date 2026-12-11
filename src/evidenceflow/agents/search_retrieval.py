"""SearchRetrievalAgent coordinating synthetic exhaustive scan and live PubMed retrieval."""

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from evidenceflow.observability.budget import BudgetCategory, BudgetExceededError, BudgetTracker
from evidenceflow.observability.context import (
    get_active_budget,
    get_active_span_id,
    get_active_tracer,
    record_runtime_warning,
    span_context,
)
from evidenceflow.observability.models import TelemetryEventKind
from evidenceflow.observability.sanitizer import format_sanitized_error
from evidenceflow.observability.tracer import RunTracer
from evidenceflow.retrieval import (
    HybridRetriever,
    PubMedClient,
    PubMedError,
    PubMedSearchQuery,
    build_pubmed_query,
    load_synthetic_dataset,
)
from evidenceflow.schemas import (
    ResearchRequest,
    RetrievalCompleteness,
    RetrievalResult,
    SourceRecord,
    SourceRetrievalStatus,
    SourceType,
)
from evidenceflow.storage import SQLiteEvidenceStore

DEFAULT_SYNTHETIC_DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


@runtime_checkable
class SearchRetrievalAgentProtocol(Protocol):
    """Protocol interface for SearchRetrievalAgent."""

    def retrieve(self, request: ResearchRequest) -> RetrievalResult:
        """Return untrusted source records and explicit per-source retrieval status."""
        ...


class SearchRetrievalAgent:
    """Retrieves candidate records from configured synthetic and live PubMed sources."""

    def __init__(
        self,
        *,
        synthetic_dataset_path: Path | str = DEFAULT_SYNTHETIC_DATASET_PATH,
        hybrid_retriever: HybridRetriever | None = None,
        pubmed_client: PubMedClient | None = None,
        pubmed_max_results: int = 20,
        pubmed_page_size: int = 20,
        pubmed_recent_days: int | None = None,
        pubmed_randomized_only: bool = False,
        pubmed_focus_intervention: bool = True,
        pubmed_exclude_reviews: bool = True,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        tracer: RunTracer | None = None,
        budget: BudgetTracker | None = None,
    ) -> None:
        self.synthetic_dataset_path = Path(synthetic_dataset_path)
        self.hybrid_retriever = hybrid_retriever
        self.pubmed_client = pubmed_client
        self.pubmed_max_results = pubmed_max_results
        self.pubmed_page_size = pubmed_page_size
        self.pubmed_recent_days = pubmed_recent_days
        self.pubmed_randomized_only = pubmed_randomized_only
        self.pubmed_focus_intervention = pubmed_focus_intervention
        self.pubmed_exclude_reviews = pubmed_exclude_reviews
        self.now_fn = now_fn
        self.tracer = tracer
        self.budget = budget

    def _effective_tracer(self) -> RunTracer | None:
        return get_active_tracer() or self.tracer

    def _effective_budget(self) -> BudgetTracker | None:
        return get_active_budget() or self.budget

    def _retrieve_synthetic(self) -> tuple[list[SourceRecord], dict[str, Any]]:
        if self.hybrid_retriever is not None:
            response = self.hybrid_retriever.screen_exhaustive()
            records = [hit.record for hit in response.hits]
            return records, {
                "coverage_label": response.coverage_label,
                "is_exhaustive": response.is_exhaustive,
                "is_complete_coverage": response.is_complete_coverage,
                "record_count": len(records),
            }

        report = load_synthetic_dataset(self.synthetic_dataset_path)
        with SQLiteEvidenceStore(":memory:") as store:
            store.upsert_records(report.records)
            retriever = HybridRetriever(store)
            response = retriever.screen_exhaustive(expected_total_records=report.total_loaded)
        records = [hit.record for hit in response.hits]
        return records, {
            "dataset_path": report.dataset_path,
            "coverage_label": response.coverage_label,
            "is_exhaustive": response.is_exhaustive,
            "is_complete_coverage": response.is_complete_coverage,
            "total_loaded": report.total_loaded,
            "accepted_count": report.accepted_count,
            "rejected_count": report.rejected_count,
            "record_count": len(records),
        }

    def _retrieve_pubmed(
        self, request: ResearchRequest
    ) -> tuple[list[SourceRecord], dict[str, Any]]:
        client = self.pubmed_client or PubMedClient(
            budget=self._effective_budget(),
            tracer=self._effective_tracer(),
        )
        query_str = build_pubmed_query(
            population=request.population,
            intervention=request.intervention,
            outcomes=request.outcomes,
            randomized_only=self.pubmed_randomized_only,
            focus_intervention=self.pubmed_focus_intervention,
            exclude_reviews=self.pubmed_exclude_reviews,
        )
        date_range = request.publication_date_range
        if date_range is not None:
            search_query = PubMedSearchQuery(
                query=query_str,
                max_results=self.pubmed_max_results,
                page_size=self.pubmed_page_size,
                min_year=date_range.start_year,
                max_year=date_range.end_year,
            )
        else:
            search_query = PubMedSearchQuery(
                query=query_str,
                max_results=self.pubmed_max_results,
                page_size=self.pubmed_page_size,
                recent_days=self.pubmed_recent_days,
            )

        report = client.search(search_query)
        return report.records, {
            "query": report.query,
            "effective_query": report.effective_query,
            "search_date_utc": report.search_date_utc,
            "recent_definition": report.recent_definition,
            "total_matching_count": report.total_matching_count,
            "fetched_pmid_count": report.fetched_pmid_count,
            "deduplicated_pmid_count": report.deduplicated_pmid_count,
            "duplicate_pmids_removed": list(report.duplicate_pmids_removed),
            "parsed_record_count": report.parsed_record_count,
            "skipped_article_count": report.skipped_article_count,
            "skipped_reasons": list(report.skipped_reasons),
            "batch_errors": list(report.batch_errors),
        }

    def retrieve(self, request: ResearchRequest) -> RetrievalResult:
        """Query all requested sources and return explicit per-source status and provenance."""
        active_tracer = self._effective_tracer()
        active_budget = self._effective_budget()
        if active_budget is not None:
            active_budget.check_deadline()

        if active_tracer is not None:
            with (
                active_tracer.span(
                    "SearchRetrievalAgent",
                    parent_span_id=get_active_span_id(),
                    attributes={
                        "requested_sources": [s.value for s in request.requested_sources],
                    },
                ) as span_id,
                span_context(span_id),
            ):
                return self._execute_retrieve(request, active_tracer=active_tracer)
        return self._execute_retrieve(request, active_tracer=None)

    def _execute_retrieve(
        self,
        request: ResearchRequest,
        *,
        active_tracer: RunTracer | None,
    ) -> RetrievalResult:
        now_dt = self.now_fn()
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        search_date_utc = now_dt.astimezone(timezone.utc).isoformat()

        records: list[SourceRecord] = []
        source_statuses: dict[SourceType, SourceRetrievalStatus] = {}
        source_errors: dict[SourceType, str] = {}
        sources_info: dict[str, Any] = {}
        recent_definition: str | None = (
            f"pdat:reldate={self.pubmed_recent_days}_days"
            if request.publication_date_range is None and self.pubmed_recent_days is not None
            else None
        )

        for source in request.requested_sources:
            if source is SourceType.SYNTHETIC:
                try:
                    syn_records, syn_info = self._retrieve_synthetic()
                    records.extend(syn_records)
                    source_statuses[SourceType.SYNTHETIC] = SourceRetrievalStatus.SUCCEEDED
                    sources_info[SourceType.SYNTHETIC.value] = syn_info
                    if active_tracer is not None:
                        active_tracer.record_event(
                            TelemetryEventKind.TOOL_INVOKED,
                            component="SyntheticRetriever",
                            status="succeeded",
                            parent_span_id=get_active_span_id(),
                            attributes={
                                "source_type": SourceType.SYNTHETIC.value,
                                "record_count": len(syn_records),
                                "coverage_label": syn_info.get("coverage_label"),
                                "is_exhaustive": syn_info.get("is_exhaustive"),
                                "zero_results": len(syn_records) == 0,
                            },
                        )
                except (FileNotFoundError, OSError, ValueError) as exc:
                    err_type, err_msg = format_sanitized_error(exc)
                    source_statuses[SourceType.SYNTHETIC] = SourceRetrievalStatus.FAILED
                    source_errors[SourceType.SYNTHETIC] = err_msg
                    if active_tracer is not None:
                        active_tracer.record_event(
                            TelemetryEventKind.TOOL_INVOKED,
                            component="SyntheticRetriever",
                            status="failed",
                            parent_span_id=get_active_span_id(),
                            error_type=err_type,
                            sanitized_error=err_msg,
                            attributes={"source_type": SourceType.SYNTHETIC.value},
                        )
            elif source is SourceType.PUBMED:
                try:
                    pm_records, pm_info = self._retrieve_pubmed(request)
                    records.extend(pm_records)
                    source_statuses[SourceType.PUBMED] = SourceRetrievalStatus.SUCCEEDED
                    sources_info[SourceType.PUBMED.value] = pm_info
                    if pm_info.get("recent_definition") is not None:
                        recent_definition = str(pm_info["recent_definition"])
                    skipped_reasons = pm_info.get("skipped_reasons") or []
                    batch_errors = pm_info.get("batch_errors") or []
                    if skipped_reasons:
                        record_runtime_warning(
                            f"PubMed skipped {len(skipped_reasons)} article(s): "
                            + "; ".join(str(r) for r in skipped_reasons)
                        )
                    if batch_errors:
                        record_runtime_warning(
                            "PubMed returned partial results due to batch error(s): "
                            + "; ".join(str(e) for e in batch_errors)
                        )
                    if active_tracer is not None:
                        active_tracer.record_event(
                            TelemetryEventKind.TOOL_INVOKED,
                            component="PubMedRetriever",
                            status="degraded" if batch_errors else "succeeded",
                            parent_span_id=get_active_span_id(),
                            attributes={
                                "source_type": SourceType.PUBMED.value,
                                "result_count": len(pm_records),
                                "total_matching_count": pm_info.get("total_matching_count", 0),
                                "duplicate_count": len(
                                    pm_info.get("duplicate_pmids_removed") or []
                                ),
                                "skipped_article_count": pm_info.get("skipped_article_count", 0),
                                "skipped_reasons": skipped_reasons,
                                "batch_errors": batch_errors,
                                "zero_results": len(pm_records) == 0,
                            },
                        )
                except BudgetExceededError as exc:
                    if exc.category is BudgetCategory.RUN_WALL_CLOCK:
                        raise
                    err_type, err_msg = format_sanitized_error(exc)
                    source_statuses[SourceType.PUBMED] = SourceRetrievalStatus.FAILED
                    source_errors[SourceType.PUBMED] = err_msg
                    record_runtime_warning(f"PubMed retrieval halted by budget: {err_msg}")
                    if active_tracer is not None:
                        active_tracer.record_event(
                            TelemetryEventKind.TOOL_INVOKED,
                            component="PubMedRetriever",
                            status="failed",
                            parent_span_id=get_active_span_id(),
                            error_type=err_type,
                            sanitized_error=err_msg,
                            attributes={"source_type": SourceType.PUBMED.value},
                        )
                except (PubMedError, ValueError) as exc:
                    err_type, err_msg = format_sanitized_error(exc)
                    source_statuses[SourceType.PUBMED] = SourceRetrievalStatus.FAILED
                    source_errors[SourceType.PUBMED] = err_msg
                    if active_tracer is not None:
                        active_tracer.record_event(
                            TelemetryEventKind.TOOL_INVOKED,
                            component="PubMedRetriever",
                            status="failed",
                            parent_span_id=get_active_span_id(),
                            error_type=err_type,
                            sanitized_error=err_msg,
                            attributes={"source_type": SourceType.PUBMED.value},
                        )

        failed_count = sum(
            1 for status in source_statuses.values() if status is SourceRetrievalStatus.FAILED
        )
        if failed_count == 0:
            completeness = RetrievalCompleteness.COMPLETE
        elif failed_count == len(source_statuses):
            completeness = RetrievalCompleteness.FAILED
        else:
            completeness = RetrievalCompleteness.PARTIAL

        if active_tracer is not None:
            active_tracer.record_event(
                TelemetryEventKind.RESEARCH_METRICS,
                component="SearchRetrievalAgent",
                status="ok",
                parent_span_id=get_active_span_id(),
                attributes={
                    "records_retrieved": len(records),
                    "retrieval_completeness": completeness.value,
                    "source_statuses": {k.value: v.value for k, v in source_statuses.items()},
                },
            )

        return RetrievalResult(
            records=records,
            source_statuses=source_statuses,
            query_info={
                "search_date_utc": search_date_utc,
                "recent_definition": recent_definition,
                "sources": sources_info,
            },
            completeness=completeness,
            source_errors=source_errors,
        )
