"""Hybrid retrieval and exhaustive screening over local EvidenceFlow storage."""

from collections.abc import Sequence

from evidenceflow.retrieval.filters import filter_records
from evidenceflow.retrieval.models import (
    LocalRetrievalResponse,
    MetadataFilter,
    RetrievalMethod,
    RetrievalMode,
    RetrievedHit,
)
from evidenceflow.retrieval.semantic import SemanticRetriever
from evidenceflow.schemas import SourceRecord
from evidenceflow.storage.sqlite_store import SQLiteEvidenceStore

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATE_DEPTH = 20


def _build_evidence_reference_and_text(record: SourceRecord) -> tuple[str, str]:
    if record.abstract is not None:
        return f"{record.source_id}:abstract", record.abstract
    return f"{record.source_id}:title", record.title


class HybridRetriever:
    """Coordinates exhaustive screening, exact ID lookup, and hybrid RRF topic search."""

    def __init__(
        self,
        store: SQLiteEvidenceStore,
        semantic_retriever: SemanticRetriever | None = None,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_depth: int = DEFAULT_CANDIDATE_DEPTH,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1.")
        if candidate_depth < 1:
            raise ValueError("candidate_depth must be >= 1.")
        self.store = store
        self.semantic = semantic_retriever or SemanticRetriever()
        self.rrf_k = rrf_k
        self.candidate_depth = candidate_depth

    def screen_exhaustive(
        self,
        metadata_filter: MetadataFilter | None = None,
        *,
        expected_total_records: int | None = None,
    ) -> LocalRetrievalResponse:
        """Inspect every ingested record without loading semantic models or top-k truncation."""
        if expected_total_records is not None and expected_total_records < 0:
            raise ValueError("expected_total_records must be >= 0.")

        all_records = self.store.list_all_records()
        stored_count = len(all_records)
        if expected_total_records is not None and expected_total_records < stored_count:
            raise ValueError(
                f"expected_total_records ({expected_total_records}) cannot be less than "
                f"stored record count ({stored_count})."
            )
        corpus_total = (
            expected_total_records if expected_total_records is not None else stored_count
        )
        matched = filter_records(all_records, metadata_filter)

        hits: list[RetrievedHit] = []
        for idx, record in enumerate(matched, start=1):
            ref, text = _build_evidence_reference_and_text(record)
            hits.append(
                RetrievedHit(
                    record=record,
                    evidence_reference=ref,
                    evidence_text=text,
                    retrieval_method=RetrievalMethod.EXHAUSTIVE_SCAN,
                    retrieval_score=None,
                    lexical_score=None,
                    semantic_score=None,
                    rank=idx,
                    metadata={
                        "mode": RetrievalMode.EXHAUSTIVE_SCREENING.value,
                        "filter_applied": metadata_filter is not None,
                        "inspected_records": stored_count,
                        "matched_records": len(matched),
                    },
                )
            )

        is_complete = corpus_total > 0 and stored_count == corpus_total
        errors: list[str] = []
        if expected_total_records is not None and stored_count < expected_total_records:
            errors.append(
                f"Incomplete coverage: {stored_count}/{expected_total_records} records available."
            )

        coverage_label = f"{stored_count}/{corpus_total} records inspected"
        if metadata_filter is not None:
            coverage_label = f"{coverage_label} ({len(hits)} matched filter)"

        return LocalRetrievalResponse(
            mode=RetrievalMode.EXHAUSTIVE_SCREENING,
            query=None,
            hits=hits,
            total_corpus_records=corpus_total,
            inspected_records=stored_count,
            coverage_label=coverage_label,
            is_exhaustive=True,
            is_complete_coverage=is_complete,
            result_limit=None,
            fts5_active=self.store.fts5_active,
            semantic_status=None,
            applied_filter=metadata_filter,
            errors=errors,
        )

    def lookup_by_id(self, source_id: str) -> LocalRetrievalResponse:
        """Perform exact lookup by stable source_id without loading semantic models."""
        total = self.store.count_records()
        cleaned = source_id.strip()
        if not cleaned:
            return LocalRetrievalResponse(
                mode=RetrievalMode.EXACT_ID_LOOKUP,
                query=source_id,
                hits=[],
                total_corpus_records=total,
                inspected_records=0,
                coverage_label="exact_id_lookup(invalid_empty_id)",
                is_exhaustive=False,
                is_complete_coverage=False,
                result_limit=None,
                fts5_active=self.store.fts5_active,
                semantic_status=None,
                errors=["source_id must not be empty."],
            )

        record = self.store.get_record(cleaned)
        hits: list[RetrievedHit] = []
        if record is not None:
            ref, text = _build_evidence_reference_and_text(record)
            hits.append(
                RetrievedHit(
                    record=record,
                    evidence_reference=ref,
                    evidence_text=text,
                    retrieval_method=RetrievalMethod.EXACT_ID,
                    retrieval_score=None,
                    lexical_score=None,
                    semantic_score=None,
                    rank=1,
                    metadata={"lookup_id": cleaned},
                )
            )

        return LocalRetrievalResponse(
            mode=RetrievalMode.EXACT_ID_LOOKUP,
            query=cleaned,
            hits=hits,
            total_corpus_records=total,
            inspected_records=1 if record is not None else 0,
            coverage_label=f"exact_id_lookup(id={cleaned}, found={len(hits)})",
            is_exhaustive=False,
            is_complete_coverage=False,
            result_limit=None,
            fts5_active=self.store.fts5_active,
            semantic_status=None,
        )

    def search_topics(
        self,
        query: str,
        *,
        limit: int = 5,
        candidate_depth: int | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> LocalRetrievalResponse:
        """Run ranked topic retrieval using lexical FTS5 + bounded semantic RRF fusion.

        When ``metadata_filter`` is None, both lexical retrieval and semantic candidate
        evaluation are bounded by ``max(limit, candidate_depth)``. When a metadata filter
        is supplied, lexical retrieval expands across the corpus before applying the
        filter so eligible records are not dropped by an unfiltered SQLite LIMIT, while
        semantic candidate evaluation remains bounded to ``max(limit, candidate_depth)``.
        """
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        effective_depth = candidate_depth if candidate_depth is not None else self.candidate_depth
        if effective_depth < 1:
            raise ValueError("candidate_depth must be >= 1.")
        bounded_depth = max(limit, effective_depth)

        all_records = self.store.list_all_records()
        total = len(all_records)
        cleaned_query = query.strip()
        if not cleaned_query:
            return LocalRetrievalResponse(
                mode=RetrievalMode.TOPIC_SEARCH,
                query=query,
                hits=[],
                total_corpus_records=total,
                inspected_records=0,
                coverage_label=f"ranked_subset(limit={limit}, returned=0, corpus={total})",
                is_exhaustive=False,
                is_complete_coverage=False,
                result_limit=limit,
                fts5_active=self.store.fts5_active,
                semantic_status=None,
                applied_filter=metadata_filter,
                errors=["Topic query must not be empty."],
            )

        candidate_records = filter_records(all_records, metadata_filter)
        candidate_by_id = {record.source_id: record for record in candidate_records}

        # Unfiltered search bounds lexical fetch to bounded_depth; filtered search expands
        # lexical fetch before filtering so eligible records are not silently dropped.
        lexical_bounded = metadata_filter is None
        lexical_fetch_limit = bounded_depth if lexical_bounded else max(total, bounded_depth)
        lexical_raw = self.store.search_lexical(cleaned_query, limit=lexical_fetch_limit)
        lexical_filtered = [
            (record, score) for record, score in lexical_raw if record.source_id in candidate_by_id
        ][:bounded_depth]

        # Build bounded semantic candidate pool: prioritize lexical hits, then fill up to depth.
        semantic_pool: list[SourceRecord] = []
        seen_pool_ids: set[str] = set()
        for record, _ in lexical_filtered:
            if record.source_id not in seen_pool_ids:
                semantic_pool.append(record)
                seen_pool_ids.add(record.source_id)
        for record in candidate_records:
            if len(semantic_pool) >= bounded_depth:
                break
            if record.source_id not in seen_pool_ids:
                semantic_pool.append(record)
                seen_pool_ids.add(record.source_id)

        semantic_filtered, sem_status = self.semantic.search(
            cleaned_query,
            semantic_pool,
            limit=bounded_depth,
        )

        hits = self._fuse_rrf(
            lexical_hits=lexical_filtered,
            semantic_hits=semantic_filtered,
            semantic_available=sem_status.available,
            limit=limit,
            candidate_depth=bounded_depth,
            semantic_candidates_evaluated=len(semantic_pool),
            lexical_bounded=lexical_bounded,
            lexical_fetch_limit=lexical_fetch_limit,
        )

        if lexical_bounded:
            inspected_count = len(
                {rec.source_id for rec, _ in lexical_filtered}
                | {rec.source_id for rec in semantic_pool}
            )
            coverage_label = f"ranked_subset(limit={limit}, returned={len(hits)}, corpus={total})"
        else:
            inspected_count = total
            coverage_label = (
                f"ranked_subset(limit={limit}, returned={len(hits)}, "
                f"corpus={total}, filtered_lexical_scan=full)"
            )

        return LocalRetrievalResponse(
            mode=RetrievalMode.TOPIC_SEARCH,
            query=cleaned_query,
            hits=hits,
            total_corpus_records=total,
            inspected_records=inspected_count,
            coverage_label=coverage_label,
            is_exhaustive=False,
            is_complete_coverage=False,
            result_limit=limit,
            fts5_active=self.store.fts5_active,
            semantic_status=sem_status,
            applied_filter=metadata_filter,
        )

    def route_query(
        self,
        *,
        mode: RetrievalMode | None = None,
        query: str | None = None,
        source_id: str | None = None,
        limit: int = 5,
        candidate_depth: int | None = None,
        metadata_filter: MetadataFilter | None = None,
    ) -> LocalRetrievalResponse:
        """Deterministic query router without any LLM planner."""
        if mode is RetrievalMode.EXHAUSTIVE_SCREENING:
            return self.screen_exhaustive(metadata_filter=metadata_filter)
        if mode is RetrievalMode.EXACT_ID_LOOKUP or source_id is not None:
            target_id = source_id if source_id is not None else (query or "")
            return self.lookup_by_id(target_id)
        if mode is RetrievalMode.TOPIC_SEARCH:
            return self.search_topics(
                query or "",
                limit=limit,
                candidate_depth=candidate_depth,
                metadata_filter=metadata_filter,
            )

        if query is not None and query.strip():
            stripped = query.strip()
            if self.store.get_record(stripped) is not None:
                return self.lookup_by_id(stripped)
            return self.search_topics(
                stripped,
                limit=limit,
                candidate_depth=candidate_depth,
                metadata_filter=metadata_filter,
            )
        return self.screen_exhaustive(metadata_filter=metadata_filter)

    def _fuse_rrf(
        self,
        *,
        lexical_hits: Sequence[tuple[SourceRecord, float]],
        semantic_hits: Sequence[tuple[SourceRecord, float]],
        semantic_available: bool,
        limit: int,
        candidate_depth: int,
        semantic_candidates_evaluated: int,
        lexical_bounded: bool,
        lexical_fetch_limit: int,
    ) -> list[RetrievedHit]:
        records_by_id: dict[str, SourceRecord] = {}
        lexical_scores: dict[str, float] = {}
        lexical_ranks: dict[str, int] = {}
        semantic_scores: dict[str, float] = {}
        semantic_ranks: dict[str, int] = {}

        for rank, (record, score) in enumerate(lexical_hits, start=1):
            records_by_id[record.source_id] = record
            lexical_scores[record.source_id] = score
            lexical_ranks[record.source_id] = rank

        for rank, (record, score) in enumerate(semantic_hits, start=1):
            records_by_id[record.source_id] = record
            semantic_scores[record.source_id] = score
            semantic_ranks[record.source_id] = rank

        fused: list[tuple[str, float]] = []
        for source_id in records_by_id:
            rrf_score = 0.0
            if source_id in lexical_ranks:
                rrf_score += 1.0 / float(self.rrf_k + lexical_ranks[source_id])
            if source_id in semantic_ranks:
                rrf_score += 1.0 / float(self.rrf_k + semantic_ranks[source_id])
            fused.append((source_id, rrf_score))

        fused.sort(key=lambda item: (-item[1], item[0]))

        method = (
            RetrievalMethod.HYBRID_RRF
            if semantic_available and semantic_hits
            else RetrievalMethod.LEXICAL_FTS5
        )

        results: list[RetrievedHit] = []
        for rank, (source_id, combined_score) in enumerate(fused[:limit], start=1):
            record = records_by_id[source_id]
            ref, text = _build_evidence_reference_and_text(record)
            results.append(
                RetrievedHit(
                    record=record,
                    evidence_reference=ref,
                    evidence_text=text,
                    retrieval_method=method,
                    retrieval_score=combined_score,
                    lexical_score=lexical_scores.get(source_id),
                    semantic_score=semantic_scores.get(source_id),
                    rank=rank,
                    metadata={
                        "fusion": "reciprocal_rank_fusion",
                        "rrf_k": self.rrf_k,
                        "candidate_depth": candidate_depth,
                        "lexical_bounded": lexical_bounded,
                        "lexical_fetch_limit": lexical_fetch_limit,
                        "semantic_bounded": True,
                        "semantic_candidates_evaluated": semantic_candidates_evaluated,
                        "lexical_rank": lexical_ranks.get(source_id),
                        "semantic_rank": semantic_ranks.get(source_id),
                        "lexical_backend": self.store.lexical_backend,
                        "semantic_available": semantic_available,
                    },
                )
            )
        return results
