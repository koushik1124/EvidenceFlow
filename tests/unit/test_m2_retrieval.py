"""Unit tests for M2 local evidence ingestion, filtering, and hybrid retrieval."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from evidenceflow.retrieval import (
    HybridRetriever,
    MetadataFilter,
    RetrievalMethod,
    RetrievalMode,
    SemanticRetriever,
    SemanticStatus,
    cosine_similarity_matrix,
    filter_records,
    load_synthetic_dataset,
)
from evidenceflow.schemas import SourceRecord, SourceType, StudyDesign, StudyPopulation
from evidenceflow.storage import SQLiteEvidenceStore

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


class DeterministicMockEmbeddingProvider:
    """Deterministic local embedding provider with zero network/model dependencies."""

    def __init__(self, *, available: bool = True, reason: str | None = None) -> None:
        self._available = available
        self._reason = reason
        self.encode_calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return "mock-clinical-minilm"

    def status(self) -> SemanticStatus:
        if self._available:
            return SemanticStatus(available=True, model_name=self.model_name)
        return SemanticStatus(
            available=False,
            model_name=self.model_name,
            reason=self._reason or "Embedding model unavailable in test environment.",
        )

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        if not self._available:
            raise RuntimeError("Embedding provider is unavailable.")
        text_list = list(texts)
        self.encode_calls.append(text_list)
        if not text_list:
            return np.zeros((0, 4), dtype=np.float64)
        vectors: list[list[float]] = []
        for text in text_list:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "metformin" in lower else 0.0,
                    1.0 if ("cardiovascular" in lower or "myocardial" in lower) else 0.0,
                    1.0 if ("type 2 diabetes" in lower or "diabetes" in lower) else 0.0,
                    1.0 if ("mouse" in lower or "mice" in lower) else 0.0,
                ]
            )
        return np.asarray(vectors, dtype=np.float64)


def test_ingest_all_eight_synthetic_records_preserving_provenance() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    assert report.total_loaded == 8
    assert report.accepted_count == 8
    assert report.rejected_count == 0
    assert [r.source_id for r in report.records] == [f"SYN00{i}" for i in range(1, 9)]

    for record in report.records:
        assert record.source_type is SourceType.SYNTHETIC
        assert record.source_url is None
        assert record.metadata["pmid"] is None
        assert record.metadata["is_synthetic"] is True

    by_id = {r.source_id: r for r in report.records}
    # SYN003 explicitly does not state sample size -> must remain None, never guessed
    assert by_id["SYN003"].metadata["derived"]["total_sample_size"] is None
    assert by_id["SYN006"].metadata["derived"]["total_sample_size"] == 50
    assert by_id["SYN005"].metadata["derived"]["human_or_animal"] == StudyPopulation.ANIMAL.value
    assert by_id["SYN007"].metadata["derived"]["study_design"] == StudyDesign.OBSERVATIONAL.value


def test_repeated_ingestion_produces_no_duplicates() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        store.upsert_records(report.records)
        assert store.count_records() == 8
        assert len(store.list_all_records()) == 8
        # Lexical FTS5 index must also stay deduplicated
        hits = store.search_lexical("metformin", limit=20)
        hit_ids = [rec.source_id for rec, _ in hits]
        assert len(hit_ids) == len(set(hit_ids)) == 8


def test_invalid_record_handling_during_ingestion(tmp_path: Path) -> None:
    bad_dataset = {
        "dataset_name": "Invalid Test Fixtures",
        "records": [
            {
                "record_id": "SYN001",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Valid record",
                "publication_year": 2022,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Valid randomized trial enrolling 100 adults.",
            },
            {
                "record_id": "BAD_PMID",
                "pmid": "12345678",
                "source_type": "synthetic",
                "title": "Invented PMID",
                "publication_year": 2022,
                "abstract": "Should be rejected.",
            },
            {
                "record_id": "BAD_SOURCE",
                "pmid": None,
                "source_type": "pubmed",
                "title": "Wrong source type",
                "publication_year": 2022,
                "abstract": "Should be rejected.",
            },
            {
                "record_id": "SYN001",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Duplicate ID",
                "publication_year": 2022,
                "abstract": "Should be rejected as duplicate.",
            },
        ],
    }
    bad_path = tmp_path / "bad_dataset.json"
    bad_path.write_text(json.dumps(bad_dataset), encoding="utf-8")

    report = load_synthetic_dataset(bad_path)
    assert report.total_loaded == 4
    assert report.accepted_count == 1
    assert report.rejected_count == 3
    assert report.records[0].source_id == "SYN001"

    with pytest.raises(ValueError):
        load_synthetic_dataset(bad_path, strict=True)


def test_deterministic_metadata_filtering_preserves_missing_values() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    records = report.records

    # Sample size >= 51 excludes SYN006 (50) and excludes missing SYN003
    # when include_missing=False.
    strict_size = filter_records(records, MetadataFilter(min_sample_size=51))
    strict_ids = {r.source_id for r in strict_size}
    assert "SYN006" not in strict_ids
    assert "SYN003" not in strict_ids
    assert "SYN001" in strict_ids

    # With include_missing=True, SYN003 stays with total_sample_size still None
    with_missing = filter_records(records, MetadataFilter(min_sample_size=51, include_missing=True))
    with_missing_map = {r.source_id: r for r in with_missing}
    assert "SYN003" in with_missing_map
    assert with_missing_map["SYN003"].metadata["derived"]["total_sample_size"] is None
    assert "SYN006" not in with_missing_map

    # Publication year >= 2015 excludes SYN004 (2014)
    recent = filter_records(records, MetadataFilter(min_publication_year=2015))
    assert "SYN004" not in {r.source_id for r in recent}

    # Study design and human population filters
    human_rcts = filter_records(
        records,
        MetadataFilter(
            study_design=StudyDesign.RANDOMIZED_TRIAL,
            human_or_animal=StudyPopulation.HUMAN,
            source_type=SourceType.SYNTHETIC,
        ),
    )
    assert {r.source_id for r in human_rcts} == {
        "SYN001",
        "SYN002",
        "SYN003",
        "SYN004",
        "SYN006",
        "SYN008",
    }


def test_lexical_fts5_indexing_querying_empty_and_fallback() -> None:
    report = load_synthetic_dataset(DATASET_PATH)

    with SQLiteEvidenceStore(":memory:") as store:
        assert store.fts5_active is True
        # Empty index returns [] safely
        assert store.search_lexical("metformin") == []

        store.upsert_records(report.records)

        # Empty and punctuation-only queries return [] safely
        assert store.search_lexical("") == []
        assert store.search_lexical("   ?!()   ") == []

        # Query targeting mouse model finds SYN005 at top
        mouse_hits = store.search_lexical("mouse biochemical histological", limit=5)
        assert mouse_hits
        assert mouse_hits[0][0].source_id == "SYN005"
        assert mouse_hits[0][1] > 0.0

        # No-result query returns []
        assert store.search_lexical("zzzznonexistentterm999") == []

    # Explicit fallback reporting when FTS5 is disabled/unavailable
    with SQLiteEvidenceStore(":memory:", enable_fts5=False) as fallback_store:
        assert fallback_store.fts5_active is False
        assert fallback_store.lexical_backend == "like_fallback"
        fallback_store.upsert_records(report.records)
        hits = fallback_store.search_lexical("mouse", limit=3)
        assert hits[0][0].source_id == "SYN005"


def test_semantic_cosine_similarity_caching_and_zero_vectors() -> None:
    # Zero vectors and empty matrices handled without NaN
    empty_res = cosine_similarity_matrix(np.array([1.0, 0.0]), np.zeros((0, 2)))
    assert empty_res.shape == (0,)

    zero_query = cosine_similarity_matrix(
        np.array([0.0, 0.0]),
        np.array([[1.0, 0.0], [0.0, 0.0]]),
    )
    assert np.all(zero_query == 0.0)

    report = load_synthetic_dataset(DATASET_PATH)
    provider = DeterministicMockEmbeddingProvider(available=True)
    semantic = SemanticRetriever(provider)

    hits1, status1 = semantic.search(
        "metformin cardiovascular type 2 diabetes", report.records, limit=3
    )
    assert status1.available is True
    assert len(hits1) == 3
    assert semantic.cache_size == 8
    # First search encodes 8 docs + 1 query = 2 encode calls
    assert len(provider.encode_calls) == 2

    # Second search must NOT re-encode the 8-record corpus (only encodes the query)
    hits2, status2 = semantic.search("mouse model injury", report.records, limit=3)
    assert status2.available is True
    assert hits2[0][0].source_id == "SYN005"
    assert len(provider.encode_calls) == 3
    assert provider.encode_calls[2] == ["mouse model injury"]


def test_semantic_unavailable_status_explicit_and_no_fake_scores() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    provider = DeterministicMockEmbeddingProvider(
        available=False,
        reason="Model weights not downloaded locally.",
    )
    semantic = SemanticRetriever(provider)

    hits, status = semantic.search("metformin", report.records, limit=5)
    assert hits == []
    assert status.available is False
    assert status.reason == "Model weights not downloaded locally."

    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        retriever = HybridRetriever(store, semantic)
        response = retriever.search_topics("metformin stroke", limit=3)
        assert response.semantic_status is not None
        assert response.semantic_status.available is False
        assert response.hits  # Lexical FTS5 still works
        for hit in response.hits:
            assert hit.semantic_score is None
            assert hit.lexical_score is not None
            assert hit.retrieval_method is RetrievalMethod.LEXICAL_FTS5


def test_hybrid_rrf_ranking_deduplication_and_exact_lookup() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    provider = DeterministicMockEmbeddingProvider(available=True)
    semantic = SemanticRetriever(provider)

    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        retriever = HybridRetriever(store, semantic)

        response = retriever.search_topics(
            "metformin cardiovascular type 2 diabetes",
            limit=3,
        )
        assert response.mode is RetrievalMode.TOPIC_SEARCH
        assert response.is_exhaustive is False
        assert response.result_limit == 3
        assert len(response.hits) == 3
        assert "ranked_subset" in response.coverage_label
        hit_ids = [hit.record.source_id for hit in response.hits]
        assert len(hit_ids) == len(set(hit_ids))

        for hit in response.hits:
            assert hit.retrieval_method is RetrievalMethod.HYBRID_RRF
            assert hit.retrieval_score is not None
            assert hit.lexical_score is not None
            assert hit.semantic_score is not None
            assert hit.record.source_type is SourceType.SYNTHETIC
            assert hit.record.metadata["pmid"] is None
            assert hit.evidence_reference == f"{hit.record.source_id}:abstract"

        # Exact ID lookup
        exact = retriever.lookup_by_id("SYN004")
        assert exact.mode is RetrievalMode.EXACT_ID_LOOKUP
        assert len(exact.hits) == 1
        assert exact.hits[0].record.source_id == "SYN004"
        assert exact.hits[0].record.publication_year == 2014

        missing = retriever.lookup_by_id("SYN999")
        assert missing.hits == []

        empty = retriever.lookup_by_id("   ")
        assert empty.hits == []
        assert empty.errors


def test_exhaustive_screening_covers_all_eight_records_without_truncation() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    provider = DeterministicMockEmbeddingProvider(available=True)
    semantic = SemanticRetriever(provider)

    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        retriever = HybridRetriever(store, semantic)

        # Even if a ranked topic search was limited to 2, exhaustive mode inspects all 8
        limited = retriever.search_topics("metformin", limit=2)
        assert len(limited.hits) == 2
        assert limited.is_exhaustive is False

        exhaustive = retriever.screen_exhaustive(expected_total_records=8)
        assert exhaustive.mode is RetrievalMode.EXHAUSTIVE_SCREENING
        assert exhaustive.is_exhaustive is True
        assert exhaustive.is_complete_coverage is True
        assert exhaustive.result_limit is None
        assert exhaustive.total_corpus_records == 8
        assert exhaustive.inspected_records == 8
        assert exhaustive.coverage_label == "8/8 records inspected"
        assert len(exhaustive.hits) == 8
        assert [h.record.source_id for h in exhaustive.hits] == [f"SYN00{i}" for i in range(1, 9)]

        # Incomplete coverage is reported explicitly if a record is missing
        incomplete = retriever.screen_exhaustive(expected_total_records=9)
        assert incomplete.is_complete_coverage is False
        assert incomplete.coverage_label == "8/9 records inspected"
        assert incomplete.errors


def test_deterministic_route_query() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    provider = DeterministicMockEmbeddingProvider(available=True)
    semantic = SemanticRetriever(provider)

    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        retriever = HybridRetriever(store, semantic)

        assert retriever.route_query(query="SYN002").mode is RetrievalMode.EXACT_ID_LOOKUP
        assert retriever.route_query(mode=RetrievalMode.EXHAUSTIVE_SCREENING).inspected_records == 8
        topic = retriever.route_query(
            mode=RetrievalMode.TOPIC_SEARCH,
            query="stroke metformin",
            limit=2,
        )
        assert topic.mode is RetrievalMode.TOPIC_SEARCH
        assert len(topic.hits) == 2
        assert topic.result_limit == 2

        empty_topic = retriever.route_query(mode=RetrievalMode.TOPIC_SEARCH, query="", limit=2)
        assert empty_topic.hits == []
        assert empty_topic.errors


def test_exhaustive_ignores_top_k_even_for_title_only_records() -> None:
    title_only = SourceRecord(
        source_id="SYN099",
        source_type=SourceType.SYNTHETIC,
        title="Title only synthetic record",
        publication_year=2023,
        abstract=None,
    )
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records([title_only])
        retriever = HybridRetriever(
            store,
            SemanticRetriever(DeterministicMockEmbeddingProvider(available=False)),
        )
        res = retriever.screen_exhaustive()
        assert res.coverage_label == "1/1 records inspected"
        assert res.hits[0].evidence_reference == "SYN099:title"
        assert res.hits[0].evidence_text == "Title only synthetic record"
