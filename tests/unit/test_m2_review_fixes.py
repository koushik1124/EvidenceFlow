"""Regression tests for M2 code review corrections."""

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from evidenceflow.retrieval import (
    HybridRetriever,
    LocalRetrievalResponse,
    MetadataFilter,
    RetrievalMethod,
    RetrievalMode,
    SemanticRetriever,
    SemanticStatus,
    SentenceTransformerProvider,
    load_synthetic_dataset,
)
from evidenceflow.schemas import SourceRecord, SourceType, StudyDesign, StudyPopulation
from evidenceflow.storage import SQLiteEvidenceStore

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


class SpyEmbeddingProvider:
    """Tracks calls and records exact candidate counts without touching real models."""

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.status_calls = 0
        self.encode_batches: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return "spy-embedding-model"

    def status(self) -> SemanticStatus:
        self.status_calls += 1
        if self._available:
            return SemanticStatus(available=True, model_name=self.model_name)
        return SemanticStatus(available=False, model_name=self.model_name, reason="disabled")

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        batch = list(texts)
        self.encode_batches.append(batch)
        return np.ones((len(batch), 4), dtype=np.float64)


class MalformedEmbeddingProvider:
    """Returns caller-specified malformed outputs to test embedding validation."""

    def __init__(self, outputs: list[object]) -> None:
        self._outputs = list(outputs)

    @property
    def model_name(self) -> str:
        return "malformed-provider"

    def status(self) -> SemanticStatus:
        return SemanticStatus(available=True, model_name=self.model_name)

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        del texts
        return self._outputs.pop(0)  # type: ignore[return-value]


# 1. Population classification: in-vitro, computational, animal, human, mixed
def test_population_classification_requires_affirmative_evidence(tmp_path: Path) -> None:
    dataset = {
        "dataset_name": "Population Edge Cases",
        "records": [
            {
                "record_id": "INVITRO1",
                "pmid": None,
                "source_type": "synthetic",
                "title": "HepG2 cell line assay of metformin",
                "publication_year": 2023,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This in vitro cell culture study exposed HepG2 cells to metformin. "
                    "The experiment involved no human participants."
                ),
            },
            {
                "record_id": "COMP1",
                "pmid": None,
                "source_type": "synthetic",
                "title": "In silico pharmacokinetic simulation",
                "publication_year": 2023,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This computational simulation modeled metformin plasma curves. "
                    "Without human participants, parameters were estimated mathematically."
                ),
            },
            {
                "record_id": "ANIMAL1",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Rat ischemia study",
                "publication_year": 2022,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Investigators allocated 40 Wistar rats to metformin or vehicle "
                    "and involved no human participants."
                ),
            },
            {
                "record_id": "HUMAN1",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Adult diabetes trial",
                "publication_year": 2022,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Enrolled 120 adults with type 2 diabetes.",
            },
            {
                "record_id": "MIXED1",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Translational human and murine study",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": "Evaluated 60 patients with diabetes alongside a murine model.",
            },
        ],
    }
    path = tmp_path / "pop_cases.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    report = load_synthetic_dataset(path)
    by_id = {r.source_id: r.metadata["derived"]["human_or_animal"] for r in report.records}
    assert by_id["INVITRO1"] is None
    assert by_id["COMP1"] is None
    assert by_id["ANIMAL1"] == StudyPopulation.ANIMAL.value
    assert by_id["HUMAN1"] == StudyPopulation.HUMAN.value
    assert by_id["MIXED1"] == StudyPopulation.MIXED.value


# 2. Exhaustive screening and exact lookup must not load semantic models
def test_exhaustive_and_exact_lookup_do_not_invoke_embedding_provider() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    spy = SpyEmbeddingProvider(available=True)
    semantic = SemanticRetriever(spy)
    real_provider = SentenceTransformerProvider(local_files_only=True)

    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)

        retriever = HybridRetriever(store, semantic)
        exhaustive = retriever.screen_exhaustive(expected_total_records=8)
        exact = retriever.lookup_by_id("SYN001")
        empty_topic = retriever.search_topics("   ", limit=3)

        assert exhaustive.semantic_status is None
        assert exact.semantic_status is None
        assert empty_topic.semantic_status is None
        assert spy.status_calls == 0
        assert spy.encode_batches == []

        # Also verify real provider remains completely unloaded.
        real_retriever = HybridRetriever(store, SemanticRetriever(real_provider))
        _ = real_retriever.screen_exhaustive(expected_total_records=8)
        _ = real_retriever.lookup_by_id("SYN001")
        assert real_provider.is_loaded is False


# 3. Bounded semantic candidate selection for topic search
def test_topic_search_uses_bounded_semantic_candidate_depth() -> None:
    records = [
        SourceRecord(
            source_id=f"REC{i:02d}",
            source_type=SourceType.SYNTHETIC,
            title=f"Clinical study {i}",
            publication_year=2020,
            abstract=(
                f"Randomized trial {i} evaluating metformin and cardiovascular stroke outcomes."
                if i < 6
                else f"Unrelated dermatology study {i}."
            ),
        )
        for i in range(12)
    ]
    spy = SpyEmbeddingProvider(available=True)
    semantic = SemanticRetriever(spy)

    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(records)
        retriever = HybridRetriever(store, semantic, candidate_depth=4)
        res = retriever.search_topics("metformin cardiovascular stroke", limit=2)

        assert res.mode is RetrievalMode.TOPIC_SEARCH
        assert res.result_limit == 2
        assert len(res.hits) == 2
        # Corpus batch encoded by semantic provider must be bounded at candidate_depth=4, not 12.
        assert len(spy.encode_batches) == 2
        assert len(spy.encode_batches[0]) == 4
        assert spy.encode_batches[1] == ["metformin cardiovascular stroke"]
        for hit in res.hits:
            assert hit.retrieval_method is RetrievalMethod.HYBRID_RRF
            assert hit.lexical_score is not None
            assert hit.semantic_score is not None
            assert hit.metadata["candidate_depth"] == 4
            assert hit.metadata["semantic_candidates_evaluated"] == 4

        # Exhaustive screening still inspects all 12 records.
        exhaustive = retriever.screen_exhaustive(expected_total_records=12)
        assert exhaustive.inspected_records == 12
        assert len(exhaustive.hits) == 12


# 4. Existing SQLite DB records indexed when FTS5 is initialized; idempotent rebuild
def test_fts5_indexes_preexisting_sqlite_records_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "preexisting.db"
    report = load_synthetic_dataset(DATASET_PATH)

    # First create database with FTS5 disabled so source_records_fts does not exist yet.
    with SQLiteEvidenceStore(db_path, enable_fts5=False) as initial_store:
        assert initial_store.fts5_active is False
        initial_store.upsert_records(report.records)
        assert initial_store.count_records() == 8

    # Reopen with FTS5 enabled: pre-existing rows must be indexed automatically.
    with SQLiteEvidenceStore(db_path, enable_fts5=True) as fts_store:
        assert fts_store.fts5_active is True
        hits = fts_store.search_lexical("histological mice", limit=5)
        assert hits
        assert hits[0][0].source_id == "SYN005"

        # Repeated rebuild_fts_index calls must be idempotent without duplicates.
        assert fts_store.rebuild_fts_index() == 8
        assert fts_store.rebuild_fts_index() == 8

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute("SELECT COUNT(*) FROM source_records_fts").fetchone()
        assert row is not None and row[0] == 8
    finally:
        conn.close()


# 5. Lexical fallback uses token-boundary matching (no partial-word false positives)
def test_lexical_fallback_token_boundary_no_substring_false_positives() -> None:
    records = [
        SourceRecord(
            source_id="DOC1",
            source_type=SourceType.SYNTHETIC,
            title="Randomized metformin trial",
            publication_year=2022,
            abstract="Evaluated heart duration and metformin administration in adults.",
        ),
        SourceRecord(
            source_id="DOC2",
            source_type=SourceType.SYNTHETIC,
            title="Laboratory rat study",
            publication_year=2022,
            abstract="Evaluated ischemic injury in rat myocardium.",
        ),
    ]
    with SQLiteEvidenceStore(":memory:", enable_fts5=False) as store:
        assert store.fts5_active is False
        assert store.lexical_backend == "like_fallback"
        store.upsert_records(records)

        # "rat" must match DOC2 only, NOT "duration" in DOC1
        rat_hits = store.search_lexical("rat", limit=10)
        assert [r.source_id for r, _ in rat_hits] == ["DOC2"]

        # "form" must NOT match "metformin", and "art" must NOT match "heart"
        assert store.search_lexical("form", limit=10) == []
        assert store.search_lexical("art", limit=10) == []


# 6. Ingestion metadata preservation and normalized duplicate ID rejection
def test_ingestion_separates_original_and_derived_metadata_and_rejects_normalized_dupes(
    tmp_path: Path,
) -> None:
    dataset: dict[str, Any] = {
        "dataset_name": "Metadata Separation Test",
        "records": [
            {
                "record_id": "SYN001",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Original metadata preservation",
                "publication_year": 2021,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Enrolled 120 adults with type 2 diabetes.",
                "custom_note": "keep-intact",
                "study_design": "randomized_trial",
            },
            {
                "record_id": "  syn001  ",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Duplicate after whitespace/case normalization",
                "publication_year": 2021,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Enrolled 120 adults.",
            },
        ],
    }
    path = tmp_path / "meta_dupes.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    report = load_synthetic_dataset(path)
    assert report.total_loaded == 2
    assert report.accepted_count == 1
    assert report.rejected_count == 1
    assert "normalization" in report.rejected_records[0]["error"]

    rec = report.records[0]
    assert rec.metadata["original"]["custom_note"] == "keep-intact"
    assert rec.metadata["original"]["publication_types"] == ["Randomized Controlled Trial"]
    assert rec.metadata["derived"]["study_design"] == StudyDesign.RANDOMIZED_TRIAL.value
    assert rec.metadata["derived"]["total_sample_size"] == 120


# 7. Semantic embedding validation and cache protection
def test_semantic_embedding_validation_rejects_malformed_and_never_caches() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    records = report.records[:2]

    # 1D output, wrong row count, NaN output, zero-column output
    malformed_batches: list[object] = [
        np.ones((4,), dtype=np.float64),
        np.ones((1, 4), dtype=np.float64),
        np.array([[1.0, np.nan, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        np.zeros((2, 0), dtype=np.float64),
    ]
    for bad in malformed_batches:
        retriever = SemanticRetriever(MalformedEmbeddingProvider([bad]))
        hits, status = retriever.search("metformin", records, limit=2)
        assert hits == []
        assert status.available is False
        assert status.reason is not None
        assert retriever.cache_size == 0

    # Dimension mismatch between cached corpus (dim=4) and query (dim=3)
    dim_mismatch_provider = MalformedEmbeddingProvider(
        [
            np.ones((2, 4), dtype=np.float64),
            np.ones((1, 3), dtype=np.float64),
        ]
    )
    dim_retriever = SemanticRetriever(dim_mismatch_provider)
    hits, status = dim_retriever.search("metformin", records, limit=2)
    assert hits == []
    assert status.available is False
    assert status.reason is not None and "dimension mismatch" in status.reason


# 8. Retrieval response invariants and filtered exhaustive screening label
def test_retrieval_response_invariants_and_filtered_exhaustive_label() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        retriever = HybridRetriever(store, SemanticRetriever(SpyEmbeddingProvider()))

        with pytest.raises(ValueError, match=">= 0"):
            retriever.screen_exhaustive(expected_total_records=-1)

        with pytest.raises(ValueError, match="cannot be less"):
            retriever.screen_exhaustive(expected_total_records=5)

        filtered = retriever.screen_exhaustive(
            metadata_filter=MetadataFilter(study_design=StudyDesign.RANDOMIZED_TRIAL),
            expected_total_records=8,
        )
        assert filtered.inspected_records == 8
        assert filtered.total_corpus_records == 8
        assert filtered.is_exhaustive is True
        assert filtered.is_complete_coverage is True
        assert len(filtered.hits) == 6
        assert filtered.coverage_label == "8/8 records inspected (6 matched filter)"

    # Direct LocalRetrievalResponse rejects inconsistent counts and exhaustive topic claims
    with pytest.raises(ValidationError):
        LocalRetrievalResponse(
            mode=RetrievalMode.TOPIC_SEARCH,
            query="metformin",
            hits=[],
            total_corpus_records=4,
            inspected_records=5,
            coverage_label="invalid",
            is_exhaustive=False,
            is_complete_coverage=False,
            result_limit=3,
            fts5_active=True,
        )

    with pytest.raises(ValidationError):
        LocalRetrievalResponse(
            mode=RetrievalMode.TOPIC_SEARCH,
            query="metformin",
            hits=[],
            total_corpus_records=8,
            inspected_records=8,
            coverage_label="invalid",
            is_exhaustive=False,
            is_complete_coverage=True,
            result_limit=3,
            fts5_active=True,
        )


# 9. Exact 8-record sample size extraction & rejection of per-arm/subgroup confusion
def test_sample_size_extraction_exact_dataset_and_per_arm_guards(tmp_path: Path) -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    sizes = {r.source_id: r.metadata["derived"]["total_sample_size"] for r in report.records}
    assert sizes == {
        "SYN001": 240,
        "SYN002": 320,
        "SYN003": None,
        "SYN004": 180,
        "SYN005": 80,
        "SYN006": 50,
        "SYN007": 600,
        "SYN008": 160,
    }

    ambiguous_dataset = {
        "dataset_name": "Per-Arm Only Fixtures",
        "records": [
            {
                "record_id": "ARM_ONLY_1",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Per arm wording",
                "publication_year": 2023,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Investigators enrolled 25 participants per arm in this trial.",
            },
            {
                "record_id": "ARM_ONLY_2",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Assigned arm counts",
                "publication_year": 2023,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "Events occurred in 24 of 160 participants assigned metformin "
                    "and 16 of 160 assigned placebo."
                ),
            },
            {
                "record_id": "SUBGROUP_ONLY",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Subgroup wording",
                "publication_year": 2023,
                "publication_types": ["Observational Study"],
                "abstract": "Analysis included 40 patients in each group of the subgroup.",
            },
        ],
    }
    path = tmp_path / "ambiguous_sizes.json"
    path.write_text(json.dumps(ambiguous_dataset), encoding="utf-8")

    ambiguous_report = load_synthetic_dataset(path)
    for rec in ambiguous_report.records:
        assert rec.metadata["derived"]["total_sample_size"] is None
