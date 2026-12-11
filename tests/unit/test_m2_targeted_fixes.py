"""Targeted regression tests for M2 review corrections."""

import json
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
    RetrievedHit,
    SemanticRetriever,
    SemanticStatus,
    load_synthetic_dataset,
)
from evidenceflow.schemas import SourceRecord, SourceType, StudyDesign, StudyPopulation
from evidenceflow.storage import SQLiteEvidenceStore

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


class _StubEmbeddingProvider:
    def __init__(self) -> None:
        self.encode_batches: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return "stub-model"

    def status(self) -> SemanticStatus:
        return SemanticStatus(available=True, model_name=self.model_name)

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        batch = list(texts)
        self.encode_batches.append(batch)
        return np.ones((len(batch), 4), dtype=np.float64)


# 1. Sample-size extraction false positives
def test_sample_size_extraction_rejects_screened_subgroup_and_outcome_subsets(
    tmp_path: Path,
) -> None:
    dataset = {
        "dataset_name": "Sample Size Edge Cases",
        "records": [
            {
                "record_id": "SCREENED_SUBSET",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Screened and outcome subset",
                "publication_year": 2023,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "Among 600 screened participants, 80 adults with type 2 diabetes "
                    "were included in the cardiovascular outcome analysis."
                ),
            },
            {
                "record_id": "TOTAL_WITH_ARMS",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Total plus arm breakdown",
                "publication_year": 2023,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "This randomized trial enrolled 240 adults with type 2 diabetes; "
                    "120 were assigned to metformin and 120 to placebo."
                ),
            },
            {
                "record_id": "SUBGROUP_NO_TOTAL",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Subgroup without total",
                "publication_year": 2023,
                "publication_types": ["Observational Study"],
                "abstract": "Subgroup analysis included 45 adults with chronic kidney disease.",
            },
            {
                "record_id": "TOTAL_PLUS_OUTCOME_SUBSET",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Overall trial plus smaller outcome analysis",
                "publication_year": 2023,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "This randomized trial enrolled 300 adults with type 2 diabetes. "
                    "Only 210 participants were included in the secondary renal outcome analysis."
                ),
            },
        ],
    }
    path = tmp_path / "sample_size_edges.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    report = load_synthetic_dataset(path)
    sizes = {r.source_id: r.metadata["derived"]["total_sample_size"] for r in report.records}
    assert sizes == {
        "SCREENED_SUBSET": None,
        "TOTAL_WITH_ARMS": 240,
        "SUBGROUP_NO_TOTAL": None,
        "TOTAL_PLUS_OUTCOME_SUBSET": 300,
    }

    # Verify supplied 8 synthetic records remain completely unchanged.
    supplied = load_synthetic_dataset(DATASET_PATH)
    supplied_sizes = {
        r.source_id: r.metadata["derived"]["total_sample_size"] for r in supplied.records
    }
    assert supplied_sizes == {
        "SYN001": 240,
        "SYN002": 320,
        "SYN003": None,
        "SYN004": 180,
        "SYN005": 80,
        "SYN006": 50,
        "SYN007": 600,
        "SYN008": 160,
    }


# 2. Population classification false positives
def test_population_classification_ignores_background_mentions(tmp_path: Path) -> None:
    dataset = {
        "dataset_name": "Population Context Cases",
        "records": [
            {
                "record_id": "RAT_PRIOR_HUMANS",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Rat metformin experiment",
                "publication_year": 2023,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Previous clinical studies in humans showed glycemic benefit. "
                    "This rat experiment allocated 40 rats to metformin or vehicle."
                ),
            },
            {
                "record_id": "CELL_MENTIONS_PATIENTS",
                "pmid": None,
                "source_type": "synthetic",
                "title": "HepG2 cell assay",
                "publication_year": 2023,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Type 2 diabetes affects millions of patients worldwide. "
                    "In this in vitro study, HepG2 cells were exposed to metformin."
                ),
            },
            {
                "record_id": "ANIMAL_VS_HUMAN_LIT",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Mouse ischemia comparison",
                "publication_year": 2022,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This animal experiment allocated 50 mice to metformin "
                    "and compared findings with published human research."
                ),
            },
            {
                "record_id": "SIM_MENTIONS_WOMEN",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Pharmacokinetic simulation",
                "publication_year": 2023,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Cardiovascular risk is elevated in women and adults with diabetes. "
                    "This computational model simulated metformin clearance."
                ),
            },
            {
                "record_id": "GENUINE_RCT",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Human randomized trial",
                "publication_year": 2023,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "This randomized trial enrolled 150 adults with type 2 diabetes.",
            },
            {
                "record_id": "ANIMAL_ONLY",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Murine trial",
                "publication_year": 2023,
                "publication_types": ["Journal Article"],
                "abstract": "Investigators allocated 40 mice to metformin or placebo.",
            },
            {
                "record_id": "GENUINE_MIXED",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Translational human and murine study",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This translational study enrolled 60 adult patients with diabetes "
                    "and evaluated 40 mice in parallel."
                ),
            },
        ],
    }
    path = tmp_path / "pop_context.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    report = load_synthetic_dataset(path)
    pops = {r.source_id: r.metadata["derived"]["human_or_animal"] for r in report.records}
    assert pops == {
        "RAT_PRIOR_HUMANS": StudyPopulation.ANIMAL.value,
        "CELL_MENTIONS_PATIENTS": None,
        "ANIMAL_VS_HUMAN_LIT": StudyPopulation.ANIMAL.value,
        "SIM_MENTIONS_WOMEN": None,
        "GENUINE_RCT": StudyPopulation.HUMAN.value,
        "ANIMAL_ONLY": StudyPopulation.ANIMAL.value,
        "GENUINE_MIXED": StudyPopulation.MIXED.value,
    }

    supplied = load_synthetic_dataset(DATASET_PATH)
    supplied_pops = {
        r.source_id: r.metadata["derived"]["human_or_animal"] for r in supplied.records
    }
    assert supplied_pops == {
        "SYN001": StudyPopulation.HUMAN.value,
        "SYN002": StudyPopulation.HUMAN.value,
        "SYN003": StudyPopulation.HUMAN.value,
        "SYN004": StudyPopulation.HUMAN.value,
        "SYN005": StudyPopulation.ANIMAL.value,
        "SYN006": StudyPopulation.HUMAN.value,
        "SYN007": StudyPopulation.HUMAN.value,
        "SYN008": StudyPopulation.HUMAN.value,
    }


# 3. Strengthened LocalRetrievalResponse invariants
def test_local_retrieval_response_unfiltered_exhaustive_and_exact_lookup_invariants() -> None:
    rec = SourceRecord(
        source_id="SYN001",
        source_type=SourceType.SYNTHETIC,
        title="Trial 1",
        publication_year=2020,
        abstract="Abstract 1.",
    )
    hit = RetrievedHit(
        record=rec,
        evidence_reference="SYN001:abstract",
        evidence_text="Abstract 1.",
        retrieval_method=RetrievalMethod.EXHAUSTIVE_SCAN,
        rank=1,
    )
    exact_hit = RetrievedHit(
        record=rec,
        evidence_reference="SYN001:abstract",
        evidence_text="Abstract 1.",
        retrieval_method=RetrievalMethod.EXACT_ID,
        rank=1,
    )

    # Valid unfiltered exhaustive (1/1, 1 hit), valid exact hit (1 hit), valid exact miss (0 hits)
    valid_unfiltered = LocalRetrievalResponse(
        mode=RetrievalMode.EXHAUSTIVE_SCREENING,
        hits=[hit],
        total_corpus_records=1,
        inspected_records=1,
        coverage_label="1/1 records inspected",
        is_exhaustive=True,
        is_complete_coverage=True,
        fts5_active=True,
    )
    assert len(valid_unfiltered.hits) == 1

    valid_exact_hit = LocalRetrievalResponse(
        mode=RetrievalMode.EXACT_ID_LOOKUP,
        query="SYN001",
        hits=[exact_hit],
        total_corpus_records=8,
        inspected_records=1,
        coverage_label="exact_id_lookup(id=SYN001, found=1)",
        is_exhaustive=False,
        is_complete_coverage=False,
        fts5_active=True,
    )
    assert len(valid_exact_hit.hits) == 1

    valid_exact_miss = LocalRetrievalResponse(
        mode=RetrievalMode.EXACT_ID_LOOKUP,
        query="SYN999",
        hits=[],
        total_corpus_records=8,
        inspected_records=0,
        coverage_label="exact_id_lookup(id=SYN999, found=0)",
        is_exhaustive=False,
        is_complete_coverage=False,
        fts5_active=True,
    )
    assert valid_exact_miss.hits == []

    # Invalid unfiltered exhaustive: len(hits) != inspected_records
    with pytest.raises(ValidationError):
        LocalRetrievalResponse(
            mode=RetrievalMode.EXHAUSTIVE_SCREENING,
            hits=[],
            total_corpus_records=1,
            inspected_records=1,
            coverage_label="1/1 records inspected",
            is_exhaustive=True,
            is_complete_coverage=True,
            fts5_active=True,
        )

    # Invalid exact lookups: inspected=2, inspected=0 with hit, inspected=1 with 0 hits
    with pytest.raises(ValidationError):
        LocalRetrievalResponse(
            mode=RetrievalMode.EXACT_ID_LOOKUP,
            query="SYN001",
            hits=[exact_hit],
            total_corpus_records=8,
            inspected_records=2,
            coverage_label="invalid",
            is_exhaustive=False,
            is_complete_coverage=False,
            fts5_active=True,
        )

    with pytest.raises(ValidationError):
        LocalRetrievalResponse(
            mode=RetrievalMode.EXACT_ID_LOOKUP,
            query="SYN001",
            hits=[exact_hit],
            total_corpus_records=8,
            inspected_records=0,
            coverage_label="invalid",
            is_exhaustive=False,
            is_complete_coverage=False,
            fts5_active=True,
        )

    with pytest.raises(ValidationError):
        LocalRetrievalResponse(
            mode=RetrievalMode.EXACT_ID_LOOKUP,
            query="SYN001",
            hits=[],
            total_corpus_records=8,
            inspected_records=1,
            coverage_label="invalid",
            is_exhaustive=False,
            is_complete_coverage=False,
            fts5_active=True,
        )


# 4. Bounded vs filtered topic-search semantics
def test_bounded_unfiltered_vs_full_lexical_filtered_topic_search() -> None:
    # Build 10 records: first 6 are observational (contain metformin),
    # last 4 are RCTs (also contain metformin). With candidate_depth=3,
    # an unfiltered lexical LIMIT 3 would miss the RCTs unless expanded before filtering.
    records = [
        SourceRecord(
            source_id=f"OBS{i:02d}",
            source_type=SourceType.SYNTHETIC,
            title=f"Observational metformin study {i}",
            publication_year=2022,
            abstract="Metformin metformin cardiovascular cohort.",
            metadata={"derived": {"study_design": StudyDesign.OBSERVATIONAL.value}},
        )
        for i in range(6)
    ] + [
        SourceRecord(
            source_id=f"RCT{i:02d}",
            source_type=SourceType.SYNTHETIC,
            title=f"Randomized metformin trial {i}",
            publication_year=2023,
            abstract="Metformin randomized trial.",
            metadata={"derived": {"study_design": StudyDesign.RANDOMIZED_TRIAL.value}},
        )
        for i in range(4)
    ]
    stub = _StubEmbeddingProvider()
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(records)
        retriever = HybridRetriever(store, SemanticRetriever(stub), candidate_depth=3)

        unfiltered = retriever.search_topics("metformin", limit=2, candidate_depth=3)
        assert unfiltered.inspected_records <= 3
        assert unfiltered.hits[0].metadata["lexical_bounded"] is True
        assert unfiltered.hits[0].metadata["lexical_fetch_limit"] == 3
        assert unfiltered.hits[0].metadata["semantic_bounded"] is True
        assert unfiltered.hits[0].metadata["semantic_candidates_evaluated"] <= 3

        filtered = retriever.search_topics(
            "metformin",
            limit=2,
            candidate_depth=3,
            metadata_filter=MetadataFilter(study_design=StudyDesign.RANDOMIZED_TRIAL),
        )
        assert len(filtered.hits) == 2
        assert all(
            h.record.metadata["derived"]["study_design"] == StudyDesign.RANDOMIZED_TRIAL.value
            for h in filtered.hits
        )
        assert filtered.inspected_records == 10
        assert "filtered_lexical_scan=full" in filtered.coverage_label
        assert filtered.hits[0].metadata["lexical_bounded"] is False
        assert filtered.hits[0].metadata["semantic_bounded"] is True
        assert filtered.hits[0].metadata["semantic_candidates_evaluated"] <= 3


# 5. Malformed first record does not allow normalized duplicate ID to pass later
def test_duplicate_normalized_id_rejected_even_when_first_record_is_malformed(
    tmp_path: Path,
) -> None:
    dataset: dict[str, Any] = {
        "dataset_name": "Malformed First Duplicate Test",
        "records": [
            {
                "record_id": "SYN001",
                "pmid": "99999999",
                "source_type": "synthetic",
                "title": "Malformed first record",
                "publication_year": 2022,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Enrolled 100 adults.",
            },
            {
                "record_id": "  syn001  ",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Valid-looking duplicate record",
                "publication_year": 2022,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "Enrolled 100 adults.",
            },
        ],
    }
    path = tmp_path / "malformed_first_dupe.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    report = load_synthetic_dataset(path)
    assert report.total_loaded == 2
    assert report.accepted_count == 0
    assert report.rejected_count == 2
    assert "pmid=null" in report.rejected_records[0]["error"]
    assert "Duplicate record_id" in report.rejected_records[1]["error"]
