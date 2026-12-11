"""Small CLI demonstration of M2 ingestion, exhaustive screening, and hybrid search."""

import argparse
import json
from pathlib import Path

from evidenceflow.retrieval import (
    DEFAULT_EMBEDDING_MODEL,
    HybridRetriever,
    MetadataFilter,
    SemanticRetriever,
    SentenceTransformerProvider,
    load_synthetic_dataset,
)
from evidenceflow.schemas import StudyDesign
from evidenceflow.storage import SQLiteEvidenceStore


def run_demo(
    dataset_path: Path,
    *,
    query: str = "metformin cardiovascular events type 2 diabetes",
    limit: int = 3,
    local_files_only: bool = True,
) -> dict[str, object]:
    """Run ingestion, exhaustive screening, and hybrid topic search over local records."""
    report = load_synthetic_dataset(dataset_path)
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        semantic = SemanticRetriever(
            SentenceTransformerProvider(
                model_name=DEFAULT_EMBEDDING_MODEL,
                local_files_only=local_files_only,
            )
        )
        retriever = HybridRetriever(store, semantic)

        exhaustive = retriever.screen_exhaustive(
            expected_total_records=report.total_loaded,
        )
        rct_filtered = retriever.screen_exhaustive(
            metadata_filter=MetadataFilter(study_design=StudyDesign.RANDOMIZED_TRIAL),
            expected_total_records=report.total_loaded,
        )
        topic_search = retriever.search_topics(query, limit=limit)
        exact_lookup = retriever.lookup_by_id("SYN001")

    return {
        "ingestion": {
            "dataset_path": report.dataset_path,
            "total_loaded": report.total_loaded,
            "accepted_count": report.accepted_count,
            "rejected_count": report.rejected_count,
            "record_ids": [r.source_id for r in report.records],
        },
        "fts5_active": exhaustive.fts5_active,
        "semantic_status_during_exhaustive": exhaustive.semantic_status,
        "semantic_status": (
            topic_search.semantic_status.model_dump()
            if topic_search.semantic_status is not None
            else None
        ),
        "exhaustive_screening": {
            "coverage_label": exhaustive.coverage_label,
            "is_exhaustive": exhaustive.is_exhaustive,
            "is_complete_coverage": exhaustive.is_complete_coverage,
            "hit_ids": [hit.record.source_id for hit in exhaustive.hits],
        },
        "filtered_rct_screening": {
            "coverage_label": rct_filtered.coverage_label,
            "matched_ids": [hit.record.source_id for hit in rct_filtered.hits],
        },
        "topic_search": {
            "query": topic_search.query,
            "coverage_label": topic_search.coverage_label,
            "result_limit": topic_search.result_limit,
            "is_exhaustive": topic_search.is_exhaustive,
            "hits": [
                {
                    "rank": hit.rank,
                    "source_id": hit.record.source_id,
                    "source_type": hit.record.source_type.value,
                    "publication_year": hit.record.publication_year,
                    "title": hit.record.title,
                    "evidence_reference": hit.evidence_reference,
                    "retrieval_method": hit.retrieval_method.value,
                    "retrieval_score": hit.retrieval_score,
                    "lexical_score": hit.lexical_score,
                    "semantic_score": hit.semantic_score,
                }
                for hit in topic_search.hits
            ],
        },
        "exact_lookup": {
            "source_id": exact_lookup.hits[0].record.source_id if exact_lookup.hits else None,
            "pmid": (
                exact_lookup.hits[0].record.metadata.get("pmid") if exact_lookup.hits else None
            ),
            "source_type": (
                exact_lookup.hits[0].record.source_type.value if exact_lookup.hits else None
            ),
        },
    }


def main() -> None:
    """CLI entry point for M2 local evidence ingestion and retrieval demonstration."""
    parser = argparse.ArgumentParser(description="EvidenceFlow M2 local retrieval demo")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/synthetic_clinical_abstracts.json"),
        help="Path to synthetic clinical abstracts JSON dataset.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="metformin cardiovascular events type 2 diabetes",
        help="Topic search query.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum hits returned for ranked topic search.",
    )
    args = parser.parse_args()
    output = run_demo(args.dataset, query=args.query, limit=args.limit)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
