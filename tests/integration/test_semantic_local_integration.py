"""Optional integration test verifying the real local Sentence Transformers model."""

from pathlib import Path

import pytest

from evidenceflow.retrieval import (
    DEFAULT_EMBEDDING_MODEL,
    HybridRetriever,
    SemanticRetriever,
    SentenceTransformerProvider,
    load_synthetic_dataset,
)
from evidenceflow.storage import SQLiteEvidenceStore


def test_real_local_sentence_transformer_retrieval() -> None:
    provider = SentenceTransformerProvider(
        model_name=DEFAULT_EMBEDDING_MODEL,
        local_files_only=True,
    )
    status = provider.status()
    if not status.available:
        pytest.skip(f"Local semantic model unavailable: {status.reason}")

    report = load_synthetic_dataset(Path("data/synthetic_clinical_abstracts.json"))
    semantic = SemanticRetriever(provider)
    with SQLiteEvidenceStore(":memory:") as store:
        store.upsert_records(report.records)
        retriever = HybridRetriever(store, semantic)
        res = retriever.search_topics(
            "laboratory mouse myocardial injury experiment",
            limit=3,
        )

    assert res.semantic_status is not None
    assert res.semantic_status.available is True
    assert res.hits
    assert res.hits[0].record.source_id == "SYN005"
    assert res.hits[0].semantic_score is not None
    assert res.hits[0].lexical_score is not None
