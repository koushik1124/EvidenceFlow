"""Retrieval layer boundary (synthetic dataset ingestion, PubMed, filtering, hybrid search)."""

from evidenceflow.retrieval.filters import filter_records, matches_metadata_filter
from evidenceflow.retrieval.hybrid import DEFAULT_CANDIDATE_DEPTH, DEFAULT_RRF_K, HybridRetriever
from evidenceflow.retrieval.ingestion import derive_study_metadata, load_synthetic_dataset
from evidenceflow.retrieval.models import (
    IngestionReport,
    LocalRetrievalResponse,
    MetadataFilter,
    PubMedRetrievalReport,
    PubMedSearchQuery,
    RetrievalMethod,
    RetrievalMode,
    RetrievedHit,
    SemanticStatus,
)
from evidenceflow.retrieval.pubmed import (
    DEFAULT_EUTILS_BASE_URL,
    TRANSIENT_HTTP_STATUS_CODES,
    PubMedClient,
    PubMedDispatchTransport,
    PubMedError,
    PubMedParseError,
    PubMedRequestError,
    PubMedTransientError,
    build_pubmed_query,
    parse_efetch_xml,
    parse_esearch_xml,
)
from evidenceflow.retrieval.semantic import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    SemanticRetriever,
    SentenceTransformerProvider,
    cosine_similarity_matrix,
)

__all__ = [
    "DEFAULT_CANDIDATE_DEPTH",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_EUTILS_BASE_URL",
    "DEFAULT_RRF_K",
    "EmbeddingProvider",
    "HybridRetriever",
    "IngestionReport",
    "LocalRetrievalResponse",
    "MetadataFilter",
    "PubMedClient",
    "PubMedDispatchTransport",
    "PubMedError",
    "PubMedParseError",
    "PubMedRequestError",
    "PubMedRetrievalReport",
    "PubMedSearchQuery",
    "PubMedTransientError",
    "RetrievalMethod",
    "RetrievalMode",
    "RetrievedHit",
    "SemanticRetriever",
    "SemanticStatus",
    "SentenceTransformerProvider",
    "TRANSIENT_HTTP_STATUS_CODES",
    "build_pubmed_query",
    "cosine_similarity_matrix",
    "derive_study_metadata",
    "filter_records",
    "load_synthetic_dataset",
    "matches_metadata_filter",
    "parse_efetch_xml",
    "parse_esearch_xml",
]
