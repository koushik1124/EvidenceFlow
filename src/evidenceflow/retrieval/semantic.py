"""Local Sentence Transformers + NumPy semantic retrieval with embedding cache."""

import hashlib
import threading
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from evidenceflow.retrieval.models import SemanticStatus
from evidenceflow.schemas import SourceRecord

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for local embedding providers (real SentenceTransformer or test double)."""

    @property
    def model_name(self) -> str:
        """Configured embedding model identifier."""
        ...

    def status(self) -> SemanticStatus:
        """Return availability status and explicit reason if unavailable."""
        ...

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        """Encode a sequence of texts into a 2D float64 NumPy matrix."""
        ...


class SentenceTransformerProvider:
    """Lightweight local Sentence Transformers encoder with explicit unavailable state."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        local_files_only: bool = False,
    ) -> None:
        self._model_name = model_name
        self._local_files_only = local_files_only
        self._model: Any = None
        self._load_error: str | None = None
        self._attempted_load: bool = False
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        """Configured Sentence Transformers model name."""
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """Return True only if the underlying model has actually been loaded."""
        return self._model is not None

    def _ensure_loaded(self) -> None:
        with self._load_lock:
            if self._attempted_load:
                return
            self._attempted_load = True
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self._model_name,
                    device="cpu",
                    local_files_only=self._local_files_only,
                )
            except Exception as exc:  # noqa: BLE001 — capture environment/model load failure cleanly
                self._model = None
                self._load_error = f"{type(exc).__name__}: {exc}"

    def status(self) -> SemanticStatus:
        """Return explicit model availability without fabricating scores."""
        self._ensure_loaded()
        if self._model is not None:
            return SemanticStatus(available=True, model_name=self._model_name)
        return SemanticStatus(
            available=False,
            model_name=self._model_name,
            reason=self._load_error or "Embedding model is unavailable.",
        )

    def encode(self, texts: Sequence[str]) -> NDArray[np.float64]:
        """Encode texts locally on CPU; returns (0, 0) array for empty input."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float64)
        self._ensure_loaded()
        if self._model is None:
            raise RuntimeError(self._load_error or "Embedding model failed to load.")
        embeddings = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float64)


def cosine_similarity_matrix(
    query_vec: NDArray[np.float64],
    doc_matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute cosine similarities safely, handling empty inputs and zero-norm vectors."""
    if doc_matrix.size == 0 or doc_matrix.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)

    query_1d = np.asarray(query_vec, dtype=np.float64).reshape(-1)
    if query_1d.size == 0 or doc_matrix.shape[1] != query_1d.size:
        return np.zeros((doc_matrix.shape[0],), dtype=np.float64)

    query_norm = float(np.linalg.norm(query_1d))
    if query_norm == 0.0 or not np.isfinite(query_norm):
        return np.zeros((doc_matrix.shape[0],), dtype=np.float64)

    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    dots = doc_matrix @ query_1d
    similarities = np.zeros((doc_matrix.shape[0],), dtype=np.float64)
    valid_mask = (doc_norms > 0.0) & np.isfinite(doc_norms)
    similarities[valid_mask] = dots[valid_mask] / (doc_norms[valid_mask] * query_norm)
    return similarities


def _record_text_for_embedding(record: SourceRecord) -> str:
    if record.abstract:
        return f"{record.title}\n\n{record.abstract}"
    return record.title


def _content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_embedding_matrix(
    raw_output: object,
    *,
    expected_count: int,
    expected_dim: int | None,
    label: str,
) -> NDArray[np.float64]:
    """Validate 2D shape, row count, non-zero uniform dimension, and finiteness."""
    try:
        matrix = np.asarray(raw_output, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label} embedding matrix: {exc}") from exc

    if matrix.ndim != 2:
        raise ValueError(f"{label} embeddings must be a 2D matrix, got ndim={matrix.ndim}.")
    if matrix.shape[0] != expected_count:
        raise ValueError(
            f"{label} embedding row count mismatch: expected {expected_count}, "
            f"got {matrix.shape[0]}."
        )
    if matrix.shape[1] < 1:
        raise ValueError(f"{label} embedding dimension must be >= 1, got {matrix.shape[1]}.")
    if expected_dim is not None and matrix.shape[1] != expected_dim:
        raise ValueError(
            f"{label} embedding dimension mismatch: expected {expected_dim}, got {matrix.shape[1]}."
        )
    if not bool(np.all(np.isfinite(matrix))):
        raise ValueError(f"{label} embeddings contain non-finite values (NaN/Inf).")
    return matrix


class SemanticRetriever:
    """Cached NumPy cosine-similarity retriever backed by an EmbeddingProvider."""

    def __init__(self, provider: EmbeddingProvider | None = None) -> None:
        self._provider: EmbeddingProvider = provider or SentenceTransformerProvider()
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[str, NDArray[np.float64]]] = {}
        self._embedding_dim: int | None = None

    @property
    def cache_size(self) -> int:
        """Number of cached document embeddings currently held in memory."""
        with self._lock:
            return len(self._cache)

    @property
    def embedding_dim(self) -> int | None:
        """Validated embedding dimensionality established by cached vectors."""
        with self._lock:
            return self._embedding_dim

    def status(self) -> SemanticStatus:
        """Report underlying embedding provider availability."""
        return self._provider.status()

    def _ensure_corpus_embeddings(
        self,
        records: Sequence[SourceRecord],
    ) -> list[tuple[SourceRecord, NDArray[np.float64]]]:
        """Encode only uncached/modified records without holding the cache lock during inference."""
        missing_records: list[tuple[SourceRecord, str, str]] = []
        with self._lock:
            expected_dim = self._embedding_dim
            for record in records:
                text = _record_text_for_embedding(record)
                digest = _content_digest(text)
                cached = self._cache.get(record.source_id)
                if cached is None or cached[0] != digest:
                    missing_records.append((record, text, digest))

        if missing_records:
            raw_encoded = self._provider.encode([item[1] for item in missing_records])
            validated = _validate_embedding_matrix(
                raw_encoded,
                expected_count=len(missing_records),
                expected_dim=expected_dim,
                label="corpus",
            )
            with self._lock:
                if self._embedding_dim is not None and validated.shape[1] != self._embedding_dim:
                    raise ValueError(
                        f"corpus embedding dimension mismatch: expected {self._embedding_dim}, "
                        f"got {validated.shape[1]}."
                    )
                self._embedding_dim = int(validated.shape[1])
                for idx, (record, _, digest) in enumerate(missing_records):
                    self._cache[record.source_id] = (digest, validated[idx].copy())

        with self._lock:
            return [(record, self._cache[record.source_id][1]) for record in records]

    def search(
        self,
        query: str,
        records: Sequence[SourceRecord],
        *,
        limit: int = 10,
    ) -> tuple[list[tuple[SourceRecord, float]], SemanticStatus]:
        """Rank records by cosine similarity; never fabricates scores or caches bad vectors."""
        sem_status = self._provider.status()
        if not sem_status.available:
            return [], sem_status

        if limit < 1 or not query.strip() or not records:
            return [], sem_status

        try:
            corpus_pairs = self._ensure_corpus_embeddings(records)
            with self._lock:
                target_dim = self._embedding_dim
            raw_query = self._provider.encode([query])
            query_matrix = _validate_embedding_matrix(
                raw_query,
                expected_count=1,
                expected_dim=target_dim,
                label="query",
            )
        except Exception as exc:  # noqa: BLE001 — degrade explicitly without fake scores
            return [], SemanticStatus(
                available=False,
                model_name=sem_status.model_name,
                reason=f"{type(exc).__name__}: {exc}",
            )

        doc_matrix = np.vstack([vec for _, vec in corpus_pairs])
        scores = cosine_similarity_matrix(query_matrix[0], doc_matrix)

        scored = [(corpus_pairs[idx][0], float(scores[idx])) for idx in range(len(corpus_pairs))]
        scored.sort(key=lambda item: (-item[1], item[0].source_id))
        return scored[:limit], sem_status
