"""SQLite storage and FTS5 lexical retrieval for EvidenceFlow."""

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from evidenceflow.schemas import SourceRecord, SourceType

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _detect_fts5_support(conn: sqlite3.Connection) -> bool:
    """Probe SQLite compile options and virtual table creation for FTS5 support."""
    try:
        conn.execute("CREATE VIRTUAL TABLE temp._fts5_probe USING fts5(content)")
        conn.execute("DROP TABLE temp._fts5_probe")
        return True
    except sqlite3.Error:
        return False


def _build_fts5_match_expression(query: str) -> str | None:
    """Convert raw user query text into a safe FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(query.lower())
    if not tokens:
        return None
    deduped = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{token}"' for token in deduped)


class SQLiteEvidenceStore:
    """SQLite persistence store with explicit FTS5 lexical indexing."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        enable_fts5: bool = True,
        timeout_seconds: float = 30.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        self.db_path = str(db_path)
        self.timeout_seconds = timeout_seconds
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=self.timeout_seconds)
        self._conn.row_factory = sqlite3.Row
        busy_ms = int(self.timeout_seconds * 1000)
        self._conn.execute(f"PRAGMA busy_timeout = {busy_ms}")
        self.fts5_active: bool = enable_fts5 and _detect_fts5_support(self._conn)
        self.lexical_backend: str = "fts5" if self.fts5_active else "like_fallback"
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> "SQLiteEvidenceStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS source_records (
                    source_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    publication_year INTEGER,
                    abstract TEXT,
                    source_url TEXT,
                    retrieved_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            if self.fts5_active:
                fts_existed = (
                    self._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'source_records_fts'"
                    ).fetchone()
                    is not None
                )
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS source_records_fts USING fts5(
                        source_id UNINDEXED,
                        title,
                        abstract
                    )
                    """
                )
                if self._fts_needs_sync(fts_existed=fts_existed):
                    self._rebuild_fts_index_unlocked()

    def _fts_needs_sync(self, *, fts_existed: bool) -> bool:
        if not fts_existed:
            return self.count_records() > 0
        base_count = self.count_records()
        fts_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM source_records_fts").fetchone()
        fts_count = int(fts_row["cnt"]) if fts_row is not None else 0
        if base_count != fts_count:
            return True
        missing_row = self._conn.execute(
            """
            SELECT 1 FROM source_records AS r
            WHERE NOT EXISTS (
                SELECT 1 FROM source_records_fts AS f WHERE f.source_id = r.source_id
            )
            LIMIT 1
            """
        ).fetchone()
        return missing_row is not None

    def _rebuild_fts_index_unlocked(self) -> int:
        self._conn.execute("DELETE FROM source_records_fts")
        self._conn.execute(
            """
            INSERT INTO source_records_fts (source_id, title, abstract)
            SELECT source_id, title, COALESCE(abstract, '')
            FROM source_records
            ORDER BY source_id ASC
            """
        )
        return self.count_records()

    def rebuild_fts_index(self) -> int:
        """Idempotently rebuild the FTS5 index from all rows in source_records."""
        if not self.fts5_active:
            return 0
        with self._conn:
            return self._rebuild_fts_index_unlocked()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SourceRecord:
        metadata: dict[str, Any] = json.loads(row["metadata_json"])
        return SourceRecord(
            source_id=row["source_id"],
            source_type=SourceType(row["source_type"]),
            title=row["title"],
            publication_year=row["publication_year"],
            abstract=row["abstract"],
            source_url=row["source_url"],
            retrieved_at=datetime.fromisoformat(row["retrieved_at"]),
            metadata=metadata,
        )

    def upsert_records(self, records: Sequence[SourceRecord]) -> int:
        """Insert or update records idempotently without creating duplicates."""
        with self._conn:
            for record in records:
                self._conn.execute(
                    """
                    INSERT INTO source_records (
                        source_id,
                        source_type,
                        title,
                        publication_year,
                        abstract,
                        source_url,
                        retrieved_at,
                        metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id) DO UPDATE SET
                        source_type = excluded.source_type,
                        title = excluded.title,
                        publication_year = excluded.publication_year,
                        abstract = excluded.abstract,
                        source_url = excluded.source_url,
                        retrieved_at = excluded.retrieved_at,
                        metadata_json = excluded.metadata_json
                    """,
                    (
                        record.source_id,
                        record.source_type.value,
                        record.title,
                        record.publication_year,
                        record.abstract,
                        str(record.source_url) if record.source_url is not None else None,
                        record.retrieved_at.isoformat(),
                        json.dumps(record.metadata, sort_keys=True, ensure_ascii=False),
                    ),
                )
                if self.fts5_active:
                    self._conn.execute(
                        "DELETE FROM source_records_fts WHERE source_id = ?",
                        (record.source_id,),
                    )
                    self._conn.execute(
                        """
                        INSERT INTO source_records_fts (source_id, title, abstract)
                        VALUES (?, ?, ?)
                        """,
                        (record.source_id, record.title, record.abstract or ""),
                    )
        return len(records)

    def count_records(self) -> int:
        """Return total number of stored SourceRecord rows."""
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM source_records").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_record(self, source_id: str) -> SourceRecord | None:
        """Retrieve a single SourceRecord by exact source_id."""
        if not source_id.strip():
            return None
        row = self._conn.execute(
            "SELECT * FROM source_records WHERE source_id = ?",
            (source_id.strip(),),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_source(self, source_id: str) -> SourceRecord | None:
        """EvidenceRegistry protocol implementation backed by SQLite storage."""
        return self.get_record(source_id)

    def list_all_records(self) -> list[SourceRecord]:
        """Return all stored records ordered deterministically by source_id."""
        rows = self._conn.execute("SELECT * FROM source_records ORDER BY source_id ASC").fetchall()
        return [self._row_to_record(row) for row in rows]

    def search_lexical(self, query: str, *, limit: int = 10) -> list[tuple[SourceRecord, float]]:
        """Run lexical search over indexed title and abstract text.

        Uses SQLite FTS5 BM25 when active; falls back explicitly to simple token
        matching only when FTS5 is unavailable (never masquerading as FTS5).
        """
        if limit < 1 or not query.strip() or self.count_records() == 0:
            return []

        tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(query.lower())))
        if not tokens:
            return []

        if self.fts5_active:
            match_expr = _build_fts5_match_expression(query)
            if match_expr is None:
                return []
            rows = self._conn.execute(
                """
                SELECT r.*, -bm25(source_records_fts) AS lexical_score
                FROM source_records_fts AS f
                JOIN source_records AS r ON r.source_id = f.source_id
                WHERE source_records_fts MATCH ?
                ORDER BY bm25(source_records_fts) ASC, r.source_id ASC
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            return [
                (self._row_to_record(row), max(1e-6, float(row["lexical_score"]))) for row in rows
            ]

        # Explicit token-boundary fallback when FTS5 is unavailable.
        scored: list[tuple[SourceRecord, float]] = []
        for record in self.list_all_records():
            haystack = f"{record.title} {record.abstract or ''}".lower()
            haystack_tokens = set(_FTS_TOKEN_RE.findall(haystack))
            hits = sum(1 for token in tokens if token in haystack_tokens)
            if hits > 0:
                scored.append((record, float(hits) / float(len(tokens))))
        scored.sort(key=lambda item: (-item[1], item[0].source_id))
        return scored[:limit]
