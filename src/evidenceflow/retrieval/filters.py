"""Deterministic structured metadata filters independent of semantic scores."""

from collections.abc import Sequence

from evidenceflow.retrieval.models import MetadataFilter
from evidenceflow.schemas import SourceRecord


def _match_optional_range(
    value: int | None,
    *,
    min_value: int | None,
    max_value: int | None,
    include_missing: bool,
) -> bool:
    if min_value is None and max_value is None:
        return True
    if value is None:
        return include_missing
    if min_value is not None and value < min_value:
        return False
    return not (max_value is not None and value > max_value)


def _match_optional_enum(
    actual_value: object,
    expected_value: str | None,
    *,
    include_missing: bool,
) -> bool:
    if expected_value is None:
        return True
    if actual_value is None:
        return include_missing
    return str(actual_value) == expected_value


def _get_screening_metadata(record: SourceRecord, key: str) -> object:
    """Read derived metadata cleanly while supporting direct top-level test fixtures."""
    derived = record.metadata.get("derived")
    if isinstance(derived, dict) and key in derived:
        return derived.get(key)
    return record.metadata.get(key)


def matches_metadata_filter(record: SourceRecord, criteria: MetadataFilter) -> bool:
    """Return True if a SourceRecord satisfies all deterministic metadata criteria."""
    if criteria.source_type is not None and record.source_type is not criteria.source_type:
        return False

    if not _match_optional_range(
        record.publication_year,
        min_value=criteria.min_publication_year,
        max_value=criteria.max_publication_year,
        include_missing=criteria.include_missing,
    ):
        return False

    if not _match_optional_enum(
        _get_screening_metadata(record, "study_design"),
        criteria.study_design.value if criteria.study_design is not None else None,
        include_missing=criteria.include_missing,
    ):
        return False

    if not _match_optional_enum(
        _get_screening_metadata(record, "human_or_animal"),
        criteria.human_or_animal.value if criteria.human_or_animal is not None else None,
        include_missing=criteria.include_missing,
    ):
        return False

    raw_sample_size = _get_screening_metadata(record, "total_sample_size")
    sample_size = (
        raw_sample_size
        if isinstance(raw_sample_size, int) and not isinstance(raw_sample_size, bool)
        else None
    )
    return _match_optional_range(
        sample_size,
        min_value=criteria.min_sample_size,
        max_value=criteria.max_sample_size,
        include_missing=criteria.include_missing,
    )


def filter_records(
    records: Sequence[SourceRecord],
    criteria: MetadataFilter | None,
) -> list[SourceRecord]:
    """Apply deterministic MetadataFilter without mutating missing values."""
    if criteria is None:
        return list(records)
    return [record for record in records if matches_metadata_filter(record, criteria)]
