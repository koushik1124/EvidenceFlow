"""Citation provenance validation boundary against source records or Evidence Registry.

Supported evidence reference format:
    ``<source_id>:<field>`` where ``<field>`` is one of ``title`` or ``abstract``.
"""

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from evidenceflow.schemas import EvidenceCitation, EvidenceClaim, SourceRecord

SUPPORTED_REFERENCE_FIELDS: frozenset[str] = frozenset({"title", "abstract"})


@runtime_checkable
class EvidenceRegistryProtocol(Protocol):
    """Lookup protocol verifying source and citation provenance."""

    def get_source(self, source_id: str) -> SourceRecord | None:
        """Return the stored SourceRecord for source_id, or None if absent."""
        ...


def parse_evidence_reference(evidence_reference: str, expected_source_id: str) -> str:
    """Parse ``<source_id>:<field>`` and return the validated field name.

    Raises ValueError if the reference format is invalid, references a different
    source_id, or targets an unsupported field.
    """
    ref_source_id, separator, field_name = evidence_reference.rpartition(":")
    if not separator or not ref_source_id or not field_name:
        raise ValueError(
            f"Malformed evidence_reference {evidence_reference!r}; expected '<source_id>:<field>'."
        )
    if ref_source_id != expected_source_id:
        raise ValueError(
            f"evidence_reference {evidence_reference!r} does not match "
            f"citation source_id {expected_source_id!r}."
        )
    if field_name not in SUPPORTED_REFERENCE_FIELDS:
        supported = ", ".join(sorted(SUPPORTED_REFERENCE_FIELDS))
        raise ValueError(
            f"Unsupported reference field {field_name!r} in {evidence_reference!r}; "
            f"supported fields: {supported}."
        )
    return field_name


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _verify_citation_against_lookup(
    claim_id: str,
    citation: EvidenceCitation,
    lookup: Callable[[str], SourceRecord | None],
    source_label: str,
) -> list[str]:
    issues: list[str] = []
    try:
        field_name = parse_evidence_reference(citation.evidence_reference, citation.source_id)
    except ValueError as exc:
        issues.append(f"Claim {claim_id!r}: {exc}")
        return issues

    record = lookup(citation.source_id)
    if record is None:
        issues.append(
            f"Claim {claim_id!r} cites unknown source_id {citation.source_id!r} ({source_label})."
        )
        return issues

    field_text: str | None = getattr(record, field_name)
    if field_text is None:
        issues.append(
            f"Claim {claim_id!r} references absent field {field_name!r} "
            f"on source {citation.source_id!r} ({source_label})."
        )
        return issues

    if citation.quoted_text is not None:
        normalized_quote = _normalize_whitespace(citation.quoted_text)
        normalized_field = _normalize_whitespace(field_text)
        if normalized_quote not in normalized_field:
            issues.append(
                f"Claim {claim_id!r} quoted_text for {citation.evidence_reference!r} "
                f"was not found in {field_name!r} ({source_label})."
            )
    return issues


def validate_claim_citations(
    claims: Sequence[EvidenceClaim],
    *,
    records: Sequence[SourceRecord] | None = None,
    registry: EvidenceRegistryProtocol | None = None,
) -> list[str]:
    """Validate structured claim citations against supplied records and/or an EvidenceRegistry.

    Enforces source existence, ``<source_id>:<field>`` format, field presence, and
    exact-field quote matching consistently across both lookup paths.
    """
    if records is None and registry is None:
        raise ValueError("At least one of records or registry must be provided.")

    records_by_id = (
        {record.source_id: record for record in records} if records is not None else None
    )
    issues: list[str] = []

    for claim in claims:
        for citation in claim.citations:
            if records_by_id is not None:
                issues.extend(
                    _verify_citation_against_lookup(
                        claim.claim_id,
                        citation,
                        records_by_id.get,
                        "records",
                    )
                )
            if registry is not None:
                issues.extend(
                    _verify_citation_against_lookup(
                        claim.claim_id,
                        citation,
                        registry.get_source,
                        "EvidenceRegistry",
                    )
                )

    return issues
