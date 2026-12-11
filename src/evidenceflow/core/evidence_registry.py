"""Single source-of-truth EvidenceRegistry for provenance and citation resolution."""

import math
from collections.abc import Sequence

from pydantic import Field, HttpUrl, StrictBool, StrictFloat, field_validator, model_validator

from evidenceflow.core.citations import parse_evidence_reference, validate_claim_citations
from evidenceflow.schemas import (
    EligibilityDecision,
    EligibilityStatus,
    EvidenceClaim,
    ExtractedStudyFacts,
    IncludedStudy,
    InterventionRole,
    SourceRecord,
    SourceType,
    StrictSchema,
    StudyDesign,
    StudyPopulation,
)
from evidenceflow.schemas.models import NonEmptyStr, NonNegativeInt, YearInt


class EvidenceTableRow(StrictSchema):
    """Structured screening and provenance row for a single evaluated literature record."""

    source_id: NonEmptyStr
    source_type: SourceType
    is_synthetic: StrictBool
    pmid: NonEmptyStr | None = None
    title: NonEmptyStr
    publication_year: YearInt | None = None
    source_url: HttpUrl | None = None
    study_design: StudyDesign | None = None
    human_or_animal: StudyPopulation | None = None
    total_sample_size: NonNegativeInt | None = None
    decision: EligibilityStatus
    intervention_role: InterventionRole | None = None
    intervention: NonEmptyStr | None = None
    comparator: NonEmptyStr | None = None
    outcome: NonEmptyStr | None = None
    follow_up: NonEmptyStr | None = None
    event_counts: dict[NonEmptyStr, NonNegativeInt] | NonEmptyStr | None = None
    confidence_interval: NonEmptyStr | None = None
    p_value: StrictFloat | NonEmptyStr | None = None
    reasons: list[NonEmptyStr] = Field(default_factory=list)
    missing_fields: list[NonEmptyStr] = Field(default_factory=list)
    evidence_references: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("p_value")
    @classmethod
    def validate_numeric_p_value(cls, value: float | str | None) -> float | str | None:
        """Ensure numeric p-values are finite and fall within [0.0, 1.0]."""
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Numeric p_value must be finite (NaN/Inf are not allowed).")
            if not (0.0 <= value <= 1.0):
                raise ValueError("Numeric p_value must be between 0.0 and 1.0.")
        return value

    @model_validator(mode="after")
    def validate_provenance_consistency(self) -> "EvidenceTableRow":
        """Ensure synthetic rows never carry a PMID or claim live PubMed provenance."""
        if self.is_synthetic and self.pmid is not None:
            raise ValueError("Synthetic EvidenceTableRow entries must not contain a PMID.")
        if self.is_synthetic and self.source_type is not SourceType.SYNTHETIC:
            raise ValueError("Synthetic EvidenceTableRow entries must use source_type='synthetic'.")
        return self


def _record_is_synthetic(record: SourceRecord) -> bool:
    return record.source_type is SourceType.SYNTHETIC or bool(record.metadata.get("is_synthetic"))


def _records_conflict(existing: SourceRecord, incoming: SourceRecord) -> bool:
    return (
        existing.source_type is not incoming.source_type
        or existing.title != incoming.title
        or existing.publication_year != incoming.publication_year
        or existing.abstract != incoming.abstract
        or existing.source_url != incoming.source_url
    )


def _extract_pmid(record: SourceRecord) -> str | None:
    if _record_is_synthetic(record):
        return None
    raw_pmid = record.metadata.get("pmid")
    if isinstance(raw_pmid, str) and raw_pmid.strip():
        return raw_pmid.strip()
    if record.source_id.startswith("PMID:"):
        suffix = record.source_id[5:].strip()
        if suffix:
            return suffix
    return None


class EvidenceRegistry:
    """In-run registry tracking retrieved records, facts, decisions, and grounded citations."""

    def __init__(self, records: Sequence[SourceRecord] = ()) -> None:
        self._records: dict[str, SourceRecord] = {}
        self._facts: dict[str, ExtractedStudyFacts] = {}
        self._decisions: dict[str, EligibilityDecision] = {}
        self._included_ids: list[str] = []
        if records:
            self.register_records(records)

    def register_record(self, record: SourceRecord) -> None:
        """Register a retrieved SourceRecord by source_id, rejecting conflicting duplicates."""
        existing = self._records.get(record.source_id)
        if existing is not None:
            if _records_conflict(existing, record):
                raise ValueError(
                    f"Conflicting duplicate source_id {record.source_id!r} in EvidenceRegistry."
                )
            return
        self._records[record.source_id] = record

    def register_records(self, records: Sequence[SourceRecord]) -> None:
        """Register multiple SourceRecords while enforcing ID provenance uniqueness."""
        for record in records:
            self.register_record(record)

    def get_source(self, source_id: str) -> SourceRecord | None:
        """Return the registered SourceRecord for source_id, or None if absent."""
        return self._records.get(source_id)

    def get_facts(self, source_id: str) -> ExtractedStudyFacts | None:
        """Return attached ExtractedStudyFacts for source_id, or None if not yet screened."""
        return self._facts.get(source_id)

    def get_decision(self, source_id: str) -> EligibilityDecision | None:
        """Return attached EligibilityDecision for source_id, or None if not yet screened."""
        return self._decisions.get(source_id)

    def attach_screening_result(
        self,
        facts: ExtractedStudyFacts,
        decision: EligibilityDecision,
    ) -> IncludedStudy | None:
        """Attach facts and deterministic eligibility decision for a registered source_id."""
        if facts.source_id != decision.source_id:
            raise ValueError(
                f"Mismatched source_id between facts ({facts.source_id!r}) "
                f"and decision ({decision.source_id!r})."
            )
        source_id = facts.source_id
        record = self._records.get(source_id)
        if record is None:
            raise ValueError(
                f"Cannot attach screening result for unregistered source_id {source_id!r}."
            )

        self._facts[source_id] = facts
        self._decisions[source_id] = decision

        if decision.decision is EligibilityStatus.INCLUDE:
            included = IncludedStudy(record=record, facts=facts, decision=decision)
            if source_id not in self._included_ids:
                self._included_ids.append(source_id)
            return included

        if source_id in self._included_ids:
            self._included_ids.remove(source_id)
        return None

    def all_records(self) -> list[SourceRecord]:
        """Return all registered records in registration order."""
        return list(self._records.values())

    def synthetic_records(self) -> list[SourceRecord]:
        """Return only synthetic test-fixture records."""
        return [record for record in self._records.values() if _record_is_synthetic(record)]

    def pubmed_records(self) -> list[SourceRecord]:
        """Return only live PubMed records."""
        return [
            record
            for record in self._records.values()
            if record.source_type is SourceType.PUBMED and not _record_is_synthetic(record)
        ]

    def included_studies(self) -> list[IncludedStudy]:
        """Return validated IncludedStudy bundles exclusively for INCLUDE records."""
        return [
            IncludedStudy(
                record=self._records[sid],
                facts=self._facts[sid],
                decision=self._decisions[sid],
            )
            for sid in self._included_ids
        ]

    def excluded_decisions(self) -> list[EligibilityDecision]:
        """Return EligibilityDecision objects for EXCLUDE records."""
        return [
            decision
            for decision in self._decisions.values()
            if decision.decision is EligibilityStatus.EXCLUDE
        ]

    def needs_review_decisions(self) -> list[EligibilityDecision]:
        """Return EligibilityDecision objects for NEEDS_REVIEW records."""
        return [
            decision
            for decision in self._decisions.values()
            if decision.decision is EligibilityStatus.NEEDS_REVIEW
        ]

    def resolve_citation(self, source_id: str, evidence_reference: str) -> tuple[SourceRecord, str]:
        """Validate evidence_reference against the registered corpus and return its text span."""
        record = self._records.get(source_id)
        if record is None:
            raise ValueError(f"Unknown source_id {source_id!r} in EvidenceRegistry.")

        field_name = parse_evidence_reference(evidence_reference, source_id)
        field_text: str | None = getattr(record, field_name)
        if field_text is None:
            raise ValueError(f"Referenced field {field_name!r} is absent on source {source_id!r}.")
        return record, field_text

    def validate_claims(
        self,
        claims: Sequence[EvidenceClaim],
        *,
        included_only: bool = True,
    ) -> list[str]:
        """Validate all claim citations against registered records and INCLUDE membership."""
        issues = validate_claim_citations(claims, registry=self)
        if not included_only:
            return issues

        included_set = set(self._included_ids)
        for claim in claims:
            for citation in claim.citations:
                if citation.source_id not in included_set:
                    decision = self._decisions.get(citation.source_id)
                    status_label = (
                        decision.decision.value if decision is not None else "unregistered"
                    )
                    issues.append(
                        f"Claim {claim.claim_id!r} cites non-included source "
                        f"{citation.source_id!r} (status={status_label})."
                    )
        return list(dict.fromkeys(issues))

    def build_evidence_table(self) -> list[EvidenceTableRow]:
        """Build structured provenance and screening rows for every screened study."""
        rows: list[EvidenceTableRow] = []
        for source_id, record in self._records.items():
            decision = self._decisions.get(source_id)
            facts = self._facts.get(source_id)
            if decision is None or facts is None:
                continue

            is_syn = _record_is_synthetic(record)
            rows.append(
                EvidenceTableRow(
                    source_id=record.source_id,
                    source_type=record.source_type,
                    is_synthetic=is_syn,
                    pmid=_extract_pmid(record),
                    title=record.title,
                    publication_year=record.publication_year,
                    source_url=record.source_url,
                    study_design=facts.study_design,
                    human_or_animal=facts.human_or_animal,
                    total_sample_size=facts.total_sample_size,
                    decision=decision.decision,
                    intervention_role=decision.intervention_role,
                    intervention=facts.intervention,
                    comparator=facts.comparator,
                    outcome=facts.outcome,
                    follow_up=facts.follow_up,
                    event_counts=(
                        dict(facts.event_counts)
                        if isinstance(facts.event_counts, dict)
                        else facts.event_counts
                    ),
                    confidence_interval=facts.confidence_interval,
                    p_value=facts.p_value,
                    reasons=list(decision.reasons),
                    missing_fields=list(facts.missing_fields),
                    evidence_references=list(decision.evidence_references),
                )
            )
        return rows
