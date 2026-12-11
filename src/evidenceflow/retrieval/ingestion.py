"""Deterministic ingestion and validation of local synthetic clinical abstracts."""

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evidenceflow.retrieval.models import IngestionReport
from evidenceflow.schemas import (
    SourceRecord,
    SourceType,
    StudyDesign,
    StudyPopulation,
)

_ENROLLMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Active study-level enrollment: "trial enrolled 240 adults", "this study ... and enrolled 120".
    re.compile(
        r"\b(?:this|the\s+present|our|current)?\s*"
        r"(?:trial|study|cohort|experiment)\s*(?:,\s*which\s+|(?:[a-z-]+\s+){0,8}?)"
        r"(?:enrolled|included|allocated)\s+(?:exactly\s+)?(\d+)\s+"
        r"(?:adults|patients|participants|mice|subjects)\b"
        r"(?!\s+(?:per\s+arm|per\s+group|in\s+each|assigned\b|randomized\s+to|subgroup\b))",
        re.IGNORECASE,
    ),
    # Sentence-initial study enrollment: "Enrolled 120 adults with type 2 diabetes."
    re.compile(
        r"^\s*(?:enrolled|included|allocated)\s+(?:exactly\s+)?(\d+)\s+"
        r"(?:adults|patients|participants|mice|subjects)\b"
        r"(?!\s+(?:per\s+arm|per\s+group|in\s+each|assigned\b|randomized\s+to|subgroup\b))",
        re.IGNORECASE,
    ),
    # Explicit "total of N participants" / "total enrollment of N".
    re.compile(
        r"\b(?:a\s+)?total\s+(?:of\s+)?(\d+)\s+"
        r"(?:adults|patients|participants|mice|subjects)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\btotal\s+(?:sample\s+size|enrollment)\s*(?:of|was|:|=)?\s*(\d+)\b",
        re.IGNORECASE,
    ),
    # Study-level passive equal randomization:
    # "In this ... trial, 320 adults ... were randomized equally".
    re.compile(
        r"\b(?:trial|study|cohort)\s*,\s*(\d+)\s+"
        r"(?:adults|patients|participants|mice|subjects)\b"
        r"(?=[^.]{0,80}\bwere\s+randomized\s+equally\b)",
        re.IGNORECASE,
    ),
)

_AMBIGUOUS_COUNT_CONTEXT_RE = re.compile(
    r"\b(?:screened|subgroup|outcome\s+analysis|primary\s+analysis|sensitivity\s+analysis|"
    r"per\s+arm|per\s+group)\b",
    re.IGNORECASE,
)

_SUBCLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?\n;]+|,\s*(?:while|whereas|although|but)\s+)",
    re.IGNORECASE,
)
_BACKGROUND_LITERATURE_RE = re.compile(
    r"\b(?:"
    r"(?:a\s+|an\s+|the\s+)?(?:previous|prior|earlier|past|published|preceding|existing)\s+"
    r"(?:[a-z0-9-]+\s+){0,4}?"
    r"(?:trials?|stud(?:y|ies)|cohorts?|experiments?|research|reports?|work|models?|data|literature)"
    r"|previously\s+(?:reported|published|shown|demonstrated|conducted)"
    r"|in\s+(?:the\s+)?literature"
    r"|background\s*:"
    r")\b",
    re.IGNORECASE,
)
_CURRENT_STUDY_CUE_RE = re.compile(
    r"\b(?:this|the\s+present|our|current)\s+(?:[a-z-]+\s+){0,4}?"
    r"(?:trial|study|cohort|experiment|analysis|investigation|model|simulation)\b",
    re.IGNORECASE,
)
_BACKGROUND_PHRASE_RE = re.compile(
    r"(?:"
    r"\b(?:unlike|compared\s+(?:with|to)|in\s+contrast\s+to|following|after|based\s+on)\s+"
    r"(?:a\s+|an\s+|the\s+)?(?:previous|prior|earlier|published)\s+[^.;,]+"
    r"|\b(?:a\s+|an\s+|the\s+)?(?:previous|prior|earlier|past|published|preceding|existing)\s+"
    r"(?:[a-z0-9-]+\s+){0,5}?"
    r"(?:trials?|stud(?:y|ies)|cohorts?|experiments?|research|reports?|work|models?|data|"
    r"literature|findings?|mechanisms?)"
    r"(?:\s+(?:involving|enrolling|including|of|in|with)\s+\d+\s+[a-z-]+)?"
    r"(?:\s+(?:enrolled|included|allocated|tested)\s+(?:exactly\s+)?\d+\s+[a-z-]+)?"
    r")",
    re.IGNORECASE,
)
_FUTURE_RESEARCH_RE = re.compile(
    r"\b(?:future|subsequent|further|upcoming|planned)\s+(?:[a-z-]+\s+){0,4}?"
    r"(?:trials?|stud(?:y|ies)|experiments?|models?|research|validation|work)\b",
    re.IGNORECASE,
)
_NON_EXPERIMENTAL_ANIMAL_RE = re.compile(
    r"\b(?:"
    r"(?:without|not)\s+(?:conducting|performing|involving|using)\s+(?:[a-z-]+\s+){0,2}?"
    r"(?:animal|mouse|mice|rat|murine)\s+(?:experiments?|models?|studies|trials?)"
    r"|(?:mouse|rat|murine|animal)-derived\s+[a-z-]+"
    r"|(?:discuss(?:es|ing)?|review(?:s|ing)?|describ(?:es|ing)?|mention(?:s|ing)?)\s+"
    r"(?:[a-z-]+\s+){0,3}?(?:animal|mouse|mice|rat|murine)\s+(?:models?|studies|experiments?)"
    r"|(?:calibrated|derived|obtained|taken)\s+from\s+[^.;]+"
    r")\b",
    re.IGNORECASE,
)
_NO_HUMAN_RE = re.compile(
    r"\b(?:does\s+not|did\s+not|not|no|without|zero)\s+"
    r"(?:involve|involved|include|included|enroll|enrolled|report|reported)?\s*"
    r"human(?:\s+(?:participants|subjects|patients|cardiovascular\s+events|events))?\b",
    re.IGNORECASE,
)
_HUMAN_SUBJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Active enrollment/assignment of human subjects.
    re.compile(
        r"\b(?:enrolled|included|recruited|randomized|allocated|assigned|evaluated|studied)\s+"
        r"(?:exactly\s+)?(?:\d+\s+)?(?:adult\s+)?(?:adults|patients|participants|volunteers|"
        r"human\s+(?:participants|subjects|patients))\b",
        re.IGNORECASE,
    ),
    # Passive enrollment/randomization of human subjects.
    re.compile(
        r"\b\d+\s+(?:adult\s+)?(?:adults|patients|participants|volunteers|"
        r"human\s+(?:participants|subjects|patients))\b[^.]{0,60}"
        r"\b(?:were|was)\s+(?:enrolled|included|randomized|allocated|assigned|recruited|studied)\b",
        re.IGNORECASE,
    ),
    # Explicit current study/trial conducted in adults/patients/humans (not prior literature).
    re.compile(
        r"\b(?:this|the\s+present|our)\s+(?:[a-z-]+\s+){0,4}?"
        r"(?:trial|study|cohort)\b[^.]{0,80}\b(?:in|among)\s+"
        r"(?:adults|patients|humans|human\s+(?:participants|subjects))\b",
        re.IGNORECASE,
    ),
)
_ANIMAL_SUBJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Active enrollment/allocation/treatment of animal subjects.
    re.compile(
        r"\b(?:enrolled|included|allocated|randomized|assigned|treated|exposed|fed|"
        r"administered|studied|used|evaluated|tested|injected|housed)\s+"
        r"(?:exactly\s+)?(?:\d+\s+)?(?:[a-z-]+\s+){0,2}?"
        r"(?:mice|mouse|rats?|animals?|rodents?|pigs|dogs)\b",
        re.IGNORECASE,
    ),
    # Passive allocation/randomization of animal subjects.
    re.compile(
        r"\b(?:\d+\s+)?(?:[a-z-]+\s+){0,2}?"
        r"(?:mice|mouse|rats?|animals?|rodents?|pigs|dogs)\s+"
        r"(?:were|was)\s+(?:enrolled|included|allocated|randomized|assigned|treated|"
        r"exposed|studied|divided|housed)\b",
        re.IGNORECASE,
    ),
    # Affirmative animal model / animal experiment for the current study.
    re.compile(
        r"\b(?:this|the\s+present|our)\s+(?:[a-z-]+\s+){0,4}?"
        r"(?:mouse|rat|murine|animal|rodent|porcine|canine)\s+"
        r"(?:experiment|study|trial|model)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:in|using|alongside)\s+(?:a\s+|an\s+)?"
        r"(?:mouse|rat|murine|animal|rodent|porcine|canine)\s+model\b",
        re.IGNORECASE,
    ),
)

_CORE_RECORD_FIELDS: frozenset[str] = frozenset(
    {
        "record_id",
        "pmid",
        "source_type",
        "title",
        "publication_year",
        "abstract",
        "source_url",
    }
)


_OBSERVATIONAL_POSTHOC_RE = re.compile(
    r"\b(?:"
    r"propensity[-\s](?:match(?:ed|ing)|score)"
    r"|(?:participants|patients|subjects|individuals)\s+were\s+not\s+randomized"
    r"|users?\s+(?:and|versus|vs\.?)\s+non[-\s]?users?\b[^.;]{0,100}"
    r"(?:propensity|proportional\s+hazards|multivariable|adjusted|baseline|cohort|observational)"
    r"|(?:propensity|proportional\s+hazards|multivariable)\b[^.;]{0,100}"
    r"users?\s+(?:and|versus|vs\.?)\s+non[-\s]?users?"
    r"|(?:used|using|received|taking)\s+[a-z0-9-]+\s+at\s+baseline\b[^.;]{0,80}"
    r"\b(?:non[-\s]?users|propensity|multivariable|retrospective|observational)"
    r"|(?:retrospective|observational)\s+(?:cohort|study|analysis)"
    r")\b",
    re.IGNORECASE,
)


def _derive_study_design(
    raw_design: object,
    publication_types: list[str],
    abstract: str | None = None,
) -> StudyDesign | None:
    """Derive StudyDesign deterministically, rejecting parent-RCT tags when observational."""
    if raw_design is not None:
        return StudyDesign(str(raw_design))
    if abstract:
        current_text = ". ".join(_current_study_sentences(abstract))
        if current_text and _OBSERVATIONAL_POSTHOC_RE.search(current_text):
            return StudyDesign.OBSERVATIONAL
    lowered = {ptype.strip().lower() for ptype in publication_types}
    if "randomized controlled trial" in lowered:
        return StudyDesign.RANDOMIZED_TRIAL
    if "observational study" in lowered:
        return StudyDesign.OBSERVATIONAL
    return None


def _current_study_sentences(abstract: str) -> list[str]:
    """Return clauses attributable to the current study, excluding background/future mentions."""
    current_clauses: list[str] = []
    for raw_clause in _SUBCLAUSE_SPLIT_RE.split(abstract):
        clause = raw_clause.strip()
        if not clause:
            continue
        if _BACKGROUND_LITERATURE_RE.search(clause) and not _CURRENT_STUDY_CUE_RE.search(clause):
            continue
        if _FUTURE_RESEARCH_RE.search(clause) and not _CURRENT_STUDY_CUE_RE.search(clause):
            continue
        cleaned = _BACKGROUND_PHRASE_RE.sub(" ", clause)
        cleaned = _FUTURE_RESEARCH_RE.sub(" ", cleaned)
        cleaned = " ".join(cleaned.split())
        if not cleaned:
            continue
        current_clauses.append(cleaned)
    return current_clauses


def _derive_human_or_animal(
    raw_pop: object,
    abstract: str | None,
) -> StudyPopulation | None:
    """Derive StudyPopulation only from affirmative current-study subject evidence.

    Generic mentions, background literature, future research, and incidental animal
    references do not trigger HUMAN or ANIMAL, and absence of humans never implies ANIMAL.
    """
    if raw_pop is not None:
        return StudyPopulation(str(raw_pop))
    if abstract is None:
        return None

    current_text = ". ".join(_current_study_sentences(abstract))
    if not current_text:
        return None

    scrubbed = _NO_HUMAN_RE.sub(" ", current_text)
    scrubbed = _NON_EXPERIMENTAL_ANIMAL_RE.sub(" ", scrubbed)
    has_human = any(pattern.search(scrubbed) for pattern in _HUMAN_SUBJECT_PATTERNS)
    has_animal = any(pattern.search(scrubbed) for pattern in _ANIMAL_SUBJECT_PATTERNS)

    if has_animal and has_human:
        return StudyPopulation.MIXED
    if has_animal:
        return StudyPopulation.ANIMAL
    if has_human:
        return StudyPopulation.HUMAN
    return None


def _derive_sample_size(raw_size: object, abstract: str | None) -> int | None:
    """Extract current-study total enrollment only when unambiguous; preserve missing as None."""
    if raw_size is not None:
        if isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size < 0:
            raise ValueError("total_sample_size must be a non-negative integer.")
        return raw_size
    if abstract is None:
        return None

    candidates: set[int] = set()
    for sentence in _current_study_sentences(abstract):
        if _AMBIGUOUS_COUNT_CONTEXT_RE.search(sentence):
            continue
        for pattern in _ENROLLMENT_PATTERNS:
            for match in pattern.finditer(sentence):
                candidates.add(int(match.group(1)))

    if len(candidates) == 1:
        return next(iter(candidates))
    return None


def derive_study_metadata(
    publication_types: list[str],
    abstract: str | None,
    *,
    raw_design: object = None,
    raw_population: object = None,
    raw_sample_size: object = None,
) -> dict[str, Any]:
    """Derive deterministic study_design, human_or_animal, and total_sample_size metadata."""
    study_design = _derive_study_design(raw_design, publication_types, abstract=abstract)
    human_or_animal = _derive_human_or_animal(raw_population, abstract)
    total_sample_size = _derive_sample_size(raw_sample_size, abstract)
    return {
        "study_design": study_design.value if study_design is not None else None,
        "human_or_animal": human_or_animal.value if human_or_animal is not None else None,
        "total_sample_size": total_sample_size,
    }


def _validate_and_build_record(
    raw_record: Any,
    *,
    index: int,
    dataset_name: str | None,
) -> SourceRecord:
    """Validate one raw JSON entry and construct a canonical synthetic SourceRecord."""
    if not isinstance(raw_record, dict):
        raise ValueError(f"Record at index {index} must be a JSON object.")

    source_id = raw_record.get("record_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError(f"Record at index {index} is missing a non-empty 'record_id'.")

    raw_source_type = raw_record.get("source_type")
    if raw_source_type != SourceType.SYNTHETIC.value:
        raise ValueError(
            f"Record {source_id!r} must have source_type='synthetic', got {raw_source_type!r}."
        )

    if raw_record.get("pmid") is not None:
        raise ValueError(
            f"Synthetic record {source_id!r} must have pmid=null; never invent a PMID."
        )

    if raw_record.get("source_url") is not None:
        raise ValueError(f"Synthetic record {source_id!r} must not invent a real source_url.")

    raw_pub_types = raw_record.get("publication_types", [])
    if not isinstance(raw_pub_types, list) or not all(
        isinstance(item, str) and item.strip() for item in raw_pub_types
    ):
        raise ValueError(f"Record {source_id!r} has invalid 'publication_types'.")
    publication_types = [item.strip() for item in raw_pub_types]

    abstract = raw_record.get("abstract")
    if abstract is not None and not isinstance(abstract, str):
        raise ValueError(f"Record {source_id!r} 'abstract' must be a string or null.")

    original_metadata: dict[str, Any] = {
        "pmid": None,
        "publication_types": publication_types,
    }
    for key, value in raw_record.items():
        if key not in _CORE_RECORD_FIELDS and key != "publication_types":
            original_metadata[key] = value

    derived_metadata = derive_study_metadata(
        publication_types,
        abstract,
        raw_design=raw_record.get("study_design"),
        raw_population=raw_record.get("human_or_animal"),
        raw_sample_size=raw_record.get("total_sample_size"),
    )

    metadata: dict[str, Any] = {
        "pmid": None,
        "is_synthetic": True,
        "original": original_metadata,
        "derived": derived_metadata,
    }
    if dataset_name:
        metadata["dataset_name"] = dataset_name

    return SourceRecord(
        source_id=source_id,
        source_type=SourceType.SYNTHETIC,
        title=raw_record.get("title"),
        publication_year=raw_record.get("publication_year"),
        abstract=abstract,
        source_url=None,
        metadata=metadata,
    )


def load_synthetic_dataset(
    dataset_path: Path | str,
    *,
    strict: bool = False,
) -> IngestionReport:
    """Load and validate synthetic clinical abstracts from a JSON file.

    Preserves original record IDs, text, and metadata without inventing PMIDs or URLs.
    Rejects malformed or duplicate records (after ID normalization) and reports counts.
    """
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError("Synthetic dataset JSON must be an object containing a 'records' list.")

    dataset_name = payload.get("dataset_name")
    dataset_label = dataset_name if isinstance(dataset_name, str) and dataset_name.strip() else None

    raw_records = payload["records"]
    accepted: list[SourceRecord] = []
    rejected: list[dict[str, Any]] = []
    seen_normalized_ids: set[str] = set()

    for index, raw_record in enumerate(raw_records):
        raw_id = raw_record.get("record_id") if isinstance(raw_record, dict) else None
        display_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
        try:
            if display_id is not None:
                normalized_raw_id = display_id.casefold()
                if normalized_raw_id in seen_normalized_ids:
                    raise ValueError(
                        f"Duplicate record_id {display_id!r} after normalization in dataset."
                    )
                seen_normalized_ids.add(normalized_raw_id)
            record = _validate_and_build_record(
                raw_record,
                index=index,
                dataset_name=dataset_label,
            )
            accepted.append(record)
        except (ValidationError, ValueError) as exc:
            if strict:
                raise
            rejected.append(
                {
                    "index": index,
                    "record_id": raw_id,
                    "error": str(exc),
                }
            )

    return IngestionReport(
        dataset_path=str(path),
        total_loaded=len(raw_records),
        accepted_count=len(accepted),
        rejected_count=len(rejected),
        rejected_records=rejected,
        records=accepted,
    )
