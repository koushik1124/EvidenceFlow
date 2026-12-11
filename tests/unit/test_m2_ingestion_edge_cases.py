"""Focused regression tests for background-literature filtering in ingestion."""

import json
from pathlib import Path

from evidenceflow.retrieval import load_synthetic_dataset
from evidenceflow.schemas import StudyPopulation

DATASET_PATH = Path("data/synthetic_clinical_abstracts.json")


def _write_temp_dataset(tmp_path: Path, name: str, records: list[dict[str, object]]) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps({"dataset_name": "Edge Cases", "records": records}),
        encoding="utf-8",
    )
    return path


def test_sample_size_ignores_background_literature_enrollments(tmp_path: Path) -> None:
    path = _write_temp_dataset(
        tmp_path,
        "bg_sample_sizes.json",
        [
            {
                "record_id": "PREV_TRIAL_ONLY",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Metformin cardiovascular outcomes evaluation",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "A previous trial enrolled 500 adults with type 2 diabetes. "
                    "The present study evaluates metformin cardiovascular outcomes."
                ),
            },
            {
                "record_id": "PREV_TOTAL_PARTICIPANTS",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Total in previous study",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "A previous study had a total of 300 participants. "
                    "This follow-up analysis did not state its own sample size."
                ),
            },
            {
                "record_id": "EARLIER_SAMPLE_SIZE",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Earlier research sample size",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Earlier research reported a total sample size of 250. "
                    "Our study examines biomarker pathways without stating cohort size."
                ),
            },
            {
                "record_id": "PREV_AND_CURRENT_ENROLLMENT",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Previous trial plus current trial enrollment",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "A previous trial enrolled 500 adults with type 2 diabetes. "
                    "The present trial enrolled 140 adults with type 2 diabetes."
                ),
            },
            {
                "record_id": "EXPLICIT_STRUCTURED_SIZE",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Explicit structured metadata preserved",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "total_sample_size": 175,
                "abstract": "A previous trial enrolled 500 adults with type 2 diabetes.",
            },
        ],
    )

    report = load_synthetic_dataset(path)
    sizes = {r.source_id: r.metadata["derived"]["total_sample_size"] for r in report.records}
    assert sizes == {
        "PREV_TRIAL_ONLY": None,
        "PREV_TOTAL_PARTICIPANTS": None,
        "EARLIER_SAMPLE_SIZE": None,
        "PREV_AND_CURRENT_ENROLLMENT": 140,
        "EXPLICIT_STRUCTURED_SIZE": 175,
    }


def test_population_ignores_background_human_and_animal_literature(tmp_path: Path) -> None:
    path = _write_temp_dataset(
        tmp_path,
        "bg_populations.json",
        [
            {
                "record_id": "COMP_WITH_PREV_HUMAN",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Computational clearance model",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Previous studies enrolled 150 adults with diabetes. "
                    "This computational study evaluates metformin clearance."
                ),
            },
            {
                "record_id": "HUMAN_RCT_WITH_PREV_MOUSE",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Human RCT mentioning mouse background",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "This randomized clinical trial enrolled 200 adults. "
                    "Previous mouse experiments suggested a possible mechanism."
                ),
            },
            {
                "record_id": "ANIMAL_WITH_PREV_HUMAN",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Animal experiment mentioning prior human trials",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Previous human trials enrolled 300 patients with diabetes. "
                    "This experiment randomly allocated 48 rats to metformin or vehicle."
                ),
            },
            {
                "record_id": "COMP_WITH_BOTH_BG",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Simulation citing human and animal background",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "Earlier clinical studies enrolled 200 patients and prior animal studies "
                    "tested 60 mice. This computational simulation models PK/PD dynamics."
                ),
            },
            {
                "record_id": "GENUINE_HUMAN",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Genuine human trial",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": "This clinical trial enrolled 180 adults with type 2 diabetes.",
            },
            {
                "record_id": "GENUINE_ANIMAL",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Genuine animal trial",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": "This laboratory experiment allocated 60 mice to drug or vehicle.",
            },
            {
                "record_id": "GENUINE_MIXED",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Genuine mixed population",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This translational study enrolled 90 adult patients and "
                    "allocated 40 mice in parallel."
                ),
            },
        ],
    )

    report = load_synthetic_dataset(path)
    pops = {r.source_id: r.metadata["derived"]["human_or_animal"] for r in report.records}
    assert pops == {
        "COMP_WITH_PREV_HUMAN": None,
        "HUMAN_RCT_WITH_PREV_MOUSE": StudyPopulation.HUMAN.value,
        "ANIMAL_WITH_PREV_HUMAN": StudyPopulation.ANIMAL.value,
        "COMP_WITH_BOTH_BG": None,
        "GENUINE_HUMAN": StudyPopulation.HUMAN.value,
        "GENUINE_ANIMAL": StudyPopulation.ANIMAL.value,
        "GENUINE_MIXED": StudyPopulation.MIXED.value,
    }


def test_supplied_synthetic_dataset_preserves_sample_sizes_and_populations() -> None:
    report = load_synthetic_dataset(DATASET_PATH)
    derived = {r.source_id: r.metadata["derived"] for r in report.records}
    assert {k: v["total_sample_size"] for k, v in derived.items()} == {
        "SYN001": 240,
        "SYN002": 320,
        "SYN003": None,
        "SYN004": 180,
        "SYN005": 80,
        "SYN006": 50,
        "SYN007": 600,
        "SYN008": 160,
    }
    assert {k: v["human_or_animal"] for k, v in derived.items()} == {
        "SYN001": StudyPopulation.HUMAN.value,
        "SYN002": StudyPopulation.HUMAN.value,
        "SYN003": StudyPopulation.HUMAN.value,
        "SYN004": StudyPopulation.HUMAN.value,
        "SYN005": StudyPopulation.ANIMAL.value,
        "SYN006": StudyPopulation.HUMAN.value,
        "SYN007": StudyPopulation.HUMAN.value,
        "SYN008": StudyPopulation.HUMAN.value,
    }


def test_same_sentence_background_does_not_contaminate_current_study(tmp_path: Path) -> None:
    path = _write_temp_dataset(
        tmp_path,
        "same_sentence_attribution.json",
        [
            {
                "record_id": "SAME_SENT_ENROLL_WHILE",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Previous trial vs our trial in one sentence",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "A previous trial enrolled 500 adults, while our trial enrolled 140 adults."
                ),
            },
            {
                "record_id": "SAME_SENT_MOUSE_INFORMED",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Mouse experiments informed this human trial",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "Previous mouse experiments informed this human trial, "
                    "which enrolled 200 adults."
                ),
            },
            {
                "record_id": "SAME_SENT_UNLIKE_ANIMAL",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Unlike earlier animal experiment",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "Unlike an earlier animal experiment, "
                    "the present clinical trial enrolled 180 patients."
                ),
            },
            {
                "record_id": "SAME_SENT_BUILDS_ON",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Builds on previous research and enrolled 120",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "This study builds on previous research involving 500 patients "
                    "and enrolled 120 participants."
                ),
            },
        ],
    )

    report = load_synthetic_dataset(path)
    derived = {r.source_id: r.metadata["derived"] for r in report.records}
    assert derived["SAME_SENT_ENROLL_WHILE"]["total_sample_size"] == 140
    assert derived["SAME_SENT_ENROLL_WHILE"]["human_or_animal"] == StudyPopulation.HUMAN.value

    assert derived["SAME_SENT_MOUSE_INFORMED"]["total_sample_size"] == 200
    assert derived["SAME_SENT_MOUSE_INFORMED"]["human_or_animal"] == StudyPopulation.HUMAN.value

    assert derived["SAME_SENT_UNLIKE_ANIMAL"]["total_sample_size"] == 180
    assert derived["SAME_SENT_UNLIKE_ANIMAL"]["human_or_animal"] == StudyPopulation.HUMAN.value

    assert derived["SAME_SENT_BUILDS_ON"]["total_sample_size"] == 120
    assert derived["SAME_SENT_BUILDS_ON"]["human_or_animal"] == StudyPopulation.HUMAN.value


def test_incidental_animal_mentions_do_not_trigger_animal_participation(tmp_path: Path) -> None:
    path = _write_temp_dataset(
        tmp_path,
        "incidental_animal_mentions.json",
        [
            {
                "record_id": "HUMAN_FUTURE_ANIMAL",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Human trial proposing future animal models",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "This clinical trial enrolled 200 adults with type 2 diabetes. "
                    "Future animal models should investigate downstream cardiac pathways."
                ),
            },
            {
                "record_id": "HUMAN_MOUSE_DERIVED_MECH",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Human trial mentioning mouse-derived mechanisms",
                "publication_year": 2024,
                "publication_types": ["Randomized Controlled Trial"],
                "abstract": (
                    "This randomized trial enrolled 160 adults to test metformin. "
                    "Earlier research linked mouse-derived mechanisms to AMPK activation."
                ),
            },
            {
                "record_id": "COMP_DISCUSSES_ANIMALS",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Computational model discussing animal models",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This computational simulation discusses animal models without conducting "
                    "animal experiments, using parameters calibrated from published mouse data."
                ),
            },
            {
                "record_id": "AFFIRMATIVE_ANIMAL_ONLY",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Affirmative rat study",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": "In this experiment, 45 rats were randomized to metformin or vehicle.",
            },
            {
                "record_id": "AFFIRMATIVE_MIXED",
                "pmid": None,
                "source_type": "synthetic",
                "title": "Affirmative mixed human and mouse study",
                "publication_year": 2024,
                "publication_types": ["Journal Article"],
                "abstract": (
                    "This translational study enrolled 90 adult patients and "
                    "treated 30 mice in parallel."
                ),
            },
        ],
    )

    report = load_synthetic_dataset(path)
    pops = {r.source_id: r.metadata["derived"]["human_or_animal"] for r in report.records}
    assert pops == {
        "HUMAN_FUTURE_ANIMAL": StudyPopulation.HUMAN.value,
        "HUMAN_MOUSE_DERIVED_MECH": StudyPopulation.HUMAN.value,
        "COMP_DISCUSSES_ANIMALS": None,
        "AFFIRMATIVE_ANIMAL_ONLY": StudyPopulation.ANIMAL.value,
        "AFFIRMATIVE_MIXED": StudyPopulation.MIXED.value,
    }
