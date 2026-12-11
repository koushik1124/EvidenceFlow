"""CLI entrypoint to run the deterministic M7.4 evaluation benchmark."""

import argparse
import json
from pathlib import Path

from evidenceflow.evaluation.runner import (
    DEFAULT_EVALUATION_OUTPUT_DIR,
    DEFAULT_SYNTHETIC_DATASET_PATH,
    run_synthetic_evaluation_suite,
    write_evaluation_reports,
)


def main(argv: list[str] | None = None) -> int:
    """Execute the deterministic synthetic evaluation suite and write JSON/Markdown reports."""
    parser = argparse.ArgumentParser(
        description="EvidenceFlow M7.4 deterministic synthetic evaluation suite",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_SYNTHETIC_DATASET_PATH,
        help="Path to synthetic clinical abstracts JSON dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EVALUATION_OUTPUT_DIR,
        help="Directory where JSON and Markdown reports will be saved.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "both"),
        default="both",
        help="Report format(s) to write.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="m7_evaluation",
        help="Filename prefix for written evaluation report artifacts.",
    )
    args = parser.parse_args(argv)

    report = run_synthetic_evaluation_suite(dataset_path=args.dataset)
    written = write_evaluation_reports(
        report,
        output_dir=args.output_dir,
        report_format=args.format,
        prefix=args.prefix,
    )

    summary = {
        "benchmark_version": report.benchmark_version,
        "generated_at_utc": report.generated_at_utc.isoformat(),
        "dataset_identity": report.dataset_identity,
        "screening_accuracy": report.screening.accuracy,
        "needs_review_preservation_rate": report.screening.needs_review_preservation_rate,
        "metadata_filter_f1": report.retrieval.metadata_filter.f1,
        "grounding_pass_rate": report.grounding.pass_rate,
        "provenance_passed": report.retrieval.provenance_separation.passed,
        "written_files": {fmt: str(path) for fmt, path in written.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
