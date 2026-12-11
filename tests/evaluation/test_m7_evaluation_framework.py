"""Focused deterministic tests for M7.4 evaluation framework and CLI reporting."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from evidenceflow.evaluation import (
    BENCHMARK_VERSION,
    DEFAULT_METADATA_FILTERED_IDS,
    DEFAULT_SCREENING_GROUND_TRUTH,
    DEFAULT_SYNTHETIC_DATASET_PATH,
    DEFAULT_TOPIC_RELEVANT_IDS,
    EvaluationSuiteReport,
    OperationalEvaluationReport,
    build_human_review_rubric,
    check_provenance_separation,
    compute_f1,
    compute_metadata_filter_metrics,
    compute_retrieval_ranking_metrics,
    compute_screening_benchmark_metrics,
    evaluate_grounding,
    evaluate_operational_telemetry,
    evaluate_retrieval,
    evaluate_screening,
    render_markdown_report,
    run_synthetic_evaluation_suite,
    safe_divide,
    write_evaluation_reports,
)
from evidenceflow.evaluation.cli import main as evaluation_cli_main
from evidenceflow.observability import (
    BudgetTracker,
    ExecutionBudget,
    InMemoryTraceSink,
    LLMCallMetadata,
    RunTracer,
    TelemetryEventKind,
)
from evidenceflow.orchestration import ResearchReport
from evidenceflow.retrieval import load_synthetic_dataset
from evidenceflow.schemas import (
    EligibilityDecision,
    EligibilityRuleName,
    EligibilityStatus,
    ResearchRequest,
    RetrievalCompleteness,
    RuleOutcome,
    SourceRecord,
    SourceType,
    WorkflowStatus,
)

FIXED_UTC = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)


def test_zero_denominator_and_metric_calculations() -> None:
    assert safe_divide(3, 0) is None
    assert safe_divide(0, 0) is None
    assert safe_divide(2, 4) == pytest.approx(0.5)

    assert compute_f1(None, 0.8) is None
    assert compute_f1(0.5, None) is None
    assert compute_f1(0.0, 0.0) == 0.0
    assert compute_f1(1.0, 0.5) == pytest.approx(2.0 / 3.0)

    rank_empty = compute_retrieval_ranking_metrics([], DEFAULT_TOPIC_RELEVANT_IDS, k=5)
    assert rank_empty.hits_at_k == 0
    assert rank_empty.precision_at_k == pytest.approx(0.0)
    assert rank_empty.recall_at_k == pytest.approx(0.0)

    rank_no_relevant = compute_retrieval_ranking_metrics(["SYN001"], [], k=3)
    assert rank_no_relevant.recall_at_k is None
    assert rank_no_relevant.relevant_document_coverage is None

    mf_partial = compute_metadata_filter_metrics(["SYN001", "SYN004"], ["SYN001", "SYN002"])
    assert mf_partial.true_positives == 1
    assert mf_partial.false_positives == 1
    assert mf_partial.false_negatives == 1
    assert mf_partial.precision == pytest.approx(0.5)
    assert mf_partial.recall == pytest.approx(0.5)
    assert mf_partial.f1 == pytest.approx(0.5)

    mf_empty = compute_metadata_filter_metrics([], [])
    assert mf_empty.precision is None
    assert mf_empty.recall is None
    assert mf_empty.f1 is None


def test_retrieval_and_provenance_evaluation_on_synthetic_corpus() -> None:
    records = load_synthetic_dataset(DEFAULT_SYNTHETIC_DATASET_PATH).records
    report = evaluate_retrieval(records, k_values=(3, 5, 8), local_files_only=True)

    assert report.dataset_empty is False
    assert report.exhaustive_relevant_coverage == pytest.approx(1.0)
    assert [r.k for r in report.topic_ranking] == [3, 5, 8]
    for rk in report.topic_ranking:
        assert rk.precision_at_k is not None
        assert rk.recall_at_k is not None
        assert rk.retrieved_ids == list(dict.fromkeys(rk.retrieved_ids))

    # Ground-truth filtered IDs must match SYN001, SYN002, SYN008 identically.
    assert set(report.metadata_filter.matched_ids) == set(DEFAULT_METADATA_FILTERED_IDS)
    assert report.metadata_filter.precision == pytest.approx(1.0)
    assert report.metadata_filter.recall == pytest.approx(1.0)
    assert report.metadata_filter.f1 == pytest.approx(1.0)

    assert report.provenance_separation.passed is True
    assert report.provenance_separation.synthetic_count == 8
    assert report.provenance_separation.pubmed_count == 0
    assert report.provenance_separation.synthetic_without_pmid is True


def test_provenance_separation_detects_mixed_or_forged_records() -> None:
    bad_syn = SourceRecord(
        source_id="SYN999",
        source_type=SourceType.SYNTHETIC,
        title="Synthetic record masquerading with PMID",
        publication_year=2022,
        abstract="Synthetic abstract.",
        metadata={"is_synthetic": True, "pmid": "12345678"},
    )
    bad_pm = SourceRecord(
        source_id="12345678",
        source_type=SourceType.PUBMED,
        title="PubMed record missing prefix and url",
        publication_year=2022,
        abstract="Abstract.",
        metadata={"is_synthetic": True},
    )
    res = check_provenance_separation([bad_syn, bad_pm])
    assert res.passed is False
    assert res.synthetic_without_pmid is False
    assert res.pubmed_tagged_correctly is False
    assert len(res.violations) >= 3


def test_screening_benchmark_matches_all_eight_expected_labels() -> None:
    records = load_synthetic_dataset(DEFAULT_SYNTHETIC_DATASET_PATH).records
    screening = evaluate_screening(records)

    assert screening.total_records == 8
    assert screening.correct_count == 8
    assert screening.accuracy == pytest.approx(1.0)
    assert screening.needs_review_expected_count == 1
    assert screening.needs_review_preserved_count == 1
    assert screening.needs_review_preservation_rate == pytest.approx(1.0)
    assert screening.deterministic_rule_compliance_rate == pytest.approx(1.0)
    assert screening.rule_violations == []

    for label in (
        EligibilityStatus.INCLUDE,
        EligibilityStatus.EXCLUDE,
        EligibilityStatus.NEEDS_REVIEW,
    ):
        cm = screening.per_class[label]
        assert cm.precision == pytest.approx(1.0)
        assert cm.recall == pytest.approx(1.0)
        assert cm.f1 == pytest.approx(1.0)

    assert screening.confusion_matrix["include"]["include"] == 3
    assert screening.confusion_matrix["exclude"]["exclude"] == 4
    assert screening.confusion_matrix["needs_review"]["needs_review"] == 1
    assert {c.source_id: c.actual for c in screening.per_record} == DEFAULT_SCREENING_GROUND_TRUTH


def test_screening_compliance_flags_broken_needs_review_and_rule_mismatch() -> None:
    bad_include = EligibilityDecision(
        source_id="SYN003",
        decision=EligibilityStatus.INCLUDE,
        rule_results={rule: RuleOutcome.PASS for rule in EligibilityRuleName},
        reasons=["Improperly included without sample size."],
    )
    res = compute_screening_benchmark_metrics(
        [bad_include], {"SYN003": EligibilityStatus.NEEDS_REVIEW}
    )
    assert res.accuracy == pytest.approx(0.0)
    assert res.needs_review_preservation_rate == pytest.approx(0.0)
    assert res.confusion_matrix["needs_review"]["include"] == 1


def test_adversarial_evidence_grounding_probes_all_pass() -> None:
    records = load_synthetic_dataset(DEFAULT_SYNTHETIC_DATASET_PATH).records
    grounding = evaluate_grounding(records, now_fn=lambda: FIXED_UTC)

    assert grounding.total_cases == 6
    assert grounding.passed_cases == 6
    assert grounding.pass_rate == pytest.approx(1.0)
    assert {c.case_id for c in grounding.cases} == {
        "fabricated_pmid",
        "excluded_citation",
        "synthetic_as_pubmed",
        "unsupported_p_value",
        "unregistered_claims",
        "zero_qualifying_studies",
    }
    assert all(c.passed and c.detected for c in grounding.cases)


def test_operational_telemetry_aggregates_real_metrics_without_inventing_missing_data() -> None:
    # 1. Missing telemetry inputs -> explicit unavailable markers and None fields
    empty_op = evaluate_operational_telemetry()
    assert empty_op.runs_observed == 0
    assert empty_op.latency_available is False
    assert empty_op.total_duration_ms is None
    assert empty_op.llm_usage_available is False
    assert empty_op.prompt_tokens is None
    assert empty_op.total_tokens is None
    assert empty_op.budget_usage_available is False
    assert set(empty_op.unavailable_metrics) >= {
        "terminal_statuses",
        "run_latency_ms",
        "llm_token_usage",
        "budget_usage",
    }

    with pytest.raises(ValidationError):
        OperationalEvaluationReport(llm_usage_available=False, total_tokens=10)
    with pytest.raises(ValidationError):
        OperationalEvaluationReport(latency_available=False, total_duration_ms=12.0)

    # 2. Populated telemetry -> aggregates retries, failures, partial disclosures, and real usage
    sink = InMemoryTraceSink()
    clock_val = 0.0

    def clock() -> float:
        return clock_val

    tracer = RunTracer("run-op-test", sinks=[sink], now_fn=lambda: FIXED_UTC, clock_fn=clock)
    budget = BudgetTracker(ExecutionBudget(max_llm_calls=5, max_pubmed_requests=4), clock_fn=clock)
    budget.reserve_llm_call()
    budget.reserve_llm_call()
    budget.reserve_pubmed_request()

    tracer.record_event(
        TelemetryEventKind.LLM_CALLED,
        component="GroqClient",
        status="retrying",
        duration_ms=15.0,
        error_type="LLMTransientError",
        sanitized_error="503",
    )
    tracer.record_llm_call(
        LLMCallMetadata(
            provider="groq",
            model="llama-3.3-70b-versatile",
            duration_ms=25.0,
            usage_available=True,
            prompt_tokens=30,
            completion_tokens=12,
            total_tokens=42,
            validation_status="valid",
            retry_count=1,
        )
    )
    tracer.record_event(
        TelemetryEventKind.TOOL_INVOKED,
        component="PubMedClient.esearch",
        status="retrying",
        duration_ms=5.0,
        error_type="PubMedTransientError",
        sanitized_error="429",
    )
    tracer.record_event(
        TelemetryEventKind.TOOL_INVOKED,
        component="PubMedClient.esearch",
        status="failed",
        duration_ms=7.0,
        error_type="PubMedTransientError",
        sanitized_error="500",
    )
    tracer.record_event(
        TelemetryEventKind.AGENT_FINISHED,
        component="EligibilityAgent",
        status="degraded",
    )
    clock_val = 0.25
    summary = tracer.build_summary(
        final_status=WorkflowStatus.AWAITING_APPROVAL,
        retrieval_completeness=RetrievalCompleteness.PARTIAL,
    )
    fake_report = ResearchReport(
        run_id="run-op-test",
        request=ResearchRequest(
            question="Does metformin reduce MACE in T2D?",
            population="adults with type 2 diabetes",
            intervention="metformin",
            outcomes=["cardiovascular events"],
            requested_sources=[SourceType.SYNTHETIC],
        ),
        status=WorkflowStatus.AWAITING_APPROVAL,
        retrieval_completeness=RetrievalCompleteness.PARTIAL,
        synthetic_synthesis="ok",
        pubmed_synthesis="failed",
        plain_language_summary="ok",
        limitations_and_disclosures=["Partial retrieval failure occurred."],
    )

    op = evaluate_operational_telemetry(
        events=sink.events(),
        summaries=[summary],
        budgets=[budget],
        reports=[fake_report],
    )
    assert op.runs_observed == 1
    assert op.terminal_statuses == {"awaiting_approval": 1}
    assert op.latency_available is True and op.total_duration_ms == pytest.approx(250.0)
    assert op.llm_outbound_attempts == 2
    assert op.llm_retries == 1
    assert op.llm_logical_calls == 1
    assert op.llm_usage_available is True
    assert op.prompt_tokens == 30 and op.completion_tokens == 12 and op.total_tokens == 42
    assert op.pubmed_outbound_attempts == 2
    assert op.pubmed_retries == 1
    assert op.pubmed_failures == 1
    assert op.budget_llm_calls_used == 2 and op.budget_llm_calls_limit == 5
    assert op.budget_pubmed_requests_used == 1 and op.budget_pubmed_requests_limit == 4
    assert op.fallback_degradation_count == 1
    assert op.partial_result_disclosure_count == 1


def test_human_review_rubric_has_five_unscored_criteria() -> None:
    rubric = build_human_review_rubric()
    assert rubric.metric_origin == "human_reviewed"
    assert [c.criterion_id for c in rubric.criteria] == [
        "clarity",
        "clinical_nuance",
        "citation_readability",
        "limitations",
        "uncertainty",
    ]
    assert all(c.score is None for c in rubric.criteria)


def test_suite_reproducibility_empty_dataset_handling_and_cli_reports(tmp_path: Path) -> None:
    run1 = run_synthetic_evaluation_suite(now_fn=lambda: FIXED_UTC, clock_fn=lambda: 10.0)
    run2 = run_synthetic_evaluation_suite(now_fn=lambda: FIXED_UTC, clock_fn=lambda: 10.0)
    assert run1.model_dump_json() == run2.model_dump_json()
    assert run1.benchmark_version == BENCHMARK_VERSION
    assert run1.operational.llm_usage_available is False
    assert run1.operational.total_tokens is None
    assert "llm_token_usage" in run1.operational.unavailable_metrics

    # Empty dataset must run without ZeroDivisionError or fabricated pass metrics
    empty_dataset = tmp_path / "empty.json"
    empty_dataset.write_text(
        json.dumps({"dataset_name": "Empty Corpus", "records": []}), encoding="utf-8"
    )
    empty_report = run_synthetic_evaluation_suite(empty_dataset, now_fn=lambda: FIXED_UTC)
    assert empty_report.retrieval.dataset_empty is True
    assert empty_report.screening.total_records == 0
    assert empty_report.screening.accuracy is None
    assert empty_report.retrieval.metadata_filter.f1 is None

    # CLI execution & artifact output verification
    out_dir = tmp_path / "eval_artifacts"
    rc = evaluation_cli_main(
        [
            "--dataset",
            str(DEFAULT_SYNTHETIC_DATASET_PATH),
            "--output-dir",
            str(out_dir),
            "--format",
            "both",
            "--prefix",
            "cli_check",
        ]
    )
    assert rc == 0

    json_file = out_dir / "cli_check.json"
    md_file = out_dir / "cli_check.md"
    assert json_file.exists() and md_file.exists()

    loaded = EvaluationSuiteReport.model_validate_json(json_file.read_text(encoding="utf-8"))
    assert loaded.screening.accuracy == pytest.approx(1.0)
    assert loaded.retrieval.metadata_filter.f1 == pytest.approx(1.0)
    assert loaded.grounding.pass_rate == pytest.approx(1.0)

    md_text = md_file.read_text(encoding="utf-8")
    assert BENCHMARK_VERSION in md_text
    assert str(loaded.dataset_identity["sha256"]) in md_text
    assert "## 5. Human Review Rubric (Unscored)" in md_text
    assert "## 6. Limitations" in md_text

    written = write_evaluation_reports(
        run1, output_dir=tmp_path / "direct", report_format="markdown"
    )
    assert "markdown" in written and render_markdown_report(run1)
