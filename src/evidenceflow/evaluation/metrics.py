"""Pure zero-denominator-safe evaluation metric calculators for EvidenceFlow M7.4."""

from collections.abc import Iterable, Mapping, Sequence

from evidenceflow.evaluation.models import (
    ClassMetrics,
    MetadataFilterMetrics,
    ProvenanceSeparationResult,
    RetrievalRankingMetrics,
    ScreeningBenchmarkReport,
    ScreeningRecordComparison,
)
from evidenceflow.schemas import (
    EligibilityDecision,
    EligibilityRuleName,
    EligibilityStatus,
    RuleOutcome,
    SourceRecord,
    SourceType,
)


def safe_divide(numerator: int | float, denominator: int | float) -> float | None:
    """Divide safely, returning None instead of raising ZeroDivisionError when denom <= 0."""
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def compute_f1(precision: float | None, recall: float | None) -> float | None:
    """Compute harmonic F1 score from optional precision and recall values."""
    if precision is None or recall is None:
        return None
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return (2.0 * precision * recall) / denom


def compute_retrieval_ranking_metrics(
    retrieved_ids: Sequence[str],
    expected_relevant_ids: Sequence[str],
    *,
    k: int,
) -> RetrievalRankingMetrics:
    """Compute Precision@K, Recall@K, and relevant-document coverage safely at cut-off k."""
    if k < 1:
        raise ValueError("k must be >= 1.")

    deduped_expected = list(dict.fromkeys(expected_relevant_ids))
    relevant_set = set(deduped_expected)
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    hits = sum(1 for sid in top_k if sid in relevant_set)

    precision_at_k = safe_divide(hits, k)
    recall_at_k = safe_divide(hits, len(relevant_set))
    return RetrievalRankingMetrics(
        k=k,
        retrieved_ids=top_k,
        expected_relevant_ids=deduped_expected,
        hits_at_k=hits,
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        relevant_document_coverage=recall_at_k,
    )


def compute_metadata_filter_metrics(
    matched_ids: Iterable[str],
    expected_ids: Iterable[str],
) -> MetadataFilterMetrics:
    """Compute exact precision, recall, and F1 for deterministic metadata filtering."""
    expected_list = list(dict.fromkeys(expected_ids))
    matched_list = list(dict.fromkeys(matched_ids))
    expected_set = set(expected_list)
    matched_set = set(matched_list)

    tp = len(expected_set & matched_set)
    fp = len(matched_set - expected_set)
    fn = len(expected_set - matched_set)

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = compute_f1(precision, recall)

    return MetadataFilterMetrics(
        expected_ids=expected_list,
        matched_ids=matched_list,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def check_provenance_separation(records: Sequence[SourceRecord]) -> ProvenanceSeparationResult:
    """Audit strict synthetic vs live PubMed provenance boundaries on SourceRecords."""
    synthetic_ids: set[str] = set()
    pubmed_ids: set[str] = set()
    violations: list[str] = []

    synthetic_without_pmid = True
    synthetic_tagged_correctly = True
    pubmed_tagged_correctly = True

    for record in records:
        raw_is_synthetic = record.metadata.get("is_synthetic")
        raw_pmid = record.metadata.get("pmid")

        if record.source_type is SourceType.SYNTHETIC:
            synthetic_ids.add(record.source_id)
            if raw_pmid is not None:
                synthetic_without_pmid = False
                violations.append(
                    f"Synthetic record {record.source_id!r} carries non-null pmid={raw_pmid!r}."
                )
            if raw_is_synthetic is not True:
                synthetic_tagged_correctly = False
                violations.append(
                    f"Synthetic record {record.source_id!r} missing metadata['is_synthetic']=True."
                )
            if record.source_url is not None:
                synthetic_tagged_correctly = False
                violations.append(f"Synthetic record {record.source_id!r} has non-null source_url.")
        elif record.source_type is SourceType.PUBMED:
            pubmed_ids.add(record.source_id)
            if raw_is_synthetic is not False:
                pubmed_tagged_correctly = False
                violations.append(
                    f"PubMed record {record.source_id!r} must set metadata['is_synthetic']=False."
                )
            if not record.source_id.startswith("PMID:") or record.source_url is None:
                pubmed_tagged_correctly = False
                violations.append(
                    f"PubMed record {record.source_id!r} missing canonical PMID prefix or URL."
                )

    overlap = synthetic_ids & pubmed_ids
    no_mixed_ids = len(overlap) == 0
    if overlap:
        violations.append(f"Overlapping source IDs across synthetic and PubMed: {sorted(overlap)}.")

    return ProvenanceSeparationResult(
        synthetic_count=len(synthetic_ids),
        pubmed_count=len(pubmed_ids),
        synthetic_without_pmid=synthetic_without_pmid,
        synthetic_tagged_correctly=synthetic_tagged_correctly,
        pubmed_tagged_correctly=pubmed_tagged_correctly,
        no_mixed_ids=no_mixed_ids,
        passed=len(violations) == 0,
        violations=violations,
    )


def check_decision_rule_compliance(decision: EligibilityDecision) -> tuple[bool, str | None]:
    """Verify an EligibilityDecision satisfies canonical deterministic rule semantics."""
    outcomes = [decision.rule_results.get(rule) for rule in EligibilityRuleName]
    if any(outcome is None for outcome in outcomes):
        return False, f"{decision.source_id}: missing required canonical eligibility rule results."

    has_fail = any(outcome is RuleOutcome.FAIL for outcome in outcomes)
    has_unknown = any(outcome is RuleOutcome.UNKNOWN for outcome in outcomes)

    if decision.decision is EligibilityStatus.INCLUDE:
        if has_fail or has_unknown:
            return False, f"{decision.source_id}: INCLUDE decision with FAIL/UNKNOWN rule."
        return True, None
    if decision.decision is EligibilityStatus.EXCLUDE:
        if not has_fail:
            return False, f"{decision.source_id}: EXCLUDE decision without any FAIL rule."
        return True, None
    # NEEDS_REVIEW
    if has_fail or not has_unknown:
        return (
            False,
            f"{decision.source_id}: NEEDS_REVIEW must have zero FAIL and >= 1 UNKNOWN rule.",
        )
    return True, None


def compute_screening_benchmark_metrics(
    decisions: Sequence[EligibilityDecision],
    expected_labels: Mapping[str, EligibilityStatus],
) -> ScreeningBenchmarkReport:
    """Compute screening accuracy, per-class P/R/F1, confusion matrix, and rule compliance."""
    labels_order = (
        EligibilityStatus.INCLUDE,
        EligibilityStatus.EXCLUDE,
        EligibilityStatus.NEEDS_REVIEW,
    )
    matrix: dict[str, dict[str, int]] = {
        exp.value: {act.value: 0 for act in labels_order} for exp in labels_order
    }
    decision_by_id = {decision.source_id: decision for decision in decisions}

    comparisons: list[ScreeningRecordComparison] = []
    rule_violations: list[str] = []
    correct = 0
    compliant_count = 0

    for source_id, expected in expected_labels.items():
        decision = decision_by_id.get(source_id)
        if decision is None:
            rule_violations.append(f"{source_id}: missing EligibilityDecision in screening output.")
            continue
        actual = decision.decision
        is_correct = actual is expected
        if is_correct:
            correct += 1
        compliant, violation = check_decision_rule_compliance(decision)
        if compliant:
            compliant_count += 1
        elif violation is not None:
            rule_violations.append(violation)

        matrix[expected.value][actual.value] += 1
        comparisons.append(
            ScreeningRecordComparison(
                source_id=source_id,
                expected=expected,
                actual=actual,
                correct=is_correct,
                rule_compliant=compliant,
                reasons=list(decision.reasons),
            )
        )

    total = len(comparisons)
    per_class: dict[EligibilityStatus, ClassMetrics] = {}
    for label in labels_order:
        tp = matrix[label.value][label.value]
        fp = sum(matrix[other.value][label.value] for other in labels_order if other is not label)
        fn = sum(matrix[label.value][other.value] for other in labels_order if other is not label)
        support = tp + fn
        predicted_count = tp + fp
        precision = safe_divide(tp, predicted_count)
        recall = safe_divide(tp, support)
        f1 = compute_f1(precision, recall)
        per_class[label] = ClassMetrics(
            label=label,
            support=support,
            predicted_count=predicted_count,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1=f1,
        )

    nr_expected = sum(1 for item in comparisons if item.expected is EligibilityStatus.NEEDS_REVIEW)
    nr_preserved = sum(
        1
        for item in comparisons
        if item.expected is EligibilityStatus.NEEDS_REVIEW
        and item.actual is EligibilityStatus.NEEDS_REVIEW
    )

    return ScreeningBenchmarkReport(
        total_records=total,
        correct_count=correct,
        accuracy=safe_divide(correct, total),
        per_class=per_class,
        confusion_matrix=matrix,
        needs_review_expected_count=nr_expected,
        needs_review_preserved_count=nr_preserved,
        needs_review_preservation_rate=safe_divide(nr_preserved, nr_expected),
        deterministic_rule_compliance_rate=safe_divide(compliant_count, total),
        rule_violations=rule_violations,
        per_record=comparisons,
    )
