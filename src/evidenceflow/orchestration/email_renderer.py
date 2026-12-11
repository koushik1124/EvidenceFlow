"""Professional HTML (inline CSS) and plain-text email renderer for EvidenceFlow."""

import html
import re
from collections.abc import Mapping, Sequence

from evidenceflow.core.evidence_registry import EvidenceTableRow
from evidenceflow.observability.sanitizer import REDACTED_PLACEHOLDER, redact_secrets_text
from evidenceflow.orchestration.models import ResearchReport
from evidenceflow.schemas import (
    EligibilityStatus,
    EmailPayload,
    EvidenceClaim,
    SourceType,
)

_ORG_ID_RE = re.compile(r"\borg_[A-Za-z0-9_-]{4,}\b")
_PROJ_ID_RE = re.compile(r"\bproj_[A-Za-z0-9_-]{4,}\b")
_REQ_ID_RE = re.compile(r"\breq_[A-Za-z0-9_-]{6,}\b")
_TRACEBACK_RE = re.compile(r"Traceback\s*\(most recent call last\):[\s\S]*", re.IGNORECASE)
_GROQ_HTTP_DUMP_RE = re.compile(
    r"Groq\s+(?:transient\s+HTTP|request\s+failed\s+with\s+HTTP)\s+(\d{3})\s*:\s*.*",
    re.IGNORECASE | re.DOTALL,
)
_PUBMED_PMID_RE = re.compile(r"^(?:PMID:)?(\d+)$")
_FIELD_TOKEN_MAP: tuple[tuple[str, str], ...] = (
    ("publication_year", "publication year"),
    ("total_sample_size", "sample size"),
    ("study_design", "study design"),
    ("human_or_animal", "study population"),
    ("confidence_interval", "confidence interval"),
    ("p_value", "p-value"),
    ("event_counts", "event counts"),
    ("follow_up", "follow-up duration"),
    ("intervention_role", "intervention role"),
    ("needs_review", "needs review"),
)


def sanitize_email_text(text: str) -> str:
    """Scrub secrets, organization/request IDs, tracebacks, and raw HTTP JSON errors."""
    cleaned = redact_secrets_text(text)
    cleaned = _TRACEBACK_RE.sub("[diagnostic details omitted; see local trace log]", cleaned)
    cleaned = _ORG_ID_RE.sub(REDACTED_PLACEHOLDER, cleaned)
    cleaned = _PROJ_ID_RE.sub(REDACTED_PLACEHOLDER, cleaned)
    cleaned = _REQ_ID_RE.sub(REDACTED_PLACEHOLDER, cleaned)

    http_match = _GROQ_HTTP_DUMP_RE.search(cleaned)
    if http_match:
        code = http_match.group(1)
        if code == "429":
            replacement = (
                "Provider temporarily rate-limited requests (HTTP 429); "
                "deterministic checks remained active."
            )
        else:
            replacement = (
                f"Provider request failed (HTTP {code}); deterministic checks remained active."
            )
        cleaned = _GROQ_HTTP_DUMP_RE.sub(replacement, cleaned)

    return " ".join(cleaned.splitlines()).strip()


def _esc(text: object) -> str:
    """HTML-escape sanitized text safely for inline email templates."""
    return html.escape(sanitize_email_text(str(text)), quote=True)


def _pubmed_url_for_row(row: EvidenceTableRow) -> str | None:
    """Return a validated PubMed HTTPS URL for live PubMed rows only."""
    if row.is_synthetic or row.source_type is not SourceType.PUBMED:
        return None
    if row.pmid and row.pmid.strip().isdigit():
        return f"https://pubmed.ncbi.nlm.nih.gov/{row.pmid.strip()}/"
    match = _PUBMED_PMID_RE.match(row.source_id.strip())
    if match:
        return f"https://pubmed.ncbi.nlm.nih.gov/{match.group(1)}/"
    if row.source_url is not None:
        raw_url = str(row.source_url).strip()
        if raw_url.startswith(("https://", "http://")):
            return raw_url
    return None


def _pubmed_url_for_source_id(
    source_id: str,
    rows_by_id: Mapping[str, EvidenceTableRow],
) -> str | None:
    row = rows_by_id.get(source_id)
    if row is not None:
        return _pubmed_url_for_row(row)
    match = _PUBMED_PMID_RE.match(source_id.strip())
    if match and not source_id.startswith("SYN"):
        return f"https://pubmed.ncbi.nlm.nih.gov/{match.group(1)}/"
    return None


def _format_publication_window(report: ResearchReport) -> str:
    """Translate publication filter parameters into readable wording while preserving rule info."""
    raw_def = report.recent_definition
    date_range = report.request.publication_date_range
    if raw_def:
        if raw_def.startswith("pdat:2015-01-01..") and (
            date_range is None or (date_range.start_year == 2015 and date_range.end_year is None)
        ):
            return f"Publications from 2015 onward (eligibility baseline; filter: {raw_def})"
        if raw_def.startswith("pdat:reldate="):
            days_part = raw_def[len("pdat:reldate=") :].replace("_days", "").strip()
            return f"Rolling {days_part}-day window (filter: {raw_def})"
        return f"Filtered publication window ({raw_def})"
    if date_range is not None:
        if date_range.end_year is not None:
            return f"Publications from {date_range.start_year} to {date_range.end_year}"
        return f"Publications from {date_range.start_year} onward (eligibility baseline)"
    return "All publication years searched (eligibility rule still requires 2015 or later)"


def _format_search_date(report: ResearchReport) -> str:
    if report.search_date_utc:
        return sanitize_email_text(report.search_date_utc)
    return "Recorded in run metadata"


def _format_decision_label(status: EligibilityStatus) -> str:
    if status is EligibilityStatus.INCLUDE:
        return "Included"
    if status is EligibilityStatus.EXCLUDE:
        return "Excluded"
    return "Needs Review"


def _format_source_label(row: EvidenceTableRow) -> str:
    if row.is_synthetic or row.source_type is SourceType.SYNTHETIC:
        return "Synthetic Fixture (Fictional)"
    return "Live PubMed"


def _replace_field_tokens(text: str) -> str:
    updated = text
    for raw_token, readable in _FIELD_TOKEN_MAP:
        updated = re.sub(rf"\b{re.escape(raw_token)}\b", readable, updated)
    return updated


def translate_screening_reasons(row: EvidenceTableRow) -> str:
    """Translate internal screening reason strings into concise human-readable explanations."""
    if row.decision is EligibilityStatus.INCLUDE and not row.reasons:
        return "Met all human, randomized trial, publication year, sample size, and outcome rules."

    cleaned_parts: list[str] = []
    seen_cf: set[str] = set()
    for raw_reason in row.reasons:
        safe = sanitize_email_text(raw_reason).strip()
        if not safe:
            continue
        safe = _replace_field_tokens(safe)
        # Strip trailing/redundant rule-tag brackets if present and normalize whitespace.
        safe = re.sub(r"\s+", " ", safe).strip().rstrip(".")
        cf = safe.casefold()
        if cf and cf not in seen_cf:
            seen_cf.add(cf)
            cleaned_parts.append(safe)

    if not cleaned_parts:
        if row.decision is EligibilityStatus.EXCLUDE:
            return "Did not meet one or more mandatory eligibility criteria."
        if row.decision is EligibilityStatus.NEEDS_REVIEW:
            return "Requires manual verification due to unresolved or unverified screening details."
        return "Met all mandatory eligibility criteria."

    return "; ".join(cleaned_parts) + "."


_P_PREFIX_RE = re.compile(r"^p(?:\s*[<>=≤≥]|\s+-?value|\s)", re.IGNORECASE)


def _format_event_counts(row: EvidenceTableRow) -> str:
    if not row.event_counts:
        return "Event counts not reported"
    if isinstance(row.event_counts, str):
        return sanitize_email_text(row.event_counts)
    return ", ".join(f"{arm}: {count}" for arm, count in row.event_counts.items())


def _format_p_value(value: float | str) -> str:
    if isinstance(value, (int, float)):
        return f"p={value:g}"
    safe = sanitize_email_text(value)
    if _P_PREFIX_RE.match(safe):
        return safe
    return f"p {safe}"


def _format_stats_summary(row: EvidenceTableRow) -> str:
    parts: list[str] = []
    if row.confidence_interval:
        parts.append(f"CI {sanitize_email_text(row.confidence_interval)}")
    if row.p_value is not None:
        parts.append(_format_p_value(row.p_value))
    if not parts:
        return "CI & p-value not reported"
    if row.confidence_interval is None:
        parts.append("CI not reported")
    elif row.p_value is None:
        parts.append("p-value not reported")
    return "; ".join(parts)


def _classify_claim_provenance(
    claim: EvidenceClaim,
    rows_by_id: Mapping[str, EvidenceTableRow],
) -> str:
    has_live = False
    has_syn = False
    for citation in claim.citations:
        row = rows_by_id.get(citation.source_id)
        if row is not None:
            if row.is_synthetic or row.source_type is SourceType.SYNTHETIC:
                has_syn = True
            else:
                has_live = True
        elif citation.source_id.startswith("SYN"):
            has_syn = True
        else:
            has_live = True
    if has_live and not has_syn:
        return "pubmed"
    if has_syn and not has_live:
        return "synthetic"
    return "mixed"


def _quality_assurance_details(report: ResearchReport) -> dict[str, str]:
    """Build honest, separated Quality Assurance status fields without hiding degradations."""
    live_claims, synthetic_claims = report.claim_provenance_counts
    total_claims = len(report.claims)
    latest_critic = report.latest_critic_report

    if not report.critic_passed:
        det_label = "Action Required — Validation Issues Detected"
        plain_validation = f"WARNING: FAILED AFTER {report.revision_count} REVISION(S)"
        det_tone = "error"
    elif total_claims == 0:
        det_label = "Not Applicable (Zero Qualifying Claims Generated)"
        plain_validation = "NOT APPLICABLE - ZERO CLAIMS (0 claims generated to validate)"
        det_tone = "neutral"
    elif live_claims > 0 and synthetic_claims > 0:
        det_label = (
            f"Passed ({live_claims} live PubMed + {synthetic_claims} synthetic fixture claims)"
        )
        plain_validation = (
            f"PASSED ({live_claims} live PubMed claim(s) + {synthetic_claims} fictional "
            "synthetic fixture claim(s) validated)"
        )
        det_tone = "ok"
    elif live_claims > 0:
        det_label = f"Passed ({live_claims} live PubMed claim(s) verified)"
        plain_validation = f"PASSED ({live_claims} live PubMed claim(s) validated)"
        det_tone = "ok"
    elif SourceType.PUBMED in report.request.requested_sources:
        det_label = (
            f"Synthetic Fixtures Only — 0 Live PubMed Claims ({synthetic_claims} fictional claims)"
        )
        plain_validation = (
            f"SYNTHETIC FIXTURES ONLY - ZERO LIVE PUBMED CLAIMS ({synthetic_claims} fictional "
            "synthetic test-fixture claim(s) validated; 0 qualifying live PubMed claims)"
        )
        det_tone = "warn"
    else:
        det_label = f"Synthetic Fixtures Only ({synthetic_claims} fictional claims)"
        plain_validation = (
            f"SYNTHETIC FIXTURES ONLY ({synthetic_claims} fictional synthetic test-fixture "
            "claim(s) validated; not real clinical evidence)"
        )
        det_tone = "warn"

    if report.semantic_audit_degraded:
        status_code = latest_critic.llm_audit_status if latest_critic is not None else None
        if status_code == "rate_limited":
            sem_label = "Degraded — Provider Rate Limit (Semantic Audit Not Completed)"
            sem_note = (
                "The optional LLM semantic audit could not run because the provider temporarily "
                "rate-limited requests. Deterministic citation and statistical rules remained "
                "fully enforced."
            )
        elif status_code == "budget_exhausted":
            sem_label = "Skipped — Execution Budget Reached (Semantic Audit Not Completed)"
            sem_note = (
                "The optional LLM semantic audit was skipped after reaching the run execution "
                "budget. Deterministic citation and statistical checks remained enforced."
            )
        else:
            sem_label = "Degraded — Provider Unavailable (Semantic Audit Not Completed)"
            sem_note = (
                "The optional LLM semantic audit could not complete due to a provider error. "
                "Deterministic citation and statistical checks remained enforced."
            )
        sem_tone = "warn"
    elif (
        latest_critic is not None
        and latest_critic.llm_audit_attempted
        and latest_critic.llm_audit_succeeded is True
    ):
        sem_label = "Passed (Optional LLM Semantic Audit Complete)"
        sem_note = (
            "Optional LLM semantic audit inspected grounded claims and reported no additional "
            "unsupported statements or provenance errors."
        )
        sem_tone = "ok"
    elif total_claims == 0:
        sem_label = "Not Run (No Claims to Audit)"
        sem_note = (
            "Optional semantic audit did not run because zero included-study claims were generated."
        )
        sem_tone = "neutral"
    else:
        sem_label = "Not Configured (Deterministic Checks Only)"
        sem_note = (
            "Checks were performed deterministically for citation provenance, inclusion status, "
            "and statistical reporting without an external LLM critic call."
        )
        sem_tone = "neutral"

    return {
        "det_label": det_label,
        "det_tone": det_tone,
        "plain_validation": plain_validation,
        "sem_label": sem_label,
        "sem_note": sem_note,
        "sem_tone": sem_tone,
        "live_claims": str(live_claims),
        "synthetic_claims": str(synthetic_claims),
        "total_claims": str(total_claims),
    }


def _executive_summary_paragraphs(report: ResearchReport) -> list[str]:
    """Compose non-duplicative plain-language executive summary paragraphs from real counts."""
    total_screened = len(report.evidence_table)
    inc_count = len(report.included_source_ids)
    exc_count = len(report.excluded_source_ids)
    rev_count = len(report.needs_review_source_ids)

    pm_rows = [
        r
        for r in report.evidence_table
        if not r.is_synthetic and r.source_type is SourceType.PUBMED
    ]
    syn_rows = [
        r for r in report.evidence_table if r.is_synthetic or r.source_type is SourceType.SYNTHETIC
    ]
    pm_inc = sum(1 for r in pm_rows if r.decision is EligibilityStatus.INCLUDE)
    syn_inc = sum(1 for r in syn_rows if r.decision is EligibilityStatus.INCLUDE)

    paragraphs: list[str] = [
        (
            f"EvidenceFlow screened {total_screened} candidate record(s) for "
            f'"{sanitize_email_text(report.request.question)}": '
            f"{inc_count} included, {exc_count} excluded, and {rev_count} held for human review."
        )
    ]

    if SourceType.PUBMED in report.request.requested_sources:
        if pm_inc == 0:
            paragraphs.append(
                f"Live PubMed Search: Across {len(pm_rows)} retrieved PubMed article(s), "
                "zero studies met all deterministic clinical trial eligibility criteria. "
                "Zero qualifying studies reflects the retrieved sample against the screening "
                "criteria and does not prove the intervention is ineffective."
            )
        else:
            paragraphs.append(
                f"Live PubMed Search: {pm_inc} of {len(pm_rows)} retrieved PubMed article(s) "
                "qualified for synthesis with verified citations."
            )
    else:
        paragraphs.append(
            "Live PubMed Search: Not requested for this run (offline benchmark/synthetic mode)."
        )

    if syn_rows:
        paragraphs.append(
            f"Synthetic Test Fixtures: {syn_inc} of {len(syn_rows)} fictional fixture record(s) "
            "met deterministic criteria. Synthetic fixtures are evaluation test data only and "
            "must not be interpreted as real clinical evidence."
        )
    return paragraphs


def _conclusion_paragraph(report: ResearchReport) -> str:
    pm_inc = [
        r
        for r in report.evidence_table
        if not r.is_synthetic
        and r.source_type is SourceType.PUBMED
        and r.decision is EligibilityStatus.INCLUDE
    ]
    pm_rev = [
        r
        for r in report.evidence_table
        if not r.is_synthetic
        and r.source_type is SourceType.PUBMED
        and r.decision is EligibilityStatus.NEEDS_REVIEW
    ]
    if SourceType.PUBMED in report.request.requested_sources and not pm_inc:
        base = (
            "No clinical efficacy conclusion can be drawn from live PubMed literature in this run "
            "because zero retrieved PubMed studies satisfied all eligibility criteria. "
            "This absence of qualifying evidence must not be interpreted as proof that the "
            "intervention lacks benefit."
        )
        if pm_rev:
            base += (
                f" {len(pm_rev)} live PubMed record(s) remain flagged for human review where key "
                "design, intervention, or outcome details require full-text verification."
            )
        if report.included_source_ids:
            base += (
                " Findings shown above under Synthetic Test-Fixture Evidence come exclusively "
                "from fictional evaluation fixtures."
            )
        return base

    if pm_inc:
        return (
            f"This report summarizes findings from {len(pm_inc)} qualifying live PubMed study/"
            "studies per study without statistical pooling. Clinical interpretation should account "
            "for reported follow-up duration, missing confidence intervals or p-values, "
            "and any records flagged for manual full-text review."
        )

    return (
        "This offline run evaluated synthetic test fixtures only. Do not use fictional evaluation "
        "fixtures to inform clinical decisions."
    )


def _sanitized_disclosures(report: ResearchReport) -> list[str]:
    """Sanitize and deduplicate disclosures while removing redundant raw warnings."""
    items: list[str] = []
    seen_cf: set[str] = set()

    for src, err in report.source_errors.items():
        line = _replace_field_tokens(f"Retrieval issue ({src.value}): {sanitize_email_text(err)}")
        cf = line.casefold()
        if cf not in seen_cf:
            seen_cf.add(cf)
            items.append(line)

    for note in report.limitations_and_disclosures:
        safe = _replace_field_tokens(sanitize_email_text(note))
        if not safe:
            continue
        cf = safe.casefold()
        if cf not in seen_cf:
            seen_cf.add(cf)
            items.append(safe)

    if not items:
        items.append("No extra technical limitations reported beyond standard screening rules.")
    return items


def _build_plain_text_report(
    report: ResearchReport,
    *,
    rows_by_id: Mapping[str, EvidenceTableRow],
    pubmed_claims: Sequence[EvidenceClaim],
    synthetic_claims: Sequence[EvidenceClaim],
    qa: Mapping[str, str],
) -> str:
    """Build clean, readable, non-duplicated UTF-8 plain-text alternative body."""
    inc_rows = [r for r in report.evidence_table if r.decision is EligibilityStatus.INCLUDE]
    pm_rows = [
        r
        for r in report.evidence_table
        if not r.is_synthetic and r.source_type is SourceType.PUBMED
    ]
    syn_rows = [
        r for r in report.evidence_table if r.is_synthetic or r.source_type is SourceType.SYNTHETIC
    ]
    completeness_label = (
        report.retrieval_completeness.value.upper()
        if report.retrieval_completeness is not None
        else "UNKNOWN"
    )

    lines: list[str] = [
        "EVIDENCEFLOW — CLINICAL LITERATURE SCREENING REPORT",
        "=" * 72,
        f"Research Question: {sanitize_email_text(report.request.question)}",
        f"Search Date (UTC): {_format_search_date(report)}",
        f"Publication Window: {_format_publication_window(report)}",
        f"Retrieval Status: {completeness_label}",
        "",
        "EXECUTIVE SUMMARY",
        "-" * 72,
        *_executive_summary_paragraphs(report),
        "",
        "SCREENING STATISTICS",
        "-" * 72,
        (
            f"Total Screened: {len(report.evidence_table)} | "
            f"Included: {len(report.included_source_ids)} | "
            f"Excluded: {len(report.excluded_source_ids)} | "
            f"Needs Review: {len(report.needs_review_source_ids)}"
        ),
        "",
        "LIVE PUBMED EVIDENCE",
        "-" * 72,
    ]
    if SourceType.PUBMED not in report.request.requested_sources:
        lines.append("Live PubMed retrieval was not requested for this run.")
    elif pubmed_claims:
        for claim in pubmed_claims:
            ref_parts: list[str] = []
            for c in claim.citations:
                url = _pubmed_url_for_source_id(c.source_id, rows_by_id)
                ref_parts.append(f"{c.evidence_reference} ({url})" if url else c.evidence_reference)
            lines.append(
                f"- {sanitize_email_text(claim.claim_text)} [Citations: {', '.join(ref_parts)}]"
            )
    else:
        pm_exc = sum(1 for r in pm_rows if r.decision is EligibilityStatus.EXCLUDE)
        pm_rev = sum(1 for r in pm_rows if r.decision is EligibilityStatus.NEEDS_REVIEW)
        lines.append(
            f"Zero of {len(pm_rows)} live PubMed record(s) qualified for inclusion "
            f"({pm_exc} excluded, {pm_rev} needing human review). "
            "Zero qualifying studies does not prove the treatment is ineffective."
        )

    lines.extend(
        [
            "",
            "SYNTHETIC TEST-FIXTURE EVIDENCE (FICTIONAL — NOT REAL CLINICAL EVIDENCE)",
            "-" * 72,
        ]
    )
    if SourceType.SYNTHETIC not in report.request.requested_sources and not syn_rows:
        lines.append("Synthetic test fixtures were not included in this run.")
    elif synthetic_claims:
        lines.append(
            "Disclosure: The records below are fictional test fixtures included for workflow "
            "verification only and are not real clinical evidence."
        )
        for claim in synthetic_claims:
            refs = ", ".join(c.evidence_reference for c in claim.citations)
            lines.append(f"- {sanitize_email_text(claim.claim_text)} [Citations: {refs}]")
    else:
        lines.append(
            f"Zero of {len(syn_rows)} synthetic fixture record(s) qualified for inclusion."
        )

    lines.extend(["", "INCLUDED-STUDY FINDINGS TABLE", "-" * 72])
    if inc_rows:
        for row in inc_rows:
            url = _pubmed_url_for_row(row)
            id_part = f"{row.source_id} ({url})" if url else row.source_id
            lines.append(
                f"- {id_part} [{_format_source_label(row)}] | "
                f"Year: {row.publication_year or 'NR'} | "
                f"Sample Size: {row.total_sample_size or 'NR'} | "
                f"Outcome: {sanitize_email_text(row.outcome or 'Not reported')} "
                f"({_format_event_counts(row)}; {_format_stats_summary(row)}) | "
                f"Follow-Up: {sanitize_email_text(row.follow_up or 'Not reported')} | "
                f"Refs: {', '.join(row.evidence_references) or 'abstract'}"
            )
    else:
        lines.append("No studies qualified for the included-study findings table.")

    lines.extend(["", "SCREENED EVIDENCE TABLE", "-" * 72])
    if report.evidence_table:
        for row in report.evidence_table:
            url = _pubmed_url_for_row(row)
            id_part = f"{row.source_id} ({url})" if url else row.source_id
            lines.append(
                f"- {id_part} | {_format_source_label(row)} | "
                f"Year: {row.publication_year or 'NR'} | "
                f"Sample Size: {row.total_sample_size or 'NR'} | "
                f"Decision: {_format_decision_label(row.decision)} | "
                f"Title: {sanitize_email_text(row.title)} | "
                f"Reason: {translate_screening_reasons(row)}"
            )
    else:
        lines.append("No candidate records were retrieved for screening.")

    lines.extend(
        [
            "",
            "QUALITY ASSURANCE STATUS",
            "-" * 72,
            f"Deterministic Validation: {qa['plain_validation']}",
            (
                f"Claims Validated: {qa['total_claims']} total "
                f"({qa['live_claims']} live PubMed, {qa['synthetic_claims']} fictional synthetic)"
            ),
            f"Optional Semantic Audit: {qa['sem_label']} — {qa['sem_note']}",
            "",
            "LIMITATIONS & DISCLOSURES",
            "-" * 72,
            *[f"- {item}" for item in _sanitized_disclosures(report)],
            "",
            "CONCLUSION",
            "-" * 72,
            _conclusion_paragraph(report),
            "",
            "=" * 72,
            f"EvidenceFlow Run ID: {sanitize_email_text(report.run_id)}",
        ]
    )
    return "\n".join(lines)


def _badge_colors(tone: str) -> tuple[str, str, str]:
    if tone in {"ok", "include"}:
        return "#ecfdf5", "#065f46", "#a7f3d0"
    if tone in {"warn", "needs_review"}:
        return "#fffbeb", "#92400e", "#fde68a"
    if tone == "error":
        return "#fef2f2", "#991b1b", "#fecaca"
    return "#f1f5f9", "#334155", "#cbd5e1"


def _decision_pill(status: EligibilityStatus) -> str:
    tone = (
        "include"
        if status is EligibilityStatus.INCLUDE
        else ("needs_review" if status is EligibilityStatus.NEEDS_REVIEW else "exclude")
    )
    bg, fg, border = _badge_colors(tone)
    label = _format_decision_label(status)
    return (
        f'<span style="display:inline-block;padding:3px 9px;border-radius:999px;'
        f"font-size:11px;font-weight:700;letter-spacing:0.02em;white-space:nowrap;"
        f'background-color:{bg};color:{fg};border:1px solid {border};">{_esc(label)}</span>'
    )


def _source_cell_html(row: EvidenceTableRow) -> str:
    url = _pubmed_url_for_row(row)
    is_syn = row.is_synthetic or row.source_type is SourceType.SYNTHETIC
    prov_bg, prov_fg = ("#fef3c7", "#92400e") if is_syn else ("#eff6ff", "#1d4ed8")
    prov_label = "Synthetic Fixture" if is_syn else "Live PubMed"
    id_html = (
        f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer" '
        f'style="color:#1d4ed8;font-weight:700;text-decoration:underline;">'
        f"{_esc(row.source_id)}</a>"
        if url is not None
        else f'<span style="font-weight:700;color:#0f2942;">{_esc(row.source_id)}</span>'
    )
    return (
        f"{id_html}<br>"
        f'<span style="display:inline-block;margin-top:4px;padding:2px 6px;border-radius:4px;'
        f'font-size:10px;font-weight:600;background-color:{prov_bg};color:{prov_fg};">'
        f"{_esc(prov_label)}</span>"
    )


def _claim_citations_html(
    claim: EvidenceClaim,
    rows_by_id: Mapping[str, EvidenceTableRow],
) -> str:
    parts: list[str] = []
    for citation in claim.citations:
        url = _pubmed_url_for_source_id(citation.source_id, rows_by_id)
        if url is not None:
            parts.append(
                f'<a href="{html.escape(url, quote=True)}" target="_blank" '
                f'rel="noopener noreferrer" style="color:#1d4ed8;text-decoration:underline;">'
                f"{_esc(citation.evidence_reference)}</a>"
            )
        else:
            parts.append(_esc(citation.evidence_reference))
    return ", ".join(parts)


def _build_html_report(
    report: ResearchReport,
    *,
    rows_by_id: Mapping[str, EvidenceTableRow],
    pubmed_claims: Sequence[EvidenceClaim],
    synthetic_claims: Sequence[EvidenceClaim],
    qa: Mapping[str, str],
) -> str:
    """Build email-client-compatible inline-CSS HTML document strictly from validated report."""
    inc_rows = [r for r in report.evidence_table if r.decision is EligibilityStatus.INCLUDE]
    pm_rows = [
        r
        for r in report.evidence_table
        if not r.is_synthetic and r.source_type is SourceType.PUBMED
    ]
    syn_rows = [
        r for r in report.evidence_table if r.is_synthetic or r.source_type is SourceType.SYNTHETIC
    ]
    completeness_label = (
        report.retrieval_completeness.value.title()
        if report.retrieval_completeness is not None
        else "Unknown"
    )

    exec_html = "".join(
        f'<p style="margin:0 0 10px 0;font-size:14px;line-height:1.55;color:#1e293b;">{_esc(p)}</p>'
        for p in _executive_summary_paragraphs(report)
    )

    # KPI stat strip (table-based for Gmail / Outlook compatibility).
    stats = (
        ("Total Screened", len(report.evidence_table), "#0f2942"),
        ("Included", len(report.included_source_ids), "#065f46"),
        ("Excluded", len(report.excluded_source_ids), "#475569"),
        ("Needs Review", len(report.needs_review_source_ids), "#92400e"),
    )
    stat_cells = "".join(
        f'<td width="25%" style="padding:12px 8px;text-align:center;border:1px solid #e2e8f0;'
        f'background-color:#f8fafc;">'
        f'<div style="font-size:22px;font-weight:700;color:{color};line-height:1.2;">{val}</div>'
        f'<div style="font-size:11px;font-weight:600;color:#64748b;text-transform:uppercase;'
        f'letter-spacing:0.04em;margin-top:4px;">{_esc(label)}</div>'
        f"</td>"
        for label, val, color in stats
    )

    # Live PubMed Evidence block.
    if SourceType.PUBMED not in report.request.requested_sources:
        pubmed_block = (
            '<p style="margin:0;font-size:14px;line-height:1.55;color:#475569;">'
            "Live PubMed retrieval was not requested for this run.</p>"
        )
    elif pubmed_claims:
        items_html = "".join(
            f'<li style="margin:0 0 8px 0;font-size:14px;line-height:1.5;color:#1e293b;">'
            f"{_esc(claim.claim_text)} "
            f'<span style="font-size:12px;color:#475569;">'
            f"(Citations: {_claim_citations_html(claim, rows_by_id)})</span></li>"
            for claim in pubmed_claims
        )
        pubmed_block = f'<ul style="margin:0;padding-left:18px;">{items_html}</ul>'
    else:
        pm_exc = sum(1 for r in pm_rows if r.decision is EligibilityStatus.EXCLUDE)
        pm_rev = sum(1 for r in pm_rows if r.decision is EligibilityStatus.NEEDS_REVIEW)
        pubmed_block = (
            '<div style="padding:12px 14px;background-color:#f8fafc;border-left:4px solid #1e3a5f;'
            'border-radius:4px;font-size:14px;line-height:1.55;color:#1e293b;">'
            f"Zero of {len(pm_rows)} live PubMed record(s) met all deterministic eligibility "
            f"criteria ({pm_exc} excluded, {pm_rev} held for review; see Screening Table below). "
            "<strong>Zero qualifying studies does not prove the intervention is "
            "ineffective.</strong></div>"
        )

    # Synthetic Fixtures block (visually distinct callout).
    if SourceType.SYNTHETIC not in report.request.requested_sources and not syn_rows:
        synthetic_block = (
            '<p style="margin:0;font-size:14px;line-height:1.55;color:#475569;">'
            "Synthetic test fixtures were not requested for this run.</p>"
        )
    else:
        banner = (
            '<p style="margin:0 0 8px 0;font-size:12px;font-weight:700;color:#92400e;">'
            "FICTIONAL EVALUATION FIXTURES ONLY — NOT REAL CLINICAL EVIDENCE</p>"
        )
        if synthetic_claims:
            syn_items = "".join(
                f'<li style="margin:0 0 6px 0;font-size:13px;line-height:1.5;color:#334155;">'
                f"{_esc(claim.claim_text)} "
                f'<span style="font-size:12px;color:#64748b;">'
                f"({_claim_citations_html(claim, rows_by_id)})</span></li>"
                for claim in synthetic_claims
            )
            syn_body = f'<ul style="margin:0;padding-left:18px;">{syn_items}</ul>'
        else:
            syn_body = (
                f'<p style="margin:0;font-size:13px;color:#475569;">'
                f"Zero of {len(syn_rows)} synthetic fixture record(s) qualified.</p>"
            )
        synthetic_block = (
            '<div style="padding:12px 14px;background-color:#fffbeb;border:1px solid #fde68a;'
            f'border-left:4px solid #d97706;border-radius:4px;">{banner}{syn_body}</div>'
        )

    # Included-Study Findings Table.
    if inc_rows:
        inc_rows_html = []
        for row in inc_rows:
            refs_html_parts: list[str] = []
            url = _pubmed_url_for_row(row)
            for ref in row.evidence_references:
                if url is not None:
                    refs_html_parts.append(
                        f'<a href="{html.escape(url, quote=True)}" target="_blank" '
                        'rel="noopener noreferrer" '
                        'style="color:#1d4ed8;text-decoration:underline;">'
                        f"{_esc(ref)}</a>"
                    )
                else:
                    refs_html_parts.append(_esc(ref))
            refs_cell = ", ".join(refs_html_parts) if refs_html_parts else "Abstract"
            outcome_cell = (
                f"<strong>{_esc(row.outcome or 'Not reported')}</strong><br>"
                f'<span style="font-size:12px;color:#475569;">'
                f"{_esc(_format_event_counts(row))} · {_esc(_format_stats_summary(row))}</span>"
            )
            inc_rows_html.append(
                "<tr>"
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;">{_source_cell_html(row)}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#334155;">{_esc(row.publication_year or "NR")}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#334155;">{_esc(row.total_sample_size or "NR")}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#1e293b;">{outcome_cell}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#334155;">{_esc(row.follow_up or "Not reported")}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:12px;color:#475569;">{refs_cell}</td>'
                "</tr>"
            )
        included_table_html = (
            '<div style="overflow-x:auto;">'
            '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
            'style="border-collapse:collapse;border:1px solid #e2e8f0;border-radius:6px;">'
            "<thead>"
            '<tr style="background-color:#f1f5f9;">'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Study ID</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Year</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">N</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Outcomes &amp; Statistics</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Follow-Up</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Citations</th>'
            "</tr></thead><tbody>" + "".join(inc_rows_html) + "</tbody></table></div>"
        )
    else:
        included_table_html = (
            '<p style="margin:0;font-size:13px;color:#475569;">'
            "No studies qualified for inclusion in this run.</p>"
        )

    # Complete Screening Evidence Table.
    if report.evidence_table:
        all_rows_html: list[str] = []
        for idx, row in enumerate(report.evidence_table):
            row_bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
            all_rows_html.append(
                f'<tr style="background-color:{row_bg};">'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;">{_source_cell_html(row)}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#1e293b;line-height:1.45;">{_esc(row.title)}</td>'
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#334155;white-space:nowrap;">'
                f"{_esc(row.publication_year or 'NR')}</td>"
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:13px;color:#334155;white-space:nowrap;">'
                f"{_esc(row.total_sample_size or 'NR')}</td>"
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;">'
                f"{_decision_pill(row.decision)}</td>"
                f'<td style="padding:10px;border-bottom:1px solid #e2e8f0;vertical-align:top;'
                f'font-size:12px;color:#475569;line-height:1.45;">'
                f"{_esc(translate_screening_reasons(row))}</td>"
                "</tr>"
            )
        screening_table_html = (
            '<div style="overflow-x:auto;">'
            '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
            'style="border-collapse:collapse;border:1px solid #e2e8f0;">'
            "<thead>"
            '<tr style="background-color:#f1f5f9;">'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Study &amp; Source</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Study Title</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Year</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Sample</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Decision</th>'
            '<th align="left" style="padding:9px 10px;font-size:12px;font-weight:700;'
            'color:#0f2942;border-bottom:1px solid #cbd5e1;">Screening Rationale</th>'
            "</tr></thead><tbody>" + "".join(all_rows_html) + "</tbody></table></div>"
        )
    else:
        screening_table_html = (
            '<p style="margin:0;font-size:13px;color:#475569;">'
            "No candidate records were retrieved for screening.</p>"
        )

    det_bg, det_fg, det_border = _badge_colors(qa["det_tone"])
    sem_bg, sem_fg, sem_border = _badge_colors(qa["sem_tone"])
    disclosures_html = "".join(
        f'<li style="margin:0 0 6px 0;font-size:13px;line-height:1.5;color:#334155;">'
        f"{_esc(item)}</li>"
        for item in _sanitized_disclosures(report)
    )

    section_heading_style = (
        "margin:24px 0 10px 0;padding-bottom:6px;border-bottom:2px solid #e2e8f0;"
        "font-size:16px;font-weight:700;color:#0f2942;"
    )

    return (
        "<!DOCTYPE html>"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
        "<title>EvidenceFlow Clinical Literature Screening Report</title>"
        "</head>"
        '<body style="margin:0;padding:0;background-color:#f8fafc;'
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,"
        'sans-serif;color:#1e293b;">'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
        'style="background-color:#f8fafc;padding:24px 12px;">'
        '<tr><td align="center">'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
        'style="max-width:760px;background-color:#ffffff;border:1px solid #e2e8f0;'
        'border-radius:8px;overflow:hidden;">'
        # Header banner
        '<tr><td style="background-color:#0f2942;padding:24px 28px;color:#ffffff;">'
        '<div style="font-size:11px;font-weight:700;letter-spacing:0.12em;color:#93c5fd;'
        'text-transform:uppercase;">EvidenceFlow</div>'
        '<h1 style="margin:6px 0 8px 0;font-size:22px;font-weight:700;color:#ffffff;'
        'line-height:1.25;">Clinical Literature Screening Report</h1>'
        f'<p style="margin:0;font-size:14px;line-height:1.45;color:#e2e8f0;">'
        f"{_esc(report.request.question)}</p>"
        "</td></tr>"
        # Metadata strip
        '<tr><td style="background-color:#f1f5f9;padding:12px 28px;'
        'border-bottom:1px solid #e2e8f0;">'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0">'
        "<tr>"
        f'<td style="font-size:12px;color:#334155;padding-right:12px;">'
        f"<strong>Search Date (UTC):</strong> {_esc(_format_search_date(report))}</td>"
        f'<td style="font-size:12px;color:#334155;padding-right:12px;">'
        f"<strong>Publication Window:</strong> {_esc(_format_publication_window(report))}</td>"
        f'<td style="font-size:12px;color:#334155;">'
        f"<strong>Retrieval:</strong> {_esc(completeness_label)}</td>"
        "</tr></table></td></tr>"
        # Main content body
        '<tr><td style="padding:20px 28px 28px 28px;">'
        f'<h2 style="{section_heading_style}margin-top:4px;">Executive Summary</h2>'
        f"{exec_html}"
        f'<h2 style="{section_heading_style}">Screening Summary</h2>'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
        f'style="border-collapse:collapse;"><tr>{stat_cells}</tr></table>'
        f'<h2 style="{section_heading_style}">Live PubMed Evidence</h2>'
        f"{pubmed_block}"
        f'<h2 style="{section_heading_style}">Synthetic Test-Fixture Evidence</h2>'
        f"{synthetic_block}"
        f'<h2 style="{section_heading_style}">Included-Study Findings</h2>'
        f"{included_table_html}"
        f'<h2 style="{section_heading_style}">Complete Screening Evidence Table</h2>'
        f"{screening_table_html}"
        f'<h2 style="{section_heading_style}">Quality Assurance Status</h2>'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" '
        'style="border-collapse:collapse;border:1px solid #e2e8f0;">'
        "<tr>"
        '<td style="padding:12px 14px;border-bottom:1px solid #e2e8f0;font-size:13px;">'
        '<strong style="color:#0f2942;">Deterministic Citation &amp; Statistical Validation:'
        "</strong> "
        f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;'
        f"font-weight:700;background-color:{det_bg};color:{det_fg};"
        f'border:1px solid {det_border};">{_esc(qa["det_label"])}</span><br>'
        f'<span style="font-size:12px;color:#475569;">Claims validated: '
        f"{_esc(qa['total_claims'])} total ({_esc(qa['live_claims'])} live PubMed, "
        f"{_esc(qa['synthetic_claims'])} fictional synthetic)</span>"
        "</td></tr>"
        "<tr>"
        '<td style="padding:12px 14px;font-size:13px;">'
        '<strong style="color:#0f2942;">Optional LLM Semantic Audit:</strong> '
        f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;'
        f"font-weight:700;background-color:{sem_bg};color:{sem_fg};"
        f'border:1px solid {sem_border};">{_esc(qa["sem_label"])}</span><br>'
        f'<span style="font-size:12px;color:#475569;">{_esc(qa["sem_note"])}</span>'
        "</td></tr></table>"
        f'<h2 style="{section_heading_style}">Limitations &amp; Disclosures</h2>'
        f'<ul style="margin:0;padding-left:18px;">{disclosures_html}</ul>'
        f'<h2 style="{section_heading_style}">Conclusion</h2>'
        '<p style="margin:0;font-size:14px;line-height:1.55;color:#1e293b;">'
        f"{_esc(_conclusion_paragraph(report))}</p>"
        "</td></tr>"
        # Footer
        '<tr><td style="background-color:#f8fafc;padding:14px 28px;border-top:1px solid #e2e8f0;'
        'font-size:12px;color:#64748b;">'
        f"<strong>EvidenceFlow</strong> Clinical Literature Screening Pipeline · "
        f"Run ID: <code>{_esc(report.run_id)}</code>"
        "</td></tr>"
        "</table></td></tr></table></body></html>"
    )


def render_draft_email(report: ResearchReport, recipient: str) -> EmailPayload:
    """Render neutral, approval-bound multipart (plain-text + inline HTML) EmailPayload."""
    rows_by_id: dict[str, EvidenceTableRow] = {row.source_id: row for row in report.evidence_table}
    pubmed_claims: list[EvidenceClaim] = []
    synthetic_claims: list[EvidenceClaim] = []
    for claim in report.claims:
        origin = _classify_claim_provenance(claim, rows_by_id)
        if origin == "synthetic":
            synthetic_claims.append(claim)
        else:
            pubmed_claims.append(claim)

    qa = _quality_assurance_details(report)
    plain_body = _build_plain_text_report(
        report,
        rows_by_id=rows_by_id,
        pubmed_claims=pubmed_claims,
        synthetic_claims=synthetic_claims,
        qa=qa,
    )
    html_body = _build_html_report(
        report,
        rows_by_id=rows_by_id,
        pubmed_claims=pubmed_claims,
        synthetic_claims=synthetic_claims,
        qa=qa,
    )

    subject_question = sanitize_email_text(report.request.question).strip()
    if len(subject_question) > 95:
        subject_question = subject_question[:92].rstrip() + "..."
    subject = f"EvidenceFlow Clinical Literature Screening Report: {subject_question}"

    return EmailPayload(
        recipient=recipient,
        subject=subject,
        body=plain_body,
        html_body=html_body,
    )
