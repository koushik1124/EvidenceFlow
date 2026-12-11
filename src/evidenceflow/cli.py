"""EvidenceFlow unified CLI for offline runs, evaluation, and real-credential smoke tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from evidenceflow.agents import (
    CriticAgent,
    EligibilityAgent,
    SearchRetrievalAgent,
    SummarizerAgent,
)
from evidenceflow.core.eligibility import MANDATORY_MIN_PUBLICATION_YEAR
from evidenceflow.core.llm import GroqClient, LLMError
from evidenceflow.delivery import (
    DeliveryCoordinator,
    DeliveryLedger,
    GmailApiSender,
    GmailError,
    authorize_gmail_desktop,
    compute_payload_fingerprint,
)
from evidenceflow.delivery.gmail import DEFAULT_CREDENTIALS_PATH, DEFAULT_TOKEN_PATH
from evidenceflow.evaluation.cli import main as evaluation_cli_main
from evidenceflow.observability.budget import ExecutionBudget
from evidenceflow.observability.sanitizer import redact_secrets_text
from evidenceflow.observability.tracer import JsonlFileTraceSink, RunTracer
from evidenceflow.orchestration import ResearchOrchestrator, ResearchReport
from evidenceflow.retrieval import (
    PubMedClient,
    PubMedError,
    PubMedSearchQuery,
    build_pubmed_query,
)
from evidenceflow.schemas import (
    PublicationDateRange,
    ResearchRequest,
    SourceType,
    StrictSchema,
    WorkflowStatus,
)
from evidenceflow.schemas.models import NonEmptyStr

DEFAULT_QUESTION = (
    "What is the effect of metformin on cardiovascular outcomes "
    "in human adults with type 2 diabetes mellitus?"
)
DEFAULT_POPULATION = "adults with type 2 diabetes mellitus"
DEFAULT_INTERVENTION = "metformin"
DEFAULT_OUTCOMES = [
    "cardiovascular events",
    "major adverse cardiovascular events",
    "cardiovascular mortality",
]


class _GroqSmokePing(StrictSchema):
    """Minimal structured JSON contract for Groq connectivity verification."""

    status: NonEmptyStr
    note: NonEmptyStr = Field(default="ok")


def load_dotenv_if_present(env_path: Path = Path(".env")) -> bool:
    """Populate unset environment variables from a local .env file using stdlib only."""
    if not env_path.is_file():
        return False
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not key:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        if cleaned and key not in os.environ:
            os.environ[key] = cleaned
    return True


def _build_research_request(
    *,
    question: str,
    population: str,
    intervention: str,
    outcomes: list[str],
    sources: Sequence[SourceType] | None = None,
    publication_date_range: PublicationDateRange | None = None,
) -> ResearchRequest:
    requested_sources = list(sources) if sources is not None else [SourceType.SYNTHETIC]
    cleaned_outcomes = [item.strip() for item in outcomes if item.strip()] or list(DEFAULT_OUTCOMES)
    return ResearchRequest(
        question=question,
        population=population,
        intervention=intervention,
        outcomes=cleaned_outcomes,
        publication_date_range=publication_date_range,
        requested_sources=requested_sources,
    )


def _resolve_groq_client(
    *,
    api_key: str,
    model_override: str | None,
    max_retries: int = 2,
    min_request_interval_seconds: float = 0.0,
) -> GroqClient:
    requested_model = (
        model_override.strip()
        if isinstance(model_override, str) and model_override.strip()
        else (os.getenv("GROQ_MODEL") or "").strip() or None
    )
    if requested_model is not None:
        return GroqClient(
            api_key=api_key,
            model=requested_model,
            max_retries=max_retries,
            min_request_interval_seconds=min_request_interval_seconds,
        )
    return GroqClient(
        api_key=api_key,
        max_retries=max_retries,
        min_request_interval_seconds=min_request_interval_seconds,
    )


def _format_offline_summary(report: ResearchReport) -> dict[str, Any]:
    live_claims, synthetic_claims = report.claim_provenance_counts
    return {
        "run_id": report.run_id,
        "status": report.status.value,
        "retrieval_completeness": (
            report.retrieval_completeness.value if report.retrieval_completeness else None
        ),
        "screened_count": len(report.evidence_table),
        "included_source_ids": list(report.included_source_ids),
        "excluded_source_ids": list(report.excluded_source_ids),
        "needs_review_source_ids": list(report.needs_review_source_ids),
        "claim_count": len(report.claims),
        "live_claim_count": live_claims,
        "synthetic_claim_count": synthetic_claims,
        "critic_passed": report.critic_passed,
        "substantive_validation": report.has_substantive_validation,
        "live_substantive_validation": report.has_live_substantive_validation,
        "validation_scope": report.critic_validation_scope,
        "revision_count": report.revision_count,
        "has_draft_email": report.draft_email is not None,
        "draft_recipient": report.draft_email.recipient if report.draft_email else None,
        "limitations_and_disclosures": [
            redact_secrets_text(item) for item in report.limitations_and_disclosures
        ],
    }


def _resolve_live_date_range(
    args: argparse.Namespace,
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[PublicationDateRange | None, int | None]:
    """Validate and construct the live PubMed publication date range consistently."""
    date_range: PublicationDateRange | None = None
    has_explicit_years = args.min_year is not None or args.max_year is not None
    if args.all_years and (has_explicit_years or args.recent_days is not None):
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        "--all-years cannot be combined with --recent-days, --min-year, "
                        "or --max-year."
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return None, 2
    if has_explicit_years:
        if args.recent_days is not None:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "--recent-days cannot be combined with --min-year or --max-year.",
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return None, 2
        try:
            date_range = PublicationDateRange(start_year=args.min_year, end_year=args.max_year)
        except ValidationError as exc:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": redact_secrets_text(str(exc), extra_secrets=extra_secrets),
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return None, 2
    elif not args.all_years and args.recent_days is None:
        date_range = PublicationDateRange(start_year=MANDATORY_MIN_PUBLICATION_YEAR)
    return date_range, None


def _cmd_run_offline(args: argparse.Namespace) -> int:
    request = _build_research_request(
        question=args.question,
        population=args.population,
        intervention=args.intervention,
        outcomes=args.outcome or list(DEFAULT_OUTCOMES),
        sources=[SourceType.SYNTHETIC],
    )
    tracer: RunTracer | None = None
    jsonl_sink: JsonlFileTraceSink | None = None
    if args.trace_jsonl is not None:
        jsonl_sink = JsonlFileTraceSink(args.trace_jsonl)
        tracer = RunTracer(
            run_id="cli-offline",
            sinks=[jsonl_sink],
        )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(synthetic_dataset_path=args.dataset),
    )
    try:
        report = orchestrator.run(request, recipient=args.recipient, tracer=tracer)
    finally:
        if jsonl_sink is not None:
            jsonl_sink.close()
    summary = _format_offline_summary(report)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            redact_secrets_text(report.model_dump_json(indent=2)),
            encoding="utf-8",
        )
        summary["report_json_path"] = str(args.output_json)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_run_live(args: argparse.Namespace) -> int:
    load_dotenv_if_present(args.env_file)
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    ncbi_key = (os.getenv("NCBI_API_KEY") or "").strip()
    extra_secrets = [s for s in (api_key, ncbi_key) if s]

    if not api_key:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        "Missing GROQ_API_KEY. Set GROQ_API_KEY in your shell or local .env file "
                        "before running run-live."
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    if not 1 <= args.max_results <= 200:
        print(
            json.dumps(
                {"ok": False, "error": "--max-results must be between 1 and 200."},
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    date_range, err_code = _resolve_live_date_range(args, extra_secrets=extra_secrets)
    if err_code is not None:
        return err_code

    try:
        request = _build_research_request(
            question=args.question,
            population=args.population,
            intervention=args.intervention,
            outcomes=args.outcome or list(DEFAULT_OUTCOMES),
            sources=[SourceType.PUBMED],
            publication_date_range=date_range,
        )
    except ValidationError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": redact_secrets_text(str(exc), extra_secrets=extra_secrets),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    groq_client = _resolve_groq_client(
        api_key=api_key,
        model_override=args.model,
        max_retries=3,
        min_request_interval_seconds=0.5,
    )
    pubmed_client = PubMedClient()
    budget_spec = ExecutionBudget(
        max_llm_calls=max(25, args.max_results * 2 + 10),
        max_pubmed_requests=max(10, (args.max_results // 10) + 10),
    )

    tracer: RunTracer | None = None
    jsonl_sink: JsonlFileTraceSink | None = None
    if args.trace_jsonl is not None:
        jsonl_sink = JsonlFileTraceSink(args.trace_jsonl)
        tracer = RunTracer(
            run_id="cli-live",
            sinks=[jsonl_sink],
            extra_secrets=extra_secrets,
        )

    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            pubmed_client=pubmed_client,
            pubmed_max_results=args.max_results,
            pubmed_page_size=min(args.max_results, 20),
            pubmed_recent_days=args.recent_days,
            pubmed_randomized_only=args.randomized_only or not args.all_study_types,
            pubmed_focus_intervention=True,
            pubmed_exclude_reviews=True,
        ),
        eligibility_agent=EligibilityAgent(llm=groq_client),
        summarizer_agent=SummarizerAgent(llm=groq_client),
        critic_agent=CriticAgent(llm=groq_client),
        execution_budget=budget_spec,
    )

    try:
        report = orchestrator.run(request, recipient=args.recipient, tracer=tracer)
    except ValidationError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": redact_secrets_text(str(exc), extra_secrets=extra_secrets),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    finally:
        if jsonl_sink is not None:
            jsonl_sink.close()

    synthetic_ids = [
        row.source_id
        for row in report.evidence_table
        if row.is_synthetic or row.source_type is SourceType.SYNTHETIC
    ]
    pubmed_ids = [
        row.source_id
        for row in report.evidence_table
        if not row.is_synthetic and row.source_type is SourceType.PUBMED
    ]
    live_claims, synthetic_claims = report.claim_provenance_counts
    summary: dict[str, Any] = {
        "ok": report.status is WorkflowStatus.AWAITING_APPROVAL,
        "run_id": report.run_id,
        "status": report.status.value,
        "model": groq_client.model,
        "search_date_utc": report.search_date_utc,
        "publication_date_range": (
            report.request.publication_date_range.model_dump()
            if report.request.publication_date_range is not None
            else None
        ),
        "recent_definition": report.recent_definition,
        "retrieval_completeness": (
            report.retrieval_completeness.value if report.retrieval_completeness else None
        ),
        "source_errors": {
            src.value: redact_secrets_text(msg, extra_secrets=extra_secrets)
            for src, msg in report.source_errors.items()
        },
        "screened_count": len(report.evidence_table),
        "pubmed_source_ids": pubmed_ids,
        "synthetic_source_ids": synthetic_ids,
        "included_source_ids": list(report.included_source_ids),
        "excluded_source_ids": list(report.excluded_source_ids),
        "needs_review_source_ids": list(report.needs_review_source_ids),
        "claim_count": len(report.claims),
        "live_claim_count": live_claims,
        "synthetic_claim_count": synthetic_claims,
        "critic_passed": report.critic_passed,
        "substantive_validation": report.has_substantive_validation,
        "live_substantive_validation": report.has_live_substantive_validation,
        "validation_scope": report.critic_validation_scope,
        "revision_count": report.revision_count,
        "has_draft_email": report.draft_email is not None,
        "draft_recipient": report.draft_email.recipient if report.draft_email else None,
        "draft_subject": report.draft_email.subject if report.draft_email else None,
        "draft_fingerprint": (
            compute_payload_fingerprint(report.draft_email)
            if report.draft_email is not None
            else None
        ),
        "email_sent": False,
        "limitations_and_disclosures": [
            redact_secrets_text(item, extra_secrets=extra_secrets)
            for item in report.limitations_and_disclosures
        ],
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            redact_secrets_text(report.model_dump_json(indent=2), extra_secrets=extra_secrets),
            encoding="utf-8",
        )
        summary["report_json_path"] = str(args.output_json)

    print(json.dumps(summary, indent=2))
    return 0 if report.status is WorkflowStatus.AWAITING_APPROVAL else 1


def _cmd_smoke_groq(args: argparse.Namespace) -> int:
    load_dotenv_if_present(args.env_file)
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        "Missing GROQ_API_KEY. Set GROQ_API_KEY in your shell or local .env file "
                        "before running smoke-groq."
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    client = _resolve_groq_client(api_key=api_key, model_override=args.model)
    try:
        parsed, meta = client.generate_structured_with_metadata(
            system_prompt='Respond ONLY with JSON matching {"status": "ok", "note": "connected"}.',
            user_prompt="Return the readiness ping JSON object.",
            response_model=_GroqSmokePing,
            max_tokens=64,
        )
    except LLMError as exc:
        print(
            json.dumps(
                {"ok": False, "error": redact_secrets_text(str(exc), extra_secrets=[api_key])},
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "provider": meta.provider,
                "model": meta.model,
                "ping_status": parsed.status,
                "validation_status": meta.validation_status,
                "duration_ms": round(meta.duration_ms, 2),
                "usage_available": meta.usage_available,
                "total_tokens": meta.total_tokens,
            },
            indent=2,
        )
    )
    return 0


def _cmd_smoke_pubmed(args: argparse.Namespace) -> int:
    load_dotenv_if_present(args.env_file)
    query_str = args.query or build_pubmed_query(
        population=DEFAULT_POPULATION,
        intervention=DEFAULT_INTERVENTION,
        outcomes=DEFAULT_OUTCOMES[:1],
        randomized_only=True,
    )
    client = PubMedClient()
    try:
        report = client.search(
            PubMedSearchQuery(
                query=query_str,
                max_results=args.max_results,
                page_size=min(args.max_results, 20),
            )
        )
    except PubMedError as exc:
        print(
            json.dumps({"ok": False, "error": redact_secrets_text(str(exc))}, indent=2),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "effective_query": report.effective_query,
                "search_date_utc": report.search_date_utc,
                "total_matching_count": report.total_matching_count,
                "fetched_pmid_count": report.fetched_pmid_count,
                "parsed_record_count": report.parsed_record_count,
                "skipped_article_count": report.skipped_article_count,
                "batch_errors": [redact_secrets_text(e) for e in report.batch_errors],
                "pmids": [rec.source_id for rec in report.records],
                "all_non_synthetic": all(
                    rec.source_type is SourceType.PUBMED
                    and rec.metadata.get("is_synthetic") is False
                    for rec in report.records
                ),
            },
            indent=2,
        )
    )
    return 0


def _resolve_gmail_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    cred_path = args.credentials_path or Path(
        os.getenv("GMAIL_CREDENTIALS_PATH") or DEFAULT_CREDENTIALS_PATH
    )
    token_path = args.token_path or Path(os.getenv("GMAIL_TOKEN_PATH") or DEFAULT_TOKEN_PATH)
    return cred_path, token_path


def _cmd_gmail_auth(args: argparse.Namespace) -> int:
    load_dotenv_if_present(args.env_file)
    cred_path, token_path = _resolve_gmail_paths(args)
    if not cred_path.is_file():
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"Missing Gmail Desktop OAuth client secrets file at '{cred_path}'. "
                        "Download OAuth Desktop client JSON from Google Cloud Console and save it "
                        "there (or set GMAIL_CREDENTIALS_PATH) before running gmail-auth."
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    try:
        saved = authorize_gmail_desktop(credentials_path=cred_path, token_path=token_path)
    except GmailError as exc:
        print(
            json.dumps({"ok": False, "error": redact_secrets_text(str(exc))}, indent=2),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "token_path": str(token_path),
                "scope": saved.get("scope"),
                "token_type": saved.get("token_type"),
                "has_refresh_token": bool(saved.get("refresh_token")),
                "expires_at": saved.get("expires_at"),
            },
            indent=2,
        )
    )
    return 0


def _cmd_gmail_verify(args: argparse.Namespace) -> int:
    load_dotenv_if_present(args.env_file)
    cred_path, token_path = _resolve_gmail_paths(args)
    sender = GmailApiSender(credentials_path=cred_path, token_path=token_path)
    try:
        token, secrets_list = sender._resolve_access_token()
    except GmailError as exc:
        print(
            json.dumps({"ok": False, "error": redact_secrets_text(str(exc))}, indent=2),
            file=sys.stderr,
        )
        return 2

    source_mode = (
        "env_access_token"
        if (sender.access_token and sender.access_token.strip())
        else (
            "env_refresh_token"
            if (sender.client_id and sender.client_secret and sender.refresh_token)
            else "saved_token_file"
        )
    )
    del token, secrets_list
    print(
        json.dumps(
            {
                "ok": True,
                "credential_source": source_mode,
                "token_ready": True,
                "token_path": str(token_path),
                "credentials_path_exists": cred_path.is_file(),
                "email_sent": False,
            },
            indent=2,
        )
    )
    return 0


def _cmd_gmail_send_demo(args: argparse.Namespace) -> int:
    load_dotenv_if_present(args.env_file)
    cred_path, token_path = _resolve_gmail_paths(args)
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    ncbi_key = (os.getenv("NCBI_API_KEY") or "").strip()
    extra_secrets = [s for s in (api_key, ncbi_key) if s]

    if args.include_pubmed and not 1 <= args.max_results <= 200:
        print(
            json.dumps(
                {"ok": False, "error": "--max-results must be between 1 and 200."},
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    date_range: PublicationDateRange | None = None
    if args.include_pubmed:
        date_range, err_code = _resolve_live_date_range(args, extra_secrets=extra_secrets)
        if err_code is not None:
            return err_code

    try:
        request = _build_research_request(
            question=args.question,
            population=args.population,
            intervention=args.intervention,
            outcomes=args.outcome or list(DEFAULT_OUTCOMES),
            sources=(
                [SourceType.SYNTHETIC, SourceType.PUBMED]
                if args.include_pubmed
                else [SourceType.SYNTHETIC]
            ),
            publication_date_range=date_range,
        )
    except ValidationError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": redact_secrets_text(str(exc), extra_secrets=extra_secrets),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    groq_client: GroqClient | None = None
    if args.include_pubmed and api_key:
        groq_client = _resolve_groq_client(
            api_key=api_key,
            model_override=args.model,
            max_retries=3,
            min_request_interval_seconds=0.5,
        )

    tracer: RunTracer | None = None
    jsonl_sink: JsonlFileTraceSink | None = None
    if args.trace_jsonl is not None:
        jsonl_sink = JsonlFileTraceSink(args.trace_jsonl)
        tracer = RunTracer(
            run_id="cli-gmail-demo",
            sinks=[jsonl_sink],
            extra_secrets=extra_secrets,
        )

    budget_spec = (
        ExecutionBudget(
            max_llm_calls=max(25, args.max_results * 2 + 10),
            max_pubmed_requests=max(10, (args.max_results // 10) + 10),
        )
        if args.include_pubmed
        else None
    )
    orchestrator = ResearchOrchestrator(
        retrieval_agent=SearchRetrievalAgent(
            synthetic_dataset_path=args.dataset,
            pubmed_client=PubMedClient() if args.include_pubmed else None,
            pubmed_max_results=args.max_results,
            pubmed_page_size=min(args.max_results, 20),
            pubmed_recent_days=args.recent_days,
            pubmed_randomized_only=args.randomized_only or not args.all_study_types,
            pubmed_focus_intervention=True,
            pubmed_exclude_reviews=True,
        ),
        eligibility_agent=EligibilityAgent(llm=groq_client),
        summarizer_agent=SummarizerAgent(llm=groq_client),
        critic_agent=CriticAgent(llm=groq_client),
        execution_budget=budget_spec,
    )
    try:
        report = orchestrator.run(request, recipient=args.recipient, tracer=tracer)
    finally:
        if jsonl_sink is not None:
            jsonl_sink.close()

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            redact_secrets_text(report.model_dump_json(indent=2), extra_secrets=extra_secrets),
            encoding="utf-8",
        )

    if report.draft_email is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "status": report.status.value,
                    "error": "Workflow did not produce a draft email payload for approval.",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    db_path = args.delivery_db or Path(
        os.getenv("EVIDENCEFLOW_DELIVERY_DB_PATH") or "data/evidenceflow_delivery.db"
    )
    ledger = DeliveryLedger(db_path=db_path)
    sender = GmailApiSender(credentials_path=cred_path, token_path=token_path)
    coordinator = DeliveryCoordinator(ledger=ledger, sender=sender)
    outcome = coordinator.deliver_via_cli(report, report.draft_email)

    live_claims, synthetic_claims = report.claim_provenance_counts
    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "workflow_status": outcome.workflow_status.value,
                "screened_count": len(report.evidence_table),
                "included_source_ids": list(report.included_source_ids),
                "excluded_source_ids": list(report.excluded_source_ids),
                "needs_review_source_ids": list(report.needs_review_source_ids),
                "claim_count": len(report.claims),
                "live_claim_count": live_claims,
                "synthetic_claim_count": synthetic_claims,
                "critic_passed": report.critic_passed,
                "live_substantive_validation": report.has_live_substantive_validation,
                "validation_scope": report.critic_validation_scope,
                "delivery_status": (
                    outcome.delivery_record.status.value if outcome.delivery_record else None
                ),
                "delivery_key": (
                    outcome.delivery_record.delivery_key if outcome.delivery_record else None
                ),
                "gmail_message_id": (
                    outcome.delivery_record.gmail_message_id if outcome.delivery_record else None
                ),
                "reused_sent_record": outcome.reused_sent_record,
                "retry_permitted": outcome.retry_permitted,
                "error": (
                    redact_secrets_text(outcome.error, extra_secrets=extra_secrets)
                    if outcome.error
                    else None
                ),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level EvidenceFlow CLI parser."""
    parser = argparse.ArgumentParser(
        prog="evidenceflow",
        description="EvidenceFlow clinical literature screening & safe delivery CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    offline = sub.add_parser(
        "run-offline",
        help="Run the deterministic offline synthetic screening & synthesis pipeline.",
    )
    offline.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/synthetic_clinical_abstracts.json"),
        help="Path to synthetic clinical abstracts JSON.",
    )
    offline.add_argument("--question", default=DEFAULT_QUESTION)
    offline.add_argument("--population", default=DEFAULT_POPULATION)
    offline.add_argument("--intervention", default=DEFAULT_INTERVENTION)
    offline.add_argument("--outcome", action="append", default=None)
    offline.add_argument("--recipient", default=None)
    offline.add_argument("--trace-jsonl", type=Path, default=None)
    offline.add_argument("--output-json", type=Path, default=None)

    live = sub.add_parser(
        "run-live",
        help="Run live PubMed + Groq research workflow and stop at AWAITING_APPROVAL.",
    )
    live.add_argument("--env-file", type=Path, default=Path(".env"))
    live.add_argument(
        "--query",
        "--question",
        dest="question",
        default=DEFAULT_QUESTION,
        help="Clinical research question to investigate.",
    )
    live.add_argument("--population", default=DEFAULT_POPULATION)
    live.add_argument("--intervention", default=DEFAULT_INTERVENTION)
    live.add_argument("--outcome", action="append", default=None)
    live.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Maximum PubMed articles to retrieve (1..200).",
    )
    live.add_argument("--recent-days", type=int, default=None)
    live.add_argument("--min-year", type=int, default=None)
    live.add_argument("--max-year", type=int, default=None)
    live.add_argument(
        "--all-years",
        action="store_true",
        help="Search all publication years rather than defaulting to >= 2015.",
    )
    live.add_argument("--randomized-only", action="store_true")
    live.add_argument(
        "--all-study-types",
        action="store_true",
        help="Do not filter PubMed ESearch by Randomized Controlled Trial publication type.",
    )
    live.add_argument("--model", default=None, help="Optional override for GROQ_MODEL.")
    live.add_argument(
        "--recipient",
        required=True,
        help="Recipient email for the approval-ready draft (run-live never sends email).",
    )
    live.add_argument("--trace-jsonl", type=Path, default=None)
    live.add_argument("--output-json", type=Path, default=None)

    eval_cmd = sub.add_parser(
        "evaluate",
        help="Run the M7.4 deterministic synthetic evaluation benchmark.",
    )
    eval_cmd.add_argument("eval_args", nargs=argparse.REMAINDER)

    groq = sub.add_parser(
        "smoke-groq",
        help="Verify live Groq API connectivity & structured JSON output (read-only ping).",
    )
    groq.add_argument("--env-file", type=Path, default=Path(".env"))
    groq.add_argument("--model", default=None)

    pubmed = sub.add_parser(
        "smoke-pubmed",
        help="Verify live NCBI PubMed E-utilities retrieval without synthetic fallback.",
    )
    pubmed.add_argument("--env-file", type=Path, default=Path(".env"))
    pubmed.add_argument("--query", default=None)
    pubmed.add_argument("--max-results", type=int, default=2)

    g_auth = sub.add_parser(
        "gmail-auth",
        help="Run manual Desktop OAuth2 browser consent and save local token JSON.",
    )
    g_auth.add_argument("--env-file", type=Path, default=Path(".env"))
    g_auth.add_argument("--credentials-path", type=Path, default=None)
    g_auth.add_argument("--token-path", type=Path, default=None)

    g_verify = sub.add_parser(
        "gmail-verify",
        help="Verify configured Gmail OAuth credentials/token without sending any email.",
    )
    g_verify.add_argument("--env-file", type=Path, default=Path(".env"))
    g_verify.add_argument("--credentials-path", type=Path, default=None)
    g_verify.add_argument("--token-path", type=Path, default=None)

    g_send = sub.add_parser(
        "gmail-send-demo",
        help="Generate research report draft and require interactive CLI human approval to send.",
    )
    g_send.add_argument("--env-file", type=Path, default=Path(".env"))
    g_send.add_argument("--recipient", required=True)
    g_send.add_argument(
        "--dataset", type=Path, default=Path("data/synthetic_clinical_abstracts.json")
    )
    g_send.add_argument("--query", "--question", dest="question", default=DEFAULT_QUESTION)
    g_send.add_argument("--population", default=DEFAULT_POPULATION)
    g_send.add_argument("--intervention", default=DEFAULT_INTERVENTION)
    g_send.add_argument("--outcome", action="append", default=None)
    g_send.add_argument("--include-pubmed", action="store_true")
    g_send.add_argument(
        "--max-results",
        type=int,
        default=25,
        help="Maximum PubMed articles to retrieve when --include-pubmed is set (1..200).",
    )
    g_send.add_argument("--recent-days", type=int, default=None)
    g_send.add_argument("--min-year", type=int, default=None)
    g_send.add_argument("--max-year", type=int, default=None)
    g_send.add_argument(
        "--all-years",
        action="store_true",
        help="Search all publication years rather than defaulting to >= 2015.",
    )
    g_send.add_argument("--randomized-only", action="store_true")
    g_send.add_argument(
        "--all-study-types",
        action="store_true",
        help="Do not filter PubMed ESearch by Randomized Controlled Trial publication type.",
    )
    g_send.add_argument("--model", default=None, help="Optional override for GROQ_MODEL.")
    g_send.add_argument("--credentials-path", type=Path, default=None)
    g_send.add_argument("--token-path", type=Path, default=None)
    g_send.add_argument("--delivery-db", type=Path, default=None)
    g_send.add_argument("--trace-jsonl", type=Path, default=None)
    g_send.add_argument("--output-json", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for EvidenceFlow."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "run-offline":
        return _cmd_run_offline(args)
    if args.command == "run-live":
        return _cmd_run_live(args)
    if args.command == "evaluate":
        return evaluation_cli_main(list(args.eval_args))
    if args.command == "smoke-groq":
        return _cmd_smoke_groq(args)
    if args.command == "smoke-pubmed":
        return _cmd_smoke_pubmed(args)
    if args.command == "gmail-auth":
        return _cmd_gmail_auth(args)
    if args.command == "gmail-verify":
        return _cmd_gmail_verify(args)
    if args.command == "gmail-send-demo":
        return _cmd_gmail_send_demo(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
