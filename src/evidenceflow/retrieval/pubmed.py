"""Live PubMed E-utilities retrieval client and XML parsers (stdlib-only HTTP/XML)."""

import contextlib
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from evidenceflow.observability.budget import BudgetCategory, BudgetExceededError, BudgetTracker
from evidenceflow.observability.context import (
    get_active_budget,
    get_active_span_id,
    get_active_tracer,
)
from evidenceflow.observability.models import TelemetryEventKind
from evidenceflow.observability.sanitizer import format_sanitized_error, redact_secrets_text
from evidenceflow.observability.tracer import RunTracer
from evidenceflow.retrieval.ingestion import derive_study_metadata
from evidenceflow.retrieval.models import PubMedRetrievalReport, PubMedSearchQuery
from evidenceflow.schemas import SourceRecord, SourceType

TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2}|2100)\b")


class PubMedError(Exception):
    """Base exception for PubMed E-utilities retrieval failures."""


class PubMedTransientError(PubMedError):
    """Retryable network timeout, connection error, or transient HTTP failure."""


class PubMedRequestError(PubMedError):
    """Non-retryable client configuration, query, or HTTP 4xx request failure."""


class PubMedParseError(PubMedError):
    """Malformed XML or E-utilities <ERROR> response payload."""


def _redact_secrets(text: str, api_key: str | None = None) -> str:
    """Redact api_key query parameters and raw key literals from logs/errors."""
    extra = [api_key] if api_key else ()
    return redact_secrets_text(text, extra_secrets=extra)


def _element_text(element: ET.Element | None) -> str:
    """Extract normalized text across an element and inline children (<i>, <sub>, <sup>)."""
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def build_pubmed_query(
    *,
    population: str,
    intervention: str,
    outcomes: Sequence[str],
    randomized_only: bool = False,
    focus_intervention: bool = False,
    exclude_reviews: bool = False,
) -> str:
    """Construct a deterministic boolean PICO query string for PubMed ESearch."""
    clean_pop = population.strip()
    clean_int = intervention.strip()
    clean_outcomes = [item.strip() for item in outcomes if item.strip()]

    if not clean_pop:
        raise PubMedRequestError("population must not be empty when building a PubMed query.")
    if not clean_int:
        raise PubMedRequestError("intervention must not be empty when building a PubMed query.")
    if not clean_outcomes:
        raise PubMedRequestError("outcomes must contain at least one non-empty entry.")

    if len(clean_outcomes) == 1:
        outcome_clause = f"({clean_outcomes[0]})"
    else:
        joined = " OR ".join(f"({item})" for item in clean_outcomes)
        outcome_clause = f"({joined})"

    if focus_intervention:
        intervention_clause = f'({clean_int}[Title] NOT "add-on to {clean_int}"[Title])'
    else:
        intervention_clause = f"({clean_int})"

    query = f"({clean_pop}) AND {intervention_clause} AND {outcome_clause}"
    if randomized_only:
        query = f"{query} AND (Randomized Controlled Trial[Publication Type])"
    if exclude_reviews:
        query = f"{query} NOT (Review[Publication Type])"
    return query


def parse_esearch_xml(xml_text: str) -> tuple[int, list[str]]:
    """Parse ESearch XML into (total_matching_count, pmids)."""
    if not xml_text.strip():
        raise PubMedParseError("ESearch response body is empty.")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise PubMedParseError(f"Malformed ESearch XML: {exc}") from exc

    error_el = root if root.tag == "ERROR" else root.find(".//ERROR")
    if error_el is not None:
        msg = _element_text(error_el) or "Unknown ESearch error"
        raise PubMedParseError(f"PubMed ESearch returned ERROR: {msg}")

    count_el = root.find("Count")
    if count_el is None:
        count_el = root.find(".//Count")
    count_text = _element_text(count_el)
    if not count_text.isdigit():
        raise PubMedParseError(f"ESearch XML missing valid integer <Count>: {count_text!r}")
    total_count = int(count_text)

    pmids: list[str] = []
    for id_el in root.findall("./IdList/Id"):
        pmid = _element_text(id_el)
        if not pmid or not pmid.isdigit():
            raise PubMedParseError(f"ESearch XML contains non-numeric PMID: {pmid!r}")
        pmids.append(pmid)

    return total_count, pmids


def _extract_publication_year(article_el: ET.Element) -> tuple[int | None, str | None]:
    """Extract publication_year (1800..2100) and raw PubDate text without guessing."""
    pub_date_el = article_el.find("./Journal/JournalIssue/PubDate")
    pub_date_raw: str | None = None
    year_int: int | None = None

    if pub_date_el is not None:
        year_text = _element_text(pub_date_el.find("Year"))
        month_text = _element_text(pub_date_el.find("Month"))
        day_text = _element_text(pub_date_el.find("Day"))
        medline_text = _element_text(pub_date_el.find("MedlineDate"))

        if medline_text:
            pub_date_raw = medline_text
        else:
            parts = [part for part in (year_text, month_text, day_text) if part]
            pub_date_raw = " ".join(parts) if parts else None

        if year_text.isdigit():
            candidate = int(year_text)
            if 1800 <= candidate <= 2100:
                year_int = candidate
        elif medline_text:
            match = _FOUR_DIGIT_YEAR_RE.search(medline_text)
            if match:
                year_int = int(match.group(1))

    if year_int is None:
        article_date_year = _element_text(article_el.find("./ArticleDate/Year"))
        if article_date_year.isdigit():
            candidate = int(article_date_year)
            if 1800 <= candidate <= 2100:
                year_int = candidate

    return year_int, pub_date_raw


def _extract_abstract(article_el: ET.Element) -> str | None:
    """Extract unstructured or structured labeled abstract sections cleanly."""
    sections: list[str] = []
    for abs_el in article_el.findall("./Abstract/AbstractText"):
        text = _element_text(abs_el)
        if not text:
            continue
        label = (abs_el.attrib.get("Label") or "").strip()
        if label:
            sections.append(f"{label}: {text}")
        else:
            sections.append(text)
    if not sections:
        return None
    return "\n".join(sections)


def _extract_authors(article_el: ET.Element) -> list[str]:
    """Extract personal or collective author names from AuthorList."""
    authors: list[str] = []
    for author_el in article_el.findall("./AuthorList/Author"):
        collective = _element_text(author_el.find("CollectiveName"))
        if collective:
            authors.append(collective)
            continue
        last_name = _element_text(author_el.find("LastName"))
        fore_name = _element_text(author_el.find("ForeName"))
        initials = _element_text(author_el.find("Initials"))
        given = fore_name or initials
        if last_name and given:
            authors.append(f"{given} {last_name}")
        elif last_name:
            authors.append(last_name)
    return authors


def _extract_doi(pubmed_article: ET.Element, article_el: ET.Element) -> str | None:
    """Extract DOI from PubmedData/ArticleIdList or Article/ELocationID."""
    for aid_el in pubmed_article.findall("./PubmedData/ArticleIdList/ArticleId"):
        if aid_el.attrib.get("IdType") == "doi":
            doi = _element_text(aid_el)
            if doi:
                return doi
    for eloc_el in article_el.findall("./ELocationID"):
        if eloc_el.attrib.get("EIdType") == "doi":
            doi = _element_text(eloc_el)
            if doi:
                return doi
    return None


def parse_efetch_xml(
    xml_text: str,
    *,
    search_date_utc: str,
    recent_definition: str | None = None,
    retrieved_at: datetime | None = None,
) -> tuple[list[SourceRecord], list[str]]:
    """Parse PubMed EFetch XML into validated SourceRecord entries and skip reasons."""
    if not xml_text.strip():
        raise PubMedParseError("EFetch response body is empty.")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise PubMedParseError(f"Malformed EFetch XML: {exc}") from exc

    error_el = root if root.tag == "ERROR" else root.find(".//ERROR")
    if error_el is not None:
        msg = _element_text(error_el) or "Unknown EFetch error"
        raise PubMedParseError(f"PubMed EFetch returned ERROR: {msg}")

    effective_retrieved_at = (
        retrieved_at if retrieved_at is not None else datetime.now(timezone.utc)
    )
    if effective_retrieved_at.tzinfo is None:
        effective_retrieved_at = effective_retrieved_at.replace(tzinfo=timezone.utc)

    if root.tag == "PubmedArticleSet":
        children = list(root)
    elif root.tag == "PubmedArticle":
        children = [root]
    else:
        raise PubMedParseError(f"Unexpected EFetch root XML element: {root.tag!r}")

    records: list[SourceRecord] = []
    skipped_reasons: list[str] = []

    for index, child in enumerate(children):
        if child.tag == "PubmedBookArticle":
            book_pmid = _element_text(child.find("./BookDocument/PMID"))
            label = f"PMID:{book_pmid}" if book_pmid else f"index={index}"
            skipped_reasons.append(f"Skipped PubmedBookArticle ({label}); books are unsupported.")
            continue

        if child.tag != "PubmedArticle":
            skipped_reasons.append(
                f"Skipped unsupported XML element <{child.tag}> at index={index}."
            )
            continue

        pmid = _element_text(child.find("./MedlineCitation/PMID"))
        if not pmid or not pmid.isdigit():
            skipped_reasons.append(
                f"Skipped PubmedArticle at index={index}: missing or non-numeric PMID ({pmid!r})."
            )
            continue

        article_el = child.find("./MedlineCitation/Article")
        if article_el is None:
            skipped_reasons.append(f"Skipped PMID:{pmid}: missing <Article> element.")
            continue

        title = _element_text(article_el.find("ArticleTitle"))
        if not title:
            skipped_reasons.append(f"Skipped PMID:{pmid}: missing or empty <ArticleTitle>.")
            continue

        abstract = _extract_abstract(article_el)
        publication_year, pub_date_raw = _extract_publication_year(article_el)
        publication_types = [
            pt_text
            for pt_el in article_el.findall("./PublicationTypeList/PublicationType")
            if (pt_text := _element_text(pt_el))
        ]
        journal = _element_text(article_el.find("./Journal/ISOAbbreviation")) or _element_text(
            article_el.find("./Journal/Title")
        )
        authors = _extract_authors(article_el)
        doi = _extract_doi(child, article_el)

        metadata: dict[str, Any] = {
            "pmid": pmid,
            "is_synthetic": False,
            "search_date_utc": search_date_utc,
            "recent_definition": recent_definition,
            "original": {
                "pmid": pmid,
                "publication_types": publication_types,
                "journal": journal or None,
                "authors": authors,
                "pub_date_raw": pub_date_raw,
                "doi": doi,
            },
            "derived": derive_study_metadata(publication_types, abstract),
        }

        try:
            record = SourceRecord(
                source_id=f"PMID:{pmid}",
                source_type=SourceType.PUBMED,
                title=title,
                publication_year=publication_year,
                abstract=abstract,
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                retrieved_at=effective_retrieved_at,
                metadata=metadata,
            )
        except ValidationError as exc:
            skipped_reasons.append(f"Skipped PMID:{pmid}: record validation failed ({exc}).")
            continue

        records.append(record)

    return records, skipped_reasons


@runtime_checkable
class PubMedDispatchTransport(Protocol):
    """Two-phase HTTP transport separating outbound dispatch from response reading.

    Because OS thread preemption between releasing a rate-limit lock and calling a
    monolithic ``transport(url, timeout)`` callable lets later callers overtake an
    earlier reservation, separating ``begin_dispatch`` from blocking response reading
    lets ``PubMedClient`` hold the FIFO dispatch turn until request initiation occurs
    while still allowing blocking response reads and XML parsing to proceed concurrently.
    """

    def begin_dispatch(self, url: str, timeout_seconds: float) -> Callable[[], tuple[int, str]]:
        """Initiate the HTTP request and return a completion thunk yielding (status, body)."""
        ...


def _default_urllib_transport(url: str, timeout_seconds: float) -> tuple[int, str]:
    """Standard-library HTTP GET transport returning (status_code, decoded_body)."""
    return _DefaultUrllibDispatchTransport().begin_dispatch(url, timeout_seconds)()


class _DefaultUrllibDispatchTransport:
    """Default stdlib urllib transport splitting request dispatch from response reading."""

    def begin_dispatch(self, url: str, timeout_seconds: float) -> Callable[[], tuple[int, str]]:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "EvidenceFlow/0.1.0 (+https://pubmed.ncbi.nlm.nih.gov/)"},
        )
        try:
            response = urllib.request.urlopen(request, timeout=timeout_seconds)
        except urllib.error.HTTPError as exc:
            http_err = exc

            def _read_http_error() -> tuple[int, str]:
                try:
                    error_body = (
                        http_err.read().decode("utf-8", errors="replace")
                        if http_err.fp
                        else str(http_err)
                    )
                    return int(http_err.code), error_body
                finally:
                    http_err.close()

            return _read_http_error
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PubMedTransientError(
                f"Network error calling {_redact_secrets(url)}: {_redact_secrets(str(exc))}"
            ) from exc

        def _read_ok_response() -> tuple[int, str]:
            try:
                status = int(getattr(response, "status", 200))
                body = response.read().decode("utf-8", errors="replace")
                return status, body
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise PubMedTransientError(
                    f"Network error reading {_redact_secrets(url)}: {_redact_secrets(str(exc))}"
                ) from exc
            finally:
                response.close()

        return _read_ok_response


@dataclass
class PubMedClient:
    """Rate-limited, bounded-retry PubMed E-utilities retrieval client."""

    api_key: str | None = field(default_factory=lambda: os.getenv("NCBI_API_KEY") or None)
    email: str | None = field(default_factory=lambda: os.getenv("NCBI_EMAIL") or None)
    tool: str = "evidenceflow"
    base_url: str = DEFAULT_EUTILS_BASE_URL
    timeout_seconds: float = 10.0
    max_retries: int = 2
    backoff_base_seconds: float = 0.5
    min_request_interval_seconds: float | None = None
    transport: Callable[[str, float], tuple[int, str]] | PubMedDispatchTransport | None = None
    sleep_fn: Callable[[float], None] = time.sleep
    clock_fn: Callable[[], float] = time.monotonic
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    budget: BudgetTracker | None = None
    tracer: RunTracer | None = None
    _last_request_at: float | None = field(default=None, init=False, repr=False)
    _rate_limit_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _dispatch_cond: threading.Condition = field(init=False, repr=False)
    _next_ticket: int = field(default=0, init=False, repr=False)
    _dispatch_turn: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._dispatch_cond = threading.Condition(self._rate_limit_lock)
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must be >= 0.")
        if self.min_request_interval_seconds is None:
            self.min_request_interval_seconds = 0.11 if self.api_key else 0.35
        elif self.min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds must be >= 0.")

    def _effective_budget(self) -> BudgetTracker | None:
        return get_active_budget() or self.budget

    def _effective_tracer(self) -> RunTracer | None:
        return get_active_tracer() or self.tracer

    def _execute_paced_dispatch(
        self,
        url: str,
        active_transport: Callable[[str, float], tuple[int, str]] | PubMedDispatchTransport,
    ) -> tuple[int, str, float]:
        """Enforce FIFO request-start pacing and dispatch without serializing slow response reads.

        Returns ``(status_code, body, transport_duration_ms)``.
        """
        interval = self.min_request_interval_seconds or 0.0
        complete_fn: Callable[[], tuple[int, str]] | None = None
        dispatch_clk: float

        with self._dispatch_cond:
            my_ticket = self._next_ticket
            self._next_ticket += 1
            while self._dispatch_turn != my_ticket:
                self._dispatch_cond.wait()

            dispatch_clk = self.clock_fn()
            try:
                while True:
                    now_clk = self.clock_fn()
                    if self._last_request_at is None or interval <= 0:
                        break
                    elapsed = now_clk - self._last_request_at
                    if elapsed + 1e-12 >= interval:
                        break
                    wait_seconds = interval - elapsed
                    # Release cond during sleep_fn while retaining _dispatch_turn == my_ticket
                    # so waiting threads cannot overtake this ticket even if preempted.
                    self._dispatch_cond.release()
                    try:
                        self.sleep_fn(wait_seconds)
                    finally:
                        self._dispatch_cond.acquire()

                dispatch_clk = self.clock_fn()
                if isinstance(active_transport, PubMedDispatchTransport):
                    complete_fn = active_transport.begin_dispatch(url, self.timeout_seconds)
                    self._last_request_at = self.clock_fn()
                else:
                    self._last_request_at = dispatch_clk
            except BaseException:
                if isinstance(active_transport, PubMedDispatchTransport):
                    with contextlib.suppress(Exception):
                        self._last_request_at = self.clock_fn()
                raise
            finally:
                if self._dispatch_turn == my_ticket:
                    self._dispatch_turn += 1
                    self._dispatch_cond.notify_all()

        if complete_fn is not None:
            status_code, body = complete_fn()
        else:
            assert not isinstance(active_transport, PubMedDispatchTransport)
            status_code, body = active_transport(url, self.timeout_seconds)
        duration_ms = max(0.0, (self.clock_fn() - dispatch_clk) * 1000.0)
        return status_code, body, duration_ms

    def _build_url(self, endpoint: str, params: dict[str, str]) -> str:
        full_params = dict(params)
        if self.tool:
            full_params["tool"] = self.tool
        if self.email:
            full_params["email"] = self.email
        if self.api_key:
            full_params["api_key"] = self.api_key
        base = self.base_url.rstrip("/")
        encoded = urllib.parse.urlencode(full_params)
        return f"{base}/{endpoint}?{encoded}"

    def _emit_tool_event(
        self,
        *,
        endpoint: str,
        attempt: int,
        status: str,
        duration_ms: float,
        status_code: int | None = None,
        error_type: str | None = None,
        sanitized_error: str | None = None,
    ) -> None:
        active_tracer = self._effective_tracer()
        if active_tracer is None:
            return
        attrs: dict[str, Any] = {
            "endpoint": endpoint,
            "attempt": attempt,
        }
        if status_code is not None:
            attrs["http_status"] = status_code
        active_tracer.record_event(
            TelemetryEventKind.TOOL_INVOKED,
            component=f"PubMedClient.{endpoint}",
            status=status,
            parent_span_id=get_active_span_id(),
            duration_ms=duration_ms,
            error_type=error_type,
            sanitized_error=sanitized_error,
            attributes=attrs,
        )

    def _request_with_retries(self, url: str, *, endpoint: str = "eutils") -> str:
        active_transport: Callable[[str, float], tuple[int, str]] | PubMedDispatchTransport = (
            self.transport if self.transport is not None else _DefaultUrllibDispatchTransport()
        )
        active_budget = self._effective_budget()
        redacted_url = _redact_secrets(url, self.api_key)

        for attempt in range(self.max_retries + 1):
            if active_budget is not None:
                active_budget.reserve_pubmed_request()
            attempt_start = self.clock_fn()
            try:
                status_code, body, duration_ms = self._execute_paced_dispatch(url, active_transport)
            except PubMedTransientError as exc:
                duration_ms = max(0.0, (self.clock_fn() - attempt_start) * 1000.0)
                safe_msg = _redact_secrets(str(exc), self.api_key)
                will_retry = attempt < self.max_retries
                self._emit_tool_event(
                    endpoint=endpoint,
                    attempt=attempt + 1,
                    status="retrying" if will_retry else "failed",
                    duration_ms=duration_ms,
                    error_type=PubMedTransientError.__name__,
                    sanitized_error=safe_msg,
                )
                if will_retry:
                    self.sleep_fn(self.backoff_base_seconds * (2**attempt))
                    continue
                raise PubMedTransientError(safe_msg) from exc
            except (TimeoutError, OSError) as exc:
                duration_ms = max(0.0, (self.clock_fn() - attempt_start) * 1000.0)
                safe_msg = _redact_secrets(
                    f"Transient network failure for {redacted_url}: {exc}",
                    self.api_key,
                )
                will_retry = attempt < self.max_retries
                self._emit_tool_event(
                    endpoint=endpoint,
                    attempt=attempt + 1,
                    status="retrying" if will_retry else "failed",
                    duration_ms=duration_ms,
                    error_type=type(exc).__name__,
                    sanitized_error=safe_msg,
                )
                if will_retry:
                    self.sleep_fn(self.backoff_base_seconds * (2**attempt))
                    continue
                raise PubMedTransientError(safe_msg) from exc

            if status_code == 200:
                self._emit_tool_event(
                    endpoint=endpoint,
                    attempt=attempt + 1,
                    status="succeeded",
                    duration_ms=duration_ms,
                    status_code=200,
                )
                return body

            safe_body = _redact_secrets(body[:300], self.api_key)
            if status_code in TRANSIENT_HTTP_STATUS_CODES:
                will_retry = attempt < self.max_retries
                self._emit_tool_event(
                    endpoint=endpoint,
                    attempt=attempt + 1,
                    status="retrying" if will_retry else "failed",
                    duration_ms=duration_ms,
                    status_code=status_code,
                    error_type=PubMedTransientError.__name__,
                    sanitized_error=f"PubMed transient HTTP {status_code}: {safe_body}",
                )
                if will_retry:
                    self.sleep_fn(self.backoff_base_seconds * (2**attempt))
                    continue
                raise PubMedTransientError(
                    f"PubMed transient HTTP {status_code} for {redacted_url}: {safe_body}"
                )

            req_err_msg = (
                f"PubMed request failed with HTTP {status_code} for {redacted_url}: {safe_body}"
            )
            self._emit_tool_event(
                endpoint=endpoint,
                attempt=attempt + 1,
                status="failed",
                duration_ms=duration_ms,
                status_code=status_code,
                error_type=PubMedRequestError.__name__,
                sanitized_error=req_err_msg,
            )
            raise PubMedRequestError(req_err_msg)

        raise PubMedTransientError(f"PubMed retries exhausted for {redacted_url}")

    def search(self, query_params: PubMedSearchQuery) -> PubMedRetrievalReport:
        """Execute paginated ESearch followed by batched EFetch with strict provenance."""
        now_dt = self.now_fn()
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_utc = now_dt.astimezone(timezone.utc)
        search_date_utc = now_utc.isoformat()

        date_params: dict[str, str] = {}
        recent_definition: str | None = None
        effective_query = query_params.query

        if query_params.recent_days is not None:
            date_params = {
                "datetype": "pdat",
                "reldate": str(query_params.recent_days),
            }
            recent_definition = f"pdat:reldate={query_params.recent_days}_days"
            effective_query = f"{query_params.query} [{recent_definition}]"
        elif query_params.min_year is not None or query_params.max_year is not None:
            start_year = query_params.min_year if query_params.min_year is not None else 1800
            end_year = query_params.max_year if query_params.max_year is not None else now_utc.year
            mindate = f"{start_year}/01/01"
            maxdate = f"{end_year}/12/31"
            date_params = {
                "datetype": "pdat",
                "mindate": mindate,
                "maxdate": maxdate,
            }
            recent_definition = f"pdat:{start_year}-01-01..{end_year}-12-31"
            effective_query = f"{query_params.query} [{recent_definition}]"

        all_pmids: list[str] = []
        batch_errors: list[str] = []
        total_matching_count = 0
        retstart = 0

        while len(all_pmids) < query_params.max_results:
            batch_retmax = min(query_params.page_size, query_params.max_results - len(all_pmids))
            esearch_params: dict[str, str] = {
                "db": "pubmed",
                "term": query_params.query,
                "retmode": "xml",
                "retstart": str(retstart),
                "retmax": str(batch_retmax),
                "sort": query_params.sort,
                **date_params,
            }
            esearch_url = self._build_url("esearch.fcgi", esearch_params)
            try:
                esearch_xml = self._request_with_retries(esearch_url, endpoint="esearch")
                page_count, page_pmids = parse_esearch_xml(esearch_xml)
            except BudgetExceededError as exc:
                if exc.category is BudgetCategory.RUN_WALL_CLOCK or not all_pmids:
                    raise
                _, err_msg = format_sanitized_error(
                    exc, extra_secrets=[self.api_key] if self.api_key else ()
                )
                batch_errors.append(f"Partial ESearch failure at retstart={retstart}: {err_msg}")
                break
            except PubMedError as exc:
                if not all_pmids:
                    raise
                _, err_msg = format_sanitized_error(
                    exc, extra_secrets=[self.api_key] if self.api_key else ()
                )
                batch_errors.append(f"Partial ESearch failure at retstart={retstart}: {err_msg}")
                break

            if retstart == 0:
                total_matching_count = page_count

            if page_count == 0 or not page_pmids:
                break

            all_pmids.extend(page_pmids)
            retstart += len(page_pmids)
            if retstart >= total_matching_count or len(page_pmids) < batch_retmax:
                break

        unique_pmids: list[str] = []
        duplicate_pmids_removed: list[str] = []
        seen_pmids: set[str] = set()
        for pmid in all_pmids:
            if pmid in seen_pmids:
                duplicate_pmids_removed.append(pmid)
            else:
                seen_pmids.add(pmid)
                unique_pmids.append(pmid)

        if not unique_pmids:
            return PubMedRetrievalReport(
                query=query_params.query,
                effective_query=effective_query,
                search_date_utc=search_date_utc,
                recent_definition=recent_definition,
                total_matching_count=total_matching_count,
                fetched_pmid_count=len(all_pmids),
                deduplicated_pmid_count=0,
                duplicate_pmids_removed=duplicate_pmids_removed,
                parsed_record_count=0,
                skipped_article_count=0,
                skipped_reasons=[],
                records=[],
            )

        records: list[SourceRecord] = []
        skipped_reasons: list[str] = []
        batch_size = query_params.page_size

        for start in range(0, len(unique_pmids), batch_size):
            batch = unique_pmids[start : start + batch_size]
            efetch_url = self._build_url(
                "efetch.fcgi",
                {
                    "db": "pubmed",
                    "id": ",".join(batch),
                    "retmode": "xml",
                    "rettype": "abstract",
                },
            )
            try:
                efetch_xml = self._request_with_retries(efetch_url, endpoint="efetch")
                batch_records, batch_skipped = parse_efetch_xml(
                    efetch_xml,
                    search_date_utc=search_date_utc,
                    recent_definition=recent_definition,
                    retrieved_at=now_utc,
                )
            except BudgetExceededError as exc:
                if exc.category is BudgetCategory.RUN_WALL_CLOCK or not records:
                    raise
                _, err_msg = format_sanitized_error(
                    exc, extra_secrets=[self.api_key] if self.api_key else ()
                )
                batch_errors.append(f"Partial EFetch batch failure at offset={start}: {err_msg}")
                break
            except PubMedError as exc:
                if not records:
                    raise
                _, err_msg = format_sanitized_error(
                    exc, extra_secrets=[self.api_key] if self.api_key else ()
                )
                batch_errors.append(f"Partial EFetch batch failure at offset={start}: {err_msg}")
                break
            records.extend(batch_records)
            skipped_reasons.extend(batch_skipped)

        return PubMedRetrievalReport(
            query=query_params.query,
            effective_query=effective_query,
            search_date_utc=search_date_utc,
            recent_definition=recent_definition,
            total_matching_count=total_matching_count,
            fetched_pmid_count=len(all_pmids),
            deduplicated_pmid_count=len(unique_pmids),
            duplicate_pmids_removed=duplicate_pmids_removed,
            parsed_record_count=len(records),
            skipped_article_count=len(skipped_reasons),
            skipped_reasons=skipped_reasons,
            batch_errors=batch_errors,
            records=records,
        )
