"""Runtime LLM provider interfaces and stdlib Groq Chat Completions client."""

import email.utils
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from evidenceflow.observability.budget import BudgetExceededError, BudgetTracker
from evidenceflow.observability.context import (
    get_active_budget,
    get_active_span_id,
    get_active_tracer,
)
from evidenceflow.observability.models import (
    LLMCallMetadata,
    LLMValidationStatus,
    TelemetryEventKind,
)
from evidenceflow.observability.sanitizer import redact_secrets_text
from evidenceflow.observability.tracer import RunTracer

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
TRANSIENT_LLM_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_JSON_WORD_RE = re.compile(r"\bjson\b", re.IGNORECASE)
_GROQ_RETRY_HINT_RE = re.compile(
    r"\btry\s+again\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s|seconds?)\b",
    re.IGNORECASE,
)


class LLMError(Exception):
    """Base exception for LLM provider failures."""


class LLMTransientError(LLMError):
    """Retryable timeout, network error, or transient HTTP failure."""


class LLMRequestError(LLMError):
    """Non-retryable configuration, auth, or client request error."""


class LLMResponseError(LLMError):
    """Malformed JSON or schema-invalid response returned by the model."""


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal LLM provider boundary without tool execution capabilities."""

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a plain-text completion for untrusted evidence processing."""
        ...

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> TModel:
        """Generate and validate a structured Pydantic output from the model."""
        ...


LLMCompleter = LLMProvider


def _redact_secrets(text: str, api_key: str | None = None) -> str:
    """Redact Bearer credentials and raw API keys from exception text."""
    extra = [api_key] if api_key else ()
    return redact_secrets_text(text, extra_secrets=extra)


def _strip_json_fences(raw_content: str) -> str:
    match = _CODE_FENCE_RE.match(raw_content)
    if match:
        return match.group(1).strip()
    return raw_content.strip()


def _ensure_json_prompt_instruction(system_prompt: str, user_prompt: str) -> str:
    """Guarantee messages contain the word 'json' when response_format=json_object is used."""
    if _JSON_WORD_RE.search(system_prompt) or _JSON_WORD_RE.search(user_prompt):
        return system_prompt
    instruction = "Respond only with a valid JSON object."
    stripped = system_prompt.rstrip()
    return f"{stripped} {instruction}" if stripped else instruction


def _non_negative_strict_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _extract_usage_counts(raw_usage: object) -> tuple[bool, int | None, int | None, int | None]:
    """Extract provider-reported token counts cleanly without estimating missing fields."""
    if not isinstance(raw_usage, dict):
        return False, None, None, None
    prompt_tokens = _non_negative_strict_int(raw_usage.get("prompt_tokens"))
    completion_tokens = _non_negative_strict_int(raw_usage.get("completion_tokens"))
    total_tokens = _non_negative_strict_int(raw_usage.get("total_tokens"))
    usage_available = any(
        tok is not None for tok in (prompt_tokens, completion_tokens, total_tokens)
    )
    return usage_available, prompt_tokens, completion_tokens, total_tokens


def _parse_retry_after_seconds(
    headers: Mapping[str, str] | None,
    body: str | None = None,
    *,
    now_utc: datetime | None = None,
) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) or 429 body wait hint."""
    if headers:
        raw_header: str | None = None
        for key, value in headers.items():
            if key.lower() == "retry-after" and isinstance(value, str) and value.strip():
                raw_header = value.strip()
                break
        if raw_header is not None:
            try:
                numeric = float(raw_header)
                if math.isfinite(numeric) and numeric >= 0.0:
                    return numeric
            except ValueError:
                pass
            try:
                target_dt = email.utils.parsedate_to_datetime(raw_header)
                if target_dt.tzinfo is None:
                    target_dt = target_dt.replace(tzinfo=timezone.utc)
                now = now_utc or datetime.now(timezone.utc)
                return max(0.0, (target_dt.astimezone(timezone.utc) - now).total_seconds())
            except (TypeError, ValueError):
                pass

    if body:
        match = _GROQ_RETRY_HINT_RE.search(body)
        if match:
            amount = float(match.group(1))
            unit = match.group(2).lower()
            if math.isfinite(amount) and amount >= 0.0:
                return amount / 1000.0 if unit == "ms" else amount
    return None


def _default_groq_transport_with_headers(
    url: str,
    headers: dict[str, str],
    payload_bytes: bytes,
    timeout_seconds: float,
) -> tuple[int, str, dict[str, str]]:
    """Standard-library HTTP POST returning (status_code, decoded_body, response_headers)."""
    request = urllib.request.Request(
        url,
        data=payload_bytes,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            status = int(getattr(response, "status", 200))
            body = response.read().decode("utf-8", errors="replace")
            resp_headers = {str(k): str(v) for k, v in response.headers.items()}
            return status, body, resp_headers
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        resp_headers = {str(k): str(v) for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), error_body, resp_headers
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMTransientError(f"Network error calling Groq API: {exc}") from exc


def _default_groq_transport(
    url: str,
    headers: dict[str, str],
    payload_bytes: bytes,
    timeout_seconds: float,
) -> tuple[int, str]:
    """Standard-library HTTP POST transport returning (status_code, decoded_body)."""
    status, body, _ = _default_groq_transport_with_headers(
        url, headers, payload_bytes, timeout_seconds
    )
    return status, body


_BUILTIN_DEFAULT_GROQ_TRANSPORT = _default_groq_transport


GroqTransportResult = tuple[int, str] | tuple[int, str, Mapping[str, str]]


@dataclass
class GroqClient:
    """Stdlib HTTP client for Groq OpenAI-compatible Chat Completions.

    Note on concurrency: ``last_call_metadata`` reflects only the most recently
    completed call on this client instance and is not concurrency-safe across
    shared concurrent runs. Concurrent callers should use
    ``generate_text_with_metadata``, ``generate_structured_with_metadata``,
    ``call_metadata_callback``, or run-scoped ``RunTracer`` events.
    """

    api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY") or None)
    model: str = field(
        default_factory=lambda: (os.getenv("GROQ_MODEL") or "").strip() or DEFAULT_GROQ_MODEL
    )
    endpoint_url: str = DEFAULT_GROQ_ENDPOINT
    timeout_seconds: float = 30.0
    max_retries: int = 2
    backoff_base_seconds: float = 0.5
    max_retry_wait_seconds: float = 30.0
    min_request_interval_seconds: float = 0.0
    transport: Callable[[str, dict[str, str], bytes, float], GroqTransportResult] | None = None
    sleep_fn: Callable[[float], None] = time.sleep
    clock_fn: Callable[[], float] = time.monotonic
    call_metadata_callback: Callable[[LLMCallMetadata], None] | None = None
    budget: BudgetTracker | None = None
    tracer: RunTracer | None = None
    last_call_metadata: LLMCallMetadata | None = field(default=None, init=False, repr=False)
    _pace_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _last_request_at: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must be >= 0.")
        if self.max_retry_wait_seconds < 0:
            raise ValueError("max_retry_wait_seconds must be >= 0.")
        if self.min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds must be >= 0.")

    def _wait_for_pacing_slot(self, active_budget: BudgetTracker | None) -> None:
        """Apply optional serialized request pacing to reduce burst HTTP 429s."""
        if self.min_request_interval_seconds <= 0.0:
            return
        with self._pace_lock:
            now = self.clock_fn()
            if self._last_request_at is not None:
                remaining_gap = self.min_request_interval_seconds - (now - self._last_request_at)
                if remaining_gap > 0.0:
                    self._check_sleep_against_budget(active_budget, remaining_gap)
                    self.sleep_fn(remaining_gap)
            self._last_request_at = self.clock_fn()

    @staticmethod
    def _check_sleep_against_budget(
        active_budget: BudgetTracker | None, delay_seconds: float
    ) -> None:
        if active_budget is None:
            return
        active_budget.check_deadline_for_wait(delay_seconds)

    def _effective_budget(self) -> BudgetTracker | None:
        return get_active_budget() or self.budget

    def _effective_tracer(self) -> RunTracer | None:
        return get_active_tracer() or self.tracer

    def _record_metadata(
        self,
        metadata: LLMCallMetadata,
        *,
        emit_trace: bool = True,
        attempt: int | None = None,
    ) -> LLMCallMetadata:
        self.last_call_metadata = metadata
        if self.call_metadata_callback is not None:
            self.call_metadata_callback(metadata)
        if emit_trace:
            active_tracer = self._effective_tracer()
            if active_tracer is not None:
                attempt_num = attempt if attempt is not None else (metadata.retry_count + 1)
                active_tracer.record_llm_call(
                    metadata,
                    component="GroqClient",
                    parent_span_id=get_active_span_id(),
                    attributes={"attempt": attempt_num},
                )
        return metadata

    def _resolve_model_name(self, response_model: object = None) -> str:
        """Prefer non-empty response model, else fall back to configured request model."""
        if isinstance(response_model, str) and response_model.strip():
            return response_model.strip()
        if isinstance(self.model, str) and self.model.strip():
            return self.model.strip()
        raise LLMRequestError(
            _redact_secrets(
                "Groq model name is missing or empty in both API response and client "
                "configuration (set GROQ_MODEL).",
                self.api_key,
            )
        )

    def _build_call_metadata(
        self,
        *,
        response_model: object = None,
        duration_ms: float,
        usage_available: bool,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        validation_status: LLMValidationStatus = "not_applicable",
        retry_count: int = 0,
        failure_classification: str | None = None,
    ) -> LLMCallMetadata:
        """Build validated LLMCallMetadata guaranteeing a non-empty resolved model string."""
        resolved_model = self._resolve_model_name(response_model)
        return LLMCallMetadata(
            provider="groq",
            model=resolved_model,
            duration_ms=duration_ms,
            usage_available=usage_available,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            validation_status=validation_status,
            retry_count=retry_count,
            failure_classification=failure_classification,
        )

    def _emit_retry_attempt_event(
        self,
        *,
        attempt_number: int,
        retry_count: int,
        duration_ms: float,
        failure_classification: str,
        sanitized_error: str,
        http_status: int | None = None,
        retry_delay_seconds: float | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        """Emit an individual TelemetryEventKind.LLM_CALLED event for a retrying attempt."""
        active_tracer = self._effective_tracer()
        if active_tracer is None:
            return
        model_label = (
            self.model.strip()
            if isinstance(self.model, str) and self.model.strip()
            else "unavailable"
        )
        attrs: dict[str, Any] = {
            "provider": "groq",
            "model": model_label,
            "attempt": attempt_number,
            "retry_count": retry_count,
            "duration_ms": duration_ms,
            "usage_available": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "validation_status": "error",
            "failure_classification": failure_classification,
        }
        if http_status is not None:
            attrs["http_status"] = http_status
        if retry_delay_seconds is not None:
            attrs["retry_delay_seconds"] = round(retry_delay_seconds, 4)
        if retry_after_seconds is not None:
            attrs["retry_after_seconds"] = round(retry_after_seconds, 4)
        active_tracer.record_event(
            TelemetryEventKind.LLM_CALLED,
            component="GroqClient",
            status="retrying",
            parent_span_id=get_active_span_id(),
            duration_ms=duration_ms,
            error_type=failure_classification,
            sanitized_error=sanitized_error,
            attributes=attrs,
        )

    def _elapsed_ms(self, start_clk: float) -> float:
        return max(0.0, (self.clock_fn() - start_clk) * 1000.0)

    def _parse_envelope(
        self, response_body: str
    ) -> tuple[str, str, bool, int | None, int | None, int | None]:
        """Parse Groq Chat Completions JSON envelope into content, model, and actual usage."""
        try:
            data = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"Groq returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMResponseError("Groq response root must be a JSON object.")

        raw_model = data.get("model")
        actual_model = self._resolve_model_name(raw_model)
        usage_available, p_tok, c_tok, t_tok = _extract_usage_counts(data.get("usage"))

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError("Groq response missing non-empty 'choices'.")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMResponseError("Groq response choice must be an object.")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("Groq response choice missing 'message'.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("Groq response missing non-empty message content.")
        return content, actual_model, usage_available, p_tok, c_tok, t_tok

    def _call_completions_with_envelope(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None,
        json_mode: bool,
    ) -> tuple[str, str, float, int, bool, int | None, int | None, int | None]:
        start_clk = self.clock_fn()
        active_budget = self._effective_budget()

        if not self.api_key:
            # Verify budget deadline/token limits before failing on missing key if configured.
            if active_budget is not None:
                active_budget.check_deadline()
            exc = LLMRequestError("GROQ_API_KEY is missing; cannot execute Groq completion.")
            if isinstance(self.model, str) and self.model.strip():
                self._record_metadata(
                    self._build_call_metadata(
                        duration_ms=self._elapsed_ms(start_clk),
                        usage_available=False,
                        validation_status="error",
                        retry_count=0,
                        failure_classification=type(exc).__name__,
                    )
                )
            raise exc

        effective_max_tokens = max_tokens
        if (
            effective_max_tokens is None
            and active_budget is not None
            and active_budget.budget.max_tokens_per_call is not None
        ):
            effective_max_tokens = active_budget.budget.max_tokens_per_call

        effective_system_prompt = (
            _ensure_json_prompt_instruction(system_prompt, user_prompt)
            if json_mode
            else system_prompt
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": effective_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if effective_max_tokens is not None:
            payload["max_tokens"] = effective_max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "EvidenceFlow/0.1.0",
        }
        active_transport = self.transport or _default_groq_transport

        for attempt in range(self.max_retries + 1):
            if active_budget is not None:
                try:
                    active_budget.reserve_llm_call(max_tokens=effective_max_tokens)
                except BudgetExceededError as exc:
                    if isinstance(self.model, str) and self.model.strip():
                        self._record_metadata(
                            self._build_call_metadata(
                                duration_ms=self._elapsed_ms(start_clk),
                                usage_available=False,
                                validation_status="error",
                                retry_count=attempt,
                                failure_classification=type(exc).__name__,
                            ),
                            emit_trace=False,
                        )
                    raise

            self._wait_for_pacing_slot(active_budget)
            attempt_start_clk = self.clock_fn()
            resp_headers: Mapping[str, str] = {}
            try:
                if (
                    self.transport is None
                    and _default_groq_transport is _BUILTIN_DEFAULT_GROQ_TRANSPORT
                ):
                    status_code, body, resp_headers = _default_groq_transport_with_headers(
                        self.endpoint_url,
                        headers,
                        payload_bytes,
                        self.timeout_seconds,
                    )
                else:
                    raw_res = active_transport(
                        self.endpoint_url,
                        headers,
                        payload_bytes,
                        self.timeout_seconds,
                    )
                    if len(raw_res) == 3:
                        status_code, body, resp_headers = raw_res
                    else:
                        status_code, body = raw_res
            except LLMTransientError as exc:
                safe_msg = _redact_secrets(str(exc), self.api_key)
                if attempt < self.max_retries:
                    delay = min(
                        self.max_retry_wait_seconds,
                        self.backoff_base_seconds * (2**attempt),
                    )
                    self._check_sleep_against_budget(active_budget, delay)
                    self._emit_retry_attempt_event(
                        attempt_number=attempt + 1,
                        retry_count=attempt,
                        duration_ms=self._elapsed_ms(attempt_start_clk),
                        failure_classification=LLMTransientError.__name__,
                        sanitized_error=safe_msg,
                        retry_delay_seconds=delay,
                    )
                    self.sleep_fn(delay)
                    continue
                self._record_metadata(
                    self._build_call_metadata(
                        duration_ms=self._elapsed_ms(start_clk),
                        usage_available=False,
                        validation_status="error",
                        retry_count=attempt,
                        failure_classification=LLMTransientError.__name__,
                    ),
                    attempt=attempt + 1,
                )
                raise LLMTransientError(safe_msg) from exc
            except (TimeoutError, OSError) as exc:
                safe_msg = _redact_secrets(f"Network error calling Groq API: {exc}", self.api_key)
                if attempt < self.max_retries:
                    delay = min(
                        self.max_retry_wait_seconds,
                        self.backoff_base_seconds * (2**attempt),
                    )
                    self._check_sleep_against_budget(active_budget, delay)
                    self._emit_retry_attempt_event(
                        attempt_number=attempt + 1,
                        retry_count=attempt,
                        duration_ms=self._elapsed_ms(attempt_start_clk),
                        failure_classification=LLMTransientError.__name__,
                        sanitized_error=safe_msg,
                        retry_delay_seconds=delay,
                    )
                    self.sleep_fn(delay)
                    continue
                self._record_metadata(
                    self._build_call_metadata(
                        duration_ms=self._elapsed_ms(start_clk),
                        usage_available=False,
                        validation_status="error",
                        retry_count=attempt,
                        failure_classification=LLMTransientError.__name__,
                    ),
                    attempt=attempt + 1,
                )
                raise LLMTransientError(safe_msg) from exc

            if status_code == 200:
                try:
                    content, actual_model, usage_ok, p_tok, c_tok, t_tok = self._parse_envelope(
                        body
                    )
                except LLMResponseError as exc:
                    val_status: LLMValidationStatus = (
                        "invalid_json" if "invalid JSON" in str(exc) else "error"
                    )
                    self._record_metadata(
                        self._build_call_metadata(
                            duration_ms=self._elapsed_ms(start_clk),
                            usage_available=False,
                            validation_status=val_status,
                            retry_count=attempt,
                            failure_classification=type(exc).__name__,
                        )
                    )
                    raise
                return (
                    content,
                    actual_model,
                    self._elapsed_ms(start_clk),
                    attempt,
                    usage_ok,
                    p_tok,
                    c_tok,
                    t_tok,
                )

            safe_body = _redact_secrets(body[:300], self.api_key)
            if status_code in TRANSIENT_LLM_HTTP_CODES:
                retry_after = (
                    _parse_retry_after_seconds(resp_headers, safe_body)
                    if status_code == 429
                    else None
                )
                exp_delay = min(
                    self.max_retry_wait_seconds,
                    self.backoff_base_seconds * (2**attempt),
                )
                if retry_after is not None and retry_after > self.max_retry_wait_seconds:
                    self._record_metadata(
                        self._build_call_metadata(
                            duration_ms=self._elapsed_ms(start_clk),
                            usage_available=False,
                            validation_status="error",
                            retry_count=attempt,
                            failure_classification=LLMTransientError.__name__,
                        ),
                        attempt=attempt + 1,
                    )
                    raise LLMTransientError(
                        f"Groq transient HTTP {status_code}: Retry-After "
                        f"({retry_after:.2f}s) exceeds bounded wait "
                        f"({self.max_retry_wait_seconds:.2f}s): {safe_body}"
                    )

                if attempt < self.max_retries:
                    delay = max(exp_delay, retry_after) if retry_after is not None else exp_delay
                    self._check_sleep_against_budget(active_budget, delay)
                    self._emit_retry_attempt_event(
                        attempt_number=attempt + 1,
                        retry_count=attempt,
                        duration_ms=self._elapsed_ms(attempt_start_clk),
                        failure_classification=LLMTransientError.__name__,
                        sanitized_error=f"Groq transient HTTP {status_code}: {safe_body}",
                        http_status=status_code,
                        retry_delay_seconds=delay,
                        retry_after_seconds=retry_after,
                    )
                    self.sleep_fn(delay)
                    continue
                self._record_metadata(
                    self._build_call_metadata(
                        duration_ms=self._elapsed_ms(start_clk),
                        usage_available=False,
                        validation_status="error",
                        retry_count=attempt,
                        failure_classification=LLMTransientError.__name__,
                    ),
                    attempt=attempt + 1,
                )
                raise LLMTransientError(f"Groq transient HTTP {status_code}: {safe_body}")

            self._record_metadata(
                self._build_call_metadata(
                    duration_ms=self._elapsed_ms(start_clk),
                    usage_available=False,
                    validation_status="error",
                    retry_count=attempt,
                    failure_classification=LLMRequestError.__name__,
                ),
                attempt=attempt + 1,
            )
            raise LLMRequestError(f"Groq request failed with HTTP {status_code}: {safe_body}")

        raise LLMTransientError("Groq retries exhausted.")

    def generate_text_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> tuple[str, LLMCallMetadata]:
        """Generate plain text while returning separated provider/usage metadata."""
        (
            content,
            actual_model,
            duration_ms,
            retry_count,
            usage_ok,
            p_tok,
            c_tok,
            t_tok,
        ) = self._call_completions_with_envelope(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )
        metadata = self._record_metadata(
            LLMCallMetadata(
                provider="groq",
                model=actual_model,
                duration_ms=duration_ms,
                usage_available=usage_ok,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                validation_status="not_applicable",
                retry_count=retry_count,
            )
        )
        return content, metadata

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a plain-text completion using Groq Chat Completions."""
        content, _ = self.generate_text_with_metadata(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return content

    def generate_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> tuple[TModel, LLMCallMetadata]:
        """Generate JSON-mode output, validate it, and return separated provider metadata."""
        start_clk = self.clock_fn()
        (
            raw_content,
            actual_model,
            envelope_ms,
            retry_count,
            usage_ok,
            p_tok,
            c_tok,
            t_tok,
        ) = self._call_completions_with_envelope(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        cleaned = _strip_json_fences(raw_content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            self._record_metadata(
                LLMCallMetadata(
                    provider="groq",
                    model=actual_model,
                    duration_ms=max(envelope_ms, self._elapsed_ms(start_clk)),
                    usage_available=usage_ok,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    validation_status="invalid_json",
                    retry_count=retry_count,
                    failure_classification=LLMResponseError.__name__,
                )
            )
            raise LLMResponseError(f"Model did not return valid JSON: {exc}") from exc

        try:
            validated = response_model.model_validate(parsed)
        except ValidationError as exc:
            self._record_metadata(
                LLMCallMetadata(
                    provider="groq",
                    model=actual_model,
                    duration_ms=max(envelope_ms, self._elapsed_ms(start_clk)),
                    usage_available=usage_ok,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    validation_status="schema_error",
                    retry_count=retry_count,
                    failure_classification=LLMResponseError.__name__,
                )
            )
            raise LLMResponseError(f"Model JSON failed {response_model.__name__}: {exc}") from exc

        metadata = self._record_metadata(
            LLMCallMetadata(
                provider="groq",
                model=actual_model,
                duration_ms=max(envelope_ms, self._elapsed_ms(start_clk)),
                usage_available=usage_ok,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                validation_status="valid",
                retry_count=retry_count,
            )
        )
        return validated, metadata

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> TModel:
        """Generate JSON-mode output and validate it against a Pydantic model."""
        validated, _ = self.generate_structured_with_metadata(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return validated
