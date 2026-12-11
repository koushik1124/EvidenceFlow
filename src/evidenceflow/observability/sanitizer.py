"""Centralized secret redaction and trace-attribute sanitization for EvidenceFlow."""

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

REDACTED_PLACEHOLDER = "REDACTED"
OMITTED_PAYLOAD_PLACEHOLDER = "[OMITTED_CONFIDENTIAL_PAYLOAD]"

_ENV_SECRET_KEYS: tuple[str, ...] = (
    "GROQ_API_KEY",
    "NCBI_API_KEY",
    "GMAIL_ACCESS_TOKEN",
    "GMAIL_REFRESH_TOKEN",
    "GMAIL_CLIENT_SECRET",
)

_SENSITIVE_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "groq_api_key",
        "ncbi_api_key",
        "access_token",
        "refresh_token",
        "id_token",
        "client_secret",
        "authorization",
        "auth_header",
        "bearer",
        "code",
        "auth_code",
        "authorization_code",
        "code_verifier",
        "password",
        "passwd",
        "secret",
        "token",
        "credentials",
        "credential_json",
    }
)

_CONFIDENTIAL_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "body",
        "email_body",
        "raw_body",
        "raw_message",
        "raw_email",
        "raw_response",
        "mime_message",
    }
)

_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"(\b(?:api_key|groq_api_key|ncbi_api_key|access_token|refresh_token|"
    r"client_secret|id_token|code|code_verifier|password|passwd|secret)\s*[=:]\s*)"
    r"([^&\s,;\"']+)",
    re.IGNORECASE,
)
_JSON_SECRET_RE = re.compile(
    r'(["\']?(?:api_key|groq_api_key|ncbi_api_key|access_token|refresh_token|'
    r'client_secret|id_token|code_verifier|password|passwd)["\']?\s*:\s*["\'])'
    r'[^"\']+(["\'])',
    re.IGNORECASE,
)
_KNOWN_TOKEN_PREFIX_RE = re.compile(r"\b(?:ya29\.[A-Za-z0-9._-]+|gsk_[A-Za-z0-9._-]{6,})")
_REFRESH_PREFIX_RE = re.compile(r"(1//[A-Za-z0-9._-]{6,})")


def collect_env_secrets() -> list[str]:
    """Collect non-empty credential values currently configured in environment variables."""
    values: list[str] = []
    for key in _ENV_SECRET_KEYS:
        val = os.getenv(key)
        if val and val.strip():
            values.append(val.strip())
    return values


def redact_secrets_text(
    text: str,
    extra_secrets: Sequence[str] = (),
    *,
    include_env_secrets: bool = True,
) -> str:
    """Scrub API keys, OAuth tokens, client secrets, codes, PKCE verifiers, and passwords."""
    redacted = _BEARER_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", text)
    redacted = _JSON_SECRET_RE.sub(rf"\1{REDACTED_PLACEHOLDER}\2", redacted)
    redacted = _KV_SECRET_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", redacted)
    redacted = _KNOWN_TOKEN_PREFIX_RE.sub(REDACTED_PLACEHOLDER, redacted)
    redacted = _REFRESH_PREFIX_RE.sub(REDACTED_PLACEHOLDER, redacted)

    all_secrets: list[str] = list(extra_secrets)
    if include_env_secrets:
        all_secrets.extend(collect_env_secrets())

    for secret_value in all_secrets:
        if secret_value and len(secret_value) >= 4:
            redacted = redacted.replace(secret_value, REDACTED_PLACEHOLDER)
    return redacted


def sanitize_value(
    value: object,
    extra_secrets: Sequence[str] = (),
    *,
    key_name: str | None = None,
    include_env_secrets: bool = True,
    max_str_length: int = 2000,
) -> Any:
    """Recursively sanitize telemetry values into safe, secret-free JSON primitives."""
    if key_name is not None:
        lowered_key = key_name.strip().lower()
        if lowered_key in _SENSITIVE_ATTR_KEYS or (
            lowered_key.endswith("_secret") or lowered_key.endswith("_token")
        ):
            return REDACTED_PLACEHOLDER
        if lowered_key in _CONFIDENTIAL_PAYLOAD_KEYS:
            return OMITTED_PAYLOAD_PLACEHOLDER

    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if (value == value and abs(value) != float("inf")) else str(value)
    if isinstance(value, str):
        cleaned = redact_secrets_text(
            value,
            extra_secrets=extra_secrets,
            include_env_secrets=include_env_secrets,
        )
        if len(cleaned) > max_str_length:
            return cleaned[:max_str_length] + "...[truncated]"
        return cleaned
    if isinstance(value, Mapping):
        return {
            str(k): sanitize_value(
                v,
                extra_secrets=extra_secrets,
                key_name=str(k),
                include_env_secrets=include_env_secrets,
                max_str_length=max_str_length,
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [
            sanitize_value(
                item,
                extra_secrets=extra_secrets,
                key_name=key_name,
                include_env_secrets=include_env_secrets,
                max_str_length=max_str_length,
            )
            for item in value
        ]
    # Never serialize arbitrary exception objects or callables directly.
    if isinstance(value, BaseException):
        sanitized_msg = redact_secrets_text(
            str(value),
            extra_secrets=extra_secrets,
            include_env_secrets=include_env_secrets,
        )
        return f"{type(value).__name__}: {sanitized_msg}"
    return redact_secrets_text(
        str(value),
        extra_secrets=extra_secrets,
        include_env_secrets=include_env_secrets,
    )


def sanitize_attributes(
    attributes: Mapping[str, Any],
    extra_secrets: Sequence[str] = (),
    *,
    include_env_secrets: bool = True,
) -> dict[str, Any]:
    """Sanitize a trace-event attribute dictionary recursively."""
    return {
        str(k): sanitize_value(
            v,
            extra_secrets=extra_secrets,
            key_name=str(k),
            include_env_secrets=include_env_secrets,
        )
        for k, v in attributes.items()
    }


def format_sanitized_error(
    exc: BaseException,
    extra_secrets: Sequence[str] = (),
    *,
    include_env_secrets: bool = True,
) -> tuple[str, str]:
    """Return (exception_type_name, redacted_message) safely without raw exc serialization."""
    sanitized = redact_secrets_text(
        str(exc),
        extra_secrets=extra_secrets,
        include_env_secrets=include_env_secrets,
    ).strip()
    return type(exc).__name__, (sanitized or type(exc).__name__)
