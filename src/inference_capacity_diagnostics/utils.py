"""Small shared helpers."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def utc_now() -> datetime:
    return datetime.now(UTC)


def rfc3339(value: datetime) -> str:
    """Format a datetime as RFC 3339 UTC with a ``Z`` suffix."""

    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    value = value.astimezone(UTC)
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def utc_now_rfc3339() -> str:
    return rfc3339(utc_now())


SENSITIVE_QUERY_PARAMS = {
    "access_token",
    "apikey",
    "api_key",
    "auth",
    "authorization",
    "key",
    "password",
    "secret",
    "sig",
    "signature",
    "token",
}

SENSITIVE_FIELD_NAMES = {
    "access_token",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "credentials",
    "password",
    "secret",
    "token",
}

_URL_RE = re.compile(r"https?://[^\s'\"<>]+")


def redact_url(url: str) -> str:
    """Remove userinfo and mask credential-like query parameters in a URL."""

    try:
        parts = urlsplit(url)
    except ValueError:
        return "REDACTED_URL"
    if parts.scheme not in {"http", "https"}:
        return "REDACTED_URL"
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    if parts.username or parts.password:
        # Keep a visible marker so operators know credentials were supplied.
        host = f"REDACTED@{host}" if host else "REDACTED"
    query_items = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key.lower() in SENSITIVE_QUERY_PARAMS:
            query_items.append((key, "REDACTED"))
        else:
            query_items.append((key, value))
    return urlunsplit((parts.scheme, host, parts.path, urlencode(query_items), ""))


def redact_text(text: str) -> str:
    """Redact URLs and bearer tokens in free-form error text."""

    def repl(match: re.Match[str]) -> str:
        return redact_url(match.group(0))

    redacted = _URL_RE.sub(repl, text)
    redacted = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer REDACTED", redacted)
    return redacted


def redact_value(key: str, value: object) -> object:
    """Recursively redact a config-like mapping for validation output."""

    lowered = key.lower()
    if isinstance(value, dict):
        return {item_key: redact_value(item_key, item_value) for item_key, item_value in value.items()}
    if isinstance(value, list):
        return [redact_value(key, item) for item in value]
    if isinstance(value, str):
        if lowered in SENSITIVE_FIELD_NAMES or lowered.endswith("_secret"):
            return "REDACTED"
        if lowered.endswith("url") or lowered in {"health_url", "metrics_url", "base_url"}:
            return redact_url(value)
        if value.startswith("http://") or value.startswith("https://"):
            return redact_url(value)
    return value