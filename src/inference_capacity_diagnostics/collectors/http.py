"""HTTP helpers with explicit failure handling.

All error text is redacted before it reaches a report. Connection failures are
``unknown`` (no observation), while an HTTP error response is a failed probe.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from ..models import CheckStatus, ProbeResult, SourceRef, SourceType
from ..utils import redact_text, redact_url, utc_now_rfc3339


@dataclass
class HttpResult:
    url: str
    checked_at: str
    status_code: int | None = None
    text: str = ""
    latency_ms: float | None = None
    error: str | None = None

    @property
    def transport_ok(self) -> bool:
        return self.status_code is not None


def join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def fetch(client: httpx.Client, url: str) -> HttpResult:
    started = time.perf_counter()
    checked_at = utc_now_rfc3339()
    try:
        response = client.get(url)
    except httpx.TimeoutException:
        return HttpResult(
            url=url,
            checked_at=checked_at,
            latency_ms=(time.perf_counter() - started) * 1000,
            error="request timed out",
        )
    except httpx.HTTPError as exc:
        return HttpResult(
            url=url,
            checked_at=checked_at,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=redact_text(f"{type(exc).__name__}: {exc}"),
        )
    return HttpResult(
        url=url,
        checked_at=checked_at,
        status_code=response.status_code,
        text=response.text,
        latency_ms=(time.perf_counter() - started) * 1000,
    )


def probe_from_result(name: str, result: HttpResult) -> ProbeResult:
    if result.status_code is None:
        status = CheckStatus.UNKNOWN
        error = result.error or "no HTTP response"
    elif 200 <= result.status_code < 300:
        status = CheckStatus.OK
        error = None
    else:
        status = CheckStatus.ERROR
        error = f"HTTP {result.status_code}"
    return ProbeResult(
        name=name,
        url=redact_url(result.url),
        status=status,
        http_status=result.status_code,
        latency_ms=result.latency_ms,
        error=error,
        checked_at=result.checked_at,
    )


def make_source(
    source_type: SourceType,
    name: str,
    *,
    target: str | None = None,
    query: str | None = None,
) -> SourceRef:
    return SourceRef(type=source_type, name=name, target=target, query=query)