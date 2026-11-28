"""Private inference gateway HTTP and metrics collection."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from ..config import GatewayConfig
from ..models import (
    CheckStatus,
    GatewayState,
    ProbeResult,
    SourceStatus,
    SourceType,
    derived_metric,
    measured_metric,
    unavailable_metric,
)
from ..utils import redact_url
from .http import fetch, join_url, make_source, probe_from_result
from .metrics_text import TextMetrics, histogram_quantile, parse_metrics_text


@dataclass
class GatewayCollection:
    gateways: list[GatewayState] = field(default_factory=list)
    sources: list[SourceStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class GatewayCollector:
    def collect(self, endpoints: list[GatewayConfig], observed_at: str) -> GatewayCollection:
        collection = GatewayCollection()
        for endpoint in endpoints:
            gateway, source, warnings = self._collect_one(endpoint, observed_at)
            collection.gateways.append(gateway)
            collection.sources.append(source)
            collection.warnings.extend(warnings)
        return collection

    def _collect_one(
        self, endpoint: GatewayConfig, observed_at: str
    ) -> tuple[GatewayState, SourceStatus, list[str]]:
        base_url = str(endpoint.base_url)
        target = redact_url(base_url)
        source_name = f"gateway:{endpoint.name}"
        warnings: list[str] = []
        probes: dict[str, ProbeResult] = {}
        metrics_text = ""
        metrics_probe: ProbeResult | None = None

        with httpx.Client(
            timeout=endpoint.timeout_seconds, follow_redirects=False, trust_env=False
        ) as client:
            health_result = fetch(client, join_url(base_url, endpoint.health_path))
            health_probe = probe_from_result("health", health_result)
            probes["health"] = health_probe

            ready_result = fetch(client, join_url(base_url, endpoint.ready_path))
            ready_probe = probe_from_result("ready", ready_result)
            if ready_result.status_code == 404:
                ready_probe = ready_probe.model_copy(
                    update={"status": CheckStatus.UNKNOWN, "error": "readiness endpoint not found"}
                )
            probes["ready"] = ready_probe

            metrics_url = join_url(base_url, endpoint.metrics_path)
            metrics_result = fetch(client, metrics_url)
            metrics_probe = probe_from_result("metrics", metrics_result)
            if metrics_result.status_code == 404:
                metrics_probe = metrics_probe.model_copy(
                    update={"status": CheckStatus.UNKNOWN, "error": "metrics endpoint not found"}
                )
                warnings.append(f"{endpoint.name}: metrics endpoint not found")
            elif metrics_result.status_code is None:
                warnings.append(f"{endpoint.name}: metrics endpoint unreachable")
            else:
                metrics_text = metrics_result.text
            probes["metrics"] = metrics_probe

        parsed = parse_metrics_text(metrics_text) if metrics_text else TextMetrics()
        if parsed.errors:
            warnings.append(f"{endpoint.name}: gateway metrics text was malformed")
        state = GatewayState(name=endpoint.name, base_url=target, probes=probes, attributes={})
        _extract_gateway_metrics(
            state,
            endpoint,
            parsed,
            source_name,
            target,
            observed_at,
            metrics_probe,
        )

        status = CheckStatus.OK
        messages = [f"health {health_probe.status.value}"]
        if health_probe.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            status = CheckStatus.ERROR
        elif ready_probe.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            status = CheckStatus.WARNING
        if metrics_probe.status == CheckStatus.ERROR:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
            messages.append("metrics failed")
        if ready_probe.status == CheckStatus.OK:
            messages.append("ready ok")
        if parsed.invalid_lines or parsed.errors:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
            messages.append(f"{parsed.invalid_lines} malformed metric line(s) ignored")
        if metrics_probe.status == CheckStatus.UNKNOWN:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
            messages.append("metrics unavailable")
        source = SourceStatus(
            name=source_name,
            type=SourceType.GATEWAY,
            target=target,
            status=status,
            message="; ".join(messages),
            checked_at=observed_at,
            latency_ms=health_probe.latency_ms,
        )
        return state, source, warnings


def _is_error_sample(labels: dict[str, str]) -> bool:
    status = labels.get("status") or labels.get("result") or labels.get("outcome")
    if isinstance(status, str) and status.lower() in {
        "error",
        "failed",
        "failure",
        "rejected",
    }:
        return True
    code = labels.get("status_code") or labels.get("code")
    if code:
        try:
            return int(code) >= 400
        except ValueError:
            return False
    return False


def _extract_gateway_metrics(
    state: GatewayState,
    endpoint: GatewayConfig,
    parsed: TextMetrics,
    source_name: str,
    target: str,
    observed_at: str,
    metrics_probe: ProbeResult,
) -> None:
    metrics_url = redact_url(join_url(str(endpoint.base_url), endpoint.metrics_path))
    source = make_source(
        SourceType.GATEWAY,
        source_name,
        target=target,
        query=f"GET {metrics_url}",
    )

    if metrics_probe.status != CheckStatus.OK and not parsed.samples:
        note = metrics_probe.error or f"metrics probe status {metrics_probe.status.value}"
        for key, unit in (
            ("gateway.requests_total", "requests"),
            ("gateway.failure_rate_lifetime", "ratio"),
            ("gateway.failure_rate", "ratio"),
            ("gateway.p95_latency_seconds_lifetime", "s"),
            ("gateway.in_flight_requests", "requests"),
            ("gateway.upstreams_up", "upstreams"),
            ("gateway.upstreams_total", "upstreams"),
            ("gateway.upstreams_healthy_ratio", "ratio"),
            ("gateway.requests_per_second", "requests/s"),
        ):
            state.metrics[key] = unavailable_metric(source, observed_at, unit=unit, note=note)
        return

    request_samples = parsed.find("pai_gateway_requests_total")
    if request_samples:
        total = sum(sample.value for sample in request_samples)
        state.metrics["gateway.requests_total"] = measured_metric(
            total,
            source,
            observed_at,
            unit="requests",
            sample_count=len(request_samples),
            note="cumulative gateway request counter",
        )
        error_samples = [sample for sample in request_samples if _is_error_sample(sample.labels)]
        if error_samples:
            errors = sum(sample.value for sample in error_samples)
            if total > 0:
                state.metrics["gateway.failure_rate_lifetime"] = derived_metric(
                    errors / total,
                    source,
                    observed_at,
                    unit="ratio",
                    sample_count=2,
                    note=(
                        "lifetime error ratio from cumulative counters with an explicit "
                        "error-labelled series; recent rate is unavailable without Prometheus"
                    ),
                )
            else:
                state.metrics["gateway.failure_rate_lifetime"] = unavailable_metric(
                    source, observed_at, unit="ratio", note="request counter total is zero"
                )
        else:
            state.metrics["gateway.failure_rate_lifetime"] = unavailable_metric(
                source,
                observed_at,
                unit="ratio",
                note=(
                    "no error-labelled series present; absence is not treated as a measured "
                    "zero failure rate"
                ),
            )
    else:
        state.metrics["gateway.requests_total"] = unavailable_metric(
            source,
            observed_at,
            unit="requests",
            note="pai_gateway_requests_total is not exposed",
        )
        state.metrics["gateway.failure_rate_lifetime"] = unavailable_metric(
            source, observed_at, unit="ratio", note="request counters unavailable"
        )

    state.metrics["gateway.failure_rate"] = unavailable_metric(
        source,
        observed_at,
        unit="ratio",
        note="a recent failure rate requires a Prometheus rate window",
    )

    latency = histogram_quantile(parsed, "pai_gateway_request_duration_seconds", 0.95)
    if latency is None:
        # Some gateway builds expose a summary rather than a histogram.
        for sample in parsed.find("pai_gateway_request_duration_seconds"):
            if sample.labels.get("quantile") == "0.95":
                latency = sample.value
                break
    if latency is not None:
        state.metrics["gateway.p95_latency_seconds_lifetime"] = derived_metric(
            latency,
            source,
            observed_at,
            unit="s",
            note="process-lifetime histogram/summary quantile; a recent rate needs Prometheus",
        )
    else:
        state.metrics["gateway.p95_latency_seconds_lifetime"] = unavailable_metric(
            source,
            observed_at,
            unit="s",
            note="pai_gateway_request_duration_seconds histogram/summary bucket is absent",
        )

    state.metrics["gateway.in_flight_requests"] = _gauge_metric(
        parsed,
        ("pai_gateway_active_requests", "pai_gateway_in_flight_requests"),
        "requests",
        source,
        observed_at,
    )
    state.metrics["gateway.requests_per_second"] = unavailable_metric(
        source,
        observed_at,
        unit="requests/s",
        note="a recent request rate requires a Prometheus rate window",
    )

    upstream_samples = parsed.find("pai_gateway_upstream_up")
    if upstream_samples:
        up = sum(1.0 for sample in upstream_samples if sample.value >= 1.0)
        total = len(upstream_samples)
        state.metrics["gateway.upstreams_up"] = measured_metric(
            up,
            source,
            observed_at,
            unit="upstreams",
            sample_count=total,
            note="count of pai_gateway_upstream_up samples with value >= 1",
        )
        state.metrics["gateway.upstreams_total"] = derived_metric(
            total,
            source,
            observed_at,
            unit="upstreams",
            sample_count=total,
        )
        state.metrics["gateway.upstreams_healthy_ratio"] = derived_metric(
            up / total,
            source,
            observed_at,
            unit="ratio",
            sample_count=total,
        )
    else:
        for key, unit in (
            ("gateway.upstreams_up", "upstreams"),
            ("gateway.upstreams_total", "upstreams"),
            ("gateway.upstreams_healthy_ratio", "ratio"),
        ):
            state.metrics[key] = _metric_unavailable(
                source,
                observed_at,
                unit,
                "pai_gateway_upstream_up is not exposed",
            )


def _gauge_metric(
    parsed: TextMetrics,
    names: str | tuple[str, ...],
    unit: str,
    source,
    observed_at: str,
):
    candidates = (names,) if isinstance(names, str) else names
    for name in candidates:
        value = parsed.value(name)
        if value is not None:
            return measured_metric(
                value, source, observed_at, unit=unit, sample_count=len(parsed.find(name))
            )
    return _metric_unavailable(
        source,
        observed_at,
        unit,
        f"{' or '.join(candidates)} is not exposed",
    )


def _metric_unavailable(source, observed_at: str, unit: str, note: str):
    return unavailable_metric(source, observed_at, unit=unit, note=note)