"""Inference runtime HTTP and metrics collection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx

from ..config import InferenceConfig
from ..models import (
    CheckStatus,
    ProbeResult,
    RuntimeState,
    SourceStatus,
    SourceType,
    derived_metric,
    measured_metric,
    unavailable_metric,
)
from ..utils import redact_url
from .http import fetch, join_url, make_source, probe_from_result
from .metrics_text import (
    TextMetrics,
    histogram_quantile,
    parse_metrics_text,
    summary_quantile,
)


@dataclass
class RuntimeCollection:
    runtimes: list[RuntimeState] = field(default_factory=list)
    sources: list[SourceStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class RuntimeCollector:
    def collect(self, endpoints: list[InferenceConfig], observed_at: str) -> RuntimeCollection:
        collection = RuntimeCollection()
        for endpoint in endpoints:
            runtime, source, warnings = self._collect_one(endpoint, observed_at)
            collection.runtimes.append(runtime)
            collection.sources.append(source)
            collection.warnings.extend(warnings)
        return collection

    def _collect_one(
        self, endpoint: InferenceConfig, observed_at: str
    ) -> tuple[RuntimeState, SourceStatus, list[str]]:
        base_url = str(endpoint.base_url)
        target = redact_url(base_url)
        source_name = f"runtime:{endpoint.name}"
        warnings: list[str] = []
        probes: dict[str, ProbeResult] = {}
        models: list[str] = []
        metrics_text = ""
        metrics_probe: ProbeResult | None = None

        with httpx.Client(
            timeout=endpoint.timeout_seconds, follow_redirects=False, trust_env=False
        ) as client:
            health_result = fetch(client, join_url(base_url, endpoint.health_path))
            health_probe = probe_from_result("health", health_result)
            health_probe = _interpret_health_probe(health_probe, health_result.text)
            probes["health"] = health_probe

            ready_result = fetch(client, join_url(base_url, endpoint.ready_path))
            ready_probe = probe_from_result("ready", ready_result)
            if ready_result.status_code == 404:
                ready_probe = ready_probe.model_copy(
                    update={"status": CheckStatus.UNKNOWN, "error": "readiness endpoint not found"}
                )
            probes["ready"] = ready_probe

            models_result = fetch(client, join_url(base_url, endpoint.models_path))
            models_probe, models = _parse_models_probe(models_result)
            probes["models"] = models_probe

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

            version: str | None = None
            version_probe: ProbeResult | None = None
            if endpoint.version_path:
                version_result = fetch(client, join_url(base_url, endpoint.version_path))
                version_probe = probe_from_result("version", version_result)
                if version_result.status_code == 200:
                    version = _parse_version(version_result.text)
                probes["version"] = version_probe

        parsed = parse_metrics_text(metrics_text) if metrics_text else TextMetrics()
        if parsed.errors:
            warnings.append(f"{endpoint.name}: metrics text was malformed")
        state = RuntimeState(
            name=endpoint.name,
            engine=endpoint.engine,
            base_url=target,
            probes=probes,
            models=models,
            attributes={
                "engine": endpoint.engine,
                "version": version or "",
                "configured_model_id": endpoint.model_id or "",
                "configured_model_revision": endpoint.model_revision or "",
            },
        )
        _extract_runtime_metrics(
            state,
            endpoint,
            parsed,
            source_name,
            target,
            observed_at,
            metrics_probe,
            version,
            version_probe,
        )

        status = CheckStatus.OK
        messages = [f"health {health_probe.status.value}"]
        if health_probe.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            status = CheckStatus.ERROR
        elif ready_probe.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            status = CheckStatus.WARNING
        if models_probe.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
        if metrics_probe.status == CheckStatus.ERROR:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
            messages.append("metrics failed")
        if status == CheckStatus.OK and ready_probe.status == CheckStatus.OK:
            messages.append("ready ok")
        if parsed.invalid_lines or parsed.errors:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
            messages.append(f"{parsed.invalid_lines} malformed metric line(s) ignored")
        if metrics_probe.status == CheckStatus.UNKNOWN:
            status = CheckStatus.WARNING if status != CheckStatus.ERROR else status
            messages.append("metrics unavailable")
        source = SourceStatus(
            name=source_name,
            type=SourceType.RUNTIME,
            target=target,
            status=status,
            message="; ".join(messages),
            checked_at=observed_at,
            latency_ms=health_probe.latency_ms,
        )
        return state, source, warnings


def _interpret_health_probe(probe: ProbeResult, body: str) -> ProbeResult:
    if probe.status != CheckStatus.OK or not body.strip():
        return probe
    try:
        payload = json.loads(body)
    except ValueError:
        return probe
    if not isinstance(payload, dict):
        return probe
    status_value = payload.get("status")
    if isinstance(status_value, str) and status_value.lower() not in {
        "ok",
        "healthy",
        "ready",
        "up",
    }:
        return probe.model_copy(
            update={
                "status": CheckStatus.ERROR,
                "error": f"health body reported status={status_value[:40]}",
            }
        )
    return probe


def _parse_models_probe(result) -> tuple[ProbeResult, list[str]]:
    probe = probe_from_result("models", result)
    if result.status_code is None:
        return probe, []
    if result.status_code == 404:
        return (
            probe.model_copy(
                update={"status": CheckStatus.UNKNOWN, "error": "models endpoint not found"}
            ),
            [],
        )
    if result.status_code != 200:
        return probe, []
    try:
        payload = json.loads(result.text)
    except ValueError:
        return (
            probe.model_copy(
                update={"status": CheckStatus.WARNING, "error": "models response was not JSON"}
            ),
            [],
        )
    entries = None
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        entries = payload["data"]
    elif isinstance(payload, dict) and isinstance(payload.get("models"), list):
        entries = payload["models"]
    if entries is None:
        return (
            probe.model_copy(
                update={
                    "status": CheckStatus.WARNING,
                    "error": "models response has no data list",
                }
            ),
            [],
        )
    models: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            model_id = entry.get("id") or entry.get("name")
            if isinstance(model_id, str) and model_id:
                models.append(model_id)
    return probe, models


def _parse_version(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        payload = json.loads(stripped)
    except ValueError:
        return stripped.splitlines()[0][:120]
    if isinstance(payload, dict):
        for key in ("version", "engine_version", "vllm_version"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value[:120]
    if isinstance(payload, str):
        return payload[:120]
    return None


def _source(
    name: str, target: str, metrics_url: str, source_type: SourceType = SourceType.RUNTIME
):
    return make_source(source_type, name, target=target, query=f"GET {metrics_url}")


def _add_gauge(
    state: RuntimeState,
    key: str,
    parsed: TextMetrics,
    sample_names: list[str],
    unit: str,
    source,
    observed_at: str,
    *,
    note: str | None = None,
) -> None:
    for name in sample_names:
        value = parsed.value(name)
        if value is not None:
            state.metrics[key] = measured_metric(
                value,
                source,
                observed_at,
                unit=unit,
                sample_count=len(parsed.find(name)),
                note=note,
            )
            return
    state.metrics[key] = unavailable_metric(
        source,
        observed_at,
        unit=unit,
        note=note or f"none of the documented metric families are present: {', '.join(sample_names)}",
    )


def _add_counter(
    state: RuntimeState,
    key: str,
    parsed: TextMetrics,
    sample_names: list[str],
    unit: str,
    source,
    observed_at: str,
) -> float | None:
    for name in sample_names:
        value = parsed.sum(name)
        if value is not None:
            state.metrics[key] = measured_metric(
                value,
                source,
                observed_at,
                unit=unit,
                sample_count=len(parsed.find(name)),
                note="cumulative counter value; rates are derived by Prometheus queries",
            )
            return value
    state.metrics[key] = unavailable_metric(
        source,
        observed_at,
        unit=unit,
        note=f"none of the documented metric families are present: {', '.join(sample_names)}",
    )
    return None


def _add_histogram_p95(
    state: RuntimeState,
    key: str,
    parsed: TextMetrics,
    base_names: list[str],
    source,
    observed_at: str,
    *,
    summary_names: list[str] | None = None,
) -> None:
    for base in base_names:
        value = histogram_quantile(parsed, base, 0.95)
        if value is not None:
            state.metrics[key] = derived_metric(
                value,
                source,
                observed_at,
                unit="s",
                note="histogram quantile over the process lifetime (not a rate window)",
            )
            return
    for name in summary_names or []:
        value = summary_quantile(parsed, name, "0.95")
        if value is not None:
            state.metrics[key] = derived_metric(
                value,
                source,
                observed_at,
                unit="s",
                note="summary quantile reported by the runtime (process lifetime)",
            )
            return
    families = ", ".join(base_names + (summary_names or []))
    state.metrics[key] = unavailable_metric(
        source,
        observed_at,
        unit="s",
        note=f"documented histogram/summary families absent: {families}",
    )


def _extract_runtime_metrics(
    state: RuntimeState,
    endpoint: InferenceConfig,
    parsed: TextMetrics,
    source_name: str,
    target: str,
    observed_at: str,
    metrics_probe: ProbeResult,
    version: str | None,
    version_probe: ProbeResult | None,
) -> None:
    metrics_url = redact_url(join_url(str(endpoint.base_url), endpoint.metrics_path))
    source = _source(source_name, target, metrics_url)
    if metrics_probe.status != CheckStatus.OK and not parsed.samples:
        unavailable_note = (
            metrics_probe.error or f"metrics probe status {metrics_probe.status.value}"
        )
        for key in (
            "runtime.requests_running",
            "runtime.requests_waiting",
            "runtime.gpu_cache_usage_ratio",
            "runtime.p95_latency_seconds",
            "runtime.ttft_p95_seconds",
            "runtime.itl_p95_seconds",
            "runtime.output_tokens_per_second",
            "runtime.failure_rate_lifetime",
            "runtime.uptime_seconds",
        ):
            state.metrics[key] = unavailable_metric(source, observed_at, note=unavailable_note)
        state.metrics["runtime.version"] = (
            measured_metric(version, source, observed_at)
            if version
            else unavailable_metric(
                source,
                observed_at,
                note="version_path not configured or no version returned",
            )
        )
        return

    if version:
        version_source = _source(source_name, target, redact_url(join_url(str(endpoint.base_url), endpoint.version_path or "")),
                                SourceType.RUNTIME)
        state.metrics["runtime.version"] = measured_metric(version, version_source, observed_at)
        state.metrics["runtime.version"].note = "reported by runtime version endpoint"
    else:
        state.metrics["runtime.version"] = unavailable_metric(
            source,
            observed_at,
            note="runtime version was not observed; set version_path when the engine exposes one",
        )
    if version_probe and version_probe.status != CheckStatus.OK:
        state.metrics["runtime.version"].note = version_probe.error

    models_probe_status = state.probes.get("models")
    if models_probe_status is not None and models_probe_status.status == CheckStatus.OK:
        state.metrics["runtime.models_count"] = derived_metric(
            len(state.models),
            source,
            observed_at,
            unit="models",
            sample_count=len(state.models),
            note="count of IDs returned by the models endpoint",
        )
    else:
        state.metrics["runtime.models_count"] = unavailable_metric(
            source,
            observed_at,
            unit="models",
            note="models endpoint did not return a usable successful response; count is not zero",
        )

    if endpoint.engine == "vllm":
        _add_gauge(
            state,
            "runtime.requests_running",
            parsed,
            ["vllm:num_requests_running"],
            "requests",
            source,
            observed_at,
        )
        _add_gauge(
            state,
            "runtime.requests_waiting",
            parsed,
            ["vllm:num_requests_waiting"],
            "requests",
            source,
            observed_at,
        )
        _add_gauge(
            state,
            "runtime.gpu_cache_usage_ratio",
            parsed,
            ["vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"],
            "ratio",
            source,
            observed_at,
            note="vLLM GPU/KV cache utilization ratio as exposed by the runtime",
        )
        _add_histogram_p95(
            state,
            "runtime.p95_latency_seconds",
            parsed,
            ["vllm:e2e_request_latency_seconds"],
            source,
            observed_at,
        )
        _add_histogram_p95(
            state,
            "runtime.ttft_p95_seconds",
            parsed,
            ["vllm:time_to_first_token_seconds"],
            source,
            observed_at,
        )
        _add_histogram_p95(
            state,
            "runtime.itl_p95_seconds",
            parsed,
            ["vllm:inter_token_latency_seconds"],
            source,
            observed_at,
        )
        _add_counter(
            state,
            "runtime.request_success_total",
            parsed,
            ["vllm:request_success_total"],
            "requests",
            source,
            observed_at,
        )
        failure_total = _add_counter(
            state,
            "runtime.request_failure_total",
            parsed,
            ["vllm:request_failure_total"],
            "requests",
            source,
            observed_at,
        )
        success_total = state.numeric("runtime.request_success_total")
        if success_total is not None and failure_total is not None and success_total + failure_total > 0:
            state.metrics["runtime.failure_rate_lifetime"] = derived_metric(
                failure_total / (success_total + failure_total),
                source,
                observed_at,
                unit="ratio",
                sample_count=2,
                note="lifetime failure ratio from cumulative counters; prefer a Prometheus rate window",
            )
        else:
            state.metrics["runtime.failure_rate_lifetime"] = unavailable_metric(
                source,
                observed_at,
                unit="ratio",
                note="failure counter not exposed by this vLLM build; lifetime ratio unavailable",
            )
        state.metrics["runtime.output_tokens_per_second"] = unavailable_metric(
            source,
            observed_at,
            unit="tokens/s",
            note=(
                "vLLM exposes cumulative generation token counters; a recent rate requires "
                "Prometheus and is reported under the runtime.vllm.* query keys"
            ),
        )
        state.metrics["runtime.uptime_seconds"] = _uptime_metric(parsed, source, observed_at)
    elif endpoint.engine == "sglang":
        _add_gauge(
            state,
            "runtime.requests_running",
            parsed,
            ["sglang:num_running_reqs"],
            "requests",
            source,
            observed_at,
        )
        _add_gauge(
            state,
            "runtime.requests_waiting",
            parsed,
            ["sglang:num_queue_reqs"],
            "requests",
            source,
            observed_at,
        )
        _add_gauge(
            state,
            "runtime.gpu_cache_usage_ratio",
            parsed,
            ["sglang:token_usage"],
            "ratio",
            source,
            observed_at,
            note="SGLang token usage gauge when exposed",
        )
        _add_gauge(
            state,
            "runtime.output_tokens_per_second",
            parsed,
            ["sglang:gen_throughput"],
            "tokens/s",
            source,
            observed_at,
            note="SGLang generation throughput gauge",
        )
        _add_histogram_p95(
            state,
            "runtime.p95_latency_seconds",
            parsed,
            ["sglang:e2e_request_latency_seconds"],
            source,
            observed_at,
        )
        _add_histogram_p95(
            state,
            "runtime.ttft_p95_seconds",
            parsed,
            ["sglang:time_to_first_token_seconds"],
            source,
            observed_at,
        )
        _add_histogram_p95(
            state,
            "runtime.itl_p95_seconds",
            parsed,
            ["sglang:inter_token_latency_seconds"],
            source,
            observed_at,
        )
        state.metrics["runtime.failure_rate_lifetime"] = unavailable_metric(
            source,
            observed_at,
            unit="ratio",
            note="SGLang failure counter is not consumed by this version; use gateway failure evidence",
        )
        state.metrics["runtime.uptime_seconds"] = _uptime_metric(parsed, source, observed_at)
    elif endpoint.engine == "triton":
        _add_gauge(
            state,
            "runtime.requests_waiting",
            parsed,
            ["nv_inference_pending_request_count"],
            "requests",
            source,
            observed_at,
        )
        _add_counter(
            state,
            "runtime.request_success_total",
            parsed,
            ["nv_inference_request_success"],
            "requests",
            source,
            observed_at,
        )
        failure_total = _add_counter(
            state,
            "runtime.request_failure_total",
            parsed,
            ["nv_inference_request_failure"],
            "requests",
            source,
            observed_at,
        )
        success_total = state.numeric("runtime.request_success_total")
        if success_total is not None and failure_total is not None and success_total + failure_total > 0:
            state.metrics["runtime.failure_rate_lifetime"] = derived_metric(
                failure_total / (success_total + failure_total),
                source,
                observed_at,
                unit="ratio",
                sample_count=2,
                note="lifetime failure ratio from cumulative counters",
            )
        else:
            state.metrics["runtime.failure_rate_lifetime"] = unavailable_metric(
                source, observed_at, unit="ratio", note="counters unavailable"
            )
        _add_histogram_p95(
            state,
            "runtime.p95_latency_seconds",
            parsed,
            [],
            source,
            observed_at,
            summary_names=["nv_inference_request_duration_us"],
        )
        _add_histogram_p95(
            state,
            "runtime.queue_p95_seconds",
            parsed,
            [],
            source,
            observed_at,
            summary_names=["nv_inference_queue_duration_us"],
        )
        for key, unit in (
            ("runtime.requests_running", "requests"),
            ("runtime.gpu_cache_usage_ratio", "ratio"),
            ("runtime.ttft_p95_seconds", "s"),
            ("runtime.itl_p95_seconds", "s"),
            ("runtime.output_tokens_per_second", "tokens/s"),
        ):
            state.metrics[key] = unavailable_metric(
                source,
                observed_at,
                unit=unit,
                note="Triton does not expose this metric family in its documented Prometheus output",
            )
        state.metrics["runtime.uptime_seconds"] = _uptime_metric(parsed, source, observed_at)


def _uptime_metric(parsed: TextMetrics, source, observed_at: str):
    started = parsed.value("process_start_time_seconds")
    if started is None:
        return unavailable_metric(
            source, observed_at, unit="s", note="process_start_time_seconds not exposed"
        )
    import time

    uptime = max(0.0, time.time() - started)
    return derived_metric(
        uptime,
        source,
        observed_at,
        unit="s",
        note="derived from process_start_time_seconds and collection wall clock",
    )