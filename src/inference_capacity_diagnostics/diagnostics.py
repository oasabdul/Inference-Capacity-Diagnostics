"""Diagnostic rules with evidence and remediation.

Rules are intentionally conservative. A rule that lacks its prerequisite data
is reported as not evaluable rather than producing a healthy or failing result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .checks import _prom_metric
from .config import Spec
from .models import (
    CheckStatus,
    Diagnostic,
    GpuState,
    MetricValue,
    Severity,
    Snapshot,
    SourceType,
    ValueClass,
)


@dataclass
class DiagnosticsResult:
    diagnostics: list[Diagnostic] = field(default_factory=list)
    rules_evaluated: int = 0
    rules_triggered: int = 0
    rules_not_evaluable: int = 0
    not_evaluable_rules: list[str] = field(default_factory=list)


def run_diagnostics(spec: Spec, snapshot: Snapshot) -> DiagnosticsResult:
    result = DiagnosticsResult()
    evaluated: set[str] = set()
    not_evaluable: set[str] = set()

    def add_finding(diagnostic: Diagnostic) -> None:
        result.diagnostics.append(diagnostic)
        evaluated.add(diagnostic.rule_id)

    _gpu_memory(spec, snapshot, add_finding, evaluated, not_evaluable)
    _gpu_hardware_errors(snapshot, add_finding, evaluated, not_evaluable)
    _thermal_throttling(spec, snapshot, add_finding, evaluated, not_evaluable)
    _model_loading(spec, snapshot, add_finding, evaluated, not_evaluable)
    _queue_latency(spec, snapshot, add_finding, evaluated, not_evaluable)
    _runtime_availability(snapshot, add_finding, evaluated, not_evaluable)
    _recent_restarts(snapshot, add_finding, evaluated, not_evaluable)
    _connectivity(snapshot, add_finding, evaluated, not_evaluable)
    _storage(spec, snapshot, add_finding, evaluated, not_evaluable)
    _unexpected_utilization(spec, snapshot, add_finding, evaluated, not_evaluable)
    _failure_spike(spec, snapshot, add_finding, evaluated, not_evaluable)
    _prometheus_dcgm(snapshot, add_finding, evaluated, not_evaluable)

    # Findings already populate evidence; any rule not evaluated and not triggered is
    # surfaced in the count so partial-data runs are not mistaken for clean scans.
    result.rules_evaluated = len(evaluated)
    result.rules_triggered = len({finding.rule_id for finding in result.diagnostics})
    result.not_evaluable_rules = sorted(not_evaluable - evaluated)
    result.rules_not_evaluable = len(result.not_evaluable_rules)
    return result


def _diagnostic(
    rule_id: str,
    entity: str,
    severity: Severity,
    title: str,
    message: str,
    evidence: list[str],
    remediation: str,
    sources: list[str],
    value_class: ValueClass,
) -> Diagnostic:
    slug = "".join(char if char.isalnum() or char in "-_." else "-" for char in entity)
    return Diagnostic(
        id=f"diag.{rule_id}.{slug}",
        rule_id=rule_id,
        severity=severity,
        title=title,
        message=message,
        evidence=evidence,
        remediation=remediation,
        sources=sources,
        measured=value_class == ValueClass.MEASURED,
        value_class=value_class,
    )


def _gpu_memory(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "gpu_memory_exhaustion"
    any_evidence = False
    memory_finding = False
    for gpu in snapshot.gpus:
        metric = gpu.metric("gpu.memory_free_ratio")
        ratio = metric.numeric() if metric else None
        if ratio is None:
            continue
        any_evidence = True
        cache_evidence: list[str] = []
        for runtime in snapshot.runtimes:
            cache = runtime.metric("runtime.gpu_cache_usage_ratio")
            if cache and cache.available:
                cache_evidence.append(
                    f"{runtime.name} cache usage {float(cache.numeric() or 0):.3f} "
                    f"({cache.source.label})"
                )
        if ratio < spec.thresholds.gpu_memory_free_ratio:
            severity = Severity.CRITICAL
            message = (
                f"GPU {gpu.entity} free framebuffer ratio {ratio:.3f} is below the "
                f"configured {spec.thresholds.gpu_memory_free_ratio:.2f} threshold; "
                "an OOM or preemption event is plausible."
            )
        elif ratio < min(1.0, spec.thresholds.gpu_memory_free_ratio * 1.5):
            severity = Severity.WARNING
            message = (
                f"GPU {gpu.entity} free framebuffer ratio {ratio:.3f} is close to the "
                f"configured {spec.thresholds.gpu_memory_free_ratio:.2f} threshold."
            )
        else:
            continue
        evidence = [
            f"GPU {gpu.entity} free ratio {ratio:.3f} ({metric.value_class.value}; "
            f"{metric.source.label})",
            *cache_evidence,
        ]
        memory_finding = True
        add(
            _diagnostic(
                rule,
                gpu.entity,
                severity,
                "GPU memory exhaustion or imminent OOM",
                message,
                evidence,
                (
                    "Lower max context/concurrency or KV-cache quota; drain the GPU if free "
                    "memory reaches zero; add replicas only after checking measured throughput."
                ),
                [metric.source.label],
                metric.value_class,
            )
        )
    for runtime in snapshot.runtimes:
        cache = runtime.metric("runtime.gpu_cache_usage_ratio")
        cache_value = cache.numeric() if cache else None
        if cache_value is None:
            continue
        any_evidence = True
        if cache_value < 0.95 or memory_finding:
            continue
        add(
            _diagnostic(
                rule,
                runtime.name,
                Severity.WARNING,
                "KV/GPU cache is nearly full",
                (
                    f"{runtime.name} reports cache utilization {cache_value * 100:.1f}%, at or above "
                    "the built-in 95% warning level. GPU free-memory evidence is absent or "
                    "non-actionable, so this is a cache-pressure signal rather than a proven OOM."
                ),
                [
                    f"cache usage {cache_value:.3f} ({cache.value_class.value}; {cache.source.label})"
                ],
                (
                    "Reduce max context/concurrency or add KV-cache headroom; watch for preemption "
                    "and OOM before changing capacity."
                ),
                [cache.source.label],
                cache.value_class,
            )
        )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _gpu_hardware_errors(snapshot, add, evaluated, not_evaluable) -> None:
    rule = "gpu_hardware_errors"
    any_evidence = False
    for gpu in snapshot.gpus:
        for metric_key, label in (
            ("gpu.xid_errors", "XID errors"),
            ("gpu.ecc_uncorrected", "uncorrectable ECC errors"),
            ("gpu.retired_pages_pending", "pending retired pages"),
        ):
            metric = gpu.metric(metric_key)
            value = metric.numeric() if metric else None
            if value is None:
                continue
            any_evidence = True
            if value <= 0:
                continue
            add(
                _diagnostic(
                    rule,
                    f"{gpu.entity}.{metric_key}",
                    Severity.CRITICAL,
                    f"GPU hardware error: {label}",
                    f"GPU {gpu.entity} reports {int(value)} {label}.",
                    [
                        f"{label}={int(value)} ({metric.value_class.value}; {metric.source.label})"
                    ],
                    (
                        "Drain and reset the GPU, collect nvidia-smi -q and kernel logs, open a "
                        "hardware case if errors persist; do not return it to service on a guess."
                    ),
                    [metric.source.label],
                    metric.value_class,
                )
            )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _thermal_throttling(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "gpu_thermal_throttling"
    any_evidence = False
    for gpu in snapshot.gpus:
        temperature = gpu.metric("gpu.temperature_c")
        clock = gpu.metric("gpu.sm_clock_mhz")
        max_clock = gpu.metric("gpu.max_sm_clock_mhz")
        temp = temperature.numeric() if temperature else None
        current = clock.numeric() if clock else None
        maximum = max_clock.numeric() if max_clock else None
        if temp is None or current is None or not maximum:
            continue
        any_evidence = True
        ratio = current / maximum
        if temp < spec.thresholds.gpu_temperature_c - 5 or ratio >= spec.thresholds.gpu_clock_ratio_low:
            continue
        severity = (
            Severity.CRITICAL
            if temp >= spec.thresholds.gpu_temperature_c
            else Severity.WARNING
        )
        add(
            _diagnostic(
                rule,
                gpu.entity,
                severity,
                "GPU thermal throttling is plausible (derived)",
                (
                    f"GPU {gpu.entity} is at {temp:.1f} °C with SM clock at "
                    f"{ratio * 100:.1f}% of its reported maximum. The combination is consistent "
                    "with thermal throttling, but temperature/clock correlation alone is not proof."
                ),
                [
                    f"temperature {temp:.1f} °C ({temperature.value_class.value}; {temperature.source.label})",
                    f"SM clock {current:.0f}/{maximum:.0f} MHz ({clock.value_class.value}; {clock.source.label})",
                ],
                (
                    "Check airflow/fan curve, inlet temperature, heatsink dust, and power cap; "
                    "compare with DCGM thermal-violation metrics and a controlled benchmark."
                ),
                [temperature.source.label, clock.source.label],
                ValueClass.DERIVED,
            )
        )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _model_loading(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "model_loading_failure"
    any_evidence = False
    configured = {item.name: item for item in spec.inference}
    for runtime in snapshot.runtimes:
        models_probe = runtime.probes.get("models")
        ready_probe = runtime.probes.get("ready")
        if models_probe is None and ready_probe is None:
            continue
        any_evidence = True
        reasons: list[str] = []
        evidence: list[str] = []
        if ready_probe is not None and ready_probe.status == CheckStatus.ERROR:
            reasons.append("readiness endpoint failed")
            evidence.append(
                f"{runtime.name} readiness HTTP {ready_probe.http_status} ({ready_probe.error or 'error'})"
            )
        if models_probe is not None:
            if models_probe.status == CheckStatus.ERROR:
                reasons.append("model listing failed")
                evidence.append(
                    f"{runtime.name} model listing HTTP {models_probe.http_status} "
                    f"({models_probe.error or 'error'})"
                )
            elif models_probe.status == CheckStatus.OK and not runtime.models:
                reasons.append("model list is empty")
                evidence.append(f"{runtime.name} /models returned an observed empty list")
            elif models_probe.status == CheckStatus.OK:
                configured_model = configured.get(runtime.name)
                if configured_model and configured_model.model_id:
                    expected = configured_model.model_id
                    matched = any(
                        model == expected
                        or model.startswith(expected + "@")
                        or (
                            configured_model.model_revision
                            and model.endswith("@" + configured_model.model_revision)
                        )
                        for model in runtime.models
                    )
                    if not matched:
                        reasons.append(f"configured model {expected} is absent")
                        evidence.append(
                            f"{runtime.name} listed {', '.join(runtime.models[:4])}; expected {expected}"
                        )
        if reasons:
            add(
                _diagnostic(
                    rule,
                    runtime.name,
                    Severity.CRITICAL,
                    "Model loading failure or model not ready",
                    f"{runtime.name}: " + "; ".join(reasons) + ".",
                    evidence,
                    (
                        "Inspect runtime logs for model path, revision, permission, GPU memory, "
                        "tokenizer/config, and readiness; fix the load before routing traffic."
                    ),
                    [f"runtime:{runtime.name}"],
                    ValueClass.MEASURED,
                )
            )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _queue_latency(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "queue_latency_pressure"
    any_evidence = False
    for runtime in snapshot.runtimes:
        queue_metric = runtime.metric("runtime.requests_waiting")
        queue = queue_metric.numeric() if queue_metric else None
        if queue is None:
            continue
        any_evidence = True
        latency = runtime.metric("runtime.p95_latency_seconds")
        latency_source = "runtime lifetime"
        if latency is None or not latency.available:
            latency = _prom_metric(
                snapshot, f"runtime.{runtime.engine}.p95_latency_seconds"
            )
            latency_source = "prometheus"
        latency_value = latency.numeric() if latency else None
        threshold = spec.thresholds
        if queue < threshold.queue_depth_high:
            continue
        if latency_value is None:
            add(
                _diagnostic(
                    rule,
                    runtime.name,
                    Severity.WARNING,
                    "Request queue is high; latency impact is unknown",
                    (
                        f"{runtime.name} has {int(queue)} waiting request(s), at/above the "
                        f"configured {threshold.queue_depth_high} threshold. Latency evidence is "
                        "unavailable, so the impact is not asserted."
                    ),
                    [
                        f"waiting={int(queue)} ({queue_metric.value_class.value}; {queue_metric.source.label})",
                        "no available p95 latency series",
                    ],
                    (
                        "Expose runtime latency histograms and correlate queue depth with measured "
                        "p95/TTFT; investigate worker saturation only with that evidence."
                    ),
                    [queue_metric.source.label],
                    queue_metric.value_class,
                )
            )
            continue
        if latency_value <= threshold.p95_latency_seconds:
            # Queue depth is high but latency is still within the configured limit.
            continue
        add(
            _diagnostic(
                rule,
                runtime.name,
                Severity.WARNING,
                "High queue depth with high request latency",
                (
                    f"{runtime.name} has {int(queue)} waiting request(s) and p95 latency "
                    f"{latency_value:.3f}s, above the configured {threshold.p95_latency_seconds:.3f}s."
                ),
                [
                    f"waiting={int(queue)} ({queue_metric.value_class.value}; {queue_metric.source.label})",
                    f"p95={latency_value:.3f}s via {latency_source} ({latency.value_class.value})",
                ],
                (
                    "Reduce arrivals/concurrency, inspect KV-cache pressure and worker utilization, "
                    "and add capacity only when measured throughput headroom supports it."
                ),
                [queue_metric.source.label, latency.source.label if latency else "latency"],
                ValueClass.DERIVED,
            )
        )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _runtime_availability(snapshot, add, evaluated, not_evaluable) -> None:
    rule = "runtime_failure"
    if not snapshot.runtimes:
        not_evaluable.add(rule)
        return
    evaluated.add(rule)
    for runtime in snapshot.runtimes:
        health = runtime.probes.get("health")
        source = snapshot.source(f"runtime:{runtime.name}")
        problems: list[str] = []
        evidence: list[str] = []
        if health is None:
            problems.append("health probe was not collected")
        elif health.status == CheckStatus.ERROR:
            problems.append("health endpoint failed")
            evidence.append(f"health HTTP {health.http_status}: {health.error or 'error'}")
        elif health.status == CheckStatus.UNKNOWN:
            problems.append("health endpoint is unreachable")
            evidence.append(f"health transport error: {health.error or 'no response'}")
        if source is not None and source.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            problems.append("source is unavailable")
            evidence.append(f"source status {source.status.value}: {source.message}")
        if not problems:
            continue
        add(
            _diagnostic(
                rule,
                runtime.name,
                Severity.CRITICAL,
                "Inference runtime failure",
                f"{runtime.name}: " + "; ".join(sorted(set(problems))) + ".",
                evidence,
                (
                    "Inspect process/orchestrator state, crash/OOM logs, port binding, and model "
                    "load logs; restart only after preserving evidence."
                ),
                [f"runtime:{runtime.name}"],
                ValueClass.UNAVAILABLE,
            )
        )


def _recent_restarts(snapshot, add, evaluated, not_evaluable) -> None:
    rule = "runtime_restart_loop"
    if not snapshot.runtimes:
        not_evaluable.add(rule)
        return
    any_evidence = False
    for runtime in snapshot.runtimes:
        uptime = runtime.metric("runtime.uptime_seconds")
        value = uptime.numeric() if uptime else None
        if value is None:
            continue
        any_evidence = True
        if value >= 120:
            continue
        add(
            _diagnostic(
                rule,
                runtime.name,
                Severity.WARNING,
                "Runtime started recently; restart loop is not proven",
                (
                    f"{runtime.name} reports {value:.0f}s of uptime. One observation cannot "
                    "establish a restart loop, but repeated short uptimes would be suspicious."
                ),
                [f"uptime={value:.0f}s ({uptime.value_class.value}; {uptime.source.label})"],
                (
                    "Check orchestrator restart counts and events, OOM kills, exit codes, and "
                    "health-check timeouts before declaring a restart loop."
                ),
                [uptime.source.label],
                uptime.value_class,
            )
        )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _connectivity(snapshot, add, evaluated, not_evaluable) -> None:
    rule = "connectivity_failure"
    unreachable: list[str] = []
    sources: list[str] = []
    for runtime in snapshot.runtimes:
        for probe_name, probe in runtime.probes.items():
            if probe.status == CheckStatus.UNKNOWN:
                unreachable.append(
                    f"{runtime.name} {probe_name} unreachable: {probe.error or 'no response'}"
                )
                sources.append(f"runtime:{runtime.name}")
    for gateway in snapshot.gateways:
        for probe_name, probe in gateway.probes.items():
            if probe.status == CheckStatus.UNKNOWN:
                unreachable.append(
                    f"{gateway.name} {probe_name} unreachable: {probe.error or 'no response'}"
                )
                sources.append(f"gateway:{gateway.name}")
    prometheus_source = next(
        (source for source in snapshot.sources if source.type == SourceType.PROMETHEUS), None
    )
    target_count = len(snapshot.runtimes) + len(snapshot.gateways) + (
        1 if prometheus_source else 0
    )
    if target_count == 0:
        not_evaluable.add(rule)
        return
    evaluated.add(rule)
    if unreachable:
        add(
            _diagnostic(
                rule,
                "sources",
                Severity.WARNING,
                "Connectivity failures to configured services",
                (
                    "The diagnostics host could not establish HTTP connectivity to at least one "
                    "configured service. This is a transport observation, not proof of a GPU or "
                    "model fault."
                ),
                unreachable,
                (
                    "Check DNS, routes, firewall/security-group rules, TLS, listen address, and "
                    "service process state from the diagnostics host."
                ),
                sorted(set(sources)),
                ValueClass.UNAVAILABLE,
            )
        )


def _storage(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "insufficient_storage"
    any_evidence = False
    for host in snapshot.hosts:
        disk = host.metric("host.disk_free_ratio")
        ratio = disk.numeric() if disk else None
        if ratio is None:
            continue
        any_evidence = True
        if ratio >= min(1.0, spec.thresholds.disk_free_ratio * 1.5):
            continue
        severity = (
            Severity.CRITICAL
            if ratio < spec.thresholds.disk_free_ratio
            else Severity.WARNING
        )
        add(
            _diagnostic(
                rule,
                host.name,
                severity,
                "Insufficient storage",
                (
                    f"Host {host.name} storage free ratio is {ratio:.3f}, near/below the "
                    f"configured {spec.thresholds.disk_free_ratio:.2f} threshold."
                ),
                [f"disk free ratio {ratio:.3f} ({disk.value_class.value}; {disk.source.label})"],
                (
                    "Remove stale model caches/logs, expand the volume, or move artifacts; preserve "
                    "space for snapshots and runtime logs."
                ),
                [disk.source.label],
                disk.value_class,
            )
        )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _active_and_queued(snapshot: Snapshot) -> tuple[float | None, float | None]:
    if not snapshot.runtimes:
        return None, None
    active_values: list[float] = []
    queue_values: list[float] = []
    for runtime in snapshot.runtimes:
        active = runtime.metric("runtime.requests_running")
        queued = runtime.metric("runtime.requests_waiting")
        if not active or active.numeric() is None:
            return None, None
        active_values.append(float(active.numeric() or 0))
        if queued and queued.numeric() is not None:
            queue_values.append(float(queued.numeric() or 0))
    queue = sum(queue_values) if len(queue_values) == len(snapshot.runtimes) else None
    return sum(active_values), queue


def _unexpected_utilization(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "unexpected_gpu_utilization"
    active, queue = _active_and_queued(snapshot)
    utilizations = [
        (gpu, gpu.metric("gpu.utilization_ratio"))
        for gpu in snapshot.gpus
        if gpu.metric("gpu.utilization_ratio")
        and gpu.metric("gpu.utilization_ratio").numeric() is not None
    ]
    if active is None or not utilizations:
        not_evaluable.add(rule)
        return
    evaluated.add(rule)
    high = [
        (gpu, metric)
        for gpu, metric in utilizations
        if float(metric.numeric() or 0) > spec.thresholds.gpu_utilization_high
    ]
    if active == 0 and high:
        evidence = [
            f"{gpu.entity} utilization {float(metric.numeric() or 0) * 100:.1f}% "
            f"({metric.value_class.value}; {metric.source.label})"
            for gpu, metric in high
        ]
        evidence.append("sum of runtime active requests is measured as 0")
        add(
            _diagnostic(
                rule,
                "gpu-utilization-high-no-requests",
                Severity.WARNING,
                "High GPU utilization with no observed inference requests",
                (
                    "GPU utilization is high while every configured runtime reports zero active "
                    "requests. Another workload may be using the GPU, or the request counters may "
                    "be stale."
                ),
                evidence,
                (
                    "Identify the process using the GPU (nvidia-smi/nvtop/DCGM), verify runtime "
                    "request metrics, and confirm runtime routing before killing anything."
                ),
                [metric.source.label for _, metric in high],
                ValueClass.DERIVED,
            )
        )
    if queue is not None and queue >= spec.thresholds.queue_depth_high:
        low = [
            (gpu, metric)
            for gpu, metric in utilizations
            if float(metric.numeric() or 0) < 0.10
        ]
        if len(low) == len(utilizations):
            add(
                _diagnostic(
                    rule,
                    "gpu-utilization-low-with-queue",
                    Severity.WARNING,
                    "Large request queue with low GPU utilization",
                    (
                        f"All {len(utilizations)} observed GPU(s) are below 10% utilization while "
                        f"the queue holds {int(queue)} request(s). This can indicate a scheduler, "
                        "data-path, or worker failure."
                    ),
                    [
                        f"{gpu.entity} utilization {float(metric.numeric() or 0) * 100:.1f}%"
                        for gpu, metric in low
                    ]
                    + [f"queue depth {int(queue)}"],
                    (
                        "Inspect worker logs, request routing, tokenizer/CPU bottlenecks, and "
                        "scheduler state; verify queue metrics before restarting."
                    ),
                    [metric.source.label for _, metric in low],
                    ValueClass.DERIVED,
                )
            )


def _failure_spike(spec, snapshot, add, evaluated, not_evaluable) -> None:
    rule = "failure_rate_spike"
    any_evidence = False
    for runtime in snapshot.runtimes:
        metric = _prom_metric(snapshot, f"runtime.{runtime.engine}.failure_rate")
        if metric is None or not metric.available:
            metric = runtime.metric("runtime.failure_rate_lifetime")
        value = metric.numeric() if metric else None
        if value is None:
            continue
        any_evidence = True
        if value <= spec.thresholds.failure_rate_high:
            continue
        add(
            _diagnostic(
                rule,
                f"runtime.{runtime.name}",
                Severity.WARNING,
                "Inference failure-rate spike",
                (
                    f"{runtime.name} failure rate is {value * 100:.2f}%, above the configured "
                    f"{spec.thresholds.failure_rate_high * 100:.2f}%."
                ),
                [f"failure rate {value:.4f} ({metric.value_class.value}; {metric.source.label})"],
                (
                    "Inspect failed request status codes and runtime logs for OOM, validation, "
                    "timeout, or upstream errors; distinguish client errors from server failures."
                ),
                [metric.source.label],
                metric.value_class,
            )
        )
    for gateway in snapshot.gateways:
        metric = _prom_metric(snapshot, "gateway.failure_rate")
        if metric is None or not metric.available:
            metric = gateway.metric("gateway.failure_rate_lifetime")
        value = metric.numeric() if metric else None
        if value is None:
            continue
        any_evidence = True
        if value <= spec.thresholds.failure_rate_high:
            continue
        add(
            _diagnostic(
                rule,
                f"gateway.{gateway.name}",
                Severity.WARNING,
                "Gateway failure-rate spike",
                (
                    f"{gateway.name} failure rate is {value * 100:.2f}%, above the configured "
                    f"{spec.thresholds.failure_rate_high * 100:.2f}%."
                ),
                [f"failure rate {value:.4f} ({metric.value_class.value}; {metric.source.label})"],
                (
                    "Break down failures by status code/upstream, inspect timeouts and auth "
                    "failures, and correlate with runtime health."
                ),
                [metric.source.label],
                metric.value_class,
            )
        )
    if any_evidence:
        evaluated.add(rule)
    else:
        not_evaluable.add(rule)


def _prometheus_dcgm(snapshot, add, evaluated, not_evaluable) -> None:
    rule = "prometheus_or_dcgm_unavailable"
    prometheus = snapshot.prometheus
    if prometheus is None:
        not_evaluable.add(rule)
        return
    source = next(
        (item for item in snapshot.sources if item.type == SourceType.PROMETHEUS), None
    )
    if source is not None and source.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
        add(
            _diagnostic(
                rule,
                "prometheus",
                Severity.WARNING,
                "Prometheus is unavailable",
                f"Prometheus API access failed: {source.message}",
                [f"source {source.name} status {source.status.value}: {source.message}"],
                (
                    "Restore Prometheus reachability and query health; direct GPU/runtime checks "
                    "may still work but historical capacity evidence is unavailable."
                ),
                [source.name],
                ValueClass.UNAVAILABLE,
            )
        )
        evaluated.add(rule)
        return
    gpu_query = prometheus.query("gpu.utilization_percent")
    if gpu_query is None:
        not_evaluable.add(rule)
        return
    evaluated.add(rule)
    if source is not None and source.status == CheckStatus.OK and not gpu_query.available:
        add(
            _diagnostic(
                rule,
                "dcgm",
                Severity.WARNING,
                "Prometheus is reachable but DCGM GPU series are absent",
                (
                    "No DCGM_FI_DEV_GPU_UTIL series were returned. The DCGM exporter may not be "
                    "scraped, or the configured dcgm_job selector may not match."
                ),
                [f"query {gpu_query.promql} returned {gpu_query.sample_count} samples"],
                (
                    "Check dcgm-exporter service/scrape config, job label, and Prometheus target "
                    "health; do not infer healthy GPUs from missing series."
                ),
                [source.name],
                ValueClass.UNAVAILABLE,
            )
        )


def gpu_metric_or_none(gpu: GpuState, key: str) -> MetricValue | None:
    """Compatibility helper for callers that need uniform metric access."""

    return gpu.metric(key)