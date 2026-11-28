"""Health check construction.

A check is a statement about observed evidence. If the evidence is missing, the
check is ``unknown`` and no synthetic zero/normal value is produced.
"""

from __future__ import annotations

from .collectors.prometheus import metric_from_prom
from .config import Spec
from .models import (
    CheckResult,
    CheckStatus,
    GpuState,
    HostState,
    MetricValue,
    ProbeResult,
    RuntimeState,
    Snapshot,
    SourceRef,
    SourceStatus,
    SourceType,
    ValueClass,
    derived_metric,
    exit_code_for_status,
    measured_metric,
)


def build_checks(spec: Spec, snapshot: Snapshot) -> list[CheckResult]:
    checks: list[CheckResult] = []
    checks.extend(_gpu_checks(spec, snapshot))
    checks.extend(_host_checks(spec, snapshot))
    checks.extend(_runtime_checks(spec, snapshot))
    checks.extend(_gateway_checks(spec, snapshot))
    checks.extend(_prometheus_checks(spec, snapshot))
    return checks


def critical_sources_missing(spec: Spec, snapshot: Snapshot) -> list[str]:
    missing: list[str] = []
    prometheus_gpu = bool(
        snapshot.prometheus
        and snapshot.prometheus.query("gpu.utilization_percent")
        and snapshot.prometheus.query("gpu.utilization_percent").available
    )
    local_gpu_sources = [
        source for source in snapshot.sources if source.type == SourceType.NVIDIA_SMI
    ]
    local_gpu_ok = any(
        source.status in {CheckStatus.OK, CheckStatus.WARNING}
        for source in local_gpu_sources
    ) and bool(snapshot.gpus) and any(
        gpu.metric("gpu.utilization_ratio") for gpu in snapshot.gpus
    )
    if spec.nodes and not local_gpu_ok and not prometheus_gpu:
        missing.append("GPU telemetry (nvidia-smi or Prometheus DCGM)")

    if spec.prometheus is not None:
        prom_source = _source_by_type(snapshot, SourceType.PROMETHEUS)
        if prom_source is not None and prom_source.status in {
            CheckStatus.ERROR,
            CheckStatus.UNKNOWN,
        }:
            missing.append("Prometheus")

    for runtime in spec.inference:
        source = snapshot.source(f"runtime:{runtime.name}")
        if source is None or source.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            missing.append(f"runtime {runtime.name}")
    for gateway in spec.gateway:
        source = snapshot.source(f"gateway:{gateway.name}")
        if source is None or source.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}:
            missing.append(f"gateway {gateway.name}")
    return missing


def summarize_checks(
    checks: list[CheckResult],
    sources: list[SourceStatus],
    missing: list[str],
) -> CheckStatus:
    if any(check.status == CheckStatus.ERROR for check in checks):
        return CheckStatus.ERROR
    if missing:
        return CheckStatus.UNKNOWN
    if any(check.status == CheckStatus.WARNING for check in checks):
        return CheckStatus.WARNING
    if any(check.status == CheckStatus.UNKNOWN for check in checks):
        return CheckStatus.UNKNOWN
    if not checks and not sources:
        return CheckStatus.UNKNOWN
    return CheckStatus.OK


def report_exit_code(status: CheckStatus) -> int:
    return exit_code_for_status(status)


def _source_by_type(snapshot: Snapshot, source_type: SourceType) -> SourceStatus | None:
    for source in snapshot.sources:
        if source.type == source_type:
            return source
    return None


def _slug(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "-" for char in value)


def _metric_source(metric: MetricValue | None, fallback: SourceType, name: str) -> tuple[str, SourceType]:
    if metric is None:
        return name, fallback
    return metric.source.label, metric.source.type


def _check_from_metric(
    check_id: str,
    category: str,
    status: CheckStatus,
    message: str,
    remediation: str,
    metric: MetricValue | None,
    *,
    fallback_type: SourceType,
    fallback_source: str,
    threshold: str | None = None,
    evidence: list[str] | None = None,
) -> CheckResult:
    source, source_type = _metric_source(metric, fallback_type, fallback_source)
    value_class = metric.value_class if metric is not None else ValueClass.UNAVAILABLE
    return CheckResult(
        id=check_id,
        category=category,
        status=status,
        message=message,
        remediation=remediation,
        source=source,
        source_type=source_type,
        measured=value_class == ValueClass.MEASURED,
        value_class=value_class,
        value=metric.value if metric is not None else None,
        threshold=threshold,
        evidence=evidence or [],
    )


def _unavailable_check(
    check_id: str,
    category: str,
    message: str,
    remediation: str,
    metric: MetricValue | None,
    source_type: SourceType,
    source_name: str,
) -> CheckResult:
    return _check_from_metric(
        check_id,
        category,
        CheckStatus.UNKNOWN,
        message,
        remediation,
        metric,
        fallback_type=source_type,
        fallback_source=source_name,
    )


def _gpu_checks(spec: Spec, snapshot: Snapshot) -> list[CheckResult]:
    checks: list[CheckResult] = []
    thresholds = spec.thresholds
    if not spec.nodes and not snapshot.gpus:
        return checks

    local_sources = [s for s in snapshot.sources if s.type == SourceType.NVIDIA_SMI]
    if snapshot.gpus:
        metric = derived_metric(
            len(snapshot.gpus),
            _gpu_availability_source(snapshot),
            snapshot.generated_at,
            unit="GPUs",
        )
        checks.append(
            _check_from_metric(
                "gpu.availability",
                "gpu",
                CheckStatus.OK,
                f"{len(snapshot.gpus)} GPU(s) observed across nvidia-smi/Prometheus sources",
                "No action required; verify source labels if a GPU is missing.",
                metric,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:dcgm",
                threshold="at least one GPU source",
            )
        )
    else:
        source_name = "nvidia-smi/Prometheus DCGM"
        if local_sources:
            source_name = local_sources[0].name
        checks.append(
            CheckResult(
                id="gpu.availability",
                category="gpu",
                status=CheckStatus.UNKNOWN,
                message="no GPU telemetry was collected; GPU health cannot be assessed",
                remediation=(
                    "Verify nvidia-smi access and the Prometheus DCGM scrape; do not treat "
                    "missing GPU series as healthy."
                ),
                source=source_name,
                source_type=SourceType.NVIDIA_SMI
                if local_sources
                else SourceType.PROMETHEUS,
                measured=False,
                value_class=ValueClass.UNAVAILABLE,
                threshold="at least one GPU source",
            )
        )

    for gpu in snapshot.gpus:
        prefix = f"gpu.{_slug(gpu.node_id)}.{gpu.index}"
        checks.append(_gpu_driver_check(gpu, prefix))
        checks.extend(_gpu_error_checks(gpu, prefix))
        checks.extend(_gpu_thermal_memory_checks(gpu, prefix, thresholds))  # type: ignore[arg-type]
        checks.extend(_gpu_power_clock_checks(gpu, prefix, thresholds))  # type: ignore[arg-type]
    return checks


def _gpu_availability_source(snapshot: Snapshot):
    for gpu in snapshot.gpus:
        for metric in gpu.metrics.values():
            if metric.available:
                return metric.source
    return SourceRef(type=SourceType.DERIVED, name="derived:gpu-count")


def _gpu_driver_check(gpu: GpuState, prefix: str) -> CheckResult:
    driver = gpu.metric("gpu.driver_version")
    cuda = gpu.metric("gpu.cuda_version")
    if driver and driver.available:
        cuda_text = cuda.value if cuda and cuda.available else "CUDA version unavailable"
        return _check_from_metric(
            f"{prefix}.driver",
            "gpu",
            CheckStatus.OK,
            f"driver {driver.value}; {cuda_text}",
            "Track driver/CUDA updates against the runtime support matrix.",
            driver,
            fallback_type=SourceType.NVIDIA_SMI,
            fallback_source=f"nvidia-smi:{gpu.node_id}",
            threshold="driver present",
            evidence=[cuda.source.label] if cuda else [],
        )
    return _unavailable_check(
        f"{prefix}.driver",
        "gpu",
        "GPU driver version is unavailable",
        "Check nvidia-smi permissions or DCGM version labels.",
        driver,
        SourceType.NVIDIA_SMI,
        f"nvidia-smi:{gpu.node_id}",
    )


def _gpu_error_checks(gpu: GpuState, prefix: str) -> list[CheckResult]:
    checks: list[CheckResult] = []
    for metric_key, check_key, label in (
        ("gpu.xid_errors", "xid", "XID errors"),
        ("gpu.ecc_uncorrected", "ecc", "uncorrectable ECC errors"),
        ("gpu.retired_pages_pending", "retired_pages", "pending retired pages"),
    ):
        metric = gpu.metric(metric_key)
        value = metric.numeric() if metric else None
        if value is None:
            checks.append(
                _unavailable_check(
                    f"{prefix}.{check_key}",
                    "gpu",
                    f"{label} are unavailable; hardware error status is unknown",
                    (
                        "Collect DCGM XID/ECC/retired-page metrics or run nvidia-smi -q with "
                        "sufficient permissions. Do not assume zero."
                    ),
                    metric,
                    metric.source.type if metric else SourceType.NVIDIA_SMI,
                    metric.source.label if metric else f"nvidia-smi:{gpu.node_id}",
                )
            )
            continue
        status = CheckStatus.ERROR if value > 0 else CheckStatus.OK
        message = f"{label}: {int(value)}"
        remediation = (
            "Drain the GPU and collect nvidia-smi -q / kernel logs; replace hardware if "
            "correctable remediation fails."
            if value > 0
            else "No action required; continue monitoring."
        )
        checks.append(
            _check_from_metric(
                f"{prefix}.{check_key}",
                "gpu",
                status,
                message,
                remediation,
                metric,
                fallback_type=SourceType.NVIDIA_SMI,
                fallback_source=f"nvidia-smi:{gpu.node_id}",
                threshold="0 errors",
            )
        )
    return checks


def _gpu_thermal_memory_checks(gpu: GpuState, prefix: str, thresholds) -> list[CheckResult]:
    checks: list[CheckResult] = []
    temperature = gpu.metric("gpu.temperature_c")
    temp = temperature.numeric() if temperature else None
    warning_limit = max(0.0, thresholds.gpu_temperature_c - 5.0)
    if temp is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.temperature",
                "gpu",
                "GPU temperature is unavailable",
                "Expose DCGM_FI_DEV_GPU_TEMP or verify nvidia-smi temperature permissions.",
                temperature,
                SourceType.NVIDIA_SMI,
                f"nvidia-smi:{gpu.node_id}",
            )
        )
    else:
        if temp >= thresholds.gpu_temperature_c:
            status, text = CheckStatus.ERROR, f"GPU temperature {temp:.1f} °C exceeds threshold"
        elif temp >= warning_limit:
            status, text = CheckStatus.WARNING, f"GPU temperature {temp:.1f} °C is near the limit"
        else:
            status, text = CheckStatus.OK, f"GPU temperature {temp:.1f} °C"
        checks.append(
            _check_from_metric(
                f"{prefix}.temperature",
                "gpu",
                status,
                text,
                "Inspect airflow, fan policy, power cap, and thermal throttling evidence; reduce load if temperature keeps rising.",
                temperature,
                fallback_type=SourceType.NVIDIA_SMI,
                fallback_source=f"nvidia-smi:{gpu.node_id}",
                threshold=f"< {thresholds.gpu_temperature_c:.0f} °C (warning from {warning_limit:.0f} °C)",
            )
        )

    free_ratio = gpu.metric("gpu.memory_free_ratio")
    ratio = free_ratio.numeric() if free_ratio else None
    if ratio is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.memory",
                "gpu",
                "GPU framebuffer free ratio is unavailable",
                "Expose memory used/free values through nvidia-smi or DCGM; do not assume memory pressure is absent.",
                free_ratio,
                SourceType.DERIVED,
                f"derived:nvidia-smi:{gpu.node_id}",
            )
        )
    else:
        warning_limit = min(1.0, thresholds.gpu_memory_free_ratio * 1.5)
        if ratio < thresholds.gpu_memory_free_ratio:
            status, text = CheckStatus.ERROR, f"GPU memory free ratio {ratio:.3f} is below threshold"
            remediation = "Reduce concurrency, lower max model length/KV cache, or move/additional replica; prepare for OOM."
        elif ratio < warning_limit:
            status, text = CheckStatus.WARNING, f"GPU memory free ratio {ratio:.3f} is low"
            remediation = "Watch KV-cache growth and queue depth; reduce max concurrency before free memory reaches zero."
        else:
            status, text = CheckStatus.OK, f"GPU memory free ratio {ratio:.3f}"
            remediation = "No action required; continue monitoring KV-cache growth."
        checks.append(
            _check_from_metric(
                f"{prefix}.memory",
                "gpu",
                status,
                text,
                remediation,
                free_ratio,
                fallback_type=SourceType.DERIVED,
                fallback_source=f"derived:nvidia-smi:{gpu.node_id}",
                threshold=f">= {thresholds.gpu_memory_free_ratio:.2f} free (warning below {warning_limit:.2f})",
            )
        )

    utilization = gpu.metric("gpu.utilization_ratio")
    util = utilization.numeric() if utilization else None
    if util is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.utilization",
                "gpu",
                "GPU utilization is unavailable",
                "Expose DCGM_FI_DEV_GPU_UTIL or nvidia-smi utilization; do not assume idle or saturated.",
                utilization,
                SourceType.NVIDIA_SMI,
                f"nvidia-smi:{gpu.node_id}",
            )
        )
    else:
        status = CheckStatus.WARNING if util > thresholds.gpu_utilization_high else CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.utilization",
                "gpu",
                status,
                f"GPU utilization {util * 100:.1f}%",
                "Correlate utilization with active requests and queue depth. If no requests are served, investigate a stuck or orphaned process.",
                utilization,
                fallback_type=SourceType.DERIVED,
                fallback_source=f"derived:nvidia-smi:{gpu.node_id}",
                threshold=f"<= {thresholds.gpu_utilization_high:.2f} (warning only when above)",
            )
        )
    return checks


def _gpu_power_clock_checks(gpu: GpuState, prefix: str, thresholds) -> list[CheckResult]:
    checks: list[CheckResult] = []
    power = gpu.metric("gpu.power_w")
    limit = gpu.metric("gpu.power_limit_w")
    if power and limit and power.numeric() is not None and limit.numeric():
        ratio = float(power.numeric() or 0) / float(limit.numeric() or 1)
        if ratio > 1.05:
            status = CheckStatus.ERROR
        elif ratio >= thresholds.gpu_power_ratio_high:
            status = CheckStatus.WARNING
        else:
            status = CheckStatus.OK
        source = power.source
        metric = derived_metric(
            ratio,
            source,
            power.observed_at,
            unit="ratio",
            sample_count=2,
            note=f"power draw {power.value} W / limit {limit.value} W",
        )
        checks.append(
            _check_from_metric(
                f"{prefix}.power",
                "gpu",
                status,
                f"GPU power draw is {ratio * 100:.1f}% of the reported limit",
                "Check power capping, PSU headroom, and whether the reported limit changed after boot.",
                metric,
                fallback_type=SourceType.NVIDIA_SMI,
                fallback_source=f"nvidia-smi:{gpu.node_id}",
                threshold=f"< {thresholds.gpu_power_ratio_high:.2f} of limit (warning)",
            )
        )
    else:
        checks.append(
            _unavailable_check(
                f"{prefix}.power",
                "gpu",
                "GPU power draw or limit is unavailable",
                "Expose power.draw/power.limit through nvidia-smi or DCGM.",
                power or limit,
                SourceType.NVIDIA_SMI,
                f"nvidia-smi:{gpu.node_id}",
            )
        )

    clock = gpu.metric("gpu.sm_clock_mhz")
    max_clock = gpu.metric("gpu.max_sm_clock_mhz")
    if clock and max_clock and clock.numeric() is not None and max_clock.numeric():
        ratio = float(clock.numeric() or 0) / float(max_clock.numeric() or 1)
        status = CheckStatus.WARNING if ratio < thresholds.gpu_clock_ratio_low else CheckStatus.OK
        metric = derived_metric(
            ratio,
            clock.source,
            clock.observed_at,
            unit="ratio",
            sample_count=2,
            note=f"SM clock {clock.value} MHz / max {max_clock.value} MHz",
        )
        checks.append(
            _check_from_metric(
                f"{prefix}.clock",
                "gpu",
                status,
                f"SM clock is {ratio * 100:.1f}% of the reported maximum",
                "Correlate a low clock with temperature, power cap, and persistence mode before calling it throttling.",
                metric,
                fallback_type=SourceType.NVIDIA_SMI,
                fallback_source=f"nvidia-smi:{gpu.node_id}",
                threshold=f">= {thresholds.gpu_clock_ratio_low:.2f} of maximum (warning below)",
            )
        )
    else:
        checks.append(
            _unavailable_check(
                f"{prefix}.clock",
                "gpu",
                "GPU SM clock or maximum clock is unavailable",
                "Expose clocks.current.graphics and clocks.max.graphics or the DCGM clock metrics.",
                clock or max_clock,
                SourceType.NVIDIA_SMI,
                f"nvidia-smi:{gpu.node_id}",
            )
        )
    return checks


def _host_checks(spec: Spec, snapshot: Snapshot) -> list[CheckResult]:
    checks: list[CheckResult] = []
    if not snapshot.hosts:
        if spec.prometheus is not None:
            checks.append(
                CheckResult(
                    id="host.availability",
                    category="host",
                    status=CheckStatus.UNKNOWN,
                    message="host CPU/memory/storage telemetry is unavailable",
                    remediation="Verify Node Exporter scraping or install psutil for the local diagnostics host.",
                    source="prometheus:node-exporter",
                    source_type=SourceType.PROMETHEUS,
                    measured=False,
                    value_class=ValueClass.UNAVAILABLE,
                )
            )
        return checks
    thresholds = spec.thresholds
    for host in snapshot.hosts:
        prefix = f"host.{_slug(host.name)}"
        checks.append(
            _check_from_metric(
                f"{prefix}.availability",
                "host",
                CheckStatus.OK,
                f"host telemetry available from {host.name}",
                "No action required.",
                host.metric("host.cpu_utilization_ratio"),
                fallback_type=SourceType.HOST,
                fallback_source="host:local",
                threshold="at least one host metric",
            )
        )
        checks.extend(_host_cpu_memory(host, prefix, thresholds))
        checks.extend(_host_storage_network(host, prefix, thresholds))
    return checks


def _host_cpu_memory(host: HostState, prefix: str, thresholds) -> list[CheckResult]:
    checks: list[CheckResult] = []
    cpu = host.metric("host.cpu_utilization_ratio")
    cpu_value = cpu.numeric() if cpu else None
    if cpu_value is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.cpu",
                "host",
                "host CPU utilization is unavailable",
                "Expose node_cpu_seconds_total through Node Exporter or install psutil.",
                cpu,
                SourceType.PROMETHEUS,
                "prometheus:node-exporter",
            )
        )
    else:
        status = CheckStatus.WARNING if cpu_value > thresholds.cpu_utilization_high else CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.cpu",
                "host",
                status,
                f"host CPU utilization is {cpu_value * 100:.1f}%",
                "Identify CPU-heavy tokenization, logging, or sidecar processes; correlate with gateway latency.",
                cpu,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:node-exporter",
                threshold=f"<= {thresholds.cpu_utilization_high:.2f} (warning above)",
            )
        )

    memory = host.metric("host.memory_free_ratio")
    memory_value = memory.numeric() if memory else None
    if memory_value is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.memory",
                "host",
                "host available-memory ratio is unavailable",
                "Expose node_memory_MemAvailable_bytes and node_memory_MemTotal_bytes, or install psutil.",
                memory,
                SourceType.PROMETHEUS,
                "prometheus:node-exporter",
            )
        )
    else:
        warning_limit = min(1.0, thresholds.system_memory_free_ratio * 1.5)
        if memory_value < thresholds.system_memory_free_ratio:
            status = CheckStatus.ERROR
        elif memory_value < warning_limit:
            status = CheckStatus.WARNING
        else:
            status = CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.memory",
                "host",
                status,
                f"host memory free ratio is {memory_value:.3f}",
                "Free page cache/caches, check for leaked processes, or add memory before the OOM killer acts.",
                memory,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:node-exporter",
                threshold=f">= {thresholds.system_memory_free_ratio:.2f} free (warning below {warning_limit:.2f})",
            )
        )
    return checks


def _host_storage_network(host: HostState, prefix: str, thresholds) -> list[CheckResult]:
    checks: list[CheckResult] = []
    disk = host.metric("host.disk_free_ratio")
    disk_value = disk.numeric() if disk else None
    if disk_value is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.storage",
                "storage",
                "storage free ratio is unavailable",
                "Expose node_filesystem_avail_bytes/node_filesystem_size_bytes or provide a local psutil disk path.",
                disk,
                SourceType.PROMETHEUS,
                "prometheus:node-exporter",
            )
        )
    else:
        warning_limit = min(1.0, thresholds.disk_free_ratio * 1.5)
        if disk_value < thresholds.disk_free_ratio:
            status, text = CheckStatus.ERROR, "storage free ratio is below threshold"
        elif disk_value < warning_limit:
            status, text = CheckStatus.WARNING, "storage free ratio is low"
        else:
            status, text = CheckStatus.OK, "storage free ratio is acceptable"
        checks.append(
            _check_from_metric(
                f"{prefix}.storage",
                "storage",
                status,
                f"{text}: {disk_value:.3f} free",
                "Delete stale model caches/logs, expand the volume, or move artifacts; leave room for KV-cache and logs.",
                disk,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:node-exporter",
                threshold=f">= {thresholds.disk_free_ratio:.2f} free (warning below {warning_limit:.2f})",
            )
        )

    network_errors = host.metric("host.network_errors_per_second")
    errors_value = network_errors.numeric() if network_errors else None
    if errors_value is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.network_errors",
                "network",
                "network error rate is unavailable",
                "Expose node_network_receive_errs_total and node_network_transmit_errs_total; cumulative counters alone cannot form a rate.",
                network_errors,
                SourceType.PROMETHEUS,
                "prometheus:node-exporter",
            )
        )
    else:
        status = (
            CheckStatus.WARNING
            if errors_value > thresholds.network_errors_per_second
            else CheckStatus.OK
        )
        checks.append(
            _check_from_metric(
                f"{prefix}.network_errors",
                "network",
                status,
                f"network error rate is {errors_value:.3f}/s",
                "Check NIC, switch, cable, MTU, and driver counters; one sample cannot establish whether errors are transient.",
                network_errors,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:node-exporter",
                threshold=f"<= {thresholds.network_errors_per_second:.2f}/s (warning above)",
            )
        )

    receive = host.metric("host.network_receive_bytes_per_second")
    transmit = host.metric("host.network_transmit_bytes_per_second")
    if receive and transmit and receive.numeric() is not None and transmit.numeric() is not None:
        source = receive.source
        total = derived_metric(
            float(receive.numeric() or 0) + float(transmit.numeric() or 0),
            source,
            receive.observed_at,
            unit="bytes/s",
            sample_count=2,
        )
        checks.append(
            _check_from_metric(
                f"{prefix}.network_throughput",
                "network",
                CheckStatus.OK,
                f"network throughput is {float(total.numeric() or 0) / 1_000_000:.2f} MB/s combined",
                "No threshold is configured; compare with NIC capacity and request throughput during incidents.",
                total,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:node-exporter",
                threshold="no threshold configured",
            )
        )
    elif receive or transmit:
        checks.append(
            _check_from_metric(
                f"{prefix}.network_throughput",
                "network",
                CheckStatus.UNKNOWN,
                "network throughput is only partially observed",
                "Expose both receive and transmit byte-rate queries.",
                receive or transmit,
                fallback_type=SourceType.PROMETHEUS,
                fallback_source="prometheus:node-exporter",
                threshold="no threshold configured",
            )
        )
    else:
        checks.append(
            _unavailable_check(
                f"{prefix}.network_throughput",
                "network",
                "network throughput is unavailable",
                "Expose Node Exporter network byte counters or inspect the local interface counters.",
                receive,
                SourceType.PROMETHEUS,
                "prometheus:node-exporter",
            )
        )
    return checks


def _probe_check(
    runtime_name: str,
    probe_name: str,
    probe: ProbeResult | None,
    category: str,
    kind: str,
) -> CheckResult:
    check_id = f"{category}.{_slug(runtime_name)}.{probe_name}"
    source_type = SourceType.RUNTIME if category == "runtime" else SourceType.GATEWAY
    source = f"{category}:{runtime_name}"
    if probe is None:
        return CheckResult(
            id=check_id,
            category=category,
            status=CheckStatus.UNKNOWN,
            message=f"{kind} was not collected",
            remediation=f"Configure and verify the {kind} endpoint.",
            source=source,
            source_type=source_type,
            measured=False,
            value_class=ValueClass.UNAVAILABLE,
        )
    if probe.status == CheckStatus.OK:
        metric = measured_metric(
            probe.http_status or 0,
            _placeholder_source(source, source_type),
            probe.checked_at,
            note=f"{probe.url}; latency {probe.latency_ms:.1f} ms" if probe.latency_ms else probe.url,
        )
        return _check_from_metric(
            check_id,
            category,
            CheckStatus.OK,
            f"{kind} returned HTTP {probe.http_status}",
            "No action required.",
            metric,
            fallback_type=source_type,
            fallback_source=source,
            threshold="HTTP 2xx",
        )
    if probe.status == CheckStatus.UNKNOWN:
        return CheckResult(
            id=check_id,
            category=category,
            status=CheckStatus.UNKNOWN,
            message=f"{kind} is unreachable: {probe.error or 'no response'}",
            remediation=f"Check DNS, routing, TLS, firewall, and the process; inspect {probe.url}.",
            source=source,
            source_type=source_type,
            measured=False,
            value_class=ValueClass.UNAVAILABLE,
            value=probe.http_status,
            threshold="HTTP 2xx",
        )
    metric = measured_metric(
        probe.http_status or 0,
        _placeholder_source(source, source_type),
        probe.checked_at,
        note=probe.error or "",
    )
    return _check_from_metric(
        check_id,
        category,
        CheckStatus.ERROR,
        f"{kind} failed: {probe.error or f'HTTP {probe.http_status}'}",
        f"Read the {kind} response and service logs; make the process ready before routing traffic.",
        metric,
        fallback_type=source_type,
        fallback_source=source,
        threshold="HTTP 2xx",
    )


def _placeholder_source(name: str, source_type: SourceType) -> SourceRef:
    return SourceRef(type=source_type, name=name)


def _runtime_checks(spec: Spec, snapshot: Snapshot) -> list[CheckResult]:
    checks: list[CheckResult] = []
    thresholds = spec.thresholds
    for runtime in snapshot.runtimes:
        runtime_prefix = f"runtime.{_slug(runtime.name)}"
        checks.append(
            _probe_check(runtime.name, "health", runtime.probes.get("health"), "runtime", "health")
        )
        checks.append(
            _probe_check(runtime.name, "ready", runtime.probes.get("ready"), "runtime", "readiness")
        )
        checks.append(_runtime_models_check(runtime, runtime_prefix, spec))
        checks.extend(_runtime_capacity_checks(runtime, runtime_prefix, snapshot, thresholds))
    return checks


def _runtime_models_check(runtime: RuntimeState, prefix: str, spec: Spec) -> CheckResult:
    models_probe = runtime.probes.get("models")
    source = f"runtime:{runtime.name}"
    expected_model = next(
        (item.model_id for item in spec.inference if item.name == runtime.name), None
    )
    expected_revision = next(
        (item.model_revision for item in spec.inference if item.name == runtime.name), None
    )
    if models_probe is None:
        return CheckResult(
            id=f"{prefix}.models",
            category="runtime",
            status=CheckStatus.UNKNOWN,
            message="model listing was not collected",
            remediation="Configure models_path and expose /v1/models.",
            source=source,
            source_type=SourceType.RUNTIME,
            measured=False,
            value_class=ValueClass.UNAVAILABLE,
        )
    if models_probe.status == CheckStatus.UNKNOWN:
        return CheckResult(
            id=f"{prefix}.models",
            category="runtime",
            status=CheckStatus.UNKNOWN,
            message=f"model listing is unavailable: {models_probe.error or 'no response'}",
            remediation="Confirm the engine exposes /v1/models and that the models path is correct.",
            source=source,
            source_type=SourceType.RUNTIME,
            measured=False,
            value_class=ValueClass.UNAVAILABLE,
            threshold="at least one model returned",
        )
    if models_probe.status == CheckStatus.ERROR:
        return CheckResult(
            id=f"{prefix}.models",
            category="runtime",
            status=CheckStatus.ERROR,
            message=f"model listing failed: {models_probe.error or 'HTTP error'}",
            remediation="Inspect runtime logs for model-loading or authentication errors.",
            source=source,
            source_type=SourceType.RUNTIME,
            measured=True,
            value_class=ValueClass.MEASURED,
            value=models_probe.http_status,
            threshold="HTTP 2xx",
        )
    if not runtime.models:
        return CheckResult(
            id=f"{prefix}.models",
            category="runtime",
            status=CheckStatus.ERROR,
            message="models endpoint returned an empty model list",
            remediation="Inspect runtime logs, model path, GPU memory, and readiness; the model may not have loaded.",
            source=source,
            source_type=SourceType.RUNTIME,
            measured=True,
            value_class=ValueClass.MEASURED,
            value=0,
            threshold="at least one model returned",
        )
    if expected_model:
        matched = any(
            model == expected_model
            or model.startswith(expected_model + "@")
            or (expected_revision and model.endswith("@" + expected_revision))
            for model in runtime.models
        )
        if not matched:
            return CheckResult(
                id=f"{prefix}.models",
                category="runtime",
                status=CheckStatus.ERROR,
                message=(
                    f"configured model {expected_model}"
                    + (f"@{expected_revision}" if expected_revision else "")
                    + " is not listed by the runtime"
                ),
                remediation="Verify the configured model/revision and inspect runtime model-loading logs.",
                source=source,
                source_type=SourceType.RUNTIME,
                measured=True,
                value_class=ValueClass.MEASURED,
                value=len(runtime.models),
                threshold="configured model present",
            )
    return CheckResult(
        id=f"{prefix}.models",
        category="runtime",
        status=CheckStatus.OK,
        message=f"{len(runtime.models)} model(s) listed: {', '.join(runtime.models[:3])}",
        remediation="No action required; keep model revision metadata aligned with the catalogue.",
        source=source,
        source_type=SourceType.RUNTIME,
        measured=True,
        value_class=ValueClass.MEASURED,
        value=len(runtime.models),
        threshold="at least one model returned",
    )


def _runtime_capacity_checks(
    runtime: RuntimeState, prefix: str, snapshot: Snapshot, thresholds
) -> list[CheckResult]:
    checks: list[CheckResult] = []
    running = runtime.metric("runtime.requests_running")
    waiting = runtime.metric("runtime.requests_waiting")
    cache = runtime.metric("runtime.gpu_cache_usage_ratio")
    checks.append(
        _check_from_metric(
            f"{prefix}.active_requests",
            "runtime",
            CheckStatus.OK if running and running.available else CheckStatus.UNKNOWN,
            (
                f"{int(running.numeric() or 0)} active request(s)"
                if running and running.available
                else "active request count is unavailable"
            ),
            "No threshold is configured; correlate with queue depth and latency.",
            running,
            fallback_type=SourceType.RUNTIME,
            fallback_source=f"runtime:{runtime.name}",
            threshold="no threshold configured",
        )
    )
    queue = waiting.numeric() if waiting else None
    if queue is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.queue",
                "runtime",
                "request queue depth is unavailable",
                "Expose vllm:num_requests_waiting, sglang:num_queue_reqs, or nv_inference_pending_request_count.",
                waiting,
                SourceType.RUNTIME,
                f"runtime:{runtime.name}",
            )
        )
    else:
        if queue >= thresholds.queue_depth_high * 2:
            status = CheckStatus.ERROR
        elif queue >= thresholds.queue_depth_high:
            status = CheckStatus.WARNING
        else:
            status = CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.queue",
                "runtime",
                status,
                f"{int(queue)} request(s) waiting",
                "Check worker health, batch limits, KV-cache free space, and whether arrivals exceed measured throughput.",
                waiting,
                fallback_type=SourceType.RUNTIME,
                fallback_source=f"runtime:{runtime.name}",
                threshold=f"< {thresholds.queue_depth_high} queued (warning at threshold)",
            )
        )

    cache_value = cache.numeric() if cache else None
    if cache_value is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.cache",
                "runtime",
                "runtime KV/GPU cache utilization is unavailable",
                "Expose the engine's KV-cache usage gauge; absence is not zero.",
                cache,
                SourceType.RUNTIME,
                f"runtime:{runtime.name}",
            )
        )
    else:
        status = CheckStatus.WARNING if cache_value >= 0.95 else CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.cache",
                "runtime",
                status,
                f"KV/GPU cache utilization is {cache_value * 100:.1f}%",
                "Reduce max context/concurrency or add capacity before preemption/OOM.",
                cache,
                fallback_type=SourceType.RUNTIME,
                fallback_source=f"runtime:{runtime.name}",
                threshold="< 0.95 (built-in warning)",
            )
        )

    latency = runtime.metric("runtime.p95_latency_seconds")
    latency_source_name = "runtime"
    if (latency is None or not latency.available) and snapshot.prometheus:
        latency = _prom_metric(snapshot, f"runtime.{runtime.engine}.p95_latency_seconds")
        latency_source_name = "prometheus"
    checks.append(
        _latency_check(
            f"{prefix}.p95_latency",
            latency,
            latency_source_name,
            thresholds.p95_latency_seconds,
            "e2e request p95",
        )
    )
    for key, label, threshold in (
        ("runtime.ttft_p95_seconds", "TTFT p95", thresholds.ttft_p95_seconds),
        ("runtime.itl_p95_seconds", "ITL p95", thresholds.itl_p95_seconds),
    ):
        metric = runtime.metric(key)
        if metric is None or not metric.available:
            metric = (
                _prom_metric(snapshot, f"runtime.{runtime.engine}.{key.split('.', 1)[1]}")
                if snapshot.prometheus
                else metric
            )
        checks.append(
            _latency_check(
                f"{prefix}.{key.split('.', 1)[1]}", metric, "runtime", threshold, label
            )
        )

    failure = None
    failure_source = "runtime"
    if snapshot.prometheus:
        failure = _prom_metric(snapshot, f"runtime.{runtime.engine}.failure_rate")
        failure_source = "prometheus"
    if failure is None or not failure.available:
        failure = runtime.metric("runtime.failure_rate_lifetime")
        failure_source = "runtime (lifetime)"
    failure_value = failure.numeric() if failure else None
    if failure_value is None:
        checks.append(
            _unavailable_check(
                f"{prefix}.failure_rate",
                "runtime",
                "runtime failure rate is unavailable",
                "Expose failure/success counters or use a gateway failure-rate query; do not assume zero failures.",
                failure,
                SourceType.RUNTIME,
                f"runtime:{runtime.name}",
            )
        )
    else:
        if failure_value > thresholds.failure_rate_high:
            status = CheckStatus.ERROR
        elif failure_value > thresholds.failure_rate_high / 2:
            status = CheckStatus.WARNING
        else:
            status = CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.failure_rate",
                "runtime",
                status,
                f"runtime failure rate is {failure_value * 100:.2f}% ({failure_source})",
                "Inspect runtime/gateway error logs, model loading, request validation, and upstream capacity.",
                failure,
                fallback_type=SourceType.RUNTIME,
                fallback_source=f"runtime:{runtime.name}",
                threshold=f"<= {thresholds.failure_rate_high:.3f}",
            )
        )

    throughput = runtime.metric("runtime.output_tokens_per_second")
    throughput_source = "runtime"
    if (throughput is None or not throughput.available) and snapshot.prometheus:
        throughput = _prom_metric(snapshot, f"runtime.{runtime.engine}.output_tokens_per_second")
        throughput_source = "prometheus"
    if throughput and throughput.available:
        status = CheckStatus.OK
        message = f"aggregate output throughput is {float(throughput.numeric() or 0):.1f} tokens/s ({throughput_source})"
    else:
        status = CheckStatus.UNKNOWN
        message = "aggregate output throughput is unavailable"
    checks.append(
        _check_from_metric(
            f"{prefix}.throughput",
            "runtime",
            status,
            message,
            "Expose a throughput gauge/rate or Prometheus generation-token counter.",
            throughput,
            fallback_type=SourceType.RUNTIME,
            fallback_source=f"runtime:{runtime.name}",
            threshold="no threshold configured",
        )
    )

    uptime = runtime.metric("runtime.uptime_seconds")
    uptime_value = uptime.numeric() if uptime else None
    if uptime_value is not None:
        status = CheckStatus.WARNING if uptime_value < 120 else CheckStatus.OK
        checks.append(
            _check_from_metric(
                f"{prefix}.uptime",
                "runtime",
                status,
                f"runtime has been up for {uptime_value:.0f}s",
                "A recent start can be normal. If restarts repeat, inspect OOM kills, crash loops, and orchestrator events.",
                uptime,
                fallback_type=SourceType.RUNTIME,
                fallback_source=f"runtime:{runtime.name}",
                threshold=">= 120s (warning below; cannot prove a restart loop from one sample)",
            )
        )
    else:
        checks.append(
            _unavailable_check(
                f"{prefix}.uptime",
                "runtime",
                "runtime uptime is unavailable; restart history cannot be assessed",
                "Expose process_start_time_seconds or use orchestrator restart counters.",
                uptime,
                SourceType.RUNTIME,
                f"runtime:{runtime.name}",
            )
        )
    return checks


def _latency_check(
    check_id: str,
    metric: MetricValue | None,
    source_name: str,
    threshold_value: float,
    label: str,
    *,
    category: str = "runtime",
) -> CheckResult:
    source_type = SourceType.GATEWAY if category == "gateway" else SourceType.RUNTIME
    value = metric.numeric() if metric else None
    if value is None:
        return _unavailable_check(
            check_id,
            category,
            f"{label} is unavailable",
            "Expose the runtime histogram/summary or a Prometheus rate-window quantile; do not assume low latency.",
            metric,
            source_type,
            source_name,
        )
    if value > threshold_value:
        status = CheckStatus.ERROR
    elif value > threshold_value * 0.8:
        status = CheckStatus.WARNING
    else:
        status = CheckStatus.OK
    note = f" ({metric.note})" if metric and metric.note else ""
    return _check_from_metric(
        check_id,
        category,
        status,
        f"{label} is {value:.3f}s{note}",
        "Check queue depth, KV-cache pressure, batch size, prefill/decode balance, and upstream GPU clocks.",
        metric,
        fallback_type=source_type,
        fallback_source=source_name,
        threshold=f"<= {threshold_value:.3f}s (warning above 80%)",
    )


def _prom_metric(snapshot: Snapshot, key: str) -> MetricValue | None:
    if snapshot.prometheus is None:
        return None
    query = snapshot.prometheus.query(key)
    if query is None:
        return None
    return metric_from_prom(
        query,
        snapshot.generated_at,
        snapshot.prometheus.url,
        source_name="prometheus",
    )


def _gateway_checks(spec: Spec, snapshot: Snapshot) -> list[CheckResult]:
    checks: list[CheckResult] = []
    thresholds = spec.thresholds
    for gateway in snapshot.gateways:
        prefix = f"gateway.{_slug(gateway.name)}"
        checks.append(
            _probe_check(gateway.name, "health", gateway.probes.get("health"), "gateway", "health")
        )
        checks.append(
            _probe_check(gateway.name, "ready", gateway.probes.get("ready"), "gateway", "readiness")
        )

        upstream_ratio = gateway.metric("gateway.upstreams_healthy_ratio")
        if upstream_ratio and upstream_ratio.numeric() is not None:
            ratio = float(upstream_ratio.numeric() or 0)
            status = CheckStatus.ERROR if ratio < 1 else CheckStatus.OK
            checks.append(
                _check_from_metric(
                    f"{prefix}.upstreams",
                    "gateway",
                    status,
                    f"{gateway.metric('gateway.upstreams_up').value if gateway.metric('gateway.upstreams_up') else '?'}"
                    f"/{gateway.metric('gateway.upstreams_total').value if gateway.metric('gateway.upstreams_total') else '?'}"
                    " upstream(s) report healthy",
                    "Inspect upstream runtime health/readiness and gateway retry/fallback configuration.",
                    upstream_ratio,
                    fallback_type=SourceType.GATEWAY,
                    fallback_source=f"gateway:{gateway.name}",
                    threshold="all sampled upstreams up",
                )
            )
        else:
            checks.append(
                _unavailable_check(
                    f"{prefix}.upstreams",
                    "gateway",
                    "upstream health is unavailable",
                    "Expose pai_gateway_upstream_up per upstream.",
                    upstream_ratio,
                    SourceType.GATEWAY,
                    f"gateway:{gateway.name}",
                )
            )

        failure = _prom_metric(snapshot, "gateway.failure_rate")
        failure_source = "prometheus"
        if failure is None or not failure.available:
            failure = gateway.metric("gateway.failure_rate_lifetime")
            failure_source = "gateway (lifetime)"
        failure_value = failure.numeric() if failure else None
        if failure_value is None:
            checks.append(
                _unavailable_check(
                    f"{prefix}.failure_rate",
                    "gateway",
                    "gateway failure rate is unavailable",
                    "Expose pai_gateway_requests_total with explicit status labels and a Prometheus rate window.",
                    failure,
                    SourceType.GATEWAY,
                    f"gateway:{gateway.name}",
                )
            )
        else:
            if failure_value > thresholds.failure_rate_high:
                status = CheckStatus.ERROR
            elif failure_value > thresholds.failure_rate_high / 2:
                status = CheckStatus.WARNING
            else:
                status = CheckStatus.OK
            checks.append(
                _check_from_metric(
                    f"{prefix}.failure_rate",
                    "gateway",
                    status,
                    f"gateway failure rate is {failure_value * 100:.2f}% ({failure_source})",
                    "Inspect gateway status codes, upstream errors/timeouts, authentication failures, and rate-limit policy.",
                    failure,
                    fallback_type=SourceType.GATEWAY,
                    fallback_source=f"gateway:{gateway.name}",
                    threshold=f"<= {thresholds.failure_rate_high:.3f}",
                )
            )

        latency = _prom_metric(snapshot, "gateway.p95_latency_seconds")
        latency_source = "prometheus"
        if latency is None or not latency.available:
            latency = gateway.metric("gateway.p95_latency_seconds_lifetime")
            latency_source = "gateway (lifetime)"
        checks.append(
            _latency_check(
                f"{prefix}.p95_latency",
                latency,
                latency_source,
                thresholds.p95_latency_seconds,
                "gateway p95 latency",
                category="gateway",
            )
        )
        in_flight = gateway.metric("gateway.in_flight_requests")
        checks.append(
            _check_from_metric(
                f"{prefix}.in_flight",
                "gateway",
                CheckStatus.OK if in_flight and in_flight.available else CheckStatus.UNKNOWN,
                (
                    f"{in_flight.numeric():.0f} request(s) in flight"
                    if in_flight and in_flight.available
                    else "gateway in-flight request count is unavailable"
                ),
                "No threshold is configured; correlate with upstream queue depth and latency.",
                in_flight,
                fallback_type=SourceType.GATEWAY,
                fallback_source=f"gateway:{gateway.name}",
                threshold="no threshold configured",
            )
        )
        request_rate = _prom_metric(snapshot, "gateway.requests_per_second")
        checks.append(
            _check_from_metric(
                f"{prefix}.request_rate",
                "gateway",
                CheckStatus.OK
                if request_rate and request_rate.available
                else CheckStatus.UNKNOWN,
                (
                    f"gateway request rate is {float(request_rate.numeric() or 0):.2f}/s"
                    if request_rate and request_rate.available
                    else "gateway request rate is unavailable"
                ),
                "Expose pai_gateway_requests_total and a Prometheus rate window.",
                request_rate,
                fallback_type=SourceType.GATEWAY,
                fallback_source=f"gateway:{gateway.name}",
                threshold="no threshold configured",
            )
        )
    return checks


def _prometheus_checks(spec: Spec, snapshot: Snapshot) -> list[CheckResult]:
    checks: list[CheckResult] = []
    if spec.prometheus is None:
        return checks
    source = _source_by_type(snapshot, SourceType.PROMETHEUS)
    if source is None:
        checks.append(
            CheckResult(
                id="prometheus.api",
                category="prometheus",
                status=CheckStatus.UNKNOWN,
                message="Prometheus source status is unavailable",
                remediation="Verify the configured Prometheus URL and timeout.",
                source="prometheus",
                source_type=SourceType.PROMETHEUS,
                measured=False,
                value_class=ValueClass.UNAVAILABLE,
            )
        )
        return checks
    api_status = (
        CheckStatus.OK
        if source.status == CheckStatus.OK
        else CheckStatus.UNKNOWN
        if source.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}
        else CheckStatus.WARNING
    )
    checks.append(
        CheckResult(
            id="prometheus.api",
            category="prometheus",
            status=api_status,
            message=f"Prometheus: {source.message}",
            remediation="Check the Prometheus service, URL, timeout, network policy, and query load.",
            source=source.name,
            source_type=SourceType.PROMETHEUS,
            measured=False,
            value_class=ValueClass.UNAVAILABLE
            if source.status in {CheckStatus.ERROR, CheckStatus.UNKNOWN}
            else ValueClass.MEASURED,
            value=source.message,
            threshold="API reachable and queries succeed",
        )
    )
    if snapshot.gpus and any(
        gpu.metric("gpu.utilization_ratio") for gpu in snapshot.gpus
    ):
        checks.append(
            CheckResult(
                id="prometheus.dcgm",
                category="prometheus",
                status=CheckStatus.OK,
                message="DCGM GPU series are present",
                remediation="No action required.",
                source="prometheus:dcgm",
                source_type=SourceType.PROMETHEUS,
                measured=True,
                value_class=ValueClass.MEASURED,
                value=len(snapshot.gpus),
                threshold="at least one DCGM GPU series",
            )
        )
    elif source.status in {CheckStatus.OK, CheckStatus.WARNING}:
        checks.append(
            CheckResult(
                id="prometheus.dcgm",
                category="prometheus",
                status=CheckStatus.UNKNOWN,
                message="DCGM GPU series are absent from Prometheus",
                remediation="Verify dcgm-exporter scrape target, job label, and configured dcgm_job values.",
                source="prometheus:dcgm",
                source_type=SourceType.PROMETHEUS,
                measured=False,
                value_class=ValueClass.UNAVAILABLE,
                threshold="at least one DCGM GPU series",
            )
        )
    host_metrics_present = bool(
        snapshot.prometheus
        and snapshot.prometheus.has("host.cpu_utilization_percent")
    ) or any(host.name.startswith("prometheus") for host in snapshot.hosts)
    if host_metrics_present:
        checks.append(
            CheckResult(
                id="prometheus.node_exporter",
                category="prometheus",
                status=CheckStatus.OK,
                message="Node Exporter host series are present",
                remediation="No action required.",
                source="prometheus:node-exporter",
                source_type=SourceType.PROMETHEUS,
                measured=True,
                value_class=ValueClass.MEASURED,
                value=1,
                threshold="at least one node_ metric",
            )
        )
    elif source.status in {CheckStatus.OK, CheckStatus.WARNING}:
        checks.append(
            CheckResult(
                id="prometheus.node_exporter",
                category="prometheus",
                status=CheckStatus.UNKNOWN,
                message="Node Exporter host series are absent from Prometheus",
                remediation="Verify node-exporter scrape targets and job labels.",
                source="prometheus:node-exporter",
                source_type=SourceType.PROMETHEUS,
                measured=False,
                value_class=ValueClass.UNAVAILABLE,
                threshold="at least one node_ metric",
            )
        )
    for engine in sorted({item.engine for item in spec.inference}):
        available = bool(
            snapshot.prometheus
            and any(
                snapshot.prometheus.has(key)
                for key in (
                    f"runtime.{engine}.p95_latency_seconds",
                    f"runtime.{engine}.output_tokens_per_second",
                    f"runtime.{engine}.requests_per_second",
                    f"runtime.{engine}.requests_waiting",
                )
            )
        )
        checks.append(
            CheckResult(
                id=f"prometheus.runtime_metrics.{engine}",
                category="prometheus",
                status=CheckStatus.OK if available else CheckStatus.UNKNOWN,
                message=(
                    f"recent {engine} Prometheus series are present"
                    if available
                    else f"recent {engine} Prometheus series are absent; direct runtime metrics may still be available"
                ),
                remediation="Verify the runtime /metrics scrape target and Prometheus recording/query names.",
                source="prometheus",
                source_type=SourceType.PROMETHEUS,
                measured=available,
                value_class=ValueClass.DERIVED if available else ValueClass.UNAVAILABLE,
                value=1 if available else None,
                threshold="at least one documented recent runtime series",
            )
        )
    return checks