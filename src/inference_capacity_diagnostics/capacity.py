"""Capacity evidence and conservative benchmark-based estimation.

The estimator performs one operation only: subtract current measured throughput
from a validated, saturated benchmark measured at compatible conditions. It does
not invent a maximum, extrapolate a curve, or claim replica counts.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

from .benchmark import BenchmarkError, load_benchmark
from .collectors.prometheus import PrometheusClient, PrometheusError, RangeResult, metric_from_prom
from .config import LoadedConfig, Spec
from .models import (
    BenchmarkDocument,
    BenchmarkSpec,
    CapacityEstimate,
    CapacityReport,
    CapacityValue,
    CompatibilityCheck,
    ConfidenceStatement,
    MetricValue,
    RuntimeState,
    Snapshot,
    SourceType,
    TrendValue,
    ValueClass,
    derived_metric,
)
from .queries import HistoryDefinition, history_definitions

CAPACITY_WINDOW_LABEL = "1h"
CAPACITY_WINDOW_SECONDS = 3600
CAPACITY_STEP_SECONDS = 60


def build_capacity_report(
    loaded: LoadedConfig,
    snapshot: Snapshot,
    benchmark_path: str | Path | None,
    *,
    range_results: dict[str, RangeResult] | None = None,
) -> CapacityReport:
    spec = loaded.config.spec
    current, observed_rates, gpu_values = _current_capacity(snapshot, spec)
    index = {value.key: value for value in current}
    definitions = _capacity_range_definitions(spec)
    ranges, range_error = _fetch_ranges(
        spec, snapshot, definitions, range_results=range_results
    )
    historical = _historical_values(spec, ranges, range_error, snapshot)
    latency_trend = _select_trend(
        definitions,
        ranges,
        range_error,
        predicate=lambda definition: "p95_latency_seconds" in definition.key,
        key="latency",
        label="Recent p95 latency trend",
        unit="s",
    )
    failure_trend = _select_trend(
        definitions,
        ranges,
        range_error,
        predicate=lambda definition: definition.key.endswith("failure_rate"),
        key="failure_rate",
        label="Recent failure-rate trend",
        unit="ratio",
    )
    estimation = _estimate(
        loaded,
        snapshot,
        benchmark_path,
        index,
        definitions,
    )
    limitations = [
        "Current values without a source sample are unavailable, not zero.",
        "Historical throughput is the mean of a Prometheus range query over the reported window, not a capacity claim.",
        "The estimator requires a validated, saturated benchmark with matching engine, model/revision, runtime version, GPU model, and GPU count.",
        "Extrapolation beyond validated benchmark conditions is not guaranteed.",
    ]
    return CapacityReport(
        generated_at=snapshot.generated_at,
        window=CAPACITY_WINDOW_LABEL,
        current=current,
        gpu=gpu_values,
        historical_throughput=historical,
        latency_trend=latency_trend,
        failure_trend=failure_trend,
        observed_rates=observed_rates,
        estimation=estimation,
        limitations=limitations,
    )


def _capacity_value_from_metric(
    key: str,
    label: str,
    metric: MetricValue | None,
    *,
    window: str | None = None,
    note: str | None = None,
) -> CapacityValue:
    if metric is None:
        return CapacityValue(
            key=key,
            label=label,
            value_class=ValueClass.UNAVAILABLE,
            source="unavailable",
            source_type=SourceType.DERIVED,
            window=window,
            note=note or "no source metric",
        )
    return CapacityValue(
        key=key,
        label=label,
        value=metric.value,
        unit=metric.unit,
        value_class=metric.value_class,
        source=metric.source.label,
        source_type=metric.source.type,
        query=metric.source.query,
        sample_count=metric.sample_count,
        window=window,
        note=note or metric.note,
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


def _unavailable_capacity(
    key: str,
    label: str,
    note: str,
    *,
    unit: str = "",
    source: str = "unavailable",
    source_type: SourceType = SourceType.DERIVED,
    window: str | None = None,
) -> CapacityValue:
    return CapacityValue(
        key=key,
        label=label,
        unit=unit,
        value_class=ValueClass.UNAVAILABLE,
        source=source,
        source_type=source_type,
        window=window,
        note=note,
    )


def _current_capacity(
    snapshot: Snapshot, spec: Spec
) -> tuple[list[CapacityValue], list[CapacityValue], list[CapacityValue]]:
    current: list[CapacityValue] = []
    observed_rates: list[CapacityValue] = []
    gpu_values: list[CapacityValue] = []

    for runtime in snapshot.runtimes:
        for metric_key, key, label in (
            ("runtime.requests_running", "active_requests", "Active requests"),
            ("runtime.requests_waiting", "queue_depth", "Queue depth"),
            ("runtime.gpu_cache_usage_ratio", "cache_usage", "KV/GPU cache usage"),
            ("runtime.p95_latency_seconds", "p95_latency", "p95 latency"),
            (
                "runtime.failure_rate_lifetime",
                "failure_rate_lifetime",
                "Lifetime failure rate",
            ),
        ):
            current.append(
                _capacity_value_from_metric(
                    f"current.{runtime.name}.{key}",
                    f"{label} — {runtime.name}",
                    runtime.metric(metric_key),
                )
            )

    _append_totals(current, snapshot)
    _append_engine_rates(current, observed_rates, snapshot, spec)
    _append_gateway_rates(current, observed_rates, snapshot)
    _append_gpu_capacity(gpu_values, current, snapshot)
    return current, observed_rates, gpu_values


def _append_totals(current: list[CapacityValue], snapshot: Snapshot) -> None:
    if not snapshot.runtimes:
        current.append(
            _unavailable_capacity(
                "current.active_requests_total",
                "Total active requests",
                "No inference runtimes configured",
                unit="requests",
            )
        )
        current.append(
            _unavailable_capacity(
                "current.queue_depth_total",
                "Total queue depth",
                "No inference runtimes configured",
                unit="requests",
            )
        )
        return
    active = [runtime.metric("runtime.requests_running") for runtime in snapshot.runtimes]
    queued = [runtime.metric("runtime.requests_waiting") for runtime in snapshot.runtimes]
    if all(metric and metric.numeric() is not None for metric in active):
        source = active[0].source  # type: ignore[union-attr]
        total = sum(float(metric.numeric() or 0) for metric in active if metric)
        metric = derived_metric(
            total,
            source,
            snapshot.generated_at,
            unit="requests",
            sample_count=len(active),
            note="complete sum across all configured runtime metrics",
        )
        current.append(
            _capacity_value_from_metric(
                "current.active_requests_total", "Total active requests", metric
            )
        )
    else:
        current.append(
            _unavailable_capacity(
                "current.active_requests_total",
                "Total active requests",
                "At least one configured runtime did not report requests_running; partial sums are not used.",
                unit="requests",
            )
        )
    if all(metric and metric.numeric() is not None for metric in queued):
        source = queued[0].source  # type: ignore[union-attr]
        total = sum(float(metric.numeric() or 0) for metric in queued if metric)
        metric = derived_metric(
            total,
            source,
            snapshot.generated_at,
            unit="requests",
            sample_count=len(queued),
            note="complete sum across all configured runtime metrics",
        )
        current.append(
            _capacity_value_from_metric(
                "current.queue_depth_total", "Total queue depth", metric
            )
        )
    else:
        current.append(
            _unavailable_capacity(
                "current.queue_depth_total",
                "Total queue depth",
                "At least one runtime did not expose a queue gauge; no partial total is claimed.",
                unit="requests",
            )
        )


def _engine_runtimes(snapshot: Snapshot, engine: str) -> list[RuntimeState]:
    return [runtime for runtime in snapshot.runtimes if runtime.engine == engine]


def _append_engine_rates(
    current: list[CapacityValue],
    observed_rates: list[CapacityValue],
    snapshot: Snapshot,
    spec: Spec,
) -> None:
    engines = sorted({inference.engine for inference in spec.inference})
    token_values: list[CapacityValue] = []
    for engine in engines:
        throughput_metric = _prom_metric(
            snapshot, f"runtime.{engine}.output_tokens_per_second"
        )
        if (throughput_metric is None or not throughput_metric.available) and engine == "sglang":
            direct = [
                runtime.metric("runtime.output_tokens_per_second")
                for runtime in _engine_runtimes(snapshot, engine)
            ]
            if direct and all(metric and metric.available for metric in direct):
                source = direct[0].source  # type: ignore[union-attr]
                value = sum(float(metric.numeric() or 0) for metric in direct if metric)
                throughput_metric = measured_or_derived_sum(
                    value, source, snapshot.generated_at, len(direct)
                )
        value = _capacity_value_from_metric(
            f"current.output_tokens_per_second.{engine}",
            f"Current output throughput — {engine}",
            throughput_metric,
            note="recent Prometheus rate or engine throughput gauge"
            if throughput_metric
            else "no recent throughput evidence; counters alone are not a rate",
        )
        current.append(value)
        if value.value_class != ValueClass.UNAVAILABLE:
            token_values.append(value)
            observed_rates.append(value)

        request_metric = _prom_metric(snapshot, f"runtime.{engine}.requests_per_second")
        if request_metric is None or not request_metric.available:
            if engine == "triton":
                request_metric = _prom_metric(
                    snapshot, "runtime.triton.requests_per_second"
                )
        request_value = _capacity_value_from_metric(
            f"current.requests_per_second.{engine}",
            f"Current request rate — {engine}",
            request_metric,
            note="recent Prometheus rate; direct counters require a time window",
        )
        current.append(request_value)
        if request_value.value_class != ValueClass.UNAVAILABLE:
            observed_rates.append(request_value)

        latency_metric = _prom_metric(snapshot, f"runtime.{engine}.p95_latency_seconds")
        if latency_metric is None or not latency_metric.available:
            direct = _engine_runtimes(snapshot, engine)
            if len(direct) == 1:
                latency_metric = direct[0].metric("runtime.p95_latency_seconds")
        current.append(
            _capacity_value_from_metric(
                f"current.p95_latency_seconds.{engine}",
                f"Current p95 latency — {engine}",
                latency_metric,
                note="recent rate-window quantile preferred; runtime lifetime quantile may be used",
            )
        )

        failure_metric = _prom_metric(snapshot, f"runtime.{engine}.failure_rate")
        if failure_metric is None or not failure_metric.available:
            direct = _engine_runtimes(snapshot, engine)
            if len(direct) == 1:
                failure_metric = direct[0].metric("runtime.failure_rate_lifetime")
        current.append(
            _capacity_value_from_metric(
                f"current.failure_rate.{engine}",
                f"Current failure rate — {engine}",
                failure_metric,
                note="recent rate where available; lifetime ratio labelled in the source metric",
            )
        )

    if engines and len(token_values) == len(engines):
        first = token_values[0]
        source = _source_from_capacity(first)
        total = sum(float(value.value or 0) for value in token_values)
        metric = derived_metric(
            total,
            source,
            snapshot.generated_at,
            unit="tokens/s",
            sample_count=len(token_values),
            note="complete sum across configured engines with observed token throughput",
        )
        current.append(
            _capacity_value_from_metric(
                "current.output_tokens_per_second_total",
                "Aggregate output throughput",
                metric,
            )
        )
    else:
        current.append(
            _unavailable_capacity(
                "current.output_tokens_per_second_total",
                "Aggregate output throughput",
                (
                    "Not every configured engine exposes a recent output-token rate; no partial "
                    "aggregate is claimed."
                    if engines
                    else "No inference runtimes are configured."
                ),
                unit="tokens/s",
            )
        )


def measured_or_derived_sum(value: float, source, observed_at: str, count: int):
    if count == 1:
        return MetricValue(
            value=value,
            value_class=ValueClass.MEASURED,
            source=source,
            unit="tokens/s",
            observed_at=observed_at,
            sample_count=1,
            note="single engine throughput gauge",
        )
    return derived_metric(
        value,
        source,
        observed_at,
        unit="tokens/s",
        sample_count=count,
        note="sum of engine throughput gauges",
    )


def _source_from_capacity(value: CapacityValue):
    from .models import SourceRef

    return SourceRef(type=value.source_type, name=value.source, query=value.query)


def _append_gateway_rates(
    current: list[CapacityValue], observed_rates: list[CapacityValue], snapshot: Snapshot
) -> None:
    for gateway in snapshot.gateways:
        failure = _prom_metric(snapshot, "gateway.failure_rate")
        if failure is None or not failure.available:
            failure = gateway.metric("gateway.failure_rate_lifetime")
        current.append(
            _capacity_value_from_metric(
                f"current.gateway.{gateway.name}.failure_rate",
                f"Current gateway failure rate — {gateway.name}",
                failure,
            )
        )
        latency = _prom_metric(snapshot, "gateway.p95_latency_seconds")
        if latency is None or not latency.available:
            latency = gateway.metric("gateway.p95_latency_seconds_lifetime")
        current.append(
            _capacity_value_from_metric(
                f"current.gateway.{gateway.name}.p95_latency",
                f"Current gateway p95 latency — {gateway.name}",
                latency,
            )
        )
        request_rate = _prom_metric(snapshot, "gateway.requests_per_second")
        value = _capacity_value_from_metric(
            f"current.gateway.{gateway.name}.requests_per_second",
            f"Current gateway request rate — {gateway.name}",
            request_rate,
            note="recent Prometheus rate",
        )
        current.append(value)
        if value.value_class != ValueClass.UNAVAILABLE:
            observed_rates.append(value)


def _append_gpu_capacity(
    gpu_values: list[CapacityValue], current: list[CapacityValue], snapshot: Snapshot
) -> None:
    for gpu in snapshot.gpus:
        for metric_key, key, label in (
            ("gpu.utilization_ratio", "utilization", "GPU utilization"),
            ("gpu.memory_used_mib", "memory_used", "GPU memory used"),
            ("gpu.memory_free_ratio", "memory_free", "GPU memory free ratio"),
            ("gpu.temperature_c", "temperature", "GPU temperature"),
        ):
            value = _capacity_value_from_metric(
                f"gpu.{gpu.entity}.{key}",
                f"{label} — {gpu.entity}",
                gpu.metric(metric_key),
            )
            gpu_values.append(value)
            current.append(value)

    utilizations = [
        gpu.metric("gpu.utilization_ratio")
        for gpu in snapshot.gpus
        if gpu.metric("gpu.utilization_ratio")
        and gpu.metric("gpu.utilization_ratio").numeric() is not None
    ]
    if snapshot.gpus and len(utilizations) == len(snapshot.gpus):
        source = utilizations[0].source  # type: ignore[union-attr]
        mean = statistics.fmean(float(metric.numeric() or 0) for metric in utilizations)
        value = _capacity_value_from_metric(
            "gpu.utilization_mean",
            "Mean GPU utilization",
            derived_metric(
                mean,
                source,
                snapshot.generated_at,
                unit="ratio",
                sample_count=len(utilizations),
            ),
        )
        gpu_values.append(value)
        current.append(value)
    else:
        gpu_values.append(
            _unavailable_capacity(
                "gpu.utilization_mean",
                "Mean GPU utilization",
                "Not every observed GPU has a utilization reading; no partial mean is claimed.",
                unit="ratio",
            )
        )


def _capacity_definition(
    definition: HistoryDefinition,
) -> bool:
    key = definition.key
    if key.endswith("output_tokens_per_second"):
        return True
    if key == "runtime.triton.requests_per_second":
        return True
    if "p95_latency_seconds" in key:
        return True
    if key.endswith("failure_rate"):
        return True
    return False


def _capacity_range_definitions(spec: Spec) -> list[HistoryDefinition]:
    return [definition for definition in history_definitions(spec) if _capacity_definition(definition)]


def _fetch_ranges(
    spec: Spec,
    snapshot: Snapshot,
    definitions: list[HistoryDefinition],
    *,
    range_results: dict[str, RangeResult] | None,
) -> tuple[dict[str, RangeResult], str | None]:
    if range_results is not None:
        missing_error = None
        for definition in definitions:
            if definition.key not in range_results:
                missing_error = "range result not supplied"
        return dict(range_results), missing_error
    if snapshot.prometheus is None or spec.prometheus is None:
        return {}, "no Prometheus endpoint configured"
    end = time.time()
    start = end - CAPACITY_WINDOW_SECONDS
    results: dict[str, RangeResult] = {}
    last_error: str | None = None
    stop = False
    with PrometheusClient(str(spec.prometheus.url), spec.prometheus.timeout_seconds) as client:
        for definition in definitions:
            if stop:
                continue
            try:
                results[definition.key] = client.query_range(
                    definition.promql, start, end, CAPACITY_STEP_SECONDS
                )
            except PrometheusError as exc:
                last_error = str(exc)
                if exc.kind in {"connection", "timeout"}:
                    stop = True
    return results, last_error


def _trend(
    values: list[float],
    *,
    key: str,
    label: str,
    unit: str,
    source: str,
    source_type: SourceType,
    query: str | None,
    note: str | None = None,
) -> TrendValue:
    if len(values) < 3:
        return TrendValue(
            key=key,
            label=label,
            sample_count=len(values),
            value_class=ValueClass.UNAVAILABLE,
            source=source,
            source_type=source_type,
            query=query,
            window=CAPACITY_WINDOW_LABEL,
            note=note or "fewer than three range samples; trend is insufficient",
        )
    first, last = values[0], values[-1]
    mean = statistics.fmean(values)
    change = last - first
    threshold = max(abs(mean) * 0.05, 1e-9)
    direction = "flat" if abs(change) <= threshold else "rising" if change > 0 else "falling"
    return TrendValue(
        key=key,
        label=label,
        sample_count=len(values),
        minimum=min(values),
        maximum=max(values),
        mean=mean,
        first=first,
        last=last,
        direction=direction,
        value_class=ValueClass.DERIVED,
        source=source,
        source_type=source_type,
        query=query,
        window=CAPACITY_WINDOW_LABEL,
        note=note,
    )


def _historical_values(
    spec: Spec,
    ranges: dict[str, RangeResult],
    range_error: str | None,
    snapshot: Snapshot,
) -> list[CapacityValue]:
    definitions = [
        definition
        for definition in _capacity_range_definitions(spec)
        if definition.key.endswith("output_tokens_per_second")
        or definition.key == "runtime.triton.requests_per_second"
    ]
    if not definitions:
        return [
            _unavailable_capacity(
                "historical.output_tokens_per_second",
                "Historical output throughput",
                "No runtime throughput definitions are configured.",
                unit="tokens/s",
                window=CAPACITY_WINDOW_LABEL,
            )
        ]
    values: list[CapacityValue] = []
    for definition in definitions:
        result = ranges.get(definition.key)
        samples = _values_from_range(result)
        if samples:
            mean = statistics.fmean(samples)
            values.append(
                CapacityValue(
                    key=f"historical.{definition.key}",
                    label=definition.label,
                    value=mean,
                    unit=definition.unit,
                    value_class=ValueClass.DERIVED,
                    source="prometheus",
                    source_type=SourceType.PROMETHEUS,
                    query=definition.promql,
                    sample_count=len(samples),
                    window=CAPACITY_WINDOW_LABEL,
                    note=(
                        f"range mean over {CAPACITY_WINDOW_LABEL}; min={min(samples):.3f}, "
                        f"max={max(samples):.3f}; step={CAPACITY_STEP_SECONDS}s"
                    ),
                )
            )
        else:
            values.append(
                _unavailable_capacity(
                    f"historical.{definition.key}",
                    definition.label,
                    range_error or "Prometheus range query returned no samples",
                    unit=definition.unit,
                    source="prometheus",
                    source_type=SourceType.PROMETHEUS,
                    window=CAPACITY_WINDOW_LABEL,
                )
            )
    return values


def _values_from_range(result: RangeResult | None) -> list[float]:
    if result is None:
        return []
    values: list[float] = []
    for series in result.series:
        values.extend(sample.value for sample in series.samples)
    return values


def _select_trend(
    definitions: list[HistoryDefinition],
    ranges: dict[str, RangeResult],
    range_error: str | None,
    *,
    predicate,
    key: str,
    label: str,
    unit: str,
) -> TrendValue:
    candidates = [definition for definition in definitions if predicate(definition)]
    if not candidates:
        return _trend(
            [],
            key=key,
            label=label,
            unit=unit,
            source="unavailable",
            source_type=SourceType.PROMETHEUS,
            query=None,
            note="no applicable Prometheus range query is configured",
        )
    selected = next(
        (definition for definition in candidates if _values_from_range(ranges.get(definition.key))),
        candidates[0],
    )
    values = _values_from_range(ranges.get(selected.key))
    return _trend(
        values,
        key=f"trend.{key}",
        label=label,
        unit=unit,
        source="prometheus",
        source_type=SourceType.PROMETHEUS,
        query=selected.promql,
        note=range_error if not values and range_error else None,
    )


def _estimate(
    loaded: LoadedConfig,
    snapshot: Snapshot,
    benchmark_path: str | Path | None,
    current_index: dict[str, CapacityValue],
    definitions: list[HistoryDefinition],
) -> CapacityEstimate:
    no_benchmark = CapacityEstimate(
        status="unavailable",
        reason=(
            "No benchmark file supplied. capacity_estimation is unavailable because additional "
            "capacity cannot be claimed without measured benchmark evidence."
        ),
        method=None,
        limitations=[
            "No capacity number is produced by default.",
            "Supply a validated, saturated benchmark with identical model, runtime version, GPU model, and GPU count.",
        ],
        statement="capacity_estimation: unavailable — no benchmark evidence was supplied.",
    )
    if benchmark_path is None:
        return no_benchmark
    try:
        benchmark = load_benchmark(benchmark_path)
    except BenchmarkError as exc:
        return CapacityEstimate(
            status="refused",
            reason=f"Benchmark evidence could not be used: {exc.message}",
            limitations=["Invalid or unreadable benchmark evidence is never converted into an estimate."],
            statement="capacity_estimation: refused — benchmark evidence is invalid.",
        )

    benchmark_spec = benchmark.spec
    compatibility: list[CompatibilityCheck] = []
    refused_reasons: list[str] = []

    def check(
        check_id: str,
        status: str,
        message: str,
        evidence: str | None = None,
    ) -> None:
        compatibility.append(
            CompatibilityCheck(id=check_id, status=status, message=message, evidence=evidence)
        )
        if status == "refused":
            refused_reasons.append(message)

    validation = benchmark_spec.validation
    check(
        "validation",
        "ok" if validation.status == "validated" else "refused",
        (
            f"benchmark validation is {validation.status}"
            if validation.status == "validated"
            else "benchmark conditions were not validated"
        ),
        f"{validation.method}; validated_at={validation.validated_at or 'not supplied'}",
    )
    if validation.status != "validated":
        return _refused_estimate(
            benchmark,
            benchmark_path,
            compatibility,
            refused_reasons,
            loaded,
        )
    check(
        "saturation",
        "ok" if benchmark_spec.measurements.saturated else "refused",
        (
            "benchmark declares a saturated, steady-state measurement"
            if benchmark_spec.measurements.saturated
            else "benchmark is not saturated; it does not establish a capacity ceiling"
        ),
        f"{benchmark_spec.measurements.repetitions} repetition(s), "
        f"{benchmark_spec.measurements.duration_seconds:.0f}s",
    )
    if not benchmark_spec.measurements.saturated:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    candidates = [
        runtime
        for runtime in snapshot.runtimes
        if runtime.engine == benchmark_spec.runtime.engine
    ]
    check(
        "runtime_engine",
        "ok" if candidates else "refused",
        (
            f"configured {benchmark_spec.runtime.engine} runtime(s) match the benchmark engine"
            if candidates
            else f"no configured runtime uses engine {benchmark_spec.runtime.engine}"
        ),
        ", ".join(runtime.name for runtime in candidates) or None,
    )
    if not candidates:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    model_matches: list[RuntimeState] = []
    model_evidence: list[str] = []
    for runtime in candidates:
        observed_models = runtime.models
        configured_revision = runtime.attributes.get("configured_model_revision") or None
        matched = any(
            _model_matches(model, benchmark_spec.model, configured_revision)
            for model in observed_models
        )
        model_evidence.append(
            f"{runtime.name}: {', '.join(observed_models) if observed_models else 'no observed models'}"
        )
        if matched:
            model_matches.append(runtime)
    check(
        "model",
        "ok" if model_matches else "refused",
        (
            "an observed runtime model matches the benchmark model/revision"
            if model_matches
            else "benchmark model/revision is not present in observed runtime model lists"
        ),
        "; ".join(model_evidence),
    )
    if not model_matches:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    version_matches: list[RuntimeState] = []
    version_evidence: list[str] = []
    for runtime in model_matches:
        version_metric = runtime.metric("runtime.version")
        version = version_metric.value if version_metric and version_metric.available else None
        version_evidence.append(f"{runtime.name}: {version or 'not observed'}")
        if isinstance(version, str) and _normalize_version(version) == _normalize_version(
            benchmark_spec.runtime.version
        ):
            version_matches.append(runtime)
    check(
        "runtime_version",
        "ok" if version_matches else "refused",
        (
            "observed runtime version matches the benchmark runtime version"
            if version_matches
            else "runtime version was not observed or does not match the validated benchmark"
        ),
        "; ".join(version_evidence),
    )
    if not version_matches:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    observed_models = {
        str(metric.value)
        for gpu in snapshot.gpus
        for metric in [gpu.metric("gpu.model")]
        if metric is not None and metric.available
    }
    gpu_model_match = any(
        _normalize_gpu_model(model) == _normalize_gpu_model(benchmark_spec.hardware.gpu_model)
        for model in observed_models
    )
    check(
        "gpu_model",
        "ok" if gpu_model_match else "refused",
        (
            "observed GPU model matches the benchmark hardware"
            if gpu_model_match
            else "observed GPU model is missing or does not match the benchmark hardware"
        ),
        "; ".join(sorted(observed_models)) or "no observed GPU model labels",
    )
    if not gpu_model_match:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    gpu_count_ok = len(snapshot.gpus) == benchmark_spec.hardware.gpu_count
    check(
        "gpu_count",
        "ok" if gpu_count_ok else "refused",
        (
            "observed GPU count matches the benchmark hardware"
            if gpu_count_ok
            else f"observed GPU count {len(snapshot.gpus)} does not match benchmark "
            f"{benchmark_spec.hardware.gpu_count}"
        ),
        f"observed={len(snapshot.gpus)}",
    )
    if not gpu_count_ok:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    if benchmark_spec.hardware.node_count is not None:
        check(
            "node_count",
            "warning",
            "benchmark node_count is not independently verified by this diagnostics run",
            f"benchmark node_count={benchmark_spec.hardware.node_count}; "
            f"configured node entries={len(loaded.config.spec.nodes)}",
        )

    current_throughput = current_index.get(
        f"current.output_tokens_per_second.{benchmark_spec.runtime.engine}"
    )
    current_value = _numeric_capacity(current_throughput)
    comparable = True
    if current_value is None:
        check(
            "current_throughput",
            "warning",
            "current measured output throughput is unavailable; additional throughput is not estimated",
        )
        comparable = False
    elif current_value > benchmark_spec.measurements.output_tokens_per_second:
        check(
            "current_throughput",
            "refused",
            "current measured throughput exceeds the benchmark reference; conditions are not comparable",
            f"current={current_value:.1f}; benchmark={benchmark_spec.measurements.output_tokens_per_second:.1f}",
        )
        comparable = False

    if refused_reasons:
        return _refused_estimate(benchmark, benchmark_path, compatibility, refused_reasons, loaded)

    engine = benchmark_spec.runtime.engine
    current_request = current_index.get(f"current.requests_per_second.{engine}")
    current_request_value = _numeric_capacity(current_request)
    active = current_index.get("current.active_requests_total")
    queued = current_index.get("current.queue_depth_total")
    active_value = _numeric_capacity(active)
    queue_value = _numeric_capacity(queued)

    additional_tokens = _unavailable_capacity(
        "estimate.additional_output_tokens_per_second",
        "Additional output tokens per second",
        "current measured output throughput is unavailable"
        if current_value is None
        else "current throughput exceeds benchmark reference",
        unit="tokens/s",
    )
    if current_value is not None and comparable:
        addition = max(
            0.0,
            benchmark_spec.measurements.output_tokens_per_second - current_value,
        )
        additional_tokens = CapacityValue(
            key="estimate.additional_output_tokens_per_second",
            label="Additional output tokens per second",
            value=addition,
            unit="tokens/s",
            value_class=ValueClass.ESTIMATED,
            source="estimated: validated benchmark throughput - current measured throughput",
            source_type=SourceType.DERIVED,
            sample_count=2,
            note=(
                "available headroom at the validated benchmark conditions; not a future maximum "
                "and not guaranteed beyond those conditions"
            ),
        )

    additional_requests = _unavailable_capacity(
        "estimate.additional_requests_per_second",
        "Additional requests per second",
        "current measured request rate is unavailable",
        unit="requests/s",
    )
    if current_request_value is not None and comparable:
        if current_request_value <= benchmark_spec.measurements.requests_per_second:
            addition = benchmark_spec.measurements.requests_per_second - current_request_value
            additional_requests = CapacityValue(
                key="estimate.additional_requests_per_second",
                label="Additional requests per second",
                value=max(0.0, addition),
                unit="requests/s",
                value_class=ValueClass.ESTIMATED,
                source="estimated: benchmark request rate - current measured request rate",
                source_type=SourceType.DERIVED,
                sample_count=2,
                note="request-shape and model conditions must match the benchmark",
            )
        else:
            additional_requests = _unavailable_capacity(
                "estimate.additional_requests_per_second",
                "Additional requests per second",
                "current request rate exceeds the benchmark reference; no comparable headroom is claimed",
                unit="requests/s",
            )

    additional_concurrency = _unavailable_capacity(
        "estimate.additional_concurrent_requests",
        "Additional concurrent requests",
        "complete active-request and queue observations are unavailable",
        unit="requests",
    )
    if active_value is not None and queue_value is not None and comparable:
        addition = benchmark_spec.workload.concurrency - (active_value + queue_value)
        additional_concurrency = CapacityValue(
            key="estimate.additional_concurrent_requests",
            label="Additional concurrent requests",
            value=max(0.0, addition),
            unit="requests",
            value_class=ValueClass.ESTIMATED,
            source="estimated: benchmark concurrency - (active + queued observations)",
            source_type=SourceType.DERIVED,
            sample_count=2,
            note=(
                "concurrency reference, not a per-replica count; queue is included conservatively"
            ),
        )

    confidence = _confidence(loaded, benchmark_spec)
    estimated_any = comparable and any(
        value.value_class == ValueClass.ESTIMATED
        for value in (additional_tokens, additional_requests, additional_concurrency)
    )
    if estimated_any:
        status = "available"
        statement = (
            "Additional workload capacity is estimated only under the validated benchmark "
            "conditions. Extrapolation beyond those conditions is not guaranteed."
        )
        reason = (
            "Validated benchmark conditions, matching model/runtime/GPU evidence, and current "
            "measured throughput were available."
        )
    else:
        status = "unavailable"
        statement = (
            "capacity_estimation: unavailable — compatible benchmark evidence was found, but "
            "current measurements needed for headroom were unavailable."
        )
        reason = (
            "Current measured output throughput is unavailable."
            if current_value is None
            else (
                "At least one current measurement is missing; partial evidence is not converted "
                "into an additional-capacity claim."
            )
        )
    return CapacityEstimate(
        status=status,
        reason=reason,
        method=(
            "validated-benchmark-headroom-v1: additional throughput = validated saturated benchmark "
            "throughput - current measured throughput; concurrency/request headroom is calculated "
            "from complete current observations"
        ),
        benchmark_id=benchmark_spec.benchmark_id,
        benchmark_source=benchmark_spec.source,
        benchmark_measurements=_benchmark_measurements(benchmark, benchmark_path),
        compatibility=compatibility,
        conditions=_conditions(benchmark_spec),
        additional_output_tokens_per_second=additional_tokens,
        additional_requests_per_second=additional_requests,
        additional_concurrent_requests=additional_concurrency,
        confidence=confidence,
        limitations=_estimate_limitations(benchmark_spec),
        statement=statement,
    )


def _refused_estimate(
    benchmark: BenchmarkDocument,
    benchmark_path: str | Path,
    compatibility: list[CompatibilityCheck],
    reasons: list[str],
    loaded: LoadedConfig,
) -> CapacityEstimate:
    return CapacityEstimate(
        status="refused",
        reason="; ".join(reasons) or "benchmark compatibility could not be established",
        method=None,
        benchmark_id=benchmark.spec.benchmark_id,
        benchmark_source=benchmark.spec.source,
        benchmark_measurements=_benchmark_measurements(benchmark, benchmark_path),
        compatibility=compatibility,
        conditions=_conditions(benchmark.spec),
        confidence=_confidence(loaded, benchmark.spec),
        limitations=_estimate_limitations(benchmark.spec),
        statement=(
            "capacity_estimation: refused — the supplied benchmark is not compatible with "
            "observed conditions. No capacity number is produced."
        ),
    )


def _benchmark_measurements(
    benchmark: BenchmarkDocument, benchmark_path: str | Path
) -> list[CapacityValue]:
    measurements = benchmark.spec.measurements
    source = f"benchmark:{benchmark_path}"
    note = (
        f"measured at {benchmark.spec.measured_at}; validated conditions; "
        "not a live measurement by this diagnostics run"
    )

    def value(
        key: str,
        label: str,
        measurement: float | None,
        unit: str,
    ) -> CapacityValue:
        return CapacityValue(
            key=key,
            label=label,
            value=measurement,
            unit=unit,
            value_class=ValueClass.MEASURED
            if measurement is not None
            else ValueClass.UNAVAILABLE,
            source=source,
            source_type=SourceType.BENCHMARK,
            sample_count=1 if measurement is not None else 0,
            note=note if measurement is not None else "not supplied by benchmark evidence",
        )

    return [
        value(
            "benchmark.output_tokens_per_second",
            "Benchmark output tokens per second",
            measurements.output_tokens_per_second,
            "tokens/s",
        ),
        value(
            "benchmark.requests_per_second",
            "Benchmark requests per second",
            measurements.requests_per_second,
            "requests/s",
        ),
        value(
            "benchmark.p95_latency_seconds",
            "Benchmark p95 latency",
            measurements.p95_latency_seconds,
            "s",
        ),
        value(
            "benchmark.ttft_p95_seconds",
            "Benchmark TTFT p95",
            measurements.ttft_p95_seconds,
            "s",
        ),
        value(
            "benchmark.itl_p95_seconds",
            "Benchmark ITL p95",
            measurements.itl_p95_seconds,
            "s",
        ),
        value(
            "benchmark.gpu_memory_used_gib",
            "Benchmark GPU memory used",
            measurements.gpu_memory_used_gib,
            "GiB",
        ),
    ]


def _conditions(benchmark_spec: BenchmarkSpec) -> dict[str, str | int | float | bool | None]:
    return {
        "benchmark_id": benchmark_spec.benchmark_id,
        "model": benchmark_spec.model.id,
        "revision": benchmark_spec.model.revision,
        "runtime_engine": benchmark_spec.runtime.engine,
        "runtime_version": benchmark_spec.runtime.version,
        "gpu_model": benchmark_spec.hardware.gpu_model,
        "gpu_count": benchmark_spec.hardware.gpu_count,
        "node_count": benchmark_spec.hardware.node_count,
        "input_tokens": benchmark_spec.workload.input_tokens,
        "output_tokens": benchmark_spec.workload.output_tokens,
        "context_tokens": benchmark_spec.workload.context_tokens,
        "concurrency": benchmark_spec.workload.concurrency,
        "request_shape": benchmark_spec.workload.request_shape,
        "saturated": benchmark_spec.measurements.saturated,
        "duration_seconds": benchmark_spec.measurements.duration_seconds,
        "repetitions": benchmark_spec.measurements.repetitions,
        "validation_method": benchmark_spec.validation.method,
    }


def _confidence(loaded: LoadedConfig, benchmark_spec: BenchmarkSpec) -> ConfidenceStatement:
    rank = {"low": 0, "medium": 1, "high": 2}
    level = min(
        (benchmark_spec.confidence.level, loaded.config.spec.capacity.confidence),
        key=lambda item: rank[item],
    )
    method = (
        f"benchmark-declared confidence {benchmark_spec.confidence.level} capped by configuration "
        f"capacity.confidence={loaded.config.spec.capacity.confidence}; headroom method uses one "
        "validated saturated benchmark point and current measured throughput"
    )
    return ConfidenceStatement(
        level=level,
        method=method + f"; benchmark method: {benchmark_spec.confidence.method}",
        uncertainty=(
            f"{benchmark_spec.confidence.uncertainty}; the additional-headroom subtraction is a "
            "single-point estimate with no extrapolation guarantee"
        ),
    )


def _estimate_limitations(benchmark_spec: BenchmarkSpec) -> list[str]:
    return [
        "Capacity is estimated only from the supplied benchmark evidence and current measured throughput.",
        "Extrapolation beyond the validated benchmark conditions is not guaranteed.",
        "The estimate assumes additional workload matches the benchmark input/output/context shape "
        f"({benchmark_spec.workload.input_tokens} input, {benchmark_spec.workload.output_tokens} output, "
        f"{benchmark_spec.workload.context_tokens} context, concurrency {benchmark_spec.workload.concurrency}).",
        "No replica count, cost, or future hardware capacity is claimed.",
        "A benchmark measurement is evidence from its recorded conditions, not a live measurement by this run.",
    ]


def _model_matches(observed: str, expected, configured_revision: str | None = None) -> bool:
    if "@" in observed:
        base, revision = observed.rsplit("@", 1)
        return base == expected.id and revision == expected.revision
    if observed == expected.id and configured_revision:
        return configured_revision == expected.revision
    return False


def _normalize_version(value: str) -> str:
    normalized = value.strip().lower()
    if normalized.startswith("v"):
        normalized = normalized[1:]
    return normalized


def _normalize_gpu_model(value: str) -> str:
    normalized = value.lower().replace("nvidia", " ")
    normalized = normalized.replace("(r)", " ").replace("(tm)", " ")
    return " ".join("".join(char if char.isalnum() else " " for char in normalized).split())


def _numeric_capacity(value: CapacityValue | None) -> float | None:
    if value is None or value.value_class == ValueClass.UNAVAILABLE:
        return None
    if isinstance(value.value, bool) or value.value is None:
        return None
    if isinstance(value.value, (int, float)):
        return float(value.value)
    return None