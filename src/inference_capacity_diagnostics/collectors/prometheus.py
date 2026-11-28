"""Prometheus HTTP API client and evidence conversion."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

from ..config import Spec
from ..models import (
    CheckStatus,
    GpuState,
    HostState,
    MetricValue,
    PrometheusState,
    PromQuery,
    PromSample,
    SourceStatus,
    SourceType,
    ValueClass,
    derived_metric,
    measured_metric,
    unavailable_metric,
)
from ..queries import GPU_QUERY_KEYS, QueryDefinition, query_definitions
from ..utils import redact_text, redact_url
from .http import make_source


class PrometheusError(Exception):
    def __init__(self, message: str, kind: str = "api"):
        super().__init__(message)
        self.kind = kind


@dataclass
class RangeResult:
    series: list[RangeSeries]
    nonfinite_samples: int = 0


@dataclass
class RangeSeries:
    labels: dict[str, str]
    samples: list[PromSample]

    def values(self) -> list[float]:
        return [sample.value for sample in self.samples]


class PrometheusClient:
    """Minimal, strict client for the Prometheus HTTP API."""

    def __init__(self, base_url: str, timeout_seconds: float, client: httpx.Client | None = None):
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_seconds, follow_redirects=False, trust_env=False
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> PrometheusClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, str | float]) -> dict:
        url = urljoin(self.base_url.rstrip("/") + "/", path.lstrip("/"))
        try:
            response = self._client.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise PrometheusError("Prometheus request timed out", "timeout") from exc
        except httpx.HTTPError as exc:
            raise PrometheusError(
                redact_text(f"Prometheus request failed: {type(exc).__name__}: {exc}"),
                "connection",
            ) from exc
        if response.status_code != 200:
            body = redact_text(response.text[:300]) if response.text else ""
            raise PrometheusError(
                f"Prometheus HTTP {response.status_code}" + (f": {body}" if body else ""),
                "http",
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise PrometheusError("Prometheus returned malformed JSON", "malformed") from exc
        if not isinstance(payload, dict):
            raise PrometheusError("Prometheus response is not a JSON object", "malformed")
        if payload.get("status") != "success":
            error_type = str(payload.get("errorType", "error"))
            error_message = redact_text(str(payload.get("error", "query failed"))[:300])
            raise PrometheusError(f"Prometheus API error ({error_type}): {error_message}")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise PrometheusError("Prometheus response has no data object", "malformed")
        return data

    def query(self, promql: str, at: float | None = None) -> tuple[list[PromSample], int]:
        params: dict[str, str | float] = {"query": promql}
        if at is not None:
            params["time"] = at
        data = self._get("/api/v1/query", params)
        result_type = data.get("resultType")
        result = data.get("result")
        if not isinstance(result, list):
            raise PrometheusError("Prometheus vector result is not a list", "malformed")
        if result_type != "vector":
            raise PrometheusError(
                f"unsupported Prometheus result type: {result_type!r}", "malformed"
            )
        samples: list[PromSample] = []
        nonfinite = 0
        for item in result:
            if not isinstance(item, dict):
                raise PrometheusError("Prometheus vector item is not an object", "malformed")
            labels = item.get("metric")
            value = item.get("value")
            if not isinstance(labels, dict) or not isinstance(value, list) or len(value) != 2:
                raise PrometheusError("Prometheus vector sample has an invalid shape", "malformed")
            numeric = self._parse_number(value[1])
            if numeric is None:
                nonfinite += 1
                continue
            samples.append(
                PromSample(
                    labels={str(key): str(item_value) for key, item_value in labels.items()},
                    value=numeric,
                    timestamp=self._parse_timestamp(value[0]),
                )
            )
        return samples, nonfinite

    def query_range(
        self, promql: str, start: float, end: float, step_seconds: int
    ) -> RangeResult:
        data = self._get(
            "/api/v1/query_range",
            {
                "query": promql,
                "start": start,
                "end": end,
                "step": f"{step_seconds}s",
            },
        )
        result_type = data.get("resultType")
        result = data.get("result")
        if not isinstance(result, list):
            raise PrometheusError("Prometheus range result is not a list", "malformed")
        if result_type != "matrix":
            raise PrometheusError(
                f"unsupported Prometheus range result type: {result_type!r}", "malformed"
            )
        series: list[RangeSeries] = []
        nonfinite = 0
        for item in result:
            if not isinstance(item, dict):
                raise PrometheusError("Prometheus matrix item is not an object", "malformed")
            labels = item.get("metric", {})
            values = item.get("values", [])
            if not isinstance(labels, dict) or not isinstance(values, list):
                raise PrometheusError("Prometheus matrix sample has an invalid shape", "malformed")
            parsed: list[PromSample] = []
            for pair in values:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise PrometheusError(
                        "Prometheus matrix value pair has an invalid shape", "malformed"
                    )
                numeric = self._parse_number(pair[1])
                timestamp = self._parse_timestamp(pair[0])
                if numeric is None or timestamp is None:
                    nonfinite += 1
                    continue
                parsed.append(PromSample(labels=labels, value=numeric, timestamp=timestamp))
            if parsed:
                series.append(
                    RangeSeries(
                        labels={str(key): str(value) for key, value in labels.items()},
                        samples=parsed,
                    )
                )
        return RangeResult(series=series, nonfinite_samples=nonfinite)

    @staticmethod
    def _parse_timestamp(value: object) -> float | None:
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _parse_number(value: object) -> float | None:
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) else None


class PrometheusCollector:
    """Collect instant evidence and convert documented families to component state."""

    def collect(
        self, spec: Spec, observed_at: str
    ) -> tuple[PrometheusState | None, list[SourceStatus], list[GpuState], list[HostState]]:
        if spec.prometheus is None:
            return None, [], [], []

        url = str(spec.prometheus.url)
        redacted = redact_url(url)
        definitions = query_definitions(spec)
        queries: dict[str, PromQuery] = {}
        errors = 0
        empty = 0
        successful = 0
        stop_early = False
        last_error = ""

        with PrometheusClient(url, spec.prometheus.timeout_seconds) as client:
            for definition in definitions:
                if stop_early:
                    queries[definition.key] = self._failed_query(
                        definition, "not attempted after a connection failure"
                    )
                    continue
                try:
                    samples, nonfinite = client.query(definition.promql)
                except PrometheusError as exc:
                    errors += 1
                    last_error = str(exc)
                    queries[definition.key] = self._failed_query(definition, str(exc))
                    if exc.kind in {"connection", "timeout"}:
                        stop_early = True
                    continue
                successful += 1
                if not samples:
                    empty += 1
                    note = "Prometheus returned no series"
                    if nonfinite:
                        note = "Prometheus returned only non-finite samples"
                    queries[definition.key] = PromQuery(
                        key=definition.key,
                        promql=definition.promql,
                        unit=definition.unit,
                        value_class=definition.value_class,
                        aggregation=definition.aggregation,  # type: ignore[arg-type]
                        samples=[],
                        error=note,
                    )
                    continue
                queries[definition.key] = PromQuery(
                    key=definition.key,
                    promql=definition.promql,
                    unit=definition.unit,
                    value_class=definition.value_class,
                    aggregation=definition.aggregation,  # type: ignore[arg-type]
                    samples=samples,
                )

        reachable = successful > 0
        if successful > 0 and errors == 0:
            status = CheckStatus.OK
            message = f"{successful} queries succeeded; {empty} returned no series"
        elif successful > 0:
            status = CheckStatus.WARNING
            message = f"{successful} queries succeeded, {errors} failed; last error: {last_error}"
        else:
            status = CheckStatus.ERROR
            message = f"Prometheus API unavailable or all queries failed: {last_error}"

        source = SourceStatus(
            name="prometheus",
            type=SourceType.PROMETHEUS,
            target=redacted,
            status=status,
            message=message,
            checked_at=observed_at,
        )
        state = PrometheusState(
            url=redacted,
            timeout_seconds=spec.prometheus.timeout_seconds,
            reachable=reachable,
            error=None if status == CheckStatus.OK else last_error or None,
            queries=queries,
        )
        gpus = build_gpu_states(queries, spec, observed_at, redacted)
        hosts = build_prometheus_host_state(queries, observed_at, redacted)
        return state, [source], gpus, hosts

    @staticmethod
    def _failed_query(definition: QueryDefinition, error: str) -> PromQuery:
        return PromQuery(
            key=definition.key,
            promql=definition.promql,
            unit=definition.unit,
            value_class=definition.value_class,
            aggregation=definition.aggregation,  # type: ignore[arg-type]
            samples=[],
            error=error,
        )


def _gpu_identity(labels: dict[str, str], fallback_index: int) -> tuple[str, str, int]:
    node = (
        labels.get("node")
        or labels.get("Hostname")
        or labels.get("hostname")
        or labels.get("instance")
        or "prometheus"
    )
    gpu_label = labels.get("gpu") or labels.get("GPU") or labels.get("device") or ""
    uuid = labels.get("UUID") or labels.get("uuid")
    identity = uuid or f"{node}/{gpu_label or fallback_index}"
    index: int
    try:
        index = int(gpu_label)
    except (TypeError, ValueError):
        index = fallback_index
    return identity, node, index


def build_gpu_states(
    queries: dict[str, PromQuery], spec: Spec, observed_at: str, target: str
) -> list[GpuState]:
    selector = GPU_QUERY_KEYS
    wanted = set(selector.values())
    gpus: dict[str, GpuState] = {}
    sequence = 0
    for key in wanted:
        query = queries.get(key)
        if query is None or not query.samples:
            continue
        for sample in query.samples:
            sequence += 1
            identity, node, index = _gpu_identity(sample.labels, sequence)
            gpu = gpus.get(identity)
            if gpu is None:
                gpu = GpuState(
                    node_id=node,
                    index=index,
                    uuid=sample.labels.get("UUID") or sample.labels.get("uuid"),
                )
                gpus[identity] = gpu
            source = make_source(
                SourceType.PROMETHEUS,
                "prometheus:dcgm",
                target=target,
                query=query.promql,
            )
            labels = {
                label: value
                for label, value in sample.labels.items()
                if label in {"gpu", "UUID", "Hostname", "node", "modelName", "instance"}
            }
            if key == selector["utilization"]:
                gpu.metrics["gpu.utilization_ratio"] = derived_metric(
                    sample.value / 100.0,
                    source,
                    observed_at,
                    unit="ratio",
                    sample_count=query.sample_count,
                    note="DCGM_FI_DEV_GPU_UTIL percent divided by 100",
                    labels=labels,
                )
            elif key == selector["memory_used"]:
                gpu.metrics["gpu.memory_used_mib"] = measured_metric(
                    sample.value, source, observed_at, unit="MiB", labels=labels
                )
            elif key == selector["memory_free"]:
                gpu.metrics["gpu.memory_free_mib"] = measured_metric(
                    sample.value, source, observed_at, unit="MiB", labels=labels
                )
            elif key == selector["temperature"]:
                gpu.metrics["gpu.temperature_c"] = measured_metric(
                    sample.value, source, observed_at, unit="°C", labels=labels
                )
            elif key == selector["power"]:
                gpu.metrics["gpu.power_w"] = measured_metric(
                    sample.value, source, observed_at, unit="W", labels=labels
                )
            elif key == selector["xid"]:
                gpu.metrics["gpu.xid_errors"] = measured_metric(
                    sample.value, source, observed_at, unit="errors", labels=labels
                )
            elif key == selector["sm_clock"]:
                gpu.metrics["gpu.sm_clock_mhz"] = measured_metric(
                    sample.value, source, observed_at, unit="MHz", labels=labels
                )
            elif key == selector["ecc_uncorrected"]:
                gpu.metrics["gpu.ecc_uncorrected"] = measured_metric(
                    sample.value, source, observed_at, unit="errors", labels=labels
                )
            elif key == selector["retired_pages"]:
                gpu.metrics["gpu.retired_pages_pending"] = measured_metric(
                    sample.value, source, observed_at, unit="pages", labels=labels
                )
            model_name = sample.labels.get("modelName") or sample.labels.get("model_name")
            if model_name and "gpu.model" not in gpu.metrics:
                gpu.metrics["gpu.model"] = measured_metric(
                    model_name, source, observed_at, labels=labels
                )

    for gpu in gpus.values():
        used = gpu.metric("gpu.memory_used_mib")
        free = gpu.metric("gpu.memory_free_mib")
        if used and free and used.numeric() is not None and free.numeric() is not None:
            used_value = float(used.numeric() or 0)
            free_value = float(free.numeric() or 0)
            total = used_value + free_value
            source = make_source(
                SourceType.DERIVED,
                "derived: DCGM framebuffer used + free",
                target=target,
            )
            gpu.metrics["gpu.memory_total_mib"] = derived_metric(
                total, source, observed_at, unit="MiB", sample_count=2
            )
            if total > 0:
                gpu.metrics["gpu.memory_free_ratio"] = derived_metric(
                    free_value / total,
                    source,
                    observed_at,
                    unit="ratio",
                    sample_count=2,
                    note="free / (used + free), from DCGM framebuffer metrics",
                )
    return sorted(gpus.values(), key=lambda item: (item.node_id, item.index))


def build_prometheus_host_state(
    queries: dict[str, PromQuery], observed_at: str, target: str
) -> list[HostState]:
    metrics: dict[str, MetricValue] = {}

    def add(key: str, target_key: str, transform: float = 1.0, unit: str = "ratio") -> None:
        query = queries.get(key)
        if query is None:
            return
        value = query.aggregated()
        if value is None or query.error:
            return
        source = make_source(
            SourceType.PROMETHEUS, "prometheus:node-exporter", target=target, query=query.promql
        )
        metrics[target_key] = derived_metric(
            value * transform,
            source,
            observed_at,
            unit=unit,
            sample_count=query.sample_count,
            note="query result aggregation: " + query.aggregation,
        )

    add("host.cpu_utilization_percent", "host.cpu_utilization_ratio", 0.01)
    add("host.memory_free_ratio", "host.memory_free_ratio")
    add("host.disk_free_ratio_min", "host.disk_free_ratio")
    add("host.network_errors_per_second", "host.network_errors_per_second", 1, "errors/s")
    add(
        "host.network_receive_bytes_per_second",
        "host.network_receive_bytes_per_second",
        1,
        "bytes/s",
    )
    add(
        "host.network_transmit_bytes_per_second",
        "host.network_transmit_bytes_per_second",
        1,
        "bytes/s",
    )
    if not metrics:
        return []
    return [HostState(name="prometheus-node-exporter", metrics=metrics)]


def unavailable_runtime_metric(source, observed_at: str, note: str) -> MetricValue:
    return unavailable_metric(source, observed_at, note=note)


def metric_from_prom(
    query: PromQuery,
    observed_at: str,
    target: str,
    *,
    source_name: str,
) -> MetricValue:
    """Convert one query to a report metric; preserve unavailable on empty results."""

    source = make_source(SourceType.PROMETHEUS, source_name, target=target, query=query.promql)
    value = query.aggregated()
    if query.error or value is None:
        return unavailable_metric(source, observed_at, note=query.error or "no series returned")
    if query.value_class == ValueClass.MEASURED:
        return measured_metric(
            value,
            source,
            observed_at,
            unit=query.unit,
            sample_count=query.sample_count,
            note=f"query aggregation: {query.aggregation}",
        )
    return derived_metric(
        value,
        source,
        observed_at,
        unit=query.unit,
        sample_count=query.sample_count,
        note=f"query aggregation: {query.aggregation}",
    )


def query_keys_for_engine(engine: str, *, suffix: str) -> Iterable[str]:
    return (f"runtime.{engine}.{suffix}",)