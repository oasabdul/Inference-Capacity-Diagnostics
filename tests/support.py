"""Test-only helpers: configs, synthetic snapshots, and a mock Prometheus server."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from inference_capacity_diagnostics.config import LoadedConfig, load_config
from inference_capacity_diagnostics.models import (
    CheckStatus,
    GatewayState,
    GpuState,
    HostState,
    MetricValue,
    ProbeResult,
    PrometheusState,
    PromQuery,
    PromSample,
    RuntimeState,
    Snapshot,
    SourceRef,
    SourceStatus,
    SourceType,
    ValueClass,
    derived_metric,
    measured_metric,
    unavailable_metric,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
FIXTURES = EXAMPLES / "fixtures"
NOW = "2026-11-28T12:00:00Z"


def write_valid_config(
    tmp_path: Path,
    *,
    prometheus_url: str = "http://127.0.0.1:9",
    nodes: bool = True,
    inference: bool = True,
    gateway: bool = True,
    benchmark_file: str | None = None,
) -> LoadedConfig:
    lines = [
        "apiVersion: pai/v1",
        "kind: DiagnosticsConfig",
        "metadata:",
        "  name: test-cluster",
        "spec:",
        "  prometheus:",
        f"    url: {prometheus_url}",
        "    timeout_seconds: 0.5",
        "  nodes:",
    ]
    if nodes:
        lines += [
            "    - node_id: gpu-01",
            "      nvidia_smi: local",
            "      dcgm_job: dcgm",
            "    - node_id: gpu-02",
            "      nvidia_smi: disabled",
            "      dcgm_job: dcgm",
        ]
    else:
        lines[-1] = "  nodes: []"
    if inference:
        lines += [
            "  inference:",
            "    - name: vllm-main",
            "      engine: vllm",
            f"      base_url: {prometheus_url.rstrip('/')}/runtime",
            "      timeout_seconds: 0.5",
            "      model_id: Qwen/Qwen2.5-7B-Instruct",
            "      model_revision: main",
        ]
    else:
        lines.append("  inference: []")
    if gateway:
        lines += [
            "  gateway:",
            "    - name: private-gateway",
            f"      base_url: {prometheus_url.rstrip('/')}/gateway",
            "      timeout_seconds: 0.5",
        ]
    else:
        lines.append("  gateway: []")
    lines += [
        "  thresholds:",
        "    gpu_temperature_c: 85",
        "    gpu_memory_free_ratio: 0.05",
        "    gpu_utilization_high: 0.95",
        "    queue_depth_high: 10",
        "    p95_latency_seconds: 30",
        "    failure_rate_high: 0.05",
        "    disk_free_ratio: 0.10",
        "  capacity:",
        f"    benchmark_file: {json.dumps(benchmark_file) if benchmark_file else 'null'}",
        "    confidence: medium",
    ]
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_config(path, environ={})


def source(
    name: str,
    source_type: SourceType = SourceType.PROMETHEUS,
    *,
    target: str | None = "http://prometheus.test:9090",
    query: str | None = None,
) -> SourceRef:
    return SourceRef(type=source_type, name=name, target=target, query=query)


def measured(
    value: float | int | str,
    name: str = "test",
    source_type: SourceType = SourceType.PROMETHEUS,
    *,
    unit: str = "",
    query: str | None = None,
    note: str | None = None,
) -> MetricValue:
    return measured_metric(
        value,
        source(name, source_type, query=query),
        NOW,
        unit=unit,
        note=note,
    )


def derived(
    value: float | int,
    name: str = "derived:test",
    source_type: SourceType = SourceType.DERIVED,
    *,
    unit: str = "",
    note: str | None = None,
) -> MetricValue:
    return derived_metric(
        value,
        source(name, source_type, target=None),
        NOW,
        unit=unit,
        note=note,
    )


def missing(
    name: str,
    source_type: SourceType = SourceType.PROMETHEUS,
    *,
    note: str = "not observed",
    unit: str = "",
) -> MetricValue:
    return unavailable_metric(
        source(name, source_type, target=None), NOW, note=note, unit=unit
    )


def probe(name: str, status: CheckStatus = CheckStatus.OK, http_status: int | None = 200) -> ProbeResult:
    return ProbeResult(
        name=name,
        url=f"http://runtime.test/{name}",
        status=status,
        http_status=http_status,
        latency_ms=4.2,
        error=None if status == CheckStatus.OK else "simulated failure",
        checked_at=NOW,
    )


def prom_query(
    key: str,
    value: float | None,
    *,
    unit: str = "",
    value_class: ValueClass = ValueClass.DERIVED,
    aggregation: str = "sum",
) -> PromQuery:
    return PromQuery(
        key=key,
        promql=f"query_{key}",
        unit=unit,
        value_class=value_class,
        aggregation=aggregation,  # type: ignore[arg-type]
        samples=[] if value is None else [PromSample(labels={}, value=value)],
        error=None if value is not None else "Prometheus returned no series",
    )


def make_gpu(
    index: int = 0,
    *,
    node_id: str = "gpu-01",
    temperature: float | None = 70.0,
    free_ratio: float | None = 0.39,
    utilization: float | None = 0.55,
    xid: float | None = 0.0,
    ecc: float | None = 0.0,
    retired: float | None = 0.0,
    model: str = "NVIDIA H100 80GB HBM3",
    source_type: SourceType = SourceType.NVIDIA_SMI,
) -> GpuState:
    name = f"nvidia-smi:{node_id}"
    metrics: dict[str, MetricValue] = {
        "gpu.model": measured(model, name, source_type),
        "gpu.driver_version": measured("535.129.03", name, source_type),
        "gpu.cuda_version": measured("12.2", name, source_type),
        "gpu.memory_used_mib": measured(50000.0, name, source_type, unit="MiB"),
        "gpu.memory_free_mib": measured(31559.0, name, source_type, unit="MiB"),
        "gpu.memory_total_mib": derived(81559.0, f"derived:{name}", unit="MiB"),
        "gpu.utilization_ratio": derived(utilization, f"derived:{name}", unit="ratio")
        if utilization is not None
        else missing(name, source_type, unit="ratio"),
        "gpu.power_w": measured(400.0, name, source_type, unit="W"),
        "gpu.power_limit_w": measured(700.0, name, source_type, unit="W"),
        "gpu.sm_clock_mhz": measured(1900.0, name, source_type, unit="MHz"),
        "gpu.max_sm_clock_mhz": measured(1980.0, name, source_type, unit="MHz"),
    }
    for key, value, unit in (
        ("gpu.temperature_c", temperature, "°C"),
        ("gpu.xid_errors", xid, "errors"),
        ("gpu.ecc_uncorrected", ecc, "errors"),
        ("gpu.retired_pages_pending", retired, "pages"),
    ):
        metrics[key] = (
            measured(value, name, source_type, unit=unit)
            if value is not None
            else missing(name, source_type, unit=unit)
        )
    metrics["gpu.memory_free_ratio"] = (
        derived(free_ratio, f"derived:{name}", unit="ratio")
        if free_ratio is not None
        else missing(f"derived:{name}", SourceType.DERIVED, unit="ratio")
    )
    return GpuState(
        node_id=node_id,
        index=index,
        uuid=f"GPU-test-{index}",
        metrics=metrics,
        attributes={},
    )


def make_runtime(
    *,
    name: str = "vllm-main",
    engine: str = "vllm",
    queue: float | None = 12.0,
    running: float | None = 19.0,
    latency: float | None = 0.92,
    version: str | None = "0.6.3",
    uptime: float | None = 3600.0,
    health: CheckStatus = CheckStatus.OK,
    ready: CheckStatus = CheckStatus.OK,
    models: list[str] | None = None,
) -> RuntimeState:
    metrics: dict[str, MetricValue] = {
        "runtime.requests_running": measured(running, f"runtime:{name}", SourceType.RUNTIME, unit="requests")
        if running is not None
        else missing(f"runtime:{name}", SourceType.RUNTIME),
        "runtime.requests_waiting": measured(queue, f"runtime:{name}", SourceType.RUNTIME, unit="requests")
        if queue is not None
        else missing(f"runtime:{name}", SourceType.RUNTIME),
        "runtime.gpu_cache_usage_ratio": measured(
            0.86, f"runtime:{name}", SourceType.RUNTIME, unit="ratio"
        ),
        "runtime.p95_latency_seconds": derived(
            latency, f"runtime:{name}", SourceType.RUNTIME, unit="s"
        )
        if latency is not None
        else missing(f"runtime:{name}", SourceType.RUNTIME, unit="s"),
        "runtime.ttft_p95_seconds": derived(0.31, f"runtime:{name}", SourceType.RUNTIME, unit="s"),
        "runtime.itl_p95_seconds": derived(0.04, f"runtime:{name}", SourceType.RUNTIME, unit="s"),
        "runtime.output_tokens_per_second": missing(
            f"runtime:{name}", SourceType.RUNTIME, unit="tokens/s"
        ),
        "runtime.failure_rate_lifetime": missing(
            f"runtime:{name}", SourceType.RUNTIME, unit="ratio"
        ),
        "runtime.uptime_seconds": derived(
            uptime, f"runtime:{name}", SourceType.RUNTIME, unit="s"
        )
        if uptime is not None
        else missing(f"runtime:{name}", SourceType.RUNTIME, unit="s"),
    }
    metrics["runtime.version"] = (
        measured(version, f"runtime:{name}", SourceType.RUNTIME)
        if version
        else missing(f"runtime:{name}", SourceType.RUNTIME)
    )
    model_list = models if models is not None else ["Qwen/Qwen2.5-7B-Instruct@main"]
    return RuntimeState(
        name=name,
        engine=engine,
        base_url="http://runtime.test",
        probes={
            "health": probe("health", health),
            "ready": probe("ready", ready),
            "models": probe("models"),
        },
        models=model_list,
        metrics=metrics,
        attributes={
            "engine": engine,
            "version": version or "",
            "configured_model_id": "Qwen/Qwen2.5-7B-Instruct",
            "configured_model_revision": "main",
        },
    )


def make_gateway(
    *,
    name: str = "private-gateway",
    health: CheckStatus = CheckStatus.OK,
    ready: CheckStatus = CheckStatus.OK,
) -> GatewayState:
    return GatewayState(
        name=name,
        base_url="http://gateway.test",
        probes={"health": probe("health", health), "ready": probe("ready", ready)},
        metrics={
            "gateway.requests_total": measured(
                998000, f"gateway:{name}", SourceType.GATEWAY, unit="requests"
            ),
            "gateway.failure_rate_lifetime": derived(
                0.013, f"gateway:{name}", SourceType.GATEWAY, unit="ratio"
            ),
            "gateway.p95_latency_seconds_lifetime": derived(
                0.94, f"gateway:{name}", SourceType.GATEWAY, unit="s"
            ),
            "gateway.in_flight_requests": measured(
                21, f"gateway:{name}", SourceType.GATEWAY, unit="requests"
            ),
            "gateway.upstreams_up": measured(
                1, f"gateway:{name}", SourceType.GATEWAY, unit="upstreams"
            ),
            "gateway.upstreams_total": derived(
                1, f"gateway:{name}", SourceType.GATEWAY, unit="upstreams"
            ),
            "gateway.upstreams_healthy_ratio": derived(
                1.0, f"gateway:{name}", SourceType.GATEWAY, unit="ratio"
            ),
        },
        attributes={},
    )


def make_host(
    *,
    name: str = "test-host",
    cpu: float = 0.35,
    memory_free: float = 0.30,
    disk_free: float = 0.40,
    network_errors: float = 0.0,
) -> HostState:
    source_name = "host:test"
    return HostState(
        name=name,
        metrics={
            "host.cpu_utilization_ratio": derived(cpu, source_name, SourceType.HOST, unit="ratio"),
            "host.memory_free_ratio": derived(
                memory_free, source_name, SourceType.HOST, unit="ratio"
            ),
            "host.disk_free_ratio": derived(
                disk_free, source_name, SourceType.HOST, unit="ratio"
            ),
            "host.network_errors_per_second": derived(
                network_errors, "prometheus:node-exporter", SourceType.PROMETHEUS, unit="errors/s"
            ),
            "host.network_receive_bytes_per_second": derived(
                1_000_000, "prometheus:node-exporter", SourceType.PROMETHEUS, unit="bytes/s"
            ),
            "host.network_transmit_bytes_per_second": derived(
                800_000, "prometheus:node-exporter", SourceType.PROMETHEUS, unit="bytes/s"
            ),
        },
    )


def make_snapshot(
    *,
    gpus: list[GpuState] | None = None,
    runtimes: list[RuntimeState] | None = None,
    gateways: list[GatewayState] | None = None,
    hosts: list[HostState] | None = None,
    prometheus: bool = True,
    sources: list[SourceStatus] | None = None,
) -> Snapshot:
    gpu_list = gpus if gpus is not None else [make_gpu(0), make_gpu(1, node_id="gpu-02")]
    runtime_list = runtimes if runtimes is not None else [make_runtime()]
    gateway_list = gateways if gateways is not None else [make_gateway()]
    host_list = hosts if hosts is not None else [make_host()]
    queries = {
        "runtime.vllm.output_tokens_per_second": prom_query(
            "runtime.vllm.output_tokens_per_second", 1610.0, unit="tokens/s"
        ),
        "runtime.vllm.requests_per_second": prom_query(
            "runtime.vllm.requests_per_second", 6.8, unit="requests/s"
        ),
        "runtime.vllm.p95_latency_seconds": prom_query(
            "runtime.vllm.p95_latency_seconds", 0.92, unit="s", aggregation="max"
        ),
        "runtime.vllm.failure_rate": prom_query("runtime.vllm.failure_rate", None),
        "gateway.failure_rate": prom_query("gateway.failure_rate", 0.013, aggregation="max"),
        "gateway.p95_latency_seconds": prom_query(
            "gateway.p95_latency_seconds", 0.94, unit="s", aggregation="max"
        ),
        "gateway.requests_per_second": prom_query(
            "gateway.requests_per_second", 7.1, unit="requests/s"
        ),
        "gpu.utilization_percent": prom_query(
            "gpu.utilization_percent", 55.0, unit="%", value_class=ValueClass.MEASURED
        ),
        "host.cpu_utilization_percent": prom_query(
            "host.cpu_utilization_percent", 35.0, unit="%"
        ),
        "host.memory_free_ratio": prom_query("host.memory_free_ratio", 0.30),
        "host.disk_free_ratio_min": prom_query("host.disk_free_ratio_min", 0.40),
    }
    prom_state = (
        PrometheusState(
            url="http://prometheus.test:9090",
            timeout_seconds=0.5,
            reachable=True,
            queries=queries,
        )
        if prometheus
        else None
    )
    if sources is None:
        sources = [
            SourceStatus(
                name="prometheus",
                type=SourceType.PROMETHEUS,
                target="http://prometheus.test:9090",
                status=CheckStatus.OK,
                message="test Prometheus healthy",
                checked_at=NOW,
            ),
            SourceStatus(
                name="nvidia-smi:gpu-01",
                type=SourceType.NVIDIA_SMI,
                target="local",
                status=CheckStatus.OK,
                message="test nvidia-smi healthy",
                checked_at=NOW,
            ),
            SourceStatus(
                name="runtime:vllm-main",
                type=SourceType.RUNTIME,
                target="http://runtime.test",
                status=CheckStatus.OK,
                message="test runtime healthy",
                checked_at=NOW,
            ),
            SourceStatus(
                name="gateway:private-gateway",
                type=SourceType.GATEWAY,
                target="http://gateway.test",
                status=CheckStatus.OK,
                message="test gateway healthy",
                checked_at=NOW,
            ),
        ]
    return Snapshot(
        generated_at=NOW,
        config_name="test-cluster",
        gpus=gpu_list,
        hosts=host_list,
        runtimes=runtime_list,
        gateways=gateway_list,
        prometheus=prom_state,
        sources=sources,
        warnings=[],
        limitations=["Synthetic unit-test snapshot, not a live measurement."],
    )


def make_benchmark(tmp_path: Path, mutate: Callable[[dict[str, Any]], None] | None = None) -> Path:
    payload = json.loads((FIXTURES / "benchmark.example.json").read_text(encoding="utf-8"))
    if mutate is not None:
        mutate(payload)
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class MockPrometheus:
    """Loopback Prometheus API stub with configurable healthy/malformed/timeout modes."""

    def __init__(
        self,
        *,
        vector_result: list[dict[str, Any]] | Callable[[str], list[dict[str, Any]]] | None = None,
        range_result: list[dict[str, Any]] | Callable[[str, float, float, float], list[dict[str, Any]]] | None = None,
        raw_body: str | None = None,
        status_code: int = 200,
        api_error: str | None = None,
        delay: float = 0.0,
    ):
        self.vector_result = vector_result
        self.range_result = range_result
        self.raw_body = raw_body
        self.status_code = status_code
        self.api_error = api_error
        self.delay = delay
        self.requests: list[tuple[str, dict[str, list[str]]]] = []
        self._server = _StubServer(("127.0.0.1", 0), self)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> MockPrometheus:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _StubServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, state: MockPrometheus):
        self.state = state
        super().__init__(address, _StubHandler)


class _StubHandler(BaseHTTPRequestHandler):
    server_version = "MockPrometheus/1.0"

    def do_GET(self) -> None:  # noqa: N802
        state: MockPrometheus = self.server.state
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        state.requests.append((parsed.path, query))
        if state.delay:
            time.sleep(state.delay)
        status = state.status_code
        body: str
        if state.raw_body is not None:
            body = state.raw_body
        elif state.api_error is not None:
            body = json.dumps(
                {
                    "status": "error",
                    "errorType": "bad_data",
                    "error": state.api_error,
                }
            )
        elif parsed.path == "/api/v1/query":
            promql = query.get("query", [""])[0]
            result = (
                state.vector_result(promql)
                if callable(state.vector_result)
                else state.vector_result or []
            )
            body = json.dumps(
                {
                    "status": "success",
                    "data": {
                        "resultType": "vector",
                        "result": [
                            {
                                "metric": item.get("labels", {}),
                                "value": [time.time(), str(item.get("value", 0))],
                            }
                            for item in result
                        ],
                    },
                }
            )
        elif parsed.path == "/api/v1/query_range":
            promql = query.get("query", [""])[0]
            try:
                start = float(query.get("start", ["0"])[0])
                end = float(query.get("end", ["0"])[0])
                step = float(query.get("step", ["60"])[0].rstrip("s"))
            except ValueError:
                start, end, step = 0.0, 0.0, 60.0
            result = (
                state.range_result(promql, start, end, step)
                if callable(state.range_result)
                else state.range_result or []
            )
            body = json.dumps(
                {
                    "status": "success",
                    "data": {"resultType": "matrix", "result": result},
                }
            )
        else:
            status = 404
            body = json.dumps({"error": "not found"})
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def vector(labels: dict[str, str], value: float) -> list[dict[str, Any]]:
    return [{"labels": labels, "value": value}]


def matrix(promql: str, start: float, end: float, step: float, values: list[float]) -> list[dict[str, Any]]:
    samples = []
    for index, value in enumerate(values):
        timestamp = start + index * step
        if timestamp > end:
            break
        samples.append([timestamp, str(value)])
    return [
        {
            "metric": {"__name__": promql},
            "values": samples,
        }
    ]