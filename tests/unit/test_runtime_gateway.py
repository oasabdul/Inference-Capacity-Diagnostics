from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx
from tests.support import write_valid_config

from inference_capacity_diagnostics.collectors.gateway import GatewayCollector
from inference_capacity_diagnostics.collectors.runtime import RuntimeCollector
from inference_capacity_diagnostics.models import CheckStatus, ValueClass

FIXTURES = Path(__file__).resolve().parents[2] / "examples" / "fixtures"
NOW = "2026-11-28T12:00:00Z"


def _runtime_routes(router: respx.Router, *, ready_status: int = 200, metrics_text: str | None = None):
    router.get("http://runtime.test/runtime/health").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    router.get("http://runtime.test/runtime/ready").mock(
        return_value=httpx.Response(ready_status, json={"status": "ready"})
    )
    router.get("http://runtime.test/runtime/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "Qwen/Qwen2.5-7B-Instruct@main"}]})
    )
    router.get("http://runtime.test/runtime/version").mock(
        return_value=httpx.Response(200, text="0.6.3")
    )
    router.get("http://runtime.test/runtime/metrics").mock(
        return_value=httpx.Response(
            200, text=metrics_text if metrics_text is not None else (FIXTURES / "vllm.metrics.txt").read_text()
        )
    )


def test_runtime_collector_healthy_metrics(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://runtime.test")
    endpoint = config.config.spec.inference[0].model_copy(update={"version_path": "/version"})
    with respx.mock(assert_all_called=False) as router:
        _runtime_routes(router)
        collection = RuntimeCollector().collect([endpoint], NOW)
    runtime = collection.runtimes[0]
    assert collection.sources[0].status == CheckStatus.OK
    assert runtime.probes["health"].status == CheckStatus.OK
    assert runtime.probes["ready"].status == CheckStatus.OK
    assert runtime.models == ["Qwen/Qwen2.5-7B-Instruct@main"]
    assert runtime.metrics["runtime.version"].value == "0.6.3"
    assert runtime.metrics["runtime.requests_running"].value == 19
    assert runtime.metrics["runtime.requests_waiting"].value == 12
    assert runtime.metrics["runtime.gpu_cache_usage_ratio"].value == pytest.approx(0.97)
    assert runtime.metrics["runtime.p95_latency_seconds"].value_class == ValueClass.DERIVED
    assert runtime.metrics["runtime.p95_latency_seconds"].value > 1.0
    assert runtime.metrics["runtime.requests_running"].source.type.value == "runtime"


def test_runtime_collector_readiness_failure(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://runtime.test")
    endpoint = config.config.spec.inference[0]
    with respx.mock(assert_all_called=False) as router:
        _runtime_routes(router, ready_status=503)
        collection = RuntimeCollector().collect([endpoint], NOW)
    assert collection.runtimes[0].probes["ready"].status == CheckStatus.ERROR
    assert collection.sources[0].status == CheckStatus.WARNING


def test_runtime_collector_unreachable_is_unknown_not_healthy(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://runtime.test")
    endpoint = config.config.spec.inference[0]
    with respx.mock(assert_all_called=False) as router:
        for path in ("health", "ready", "v1/models", "metrics"):
            router.get(f"http://runtime.test/runtime/{path}").mock(
                side_effect=httpx.ConnectError("connection refused")
            )
        collection = RuntimeCollector().collect([endpoint], NOW)
    assert collection.runtimes[0].probes["health"].status == CheckStatus.UNKNOWN
    assert collection.sources[0].status == CheckStatus.ERROR
    assert "unavailable" in collection.sources[0].message.lower() or "health unknown" in collection.sources[0].message.lower()


def test_runtime_collector_malformed_metrics_is_warning(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://runtime.test")
    endpoint = config.config.spec.inference[0]
    with respx.mock(assert_all_called=False) as router:
        _runtime_routes(router, metrics_text="this is not prometheus text\n")
        collection = RuntimeCollector().collect([endpoint], NOW)
    assert collection.sources[0].status == CheckStatus.WARNING
    assert collection.runtimes[0].metrics["runtime.requests_running"].value_class == ValueClass.UNAVAILABLE


def test_runtime_collector_metrics_404_is_warning_and_unavailable(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://runtime.test")
    endpoint = config.config.spec.inference[0]
    with respx.mock(assert_all_called=False) as router:
        router.get("http://runtime.test/runtime/health").mock(
            return_value=httpx.Response(200, json={"status": "ok"})
        )
        router.get("http://runtime.test/runtime/ready").mock(
            return_value=httpx.Response(200, json={"status": "ready"})
        )
        router.get("http://runtime.test/runtime/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "m"}]})
        )
        router.get("http://runtime.test/runtime/metrics").mock(return_value=httpx.Response(404))
        collection = RuntimeCollector().collect([endpoint], NOW)
    assert collection.sources[0].status == CheckStatus.WARNING
    assert collection.runtimes[0].metrics["runtime.requests_running"].value is None


def _gateway_routes(router: respx.Router, *, metrics_status: int = 200, metrics_text: str | None = None):
    router.get("http://gateway.test/gateway/health").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    router.get("http://gateway.test/gateway/ready").mock(
        return_value=httpx.Response(200, json={"status": "ready"})
    )
    router.get("http://gateway.test/gateway/metrics").mock(
        return_value=httpx.Response(
            metrics_status,
            text=metrics_text if metrics_text is not None else (FIXTURES / "gateway.metrics.txt").read_text(),
        )
    )


def test_gateway_collector_metrics(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://gateway.test")
    endpoint = config.config.spec.gateway[0]
    with respx.mock(assert_all_called=False) as router:
        _gateway_routes(router)
        collection = GatewayCollector().collect([endpoint], NOW)
    gateway = collection.gateways[0]
    assert collection.sources[0].status == CheckStatus.OK
    assert gateway.probes["health"].status == CheckStatus.OK
    assert gateway.metrics["gateway.failure_rate_lifetime"].value == pytest.approx(0.013, abs=0.0001)
    assert gateway.metrics["gateway.upstreams_healthy_ratio"].value == 1.0
    assert gateway.metrics["gateway.in_flight_requests"].value == 21
    latency = gateway.metrics["gateway.p95_latency_seconds_lifetime"].value
    assert latency is not None and 1.3 < latency < 1.5
    assert gateway.metrics["gateway.failure_rate"].value_class == ValueClass.UNAVAILABLE


def test_gateway_collector_accepts_active_requests_alias(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://gateway.test")
    endpoint = config.config.spec.gateway[0]
    metrics_text = (FIXTURES / "gateway.metrics.txt").read_text().replace(
        "pai_gateway_in_flight_requests", "pai_gateway_active_requests"
    )
    with respx.mock(assert_all_called=False) as router:
        _gateway_routes(router, metrics_text=metrics_text)
        collection = GatewayCollector().collect([endpoint], NOW)
    gateway = collection.gateways[0]
    assert gateway.metrics["gateway.in_flight_requests"].value == 21


def test_gateway_collector_metrics_missing(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://gateway.test")
    endpoint = config.config.spec.gateway[0]
    with respx.mock(assert_all_called=False) as router:
        _gateway_routes(router, metrics_status=404)
        collection = GatewayCollector().collect([endpoint], NOW)
    assert collection.sources[0].status == CheckStatus.WARNING
    assert collection.gateways[0].metrics["gateway.failure_rate_lifetime"].value is None


def test_gateway_collector_malformed_metrics(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://gateway.test")
    endpoint = config.config.spec.gateway[0]
    with respx.mock(assert_all_called=False) as router:
        _gateway_routes(router, metrics_text="\x00not metrics")
        collection = GatewayCollector().collect([endpoint], NOW)
    assert collection.sources[0].status == CheckStatus.WARNING

def test_runtime_missing_models_is_zero_count_not_fabricated(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path, prometheus_url="http://runtime.test")
    endpoint = config.config.spec.inference[0]
    with respx.mock(assert_all_called=False) as router:
        router.get("http://runtime.test/runtime/health").mock(
            return_value=httpx.Response(200, json={"status": "ok"})
        )
        router.get("http://runtime.test/runtime/ready").mock(
            return_value=httpx.Response(200, json={"status": "ready"})
        )
        router.get("http://runtime.test/runtime/v1/models").mock(return_value=httpx.Response(404))
        router.get("http://runtime.test/runtime/metrics").mock(
            return_value=httpx.Response(200, text=(FIXTURES / "vllm.metrics.txt").read_text())
        )
        collection = RuntimeCollector().collect([endpoint], NOW)
    runtime = collection.runtimes[0]
    assert runtime.models == []
    assert runtime.metrics["runtime.models_count"].value is None
    assert runtime.metrics["runtime.models_count"].value_class == ValueClass.UNAVAILABLE
