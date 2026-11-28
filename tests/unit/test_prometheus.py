from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support import MockPrometheus, write_valid_config

from inference_capacity_diagnostics.collectors.metrics_text import (
    histogram_quantile,
    parse_metrics_text,
    summary_quantile,
)
from inference_capacity_diagnostics.collectors.prometheus import (
    PrometheusClient,
    PrometheusCollector,
    PrometheusError,
)
from inference_capacity_diagnostics.models import CheckStatus, ValueClass
from inference_capacity_diagnostics.queries import query_definitions

FIXTURES = Path(__file__).resolve().parents[2] / "examples" / "fixtures"
TEST_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_prometheus_response_fixtures() -> None:
    with MockPrometheus(raw_body=(TEST_FIXTURES / "prometheus-malformed.json").read_text()) as server:
        with PrometheusClient(server.url, 1.0) as client:
            with pytest.raises(PrometheusError) as malformed:
                client.query("up")
    assert malformed.value.kind == "malformed"

    with MockPrometheus(raw_body=(TEST_FIXTURES / "prometheus-api-error.json").read_text()) as server:
        with PrometheusClient(server.url, 1.0) as client:
            with pytest.raises(PrometheusError, match="parse error"):
                client.query("up")

    with MockPrometheus(raw_body=(TEST_FIXTURES / "prometheus-empty.json").read_text()) as server:
        with PrometheusClient(server.url, 1.0) as client:
            samples, nonfinite = client.query("up")
    assert samples == [] and nonfinite == 0

    with MockPrometheus(raw_body=(TEST_FIXTURES / "prometheus-partial.json").read_text()) as server:
        with PrometheusClient(server.url, 1.0) as client:
            samples, nonfinite = client.query("up")
    assert len(samples) == 1
    assert samples[0].value == 1.5
    assert nonfinite == 1


def test_prometheus_client_parses_vector() -> None:
    payload = json.loads((FIXTURES / "prometheus-series.json").read_text())
    sample = payload["series"]["gpu.utilization_percent"][0]
    with MockPrometheus(vector_result=[sample]) as server:
        with PrometheusClient(server.url, 1.0) as client:
            samples, nonfinite = client.query("DCGM_FI_DEV_GPU_UTIL")
    assert len(samples) == 1
    assert samples[0].value == 96.0
    assert samples[0].labels["modelName"] == "NVIDIA H100 80GB HBM3"
    assert nonfinite == 0


def test_prometheus_client_empty_result_is_empty_not_zero() -> None:
    with MockPrometheus() as server:
        with PrometheusClient(server.url, 1.0) as client:
            samples, nonfinite = client.query("up")
    assert samples == []
    assert nonfinite == 0


def test_prometheus_client_malformed_json() -> None:
    with MockPrometheus(raw_body="{not-json") as server:
        with PrometheusClient(server.url, 1.0) as client:
            with pytest.raises(PrometheusError) as excinfo:
                client.query("up")
    assert excinfo.value.kind == "malformed"
    assert "malformed JSON" in str(excinfo.value)


def test_prometheus_client_api_error() -> None:
    with MockPrometheus(api_error="parse error at char 1") as server:
        with PrometheusClient(server.url, 1.0) as client:
            with pytest.raises(PrometheusError) as excinfo:
                client.query("bad(")
    assert "parse error" in str(excinfo.value)


def test_prometheus_client_http_error() -> None:
    with MockPrometheus(status_code=503, raw_body="upstream unavailable") as server:
        with PrometheusClient(server.url, 1.0) as client:
            with pytest.raises(PrometheusError) as excinfo:
                client.query("up")
    assert excinfo.value.kind == "http"
    assert "503" in str(excinfo.value)


def test_prometheus_client_timeout() -> None:
    with MockPrometheus(delay=0.3) as server:
        with PrometheusClient(server.url, 0.05) as client:
            with pytest.raises(PrometheusError) as excinfo:
                client.query("up")
    assert excinfo.value.kind == "timeout"


def test_prometheus_client_query_range() -> None:
    rows = [
        [1700000000.0, "1.5"],
        [1700000060.0, "2.5"],
    ]
    with MockPrometheus(range_result=[{"metric": {"instance": "a"}, "values": rows}]) as server:
        with PrometheusClient(server.url, 1.0) as client:
            result = client.query_range("up", 1700000000, 1700000060, 60)
    assert len(result.series) == 1
    assert [sample.value for sample in result.series[0].samples] == [1.5, 2.5]


def test_nonfinite_prometheus_samples_are_unavailable() -> None:
    with MockPrometheus(vector_result=[{"labels": {}, "value": "NaN"}]) as server:
        with PrometheusClient(server.url, 1.0) as client:
            samples, nonfinite = client.query("histogram_quantile(0.95, x)")
    assert samples == []
    assert nonfinite == 1


def test_metrics_text_parsing_valid_and_invalid() -> None:
    text = (FIXTURES / "vllm.metrics.txt").read_text()
    parsed = parse_metrics_text(text)
    assert parsed.invalid_lines == 0
    assert parsed.value("vllm:num_requests_running") == 19
    assert parsed.value("vllm:gpu_cache_usage_perc") == pytest.approx(0.97)
    assert len(parsed.find("vllm:e2e_request_latency_seconds_bucket")) == 9


def test_metrics_text_nan_and_malformed_are_not_zero() -> None:
    parsed = parse_metrics_text(
        "good_metric 1\n"
        "bad_line_without_value\n"
        "nan_metric NaN\n"
        'label_metric{path="a\\"b"} 2.5\n'
    )
    assert parsed.value("good_metric") == 1
    assert parsed.value("nan_metric") is None
    assert parsed.nonfinite_samples == 1
    assert parsed.invalid_lines == 1
    assert parsed.value('label_metric{path="a\\"b"}') is None
    assert parsed.find("label_metric")[0].labels["path"] == 'a"b'


def test_histogram_quantile() -> None:
    parsed = parse_metrics_text(
        "\n".join(
            [
                'lat_bucket{le="0.5"} 50',
                'lat_bucket{le="1.0"} 90',
                'lat_bucket{le="2.0"} 100',
                'lat_bucket{le="+Inf"} 100',
            ]
        )
    )
    result = histogram_quantile(parsed, "lat", 0.95)
    assert result == pytest.approx(1.5)
    assert histogram_quantile(parsed, "absent", 0.95) is None


def test_summary_quantile() -> None:
    parsed = parse_metrics_text('duration{quantile="0.95"} 1200\n')
    assert summary_quantile(parsed, "duration", "0.95") == 1200
    assert summary_quantile(parsed, "duration", "0.5") is None


def test_prometheus_collector_builds_gpu_and_host_state(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path, prometheus_url="http://127.0.0.1:9")
    config = loaded.config
    definitions = query_definitions(config.spec)
    payload = json.loads((FIXTURES / "prometheus-series.json").read_text())["series"]

    def vector_for(promql: str):
        for definition in definitions:
            if definition.promql == promql:
                return payload.get(definition.key, [])
        return []

    with MockPrometheus(vector_result=vector_for) as server:
        spec = config.spec.model_copy(
            update={
                "prometheus": config.spec.prometheus.model_copy(
                    update={"url": server.url}
                )
            }
        )
        state, sources, gpus, hosts = PrometheusCollector().collect(
            spec, "2026-11-28T12:00:00Z"
        )
    assert sources[0].status in {CheckStatus.OK, CheckStatus.WARNING}
    assert state is not None
    assert state.reachable is True
    assert len(gpus) == 2
    assert gpus[0].metrics["gpu.temperature_c"].value == 82
    assert gpus[0].metrics["gpu.memory_free_ratio"].value_class == ValueClass.DERIVED
    assert gpus[0].metrics["gpu.model"].value == "NVIDIA H100 80GB HBM3"
    assert hosts and hosts[0].metric("host.cpu_utilization_ratio").value == pytest.approx(0.3575)
    assert state.query("runtime.vllm.output_tokens_per_second").aggregated() == 1610


def test_prometheus_collector_missing_series_is_unavailable(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    config = loaded.config
    with MockPrometheus(vector_result=[]) as server:
        spec = config.spec.model_copy(
            update={
                "prometheus": config.spec.prometheus.model_copy(update={"url": server.url})
            }
        )
        state, sources, gpus, hosts = PrometheusCollector().collect(
            spec, "2026-11-28T12:00:00Z"
        )
    assert gpus == []
    assert hosts == []
    assert state is not None
    query = state.query("gpu.utilization_percent")
    assert query is not None and not query.available
    assert sources[0].status == CheckStatus.OK
    assert "no series" in query.error


def test_prometheus_collector_connection_failure_and_partial_data(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path, prometheus_url="http://127.0.0.1:9")
    with MockPrometheus(raw_body="{bad", status_code=500) as server:
        spec = loaded.config.spec.model_copy(
            update={"prometheus": loaded.config.spec.prometheus.model_copy(update={"url": server.url})}
        )
        state, sources, gpus, hosts = PrometheusCollector().collect(
            spec, "2026-11-28T12:00:00Z"
        )
    assert sources[0].status == CheckStatus.ERROR
    assert state is not None and state.reachable is False
    assert gpus == []
