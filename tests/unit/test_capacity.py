from __future__ import annotations

from pathlib import Path

import pytest
from tests.support import (
    MockPrometheus,
    make_benchmark,
    make_runtime,
    make_snapshot,
    prom_query,
    write_valid_config,
)

from inference_capacity_diagnostics.capacity import build_capacity_report
from inference_capacity_diagnostics.collectors.prometheus import RangeResult, RangeSeries
from inference_capacity_diagnostics.models import PromSample, ValueClass


def build(tmp_path: Path, snapshot=None, benchmark=None):
    loaded = write_valid_config(tmp_path)
    snapshot = snapshot or make_snapshot()
    return loaded, build_capacity_report(
        loaded, snapshot, benchmark, range_results={}
    )


def test_no_benchmark_is_unavailable_and_does_not_claim_capacity(tmp_path: Path) -> None:
    _, report = build(tmp_path, benchmark=None)
    assert report.estimation.status == "unavailable"
    assert "No benchmark file supplied" in report.estimation.reason
    assert report.estimation.additional_output_tokens_per_second is None
    assert "capacity_estimation: unavailable" in report.estimation.statement
    assert report.current


def test_compatible_benchmark_estimate_has_conditions_and_uncertainty(tmp_path: Path) -> None:
    benchmark = make_benchmark(tmp_path)
    _, report = build(tmp_path, benchmark=benchmark)
    estimate = report.estimation
    assert estimate.status == "available"
    assert estimate.benchmark_id and estimate.benchmark_id.startswith("bench_")
    assert estimate.benchmark_source
    assert estimate.method and "validated-benchmark-headroom-v1" in estimate.method
    assert estimate.conditions["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert estimate.conditions["revision"] == "main"
    assert estimate.conditions["runtime_version"] == "0.6.3"
    assert estimate.conditions["gpu_count"] == 2
    assert estimate.confidence is not None
    assert estimate.confidence.level == "medium"  # config cap downgrades benchmark high
    assert estimate.confidence.uncertainty
    assert "not guaranteed" in estimate.statement
    assert any("Extrapolation" in item for item in estimate.limitations)
    assert estimate.additional_output_tokens_per_second is not None
    assert estimate.additional_output_tokens_per_second.value == pytest.approx(240.0)
    assert estimate.additional_output_tokens_per_second.value_class == ValueClass.ESTIMATED
    assert estimate.additional_requests_per_second is not None
    assert estimate.additional_requests_per_second.value == pytest.approx(0.6)
    assert estimate.additional_concurrent_requests is not None
    assert estimate.additional_concurrent_requests.value == pytest.approx(9.0)
    assert all(
        item.status in {"ok", "warning"} for item in estimate.compatibility
    )
    assert any(item.status == "warning" for item in estimate.compatibility)
    assert report.historical_throughput  # present, even if unavailable without range data
    assert report.current


def test_incompatible_engine_is_refused(tmp_path: Path) -> None:
    benchmark = make_benchmark(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(engine="sglang")])
    _, report = build(tmp_path, snapshot=snapshot, benchmark=benchmark)
    estimate = report.estimation
    assert estimate.status == "refused"
    assert "no configured runtime uses engine" in estimate.reason
    assert estimate.additional_output_tokens_per_second is None
    assert estimate.confidence is not None
    assert estimate.confidence.uncertainty
    assert "refused" in estimate.statement


def test_incompatible_gpu_model_is_refused(tmp_path: Path) -> None:
    benchmark = make_benchmark(
        tmp_path,
        lambda payload: payload["spec"]["hardware"].update({"gpu_model": "NVIDIA A100-SXM4-80GB"}),
    )
    _, report = build(tmp_path, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "GPU model" in report.estimation.reason


def test_incompatible_gpu_count_is_refused(tmp_path: Path) -> None:
    benchmark = make_benchmark(
        tmp_path,
        lambda payload: payload["spec"]["hardware"].update({"gpu_count": 4}),
    )
    _, report = build(tmp_path, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "GPU count" in report.estimation.reason


def test_unvalidated_benchmark_is_refused(tmp_path: Path) -> None:
    benchmark = make_benchmark(
        tmp_path,
        lambda payload: payload["spec"]["validation"].update({"status": "unvalidated"}),
    )
    _, report = build(tmp_path, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "not validated" in report.estimation.reason


def test_unsaturated_benchmark_is_refused(tmp_path: Path) -> None:
    benchmark = make_benchmark(
        tmp_path,
        lambda payload: payload["spec"]["measurements"].update({"saturated": False}),
    )
    _, report = build(tmp_path, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "not saturated" in report.estimation.reason


def test_model_revision_mismatch_is_refused(tmp_path: Path) -> None:
    benchmark = make_benchmark(
        tmp_path,
        lambda payload: payload["spec"]["model"].update({"revision": "v2"}),
    )
    _, report = build(tmp_path, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "model/revision" in report.estimation.reason


def test_missing_runtime_version_is_refused(tmp_path: Path) -> None:
    snapshot = make_snapshot(runtimes=[make_runtime(version=None)])
    benchmark = make_benchmark(tmp_path)
    _, report = build(tmp_path, snapshot=snapshot, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "runtime version" in report.estimation.reason


def test_missing_current_throughput_yields_unavailable_not_estimate(tmp_path: Path) -> None:
    snapshot = make_snapshot()
    snapshot.prometheus.queries["runtime.vllm.output_tokens_per_second"] = prom_query(
        "runtime.vllm.output_tokens_per_second", None
    )
    benchmark = make_benchmark(tmp_path)
    _, report = build(tmp_path, snapshot=snapshot, benchmark=benchmark)
    estimate = report.estimation
    assert estimate.status == "unavailable"
    assert estimate.additional_output_tokens_per_second is not None
    assert estimate.additional_output_tokens_per_second.value_class == ValueClass.UNAVAILABLE
    assert "current measured output throughput" in estimate.reason.lower()
    assert estimate.confidence is not None


def test_missing_benchmark_file_is_refused(tmp_path: Path) -> None:
    _, report = build(tmp_path, benchmark=tmp_path / "absent.json")
    assert report.estimation.status == "refused"
    assert "not found" in report.estimation.reason


def test_current_throughput_above_benchmark_is_refused(tmp_path: Path) -> None:
    snapshot = make_snapshot()
    snapshot.prometheus.queries["runtime.vllm.output_tokens_per_second"] = prom_query(
        "runtime.vllm.output_tokens_per_second", 2000.0
    )
    benchmark = make_benchmark(tmp_path)
    _, report = build(tmp_path, snapshot=snapshot, benchmark=benchmark)
    assert report.estimation.status == "refused"
    assert "exceeds" in report.estimation.reason


def test_capacity_values_include_provenance_and_window(tmp_path: Path) -> None:
    benchmark = make_benchmark(tmp_path)
    loaded, _ = build(tmp_path, benchmark=benchmark)
    throughput = RangeSeries(
        labels={"job": "vllm"},
        samples=[
            PromSample(labels={}, value=1500.0 + index, timestamp=1700000000 + index * 60)
            for index in range(61)
        ],
    )
    latency = RangeSeries(
        labels={"job": "vllm"},
        samples=[
            PromSample(labels={}, value=0.9 + index * 0.001, timestamp=1700000000 + index * 60)
            for index in range(61)
        ],
    )
    failure = RangeSeries(
        labels={"job": "gateway"},
        samples=[
            PromSample(labels={}, value=0.01 + index * 0.0001, timestamp=1700000000 + index * 60)
            for index in range(61)
        ],
    )
    report = build_capacity_report(
        loaded,
        make_snapshot(),
        benchmark,
        range_results={
            "runtime.vllm.output_tokens_per_second": RangeResult(series=[throughput]),
            "runtime.vllm.p95_latency_seconds": RangeResult(series=[latency]),
            "gateway.failure_rate": RangeResult(series=[failure]),
        },
    )
    historical = report.historical_throughput[0]
    assert historical.value_class == ValueClass.DERIVED
    assert historical.sample_count == 61
    assert historical.window == "1h"
    assert historical.query
    assert report.latency_trend is not None
    assert report.latency_trend.direction == "rising"
    assert report.failure_trend is not None
    assert report.failure_trend.direction == "rising"
    assert report.failure_trend.mean is not None


def test_capacity_range_http_failure_is_unavailable_with_reason(tmp_path: Path) -> None:
    with MockPrometheus(status_code=503, raw_body="prometheus overloaded") as server:
        loaded = write_valid_config(tmp_path, prometheus_url=server.url)
        report = build_capacity_report(loaded, make_snapshot(), None)

    historical = report.historical_throughput[0]
    assert historical.value_class == ValueClass.UNAVAILABLE
    assert historical.value is None
    assert historical.note is not None and "503" in historical.note
    assert report.latency_trend is not None
    assert report.latency_trend.value_class == ValueClass.UNAVAILABLE
    assert report.latency_trend.note is not None and "503" in report.latency_trend.note
    assert report.failure_trend is not None
    assert report.failure_trend.value_class == ValueClass.UNAVAILABLE
