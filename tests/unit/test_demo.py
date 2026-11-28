from __future__ import annotations

import json
from pathlib import Path

from inference_capacity_diagnostics.config import load_config
from inference_capacity_diagnostics.demo import run_demo
from inference_capacity_diagnostics.models import RunMode


def test_demo_produces_labelled_offline_reports(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    artifacts = run_demo(output)
    assert artifacts.output_dir == output.resolve()
    for name in (
        "README.md",
        "config.yaml",
        "benchmark.json",
        "report.json",
        "report.html",
        "report.md",
        "fixtures/prometheus_series.json",
        "fixtures/prometheus_ranges.json",
        "fixtures/runtime_vllm_metrics.txt",
        "fixtures/gateway_metrics.txt",
    ):
        assert (output / name).is_file(), name
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "demo"
    assert payload["kind"] == "capacity"
    assert "SYNTHETIC DEMO FIXTURE" in payload["data_provenance"]
    assert "no value is a live measurement" in payload["data_provenance"].lower()
    assert payload["overall_status"] in {"ok", "warning"}
    assert payload["capacity"]["estimation"]["status"] == "available"
    assert payload["capacity"]["estimation"]["additional_output_tokens_per_second"]["value_class"] == "estimated"
    assert payload["capacity"]["historical_throughput"][0]["sample_count"] == 61
    html = artifacts.html_path.read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO FIXTURE" in html
    assert "no value is a live measurement" in html.lower()
    assert "<script" not in html.lower()
    markdown = artifacts.markdown_path.read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO FIXTURE" in markdown
    assert "NOT A LIVE MEASUREMENT" in markdown
    assert "### Capacity estimation: available" in markdown
    assert artifacts.report.mode == RunMode.DEMO


def test_demo_config_and_benchmark_are_valid(tmp_path: Path) -> None:
    artifacts = run_demo(tmp_path / "demo")
    loaded = load_config(artifacts.config_path, environ={})
    assert loaded.config.metadata.name == "demo-h100-cluster"
    assert loaded.config.spec.capacity.benchmark_file == "benchmark.json"
    benchmark = json.loads(artifacts.benchmark_path.read_text(encoding="utf-8"))
    assert benchmark["spec"]["validation"]["status"] == "validated"
    assert "synthetic" in benchmark["spec"]["source"].lower()