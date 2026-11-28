from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from tests.support import (
    NOW,
    derived,
    make_benchmark,
    make_host,
    make_runtime,
    make_snapshot,
    write_valid_config,
)

from inference_capacity_diagnostics.capacity import build_capacity_report
from inference_capacity_diagnostics.checks import build_checks
from inference_capacity_diagnostics.diagnostics import run_diagnostics
from inference_capacity_diagnostics.models import ReportKind, SourceStatus, SourceType, ValueClass
from inference_capacity_diagnostics.reports import (
    build_report,
    render_html,
    render_json,
    render_markdown,
    render_terminal,
    write_html_report,
    write_markdown_report,
)
from inference_capacity_diagnostics.utils import redact_text, redact_url


def make_check_report(tmp_path: Path):
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(queue=2)])
    runtime = snapshot.runtimes[0].model_copy(deep=True)
    runtime.metrics["runtime.failure_rate_lifetime"] = derived(
        0.001, "runtime:vllm-main", SourceType.RUNTIME, unit="ratio"
    )
    snapshot.runtimes = [runtime]
    checks = build_checks(loaded.config.spec, snapshot)
    return loaded, snapshot, build_report(ReportKind.CHECK, loaded, snapshot, checks=checks)


def test_json_report_is_stable_and_has_provenance(tmp_path: Path) -> None:
    loaded, snapshot, report = make_check_report(tmp_path)
    payload = json.loads(render_json(report))
    assert payload["schema_version"] == "1.0"
    assert payload["tool_name"] == "inference-capacity-diagnostics"
    assert payload["tool_version"] == "0.1.0"
    assert payload["kind"] == "check"
    assert payload["overall_status"] in {"ok", "warning", "unknown"}
    assert payload["data_provenance"]
    assert payload["sources"]
    assert payload["checks"]
    assert payload["metrics"]
    assert payload["summary"]["checks_total"] == len(payload["checks"])
    for check in payload["checks"]:
        assert check["source"]
        assert "measured" in check
        assert check["value_class"] in {"measured", "derived", "estimated", "unavailable"}
    assert payload["capacity"] is None


def test_missing_metric_is_unavailable_json_not_zero(tmp_path: Path) -> None:
    loaded, snapshot, report = make_check_report(tmp_path)
    # Replace the GPU temperature observation with an explicitly unavailable metric.
    broken = snapshot.gpus[0].model_copy(deep=True)
    broken.metrics["gpu.temperature_c"] = broken.metrics["gpu.temperature_c"].model_copy(
        update={
            "value": None,
            "value_class": ValueClass.UNAVAILABLE,
            "note": "missing",
            "sample_count": None,
        }
    )
    snapshot.gpus = [broken, *snapshot.gpus[1:]]
    report2 = build_report(
        ReportKind.CHECK,
        loaded,
        snapshot,
        checks=build_checks(loaded.config.spec, snapshot),
    )
    assert any(
        item.key == "gpu.temperature_c"
        and item.value is None
        and item.value_class == ValueClass.UNAVAILABLE
        for item in report2.metrics
    )


def test_html_report_is_self_contained(tmp_path: Path) -> None:
    loaded, snapshot, report = make_check_report(tmp_path)
    html = render_html(report)
    assert "<!doctype html>" in html
    assert "<style>" in html
    assert "<script" not in html.lower()
    assert "<link" not in html.lower()
    assert "http-equiv" not in html.lower()
    assert "Health checks" in html
    assert "data-provenance" not in html
    output = tmp_path / "nested" / "report.html"
    written = write_html_report(report, output)
    assert written == output
    assert output.exists()
    assert "<!doctype html>" in output.read_text(encoding="utf-8")


def test_html_capacity_report_marks_estimates(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot()
    benchmark = make_benchmark(tmp_path)
    checks = build_checks(loaded.config.spec, snapshot)
    diagnostics = run_diagnostics(loaded.config.spec, snapshot)
    capacity = build_capacity_report(loaded, snapshot, benchmark, range_results={})
    report = build_report(
        ReportKind.CAPACITY,
        loaded,
        snapshot,
        checks=checks,
        diagnostics=diagnostics,
        capacity=capacity,
    )
    payload = json.loads(render_json(report))
    assert payload["capacity"]["estimation"]["status"] == "available"
    assert payload["capacity"]["estimation"]["additional_output_tokens_per_second"]["value_class"] == "estimated"
    html = render_html(report)
    assert "Capacity estimation" in html
    assert "estimated" in html
    assert "Additional workload capacity" in html


def test_terminal_report_contains_colour_coded_statuses_and_provenance(tmp_path: Path) -> None:
    loaded, snapshot, report = make_check_report(tmp_path)
    console = Console(record=True, width=180, force_terminal=False)
    render_terminal(report, console)
    text = console.export_text()
    assert "inference-capacity-diagnostics" in text
    assert "overall:" in text
    assert "Health checks" in text
    assert "measured" in text
    assert "derived" in text
    assert "metric records" in text
    assert "Limitations and provenance" in text


def test_report_shows_source_status_and_missing_sources(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[],
        runtimes=[],
        gateways=[],
        prometheus=False,
        sources=[
            SourceStatus(
                name="prometheus",
                type=SourceType.PROMETHEUS,
                target="http://prometheus.test",
                status="error",  # type: ignore[arg-type]
                message="connection refused",
                checked_at=NOW,
            )
        ],
    )
    report = build_report(ReportKind.CHECK, loaded, snapshot, checks=build_checks(loaded.config.spec, snapshot))
    payload = json.loads(render_json(report))
    assert payload["summary"]["critical_sources_missing"]
    assert payload["overall_status"] == "unknown"
    assert payload["exit_code"] == 4


def test_redaction_helpers() -> None:
    redacted = redact_url("https://user:secret@prom.example:9090/api?token=abc&safe=ok#frag")
    assert "user" not in redacted
    assert "secret" not in redacted
    assert "abc" not in redacted
    assert "safe=ok" in redacted
    assert "#frag" not in redacted
    assert "REDACTED" in redacted
    text = redact_text("failed https://user:pw@host/x?api_key=topsecret Bearer abc.def")
    assert "pw" not in text
    assert "topsecret" not in text
    assert "abc.def" not in text
    assert "Bearer REDACTED" in text


def test_report_redacts_prometheus_url_credentials(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path, prometheus_url="http://prometheus.test")
    snapshot = make_snapshot()
    snapshot.prometheus.url = "http://REDACTED@prometheus.test:9090/path?token=REDACTED"
    report = build_report(ReportKind.CHECK, loaded, snapshot, checks=[])
    payload = render_json(report)
    assert "secret" not in payload
    assert "REDACTED" in payload


def test_markdown_capacity_report_includes_evidence_and_classes(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot()
    benchmark = make_benchmark(tmp_path)
    checks = build_checks(loaded.config.spec, snapshot)
    diagnostics = run_diagnostics(loaded.config.spec, snapshot)
    capacity = build_capacity_report(loaded, snapshot, benchmark, range_results={})
    report = build_report(
        ReportKind.CAPACITY,
        loaded,
        snapshot,
        checks=checks,
        diagnostics=diagnostics,
        capacity=capacity,
    )
    markdown = render_markdown(report)
    assert markdown.startswith("# Inference diagnostics — capacity report")
    assert "- **Mode:** live" in markdown
    assert "**Overall status:**" in markdown
    assert "## Summary" in markdown
    assert "## Value provenance" in markdown
    assert "## Sources" in markdown
    assert "## Health checks" in markdown
    assert "## Diagnostics" in markdown
    assert "## Capacity" in markdown
    assert "### Capacity estimation: available" in markdown
    assert "### Benchmark compatibility" in markdown
    assert "### Benchmark evidence" in markdown
    assert "### Additional workload capacity (estimated)" in markdown
    assert "### Current capacity evidence" in markdown
    assert "### Historical throughput" in markdown
    assert "## Metric records" in markdown
    assert "No external assets are loaded." in markdown
    for value_class in ("measured", "derived", "estimated", "unavailable"):
        assert f"| {value_class} |" in markdown
    assert "| unavailable |" in markdown
    output = tmp_path / "nested" / "report.md"
    written = write_markdown_report(report, output)
    assert written == output
    assert output.read_text(encoding="utf-8") == markdown


def test_markdown_escapes_html_and_table_separators(tmp_path: Path) -> None:
    _, _, report = make_check_report(tmp_path)
    report = report.model_copy(deep=True)
    report.checks[0].message = "pipe | value <script>alert('x')</script>"
    report.checks[0].source = "source|one"
    report.sources[0].message = "line one\nline two & <b>bold</b>"
    markdown = render_markdown(report)
    assert "<script>" not in markdown
    assert "&lt;script&gt;" in markdown
    assert "pipe \\| value" in markdown
    assert "source\\|one" in markdown
    assert "line one <br> line two &amp; &lt;b&gt;bold&lt;/b&gt;" in markdown


def test_markdown_empty_and_partial_reports(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path, nodes=False, inference=False, gateway=False)
    snapshot = make_snapshot(
        gpus=[],
        runtimes=[],
        gateways=[],
        hosts=[],
        prometheus=False,
        sources=[],
    )
    report = build_report(ReportKind.CHECK, loaded, snapshot, checks=[])
    markdown = render_markdown(report)
    assert "**Overall status:** unknown" in markdown
    assert "No sources were collected." in markdown
    assert "No health checks were produced." in markdown
    assert "No diagnostics were triggered." in markdown
    assert "No capacity evidence was collected for this report." in markdown
    assert "No metric records were collected." in markdown

    capacity = build_capacity_report(loaded, snapshot, None, range_results={})
    report = build_report(
        ReportKind.CAPACITY, loaded, snapshot, capacity=capacity, checks=[]
    )
    markdown = render_markdown(report)
    assert "### Capacity estimation: unavailable" in markdown
    assert "No benchmark measurements were supplied." in markdown
    assert "No additional capacity was estimated." in markdown
    assert "| unavailable |" in markdown


def test_markdown_redacts_credentials_and_never_contains_prompt_text(tmp_path: Path) -> None:
    _, _, report = make_check_report(tmp_path)
    report = report.model_copy(deep=True)
    report.metrics[0].note = (
        "failed https://user:swordfish@example.test/run?token=blazesecret "
        "Authorization: Bearer deadbeef"
    )
    markdown = render_markdown(report)
    assert "swordfish" not in markdown
    assert "blazesecret" not in markdown
    assert "deadbeef" not in markdown
    assert "REDACTED" in markdown
    assert "prompt" not in markdown.lower()


def test_host_metric_metadata_in_report(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(hosts=[make_host()], runtimes=[make_runtime(queue=2)])
    report = build_report(ReportKind.CHECK, loaded, snapshot, checks=[])
    host_records = [item for item in report.metrics if item.entity.startswith("host:")]
    assert host_records
    assert any(item.key == "host.disk_free_ratio" for item in host_records)