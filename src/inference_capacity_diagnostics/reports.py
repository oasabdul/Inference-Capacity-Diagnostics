"""Terminal, JSON, self-contained HTML, and Markdown report rendering."""

from __future__ import annotations

import html
import json
from pathlib import Path

from jinja2 import Environment, select_autoescape
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .checks import critical_sources_missing, report_exit_code, summarize_checks
from .config import LoadedConfig
from .diagnostics import DiagnosticsResult
from .models import (
    CapacityReport,
    CheckResult,
    CheckStatus,
    Diagnostic,
    DiagnosticsReport,
    HistoryReport,
    MetricRecord,
    ReportKind,
    ReportSummary,
    RunMode,
    Severity,
    Snapshot,
    SourceStatus,
    SourceType,
    ValueClass,
)
from .utils import redact_text


def build_report(
    kind: ReportKind,
    loaded: LoadedConfig,
    snapshot: Snapshot,
    *,
    checks: list[CheckResult] | None = None,
    diagnostics: DiagnosticsResult | None = None,
    capacity: CapacityReport | None = None,
    history: HistoryReport | None = None,
) -> DiagnosticsReport:
    check_list = checks or []
    diagnostic_list = diagnostics.diagnostics if diagnostics else []
    missing = critical_sources_missing(loaded.config.spec, snapshot) if kind != ReportKind.HISTORY else []
    overall = _overall(kind, check_list, diagnostic_list, snapshot.sources, missing, history)
    summary = _summary(
        check_list,
        snapshot.sources,
        diagnostic_list,
        missing,
        diagnostics,
    )
    metrics = _flatten_metrics(snapshot)
    provenance = _provenance(snapshot.mode)
    limitations = list(snapshot.limitations)
    if capacity is not None:
        limitations.extend(capacity.limitations)
    if history is not None:
        limitations.extend(history.notes)
    return DiagnosticsReport(
        kind=kind,
        tool_version=_version(),
        generated_at=snapshot.generated_at,
        config_name=loaded.config.metadata.name,
        config_source=str(loaded.path),
        mode=snapshot.mode,
        data_provenance=provenance,
        overall_status=overall,
        exit_code=report_exit_code(overall),
        summary=summary,
        sources=snapshot.sources,
        checks=check_list,
        diagnostics=diagnostic_list,
        metrics=metrics,
        capacity=capacity,
        history=history,
        limitations=limitations,
        warnings=snapshot.warnings,
    )


def build_health_report(
    loaded: LoadedConfig,
    snapshot: Snapshot,
    checks: list[CheckResult] | None = None,
) -> DiagnosticsReport:
    source_statuses = [source.status for source in snapshot.sources]
    overall = _health_overall(source_statuses)
    diagnostic_list: list[Diagnostic] = []
    missing = []
    summary = _summary(checks or [], snapshot.sources, diagnostic_list, missing, None)
    return DiagnosticsReport(
        kind=ReportKind.HEALTH,
        tool_version=_version(),
        generated_at=snapshot.generated_at,
        config_name=loaded.config.metadata.name,
        config_source=str(loaded.path),
        mode=snapshot.mode,
        data_provenance=_provenance(snapshot.mode),
        overall_status=overall,
        exit_code=report_exit_code(overall),
        summary=summary,
        sources=snapshot.sources,
        checks=checks or [],
        diagnostics=[],
        metrics=_flatten_metrics(snapshot),
        limitations=snapshot.limitations,
        warnings=snapshot.warnings,
    )


def _health_overall(statuses: list[CheckStatus]) -> CheckStatus:
    if not statuses:
        return CheckStatus.UNKNOWN
    if any(status in {CheckStatus.ERROR, CheckStatus.UNKNOWN} for status in statuses):
        return CheckStatus.UNKNOWN
    if any(status == CheckStatus.WARNING for status in statuses):
        return CheckStatus.WARNING
    return CheckStatus.OK


def _overall(
    kind: ReportKind,
    checks: list[CheckResult],
    diagnostics: list[Diagnostic],
    sources: list[SourceStatus],
    missing: list[str],
    history: HistoryReport | None,
) -> CheckStatus:
    if kind == ReportKind.HISTORY:
        return history.overall_status if history else CheckStatus.UNKNOWN
    base = summarize_checks(checks, sources, missing)
    if base == CheckStatus.ERROR:
        return CheckStatus.ERROR
    if any(item.severity == Severity.CRITICAL for item in diagnostics):
        return CheckStatus.ERROR
    if missing:
        return CheckStatus.UNKNOWN
    if base == CheckStatus.WARNING or any(
        item.severity == Severity.WARNING for item in diagnostics
    ):
        return CheckStatus.WARNING
    if base == CheckStatus.UNKNOWN or any(
        item.severity == Severity.UNKNOWN for item in diagnostics
    ):
        return CheckStatus.UNKNOWN
    return CheckStatus.OK


def _summary(
    checks: list[CheckResult],
    sources: list[SourceStatus],
    diagnostics: list[Diagnostic],
    missing: list[str],
    diagnostics_result: DiagnosticsResult | None,
) -> ReportSummary:
    return ReportSummary(
        checks_total=len(checks),
        checks_ok=sum(1 for check in checks if check.status == CheckStatus.OK),
        checks_warning=sum(1 for check in checks if check.status == CheckStatus.WARNING),
        checks_error=sum(1 for check in checks if check.status == CheckStatus.ERROR),
        checks_unknown=sum(1 for check in checks if check.status == CheckStatus.UNKNOWN),
        diagnostics_total=len(diagnostics),
        diagnostics_critical=sum(
            1 for item in diagnostics if item.severity == Severity.CRITICAL
        ),
        diagnostics_warning=sum(
            1 for item in diagnostics if item.severity == Severity.WARNING
        ),
        sources_total=len(sources),
        sources_ok=sum(1 for source in sources if source.status == CheckStatus.OK),
        sources_warning=sum(
            1 for source in sources if source.status == CheckStatus.WARNING
        ),
        sources_error=sum(1 for source in sources if source.status == CheckStatus.ERROR),
        sources_unknown=sum(
            1 for source in sources if source.status == CheckStatus.UNKNOWN
        ),
        critical_sources_missing=missing,
        rules_evaluated=diagnostics_result.rules_evaluated if diagnostics_result else 0,
        rules_triggered=diagnostics_result.rules_triggered if diagnostics_result else 0,
        rules_not_evaluable=diagnostics_result.rules_not_evaluable
        if diagnostics_result
        else 0,
    )


def _version() -> str:
    from . import __version__

    return __version__


def _provenance(mode: RunMode) -> str:
    if mode == RunMode.DEMO:
        return (
            "SYNTHETIC DEMO FIXTURE: values are bundled sample data served by a local mock "
            "HTTP server and a sample benchmark file. No value is a live measurement."
        )
    if mode == RunMode.FIXTURE:
        return "FIXTURE DATA: bundled sample data, not a live measurement."
    return "Live collection from configured sources; every value retains its provenance label."


def _flatten_metrics(snapshot: Snapshot) -> list[MetricRecord]:
    metrics: list[MetricRecord] = []

    def add(key: str, entity: str, metric) -> None:
        metrics.append(
            MetricRecord(
                key=key,
                entity=entity,
                unit=metric.unit,
                value=metric.value,
                value_class=metric.value_class,
                source=metric.source.label,
                source_type=metric.source.type,
                query=metric.source.query,
                sample_count=metric.sample_count,
                observed_at=metric.observed_at,
                note=metric.note,
            )
        )

    for gpu in snapshot.gpus:
        for key, metric in gpu.metrics.items():
            add(key, gpu.entity, metric)
    for host in snapshot.hosts:
        for key, metric in host.metrics.items():
            add(key, f"host:{host.name}", metric)
    for runtime in snapshot.runtimes:
        for key, metric in runtime.metrics.items():
            add(key, f"runtime:{runtime.name}", metric)
        for probe_name, probe in runtime.probes.items():
            metrics.append(
                MetricRecord(
                    key=f"probe.runtime.{probe_name}",
                    entity=f"runtime:{runtime.name}",
                    value=probe.http_status,
                    value_class=ValueClass.MEASURED
                    if probe.http_status is not None
                    else ValueClass.UNAVAILABLE,
                    source=f"runtime:{runtime.name}",
                    source_type=SourceType.RUNTIME,
                    sample_count=1 if probe.http_status is not None else 0,
                    observed_at=probe.checked_at,
                    note=probe.error,
                )
            )
    for gateway in snapshot.gateways:
        for key, metric in gateway.metrics.items():
            add(key, f"gateway:{gateway.name}", metric)
        for probe_name, probe in gateway.probes.items():
            metrics.append(
                MetricRecord(
                    key=f"probe.gateway.{probe_name}",
                    entity=f"gateway:{gateway.name}",
                    value=probe.http_status,
                    value_class=ValueClass.MEASURED
                    if probe.http_status is not None
                    else ValueClass.UNAVAILABLE,
                    source=f"gateway:{gateway.name}",
                    source_type=SourceType.GATEWAY,
                    sample_count=1 if probe.http_status is not None else 0,
                    observed_at=probe.checked_at,
                    note=probe.error,
                )
            )
    if snapshot.prometheus is not None:
        for key, query in snapshot.prometheus.queries.items():
            value = query.aggregated()
            value_class = (
                query.value_class
                if value is not None and not query.error
                else ValueClass.UNAVAILABLE
            )
            metrics.append(
                MetricRecord(
                    key=f"prometheus.{key}",
                    entity="prometheus",
                    unit=query.unit,
                    value=value,
                    value_class=value_class,
                    source=f"prometheus | {snapshot.prometheus.url}",
                    source_type=SourceType.PROMETHEUS,
                    query=query.promql,
                    sample_count=query.sample_count,
                    observed_at=snapshot.generated_at,
                    note=query.error,
                )
            )
    return sorted(metrics, key=lambda item: (item.entity, item.key))


def render_json(report: BaseModel, *, indent: int = 2) -> str:
    return json.dumps(report.model_dump(mode="json"), indent=indent, ensure_ascii=False)


_STATUS_STYLES = {
    CheckStatus.OK: "green",
    CheckStatus.WARNING: "yellow",
    CheckStatus.ERROR: "bold red",
    CheckStatus.UNKNOWN: "dim cyan",
}

_VALUE_STYLES = {
    ValueClass.MEASURED: "green",
    ValueClass.DERIVED: "cyan",
    ValueClass.ESTIMATED: "magenta",
    ValueClass.UNAVAILABLE: "dim",
}

_SEVERITY_STYLES = {
    Severity.CRITICAL: "bold red",
    Severity.WARNING: "yellow",
    Severity.INFO: "cyan",
    Severity.UNKNOWN: "dim cyan",
}


def _status_text(status: CheckStatus) -> Text:
    return Text(status.value, style=_STATUS_STYLES[status])


def _value_class_text(value_class: ValueClass) -> Text:
    return Text(value_class.value, style=_VALUE_STYLES[value_class])


def _format_value(value: object, unit: str = "") -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        formatted = f"{value:.3f}".rstrip("0").rstrip(".")
        return f"{formatted} {unit}".strip()
    if isinstance(value, int):
        return f"{value} {unit}".strip()
    text = str(value)
    if len(text) > 100:
        text = text[:97] + "..."
    return f"{text} {unit}".strip()


def _compact_source(source: str, limit: int = 54) -> str:
    short = source.split(" | query=", 1)[0]
    short = short.split(" | ", 1)[0]
    return short if len(short) <= limit else short[: limit - 1] + "…"


def render_terminal(report: DiagnosticsReport, console: Console) -> None:
    console.print(
        f"[bold]inference-capacity-diagnostics {report.tool_version}[/bold] · "
        f"{report.kind.value} report"
    )
    console.print(
        f"config [bold]{report.config_name}[/bold] · mode {report.mode.value} · "
        f"generated {report.generated_at}"
    )
    if report.mode == RunMode.DEMO:
        console.print(
            Panel(
                report.data_provenance,
                title="DEMO — SYNTHETIC FIXTURES",
                border_style="magenta",
            )
        )
    else:
        console.print(f"[dim]{report.data_provenance}[/dim]")
    console.print(
        "overall: "
        + _status_text(report.overall_status).markup
        + f" · exit code {report.exit_code}"
    )

    summary = report.summary
    summary_table = Table(title="Summary", show_header=True, header_style="bold")
    summary_table.add_column("Checks")
    summary_table.add_column("Diagnostics")
    summary_table.add_column("Sources")
    summary_table.add_row(
        f"{summary.checks_total} total · {summary.checks_error} error · "
        f"{summary.checks_warning} warning · {summary.checks_unknown} unknown",
        f"{summary.diagnostics_total} total · {summary.diagnostics_critical} critical · "
        f"{summary.diagnostics_warning} warning",
        f"{summary.sources_total} total · {summary.sources_error} error · "
        f"{summary.sources_warning} warning · {summary.sources_unknown} unknown",
    )
    console.print(summary_table)
    if summary.critical_sources_missing:
        console.print(
            Panel(
                "\n".join(f"• {item}" for item in summary.critical_sources_missing),
                title="Critical sources missing",
                border_style="cyan",
            )
        )
    if report.kind != ReportKind.HISTORY:
        _terminal_sources(report.sources, console)
    if report.kind == ReportKind.HISTORY and report.history is not None:
        _terminal_history(report.history, console)
    if report.checks and report.kind != ReportKind.HISTORY:
        _terminal_checks(report.checks, console)
    if report.diagnostics:
        _terminal_diagnostics(report.diagnostics, console)
    if report.capacity is not None:
        _terminal_capacity(report.capacity, console)
    if report.history is not None and report.kind == ReportKind.HISTORY:
        console.print(
            f"[dim]{report.history.method} · insufficient_data={report.history.insufficient_data}[/dim]"
        )
    if report.warnings:
        console.print(
            Panel(
                "\n".join(f"• {warning}" for warning in report.warnings),
                title="Collection warnings",
                border_style="yellow",
            )
        )
    console.print(
        Panel(
            "\n".join(f"• {item}" for item in report.limitations),
            title="Limitations and provenance",
            border_style="dim",
        )
    )
    if report.kind not in {ReportKind.HISTORY}:
        console.print(
            f"[dim]{len(report.metrics)} metric records; use --json for the full machine-readable "
            "report or --html for a self-contained file.[/dim]"
        )


def _terminal_sources(sources: list[SourceStatus], console: Console) -> None:
    if not sources:
        console.print(Panel("No sources were collected.", title="Sources", border_style="dim"))
        return
    table = Table(title="Sources", show_header=True, header_style="bold")
    table.add_column("Source")
    table.add_column("Type")
    table.add_column("Status")
    table.add_column("Message")
    for source in sources:
        table.add_row(
            source.name,
            source.type.value,
            _status_text(source.status).markup,
            source.message,
        )
    console.print(table)


def _terminal_checks(checks: list[CheckResult], console: Console) -> None:
    table = Table(title="Health checks", show_header=True, header_style="bold")
    table.add_column("Status")
    table.add_column("Check")
    table.add_column("Category")
    table.add_column("Message")
    table.add_column("Value")
    table.add_column("Class")
    table.add_column("Source")
    for check in checks:
        table.add_row(
            _status_text(check.status).markup,
            check.id,
            check.category,
            check.message,
            _format_value(check.value),
            _value_class_text(check.value_class).markup,
            _compact_source(check.source),
        )
    console.print(table)


def _terminal_diagnostics(diagnostics: list[Diagnostic], console: Console) -> None:
    table = Table(title="Diagnostics", show_header=True, header_style="bold")
    table.add_column("Severity")
    table.add_column("Rule")
    table.add_column("Message")
    table.add_column("Evidence")
    for diagnostic in diagnostics:
        evidence = "\n".join(diagnostic.evidence[:3])
        table.add_row(
            Text(diagnostic.severity.value, style=_SEVERITY_STYLES[diagnostic.severity]),
            diagnostic.rule_id,
            diagnostic.message,
            evidence,
        )
    console.print(table)


def _terminal_capacity(capacity: CapacityReport, console: Console) -> None:
    estimation = capacity.estimation
    console.print(
        Panel(
            f"{estimation.statement}\nreason: {estimation.reason}"
            + (
                f"\nmethod: {estimation.method}"
                if estimation.method
                else ""
            )
            + (
                f"\nconfidence: {estimation.confidence.level} — {estimation.confidence.method}"
                if estimation.confidence
                else ""
            )
            + (
                f"\nuncertainty: {estimation.confidence.uncertainty}"
                if estimation.confidence
                else ""
            ),
            title=f"Capacity estimation: {estimation.status}",
            border_style="magenta" if estimation.status == "available" else "yellow",
        )
    )
    table = Table(title="Current capacity evidence", show_header=True, header_style="bold")
    table.add_column("Value")
    table.add_column("Observed")
    table.add_column("Unit")
    table.add_column("Class")
    table.add_column("Source")
    for value in capacity.current:
        table.add_row(
            value.label,
            _format_value(value.value),
            value.unit,
            _value_class_text(value.value_class).markup,
            _compact_source(value.source),
        )
    console.print(table)
    if capacity.historical_throughput:
        history_table = Table(
            title=f"Historical throughput · {capacity.window}",
            show_header=True,
            header_style="bold",
        )
        history_table.add_column("Series")
        history_table.add_column("Mean")
        history_table.add_column("Unit")
        history_table.add_column("Samples")
        history_table.add_column("Class")
        for value in capacity.historical_throughput:
            history_table.add_row(
                value.label,
                _format_value(value.value),
                value.unit,
                str(value.sample_count or 0),
                _value_class_text(value.value_class).markup,
            )
        console.print(history_table)
    trend_table = Table(title="Recent trends", show_header=True, header_style="bold")
    trend_table.add_column("Metric")
    trend_table.add_column("First")
    trend_table.add_column("Last")
    trend_table.add_column("Mean")
    trend_table.add_column("Direction")
    trend_table.add_column("Samples")
    for trend in (capacity.latency_trend, capacity.failure_trend):
        if trend is None:
            continue
        trend_table.add_row(
            trend.label,
            _format_value(trend.first),
            _format_value(trend.last),
            _format_value(trend.mean),
            trend.direction,
            str(trend.sample_count),
        )
    console.print(trend_table)
    if estimation.benchmark_measurements:
        benchmark_table = Table(
            title="Benchmark evidence", show_header=True, header_style="bold"
        )
        benchmark_table.add_column("Measurement")
        benchmark_table.add_column("Value")
        benchmark_table.add_column("Unit")
        benchmark_table.add_column("Class")
        for measurement in estimation.benchmark_measurements:
            benchmark_table.add_row(
                measurement.label,
                _format_value(measurement.value),
                measurement.unit,
                _value_class_text(measurement.value_class).markup,
            )
        console.print(benchmark_table)
    estimates = [
        value
        for value in (
            estimation.additional_output_tokens_per_second,
            estimation.additional_requests_per_second,
            estimation.additional_concurrent_requests,
        )
        if value is not None
    ]
    if estimates:
        estimate_table = Table(
            title="Additional workload capacity (estimated)", show_header=True, header_style="bold"
        )
        estimate_table.add_column("Dimension")
        estimate_table.add_column("Value")
        estimate_table.add_column("Unit")
        estimate_table.add_column("Class")
        estimate_table.add_column("Note")
        for value in estimates:
            estimate_table.add_row(
                value.label,
                _format_value(value.value),
                value.unit,
                _value_class_text(value.value_class).markup,
                value.note or "",
            )
        console.print(estimate_table)
    if estimation.compatibility:
        compatibility_table = Table(
            title="Benchmark compatibility", show_header=True, header_style="bold"
        )
        compatibility_table.add_column("Check")
        compatibility_table.add_column("Status")
        compatibility_table.add_column("Evidence")
        for item in estimation.compatibility:
            compatibility_table.add_row(item.id, item.status, item.message)
        console.print(compatibility_table)


def _terminal_history(history: HistoryReport, console: Console) -> None:
    table = Table(
        title=f"History · {history.window} vs {history.previous_window}",
        show_header=True,
        header_style="bold",
    )
    table.add_column("Series")
    table.add_column("Current mean")
    table.add_column("Previous mean")
    table.add_column("Change")
    table.add_column("Samples")
    table.add_column("Status")
    for series in history.series:
        change = (
            f"{series.change_ratio * 100:+.1f}%"
            if series.change_ratio is not None
            else "unavailable"
        )
        table.add_row(
            series.label,
            _format_value(series.current.mean),
            _format_value(series.previous.mean if series.previous else None),
            change,
            f"{series.current.sample_count} / "
            f"{series.previous.sample_count if series.previous else 0}",
            _status_text(series.status).markup,
        )
    console.print(table)


def render_html(report: DiagnosticsReport) -> str:
    environment = Environment(autoescape=select_autoescape(["html", "xml"]))
    template = environment.from_string(HTML_TEMPLATE)
    return template.render(
        report=report.model_dump(mode="json"),
        status_styles={key.value: value for key, value in _STATUS_STYLES.items()},
        value_styles={key.value: value for key, value in _VALUE_STYLES.items()},
    )


def write_html_report(report: DiagnosticsReport, path: str | Path) -> Path:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_html(report), encoding="utf-8")
    return destination


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inference diagnostics — {{ report.kind }} report</title>
<style>
:root { color-scheme: light dark; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
body { max-width: 1400px; margin: 2rem auto; padding: 0 1rem; line-height: 1.45; }
h1, h2, h3 { line-height: 1.2; }
table { border-collapse: collapse; width: 100%; margin: 0.75rem 0 1.5rem; font-size: 0.9rem; }
th, td { border: 1px solid #8884; padding: 0.35rem 0.5rem; text-align: left; vertical-align: top; }
th { background: #8882; }
.status-ok, .value-measured { color: #16794c; font-weight: 600; }
.status-warning, .value-derived { color: #9a6700; font-weight: 600; }
.status-error { color: #c62828; font-weight: 700; }
.status-unknown, .value-unavailable { color: #6a737d; font-weight: 600; }
.value-estimated { color: #7b1fa2; font-weight: 600; }
.banner { padding: 0.8rem 1rem; border-radius: 0.4rem; margin: 1rem 0; background: #7b1fa222; border: 1px solid #7b1fa266; }
.meta { color: #6a737d; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #8881; padding: 0.6rem; }
details { margin: 0.5rem 0 1rem; }
ul { margin-top: 0.3rem; }
.small { font-size: 0.85rem; }
</style>
</head>
<body>
<h1>Inference diagnostics — {{ report.kind }} report</h1>
<p class="meta">inference-capacity-diagnostics {{ report.tool_version }} · config {{ report.config_name }} · mode {{ report.mode }} · generated {{ report.generated_at }} · schema {{ report.schema_version }}</p>
<div class="banner"><strong>Overall status:</strong> <span class="status-{{ report.overall_status }}">{{ report.overall_status }}</span> · exit code {{ report.exit_code }}<br>{{ report.data_provenance }}</div>

<h2>Summary</h2>
<table>
<tr><th>Checks</th><th>Diagnostics</th><th>Sources</th></tr>
<tr>
<td>{{ report.summary.checks_total }} total · {{ report.summary.checks_error }} error · {{ report.summary.checks_warning }} warning · {{ report.summary.checks_unknown }} unknown</td>
<td>{{ report.summary.diagnostics_total }} total · {{ report.summary.diagnostics_critical }} critical · {{ report.summary.diagnostics_warning }} warning</td>
<td>{{ report.summary.sources_total }} total · {{ report.summary.sources_error }} error · {{ report.summary.sources_warning }} warning · {{ report.summary.sources_unknown }} unknown</td>
</tr>
</table>
{% if report.summary.critical_sources_missing %}
<h3>Critical sources missing</h3>
<ul>{% for item in report.summary.critical_sources_missing %}<li>{{ item }}</li>{% endfor %}</ul>
{% endif %}

<h2>Sources</h2>
{% if report.sources %}
<table><tr><th>Source</th><th>Type</th><th>Status</th><th>Target</th><th>Message</th></tr>
{% for source in report.sources %}<tr><td>{{ source.name }}</td><td>{{ source.type }}</td><td class="status-{{ source.status }}">{{ source.status }}</td><td>{{ source.target or '' }}</td><td>{{ source.message }}</td></tr>{% endfor %}
</table>
{% else %}<p>No sources were collected.</p>{% endif %}

{% if report.checks %}
<h2>Health checks</h2>
<table><tr><th>Status</th><th>Check</th><th>Category</th><th>Message</th><th>Value</th><th>Class</th><th>Source</th><th>Threshold</th></tr>
{% for check in report.checks %}<tr>
<td class="status-{{ check.status }}">{{ check.status }}</td>
<td>{{ check.id }}</td><td>{{ check.category }}</td><td>{{ check.message }}</td>
<td>{{ check.value if check.value is not none else 'unavailable' }}</td>
<td class="value-{{ check.value_class }}">{{ check.value_class }}{% if check.measured %} (measured){% endif %}</td>
<td>{{ check.source }}</td><td>{{ check.threshold or '' }}</td>
</tr>{% endfor %}</table>
{% endif %}

{% if report.diagnostics %}
<h2>Diagnostics</h2>
<table><tr><th>Severity</th><th>Rule</th><th>Title</th><th>Message</th><th>Evidence</th><th>Remediation</th><th>Class</th></tr>
{% for item in report.diagnostics %}<tr><td>{{ item.severity }}</td><td>{{ item.rule_id }}</td><td>{{ item.title }}</td><td>{{ item.message }}</td><td><ul>{% for evidence in item.evidence %}<li>{{ evidence }}</li>{% endfor %}</ul></td><td>{{ item.remediation }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td></tr>{% endfor %}</table>
{% endif %}

{% if report.capacity %}
<h2>Capacity</h2>
{% set est = report.capacity.estimation %}
<h3>Capacity estimation: {{ est.status }}</h3>
<p>{{ est.statement }}</p>
<p><strong>Reason:</strong> {{ est.reason }}</p>
{% if est.method %}<p><strong>Method:</strong> {{ est.method }}</p>{% endif %}
{% if est.confidence %}<p><strong>Confidence:</strong> {{ est.confidence.level }} — {{ est.confidence.method }}<br><strong>Uncertainty:</strong> {{ est.confidence.uncertainty }}</p>{% endif %}
{% if est.compatibility %}
<table><tr><th>Compatibility check</th><th>Status</th><th>Message</th><th>Evidence</th></tr>
{% for item in est.compatibility %}<tr><td>{{ item.id }}</td><td>{{ item.status }}</td><td>{{ item.message }}</td><td>{{ item.evidence or '' }}</td></tr>{% endfor %}</table>
{% endif %}
{% if est.benchmark_measurements %}
<h3>Benchmark evidence</h3>
<table><tr><th>Measurement</th><th>Value</th><th>Unit</th><th>Class</th><th>Source</th></tr>
{% for item in est.benchmark_measurements %}<tr><td>{{ item.label }}</td><td>{{ item.value if item.value is not none else 'unavailable' }}</td><td>{{ item.unit }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td><td>{{ item.source }}</td></tr>{% endfor %}</table>
{% endif %}
{% set estimates = [est.additional_output_tokens_per_second, est.additional_requests_per_second, est.additional_concurrent_requests] %}
{% if est.additional_output_tokens_per_second or est.additional_requests_per_second or est.additional_concurrent_requests %}
<h3>Additional workload capacity (estimated)</h3>
<table><tr><th>Dimension</th><th>Value</th><th>Unit</th><th>Class</th><th>Note</th></tr>
{% for item in estimates if item %}<tr><td>{{ item.label }}</td><td>{{ item.value if item.value is not none else 'unavailable' }}</td><td>{{ item.unit }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td><td>{{ item.note or '' }}</td></tr>{% endfor %}</table>
{% endif %}

<h3>Current capacity evidence</h3>
<table><tr><th>Value</th><th>Observed</th><th>Unit</th><th>Class</th><th>Source</th><th>Query</th><th>Samples</th></tr>
{% for item in report.capacity.current %}<tr><td>{{ item.label }}</td><td>{{ item.value if item.value is not none else 'unavailable' }}</td><td>{{ item.unit }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td><td>{{ item.source }}</td><td class="small">{{ item.query or '' }}</td><td>{{ item.sample_count if item.sample_count is not none else '' }}</td></tr>{% endfor %}</table>

<h3>Historical throughput · {{ report.capacity.window }}</h3>
<table><tr><th>Series</th><th>Mean</th><th>Unit</th><th>Samples</th><th>Class</th><th>Note</th></tr>
{% for item in report.capacity.historical_throughput %}<tr><td>{{ item.label }}</td><td>{{ item.value if item.value is not none else 'unavailable' }}</td><td>{{ item.unit }}</td><td>{{ item.sample_count or 0 }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td><td>{{ item.note or '' }}</td></tr>{% endfor %}</table>

<h3>GPU evidence</h3>
<table><tr><th>Value</th><th>Observed</th><th>Unit</th><th>Class</th><th>Source</th></tr>
{% for item in report.capacity.gpu %}<tr><td>{{ item.label }}</td><td>{{ item.value if item.value is not none else 'unavailable' }}</td><td>{{ item.unit }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td><td>{{ item.source }}</td></tr>{% endfor %}</table>

<h3>Recent trends · {{ report.capacity.window }}</h3>
<table><tr><th>Metric</th><th>First</th><th>Last</th><th>Mean</th><th>Direction</th><th>Samples</th><th>Class</th></tr>
{% for item in [report.capacity.latency_trend, report.capacity.failure_trend] if item %}<tr><td>{{ item.label }}</td><td>{{ item.first if item.first is not none else 'unavailable' }}</td><td>{{ item.last if item.last is not none else 'unavailable' }}</td><td>{{ item.mean if item.mean is not none else 'unavailable' }}</td><td>{{ item.direction }}</td><td>{{ item.sample_count }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td></tr>{% endfor %}</table>
{% endif %}

{% if report.history %}
<h2>History · {{ report.history.window }}</h2>
<p class="meta">{{ report.history.method }}</p>
<table><tr><th>Series</th><th>Current mean</th><th>Previous mean</th><th>Change</th><th>Current samples</th><th>Previous samples</th><th>Status</th><th>Note</th></tr>
{% for item in report.history.series %}<tr><td>{{ item.label }}</td><td>{{ item.current.mean if item.current.mean is not none else 'unavailable' }}</td><td>{{ item.previous.mean if item.previous and item.previous.mean is not none else 'unavailable' }}</td><td>{{ item.change_ratio if item.change_ratio is not none else 'unavailable' }}</td><td>{{ item.current.sample_count }}</td><td>{{ item.previous.sample_count if item.previous else 0 }}</td><td class="status-{{ item.status }}">{{ item.status }}</td><td>{{ item.note or '' }}</td></tr>{% endfor %}</table>
{% endif %}

<h2>Limitations and provenance</h2>
<ul>{% for item in report.limitations %}<li>{{ item }}</li>{% endfor %}</ul>
{% if report.warnings %}<h3>Collection warnings</h3><ul>{% for item in report.warnings %}<li>{{ item }}</li>{% endfor %}</ul>{% endif %}

<h2>Metric records</h2>
<p class="meta">Every record carries its source and measured/derived/estimated/unavailable class. Empty Prometheus query results are unavailable.</p>
<details><summary>Show {{ report.metrics|length }} metric records</summary>
<table><tr><th>Entity</th><th>Key</th><th>Value</th><th>Unit</th><th>Class</th><th>Source</th><th>Query</th><th>Samples</th><th>Note</th></tr>
{% for item in report.metrics %}<tr><td>{{ item.entity }}</td><td>{{ item.key }}</td><td>{{ item.value if item.value is not none else 'unavailable' }}</td><td>{{ item.unit }}</td><td class="value-{{ item.value_class }}">{{ item.value_class }}</td><td>{{ item.source }}</td><td class="small">{{ item.query or '' }}</td><td>{{ item.sample_count if item.sample_count is not none else '' }}</td><td>{{ item.note or '' }}</td></tr>{% endfor %}</table>
</details>
<p class="meta">Report schema {{ report.schema_version }}; no external assets are loaded.</p>
</body>
</html>
"""


_VALUE_CLASS_MEANINGS = {
    ValueClass.MEASURED: "Observed directly from a configured source at collection time.",
    ValueClass.DERIVED: "Computed from measured values; the source names the measurement path.",
    ValueClass.ESTIMATED: "Capacity headroom inferred from benchmark evidence; never a live measurement.",
    ValueClass.UNAVAILABLE: "No usable observation. This is not zero.",
}


def _md_inline(value: object) -> str:
    """Escape a value for a single Markdown line or table cell.

    HTML is escaped so a report cannot inject markup when rendered by a Markdown
    viewer. Credentials are redacted as a second line of defence even if an
    upstream collector missed them. Newlines are flattened.
    """

    if value is None:
        return ""
    text = redact_text(str(value))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(part.strip() for part in text.split("\n") if part.strip())
    text = html.escape(text, quote=False)
    text = text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")
    text = text.replace("*", "\\*").replace("_", "\\_")
    return text


def _md_cell(value: object) -> str:
    """Escape a table cell, keeping intentional line breaks visible."""

    if value is None:
        return ""
    text = redact_text(str(value))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = html.escape(text, quote=False)
    text = text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")
    text = text.replace("*", "\\*").replace("_", "\\_")
    return " <br> ".join(part.strip() for part in text.split("\n") if part.strip())


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(_md_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _md_bullets(items: list[str]) -> str:
    return "\n".join(f"- {_md_inline(item)}" for item in items)


def _value_class_counts(report: DiagnosticsReport) -> dict[ValueClass, int]:
    counts = {value_class: 0 for value_class in ValueClass}

    def add(value_class: ValueClass) -> None:
        counts[value_class] += 1

    for metric in report.metrics:
        add(metric.value_class)
    for check in report.checks:
        add(check.value_class)
    for diagnostic in report.diagnostics:
        add(diagnostic.value_class)

    capacity = report.capacity
    if capacity is not None:
        for collection in (
            capacity.current,
            capacity.gpu,
            capacity.historical_throughput,
            capacity.observed_rates,
            capacity.estimation.benchmark_measurements,
        ):
            for value in collection:
                add(value.value_class)
        for value in (
            capacity.estimation.additional_output_tokens_per_second,
            capacity.estimation.additional_requests_per_second,
            capacity.estimation.additional_concurrent_requests,
        ):
            if value is not None:
                add(value.value_class)
        for trend in (capacity.latency_trend, capacity.failure_trend):
            if trend is not None:
                add(trend.value_class)
    return counts


def _markdown_capacity(capacity: CapacityReport) -> list[str]:
    estimation = capacity.estimation
    lines = [
        "## Capacity",
        "",
        f"### Capacity estimation: {_md_inline(estimation.status)}",
        "",
        _md_inline(estimation.statement),
        "",
        f"- **Reason:** {_md_inline(estimation.reason)}",
    ]
    if estimation.method:
        lines.append(f"- **Method:** {_md_inline(estimation.method)}")
    if estimation.benchmark_id:
        lines.append(f"- **Benchmark ID:** {_md_inline(estimation.benchmark_id)}")
    if estimation.benchmark_source:
        lines.append(f"- **Benchmark source:** {_md_inline(estimation.benchmark_source)}")
    if estimation.confidence is not None:
        lines.append(
            f"- **Confidence:** {_md_inline(estimation.confidence.level)} — "
            f"{_md_inline(estimation.confidence.method)}"
        )
        lines.append(
            f"- **Uncertainty:** {_md_inline(estimation.confidence.uncertainty)}"
        )
    lines.append("")

    if estimation.compatibility:
        lines += [
            "### Benchmark compatibility",
            "",
            _md_table(
                ["Check", "Status", "Message", "Evidence"],
                [
                    [item.id, item.status, item.message, item.evidence or ""]
                    for item in estimation.compatibility
                ],
            ),
            "",
        ]
    else:
        lines += [
            "### Benchmark compatibility",
            "",
            "No benchmark compatibility checks were recorded.",
            "",
        ]

    if estimation.benchmark_measurements:
        lines += [
            "### Benchmark evidence",
            "",
            _md_table(
                ["Measurement", "Value", "Unit", "Class", "Source"],
                [
                    [
                        item.label,
                        _format_value(item.value),
                        item.unit,
                        item.value_class.value,
                        item.source,
                    ]
                    for item in estimation.benchmark_measurements
                ],
            ),
            "",
        ]
    else:
        lines += [
            "### Benchmark evidence",
            "",
            "No benchmark measurements were supplied.",
            "",
        ]

    estimates = [
        value
        for value in (
            estimation.additional_output_tokens_per_second,
            estimation.additional_requests_per_second,
            estimation.additional_concurrent_requests,
        )
        if value is not None
    ]
    if estimates:
        lines += [
            "### Additional workload capacity (estimated)",
            "",
            _md_table(
                ["Dimension", "Value", "Unit", "Class", "Note"],
                [
                    [
                        value.label,
                        _format_value(value.value),
                        value.unit,
                        value.value_class.value,
                        value.note or "",
                    ]
                    for value in estimates
                ],
            ),
            "",
        ]
    else:
        lines += [
            "### Additional workload capacity (estimated)",
            "",
            "No additional capacity was estimated.",
            "",
        ]

    if estimation.conditions:
        lines += [
            "### Estimation conditions",
            "",
            _md_table(
                ["Condition", "Value"],
                [[key, value] for key, value in estimation.conditions.items()],
            ),
            "",
        ]

    lines += ["### Current capacity evidence", ""]
    if capacity.current:
        lines += [
            _md_table(
                ["Value", "Observed", "Unit", "Class", "Source", "Samples", "Note"],
                [
                    [
                        value.label,
                        _format_value(value.value),
                        value.unit,
                        value.value_class.value,
                        value.source,
                        value.sample_count if value.sample_count is not None else "",
                        value.note or "",
                    ]
                    for value in capacity.current
                ],
            ),
            "",
        ]
    else:
        lines += ["No current capacity evidence was collected.", ""]

    if capacity.historical_throughput:
        lines += [
            f"### Historical throughput · {_md_inline(capacity.window)}",
            "",
            _md_table(
                ["Series", "Mean", "Unit", "Samples", "Class", "Note"],
                [
                    [
                        value.label,
                        _format_value(value.value),
                        value.unit,
                        value.sample_count if value.sample_count is not None else 0,
                        value.value_class.value,
                        value.note or "",
                    ]
                    for value in capacity.historical_throughput
                ],
            ),
            "",
        ]
    else:
        lines += [
            f"### Historical throughput · {_md_inline(capacity.window)}",
            "",
            "No historical throughput was available for this window.",
            "",
        ]

    if capacity.gpu:
        lines += [
            "### GPU evidence",
            "",
            _md_table(
                ["Value", "Observed", "Unit", "Class", "Source"],
                [
                    [
                        value.label,
                        _format_value(value.value),
                        value.unit,
                        value.value_class.value,
                        value.source,
                    ]
                    for value in capacity.gpu
                ],
            ),
            "",
        ]

    if capacity.observed_rates:
        lines += [
            "### Observed rates",
            "",
            _md_table(
                ["Rate", "Value", "Unit", "Class", "Source", "Samples", "Note"],
                [
                    [
                        value.label,
                        _format_value(value.value),
                        value.unit,
                        value.value_class.value,
                        value.source,
                        value.sample_count if value.sample_count is not None else "",
                        value.note or "",
                    ]
                    for value in capacity.observed_rates
                ],
            ),
            "",
        ]

    trends = [
        trend
        for trend in (capacity.latency_trend, capacity.failure_trend)
        if trend is not None
    ]
    if trends:
        lines += [
            f"### Recent trends · {_md_inline(capacity.window)}",
            "",
            _md_table(
                ["Metric", "First", "Last", "Mean", "Direction", "Samples", "Class"],
                [
                    [
                        trend.label,
                        _format_value(trend.first),
                        _format_value(trend.last),
                        _format_value(trend.mean),
                        trend.direction,
                        trend.sample_count,
                        trend.value_class.value,
                    ]
                    for trend in trends
                ],
            ),
            "",
        ]
    return lines


def _markdown_history(report: DiagnosticsReport) -> list[str]:
    history = report.history
    if history is None:
        return []
    lines = [
        "## History",
        "",
        f"Current window {_md_inline(history.window)} versus "
        f"{_md_inline(history.previous_window)}.",
        "",
        f"- **Method:** {_md_inline(history.method)}",
        f"- **Insufficient data:** {'true' if history.insufficient_data else 'false'}",
        "",
    ]
    if history.series:
        rows = []
        for series in history.series:
            change = (
                f"{series.change_ratio * 100:+.1f}%"
                if series.change_ratio is not None
                else "unavailable"
            )
            rows.append(
                [
                    series.label,
                    _format_value(series.current.mean),
                    _format_value(series.previous.mean if series.previous else None),
                    change,
                    f"{series.current.sample_count} / "
                    f"{series.previous.sample_count if series.previous else 0}",
                    series.status.value,
                    series.value_class.value,
                    series.note or "",
                ]
            )
        lines += [
            _md_table(
                [
                    "Series",
                    "Current mean",
                    "Previous mean",
                    "Change",
                    "Samples (current / previous)",
                    "Status",
                    "Class",
                    "Note",
                ],
                rows,
            ),
            "",
        ]
    else:
        lines += ["No history series were returned.", ""]
    return lines


def render_markdown(report: DiagnosticsReport) -> str:
    """Render a report as GitHub-flavoured Markdown.

    The renderer consumes the same ``DiagnosticsReport`` model as the terminal,
    JSON, and HTML outputs, so statuses, evidence, and value classes cannot
    drift between formats.
    """

    lines = [
        f"# Inference diagnostics — {_md_inline(report.kind.value)} report",
        "",
        f"- **Tool:** inference-capacity-diagnostics {_md_inline(report.tool_version)} "
        f"(schema {_md_inline(report.schema_version)})",
        f"- **Config:** {_md_inline(report.config_name)}",
        f"- **Mode:** {_md_inline(report.mode.value)}",
        f"- **Generated:** {_md_inline(report.generated_at)}",
        "",
    ]
    if report.mode == RunMode.DEMO:
        lines += [
            "> **SYNTHETIC DEMO FIXTURE — NOT A LIVE MEASUREMENT**",
            f"> {_md_inline(report.data_provenance)}",
            "",
        ]
    else:
        lines += [f"**Data provenance:** {_md_inline(report.data_provenance)}", ""]

    lines += [
        f"**Overall status:** {_md_inline(report.overall_status.value)} · "
        f"exit code {report.exit_code}",
        "",
    ]

    summary = report.summary
    lines += [
        "## Summary",
        "",
        _md_table(
            ["Checks", "Diagnostics", "Sources"],
            [
                [
                    f"{summary.checks_total} total · {summary.checks_error} error · "
                    f"{summary.checks_warning} warning · {summary.checks_unknown} unknown",
                    f"{summary.diagnostics_total} total · "
                    f"{summary.diagnostics_critical} critical · "
                    f"{summary.diagnostics_warning} warning",
                    f"{summary.sources_total} total · {summary.sources_error} error · "
                    f"{summary.sources_warning} warning · "
                    f"{summary.sources_unknown} unknown",
                ]
            ],
        ),
        "",
    ]
    if summary.critical_sources_missing:
        lines += ["### Critical sources missing", ""]
        lines += [_md_bullets(summary.critical_sources_missing), ""]

    counts = _value_class_counts(report)
    lines += [
        "## Value provenance",
        "",
        "Every reported value keeps its provenance class. `unavailable` means no usable "
        "observation; it is never rendered as zero.",
        "",
        _md_table(
            ["Class", "Meaning", "Records"],
            [
                [value_class.value, _VALUE_CLASS_MEANINGS[value_class], counts[value_class]]
                for value_class in ValueClass
            ],
        ),
        "",
    ]

    lines += ["## Sources", ""]
    if report.sources:
        lines += [
            _md_table(
                ["Source", "Type", "Status", "Target", "Message"],
                [
                    [
                        source.name,
                        source.type.value,
                        source.status.value,
                        source.target or "",
                        source.message,
                    ]
                    for source in report.sources
                ],
            ),
            "",
        ]
    else:
        lines += ["No sources were collected.", ""]

    lines += ["## Health checks", ""]
    if report.checks:
        lines += [
            _md_table(
                [
                    "Status",
                    "Check",
                    "Category",
                    "Message",
                    "Value",
                    "Class",
                    "Source",
                    "Threshold",
                ],
                [
                    [
                        check.status.value,
                        check.id,
                        check.category,
                        check.message,
                        _format_value(check.value),
                        check.value_class.value,
                        check.source,
                        check.threshold or "",
                    ]
                    for check in report.checks
                ],
            ),
            "",
        ]
    else:
        lines += ["No health checks were produced.", ""]

    lines += ["## Diagnostics", ""]
    if report.diagnostics:
        for diagnostic in report.diagnostics:
            lines += [
                f"### {_md_inline(diagnostic.severity.value.upper())} — "
                f"{_md_inline(diagnostic.rule_id)}: {_md_inline(diagnostic.title)}",
                "",
                f"**Message:** {_md_inline(diagnostic.message)}",
                "",
            ]
            if diagnostic.evidence:
                lines += ["**Evidence:**", ""]
                lines += [_md_bullets(diagnostic.evidence), ""]
            lines += [
                f"**Remediation:** {_md_inline(diagnostic.remediation)}",
                "",
                f"**Classification:** {_md_inline(diagnostic.value_class.value)} "
                f"(measured: {'true' if diagnostic.measured else 'false'})",
                "",
            ]
            if diagnostic.sources:
                lines += [
                    f"**Sources:** {_md_inline('; '.join(diagnostic.sources))}",
                    "",
                ]
    else:
        lines += ["No diagnostics were triggered.", ""]

    if report.capacity is not None:
        lines += _markdown_capacity(report.capacity)
    else:
        lines += [
            "## Capacity",
            "",
            "No capacity evidence was collected for this report.",
            "",
        ]

    lines += _markdown_history(report)

    if report.warnings:
        lines += ["## Collection warnings", ""]
        lines += [_md_bullets(report.warnings), ""]

    lines += ["## Limitations and provenance", ""]
    if report.limitations:
        lines += [_md_bullets(report.limitations), ""]
    else:
        lines += ["No additional limitations were recorded.", ""]

    lines += ["## Metric records", ""]
    if report.metrics:
        lines += [
            f"{len(report.metrics)} records. Every record carries its source and "
            "measured/derived/estimated/unavailable class.",
            "",
            _md_table(
                [
                    "Entity",
                    "Key",
                    "Value",
                    "Unit",
                    "Class",
                    "Source",
                    "Query",
                    "Samples",
                    "Note",
                ],
                [
                    [
                        metric.entity,
                        metric.key,
                        _format_value(metric.value),
                        metric.unit,
                        metric.value_class.value,
                        metric.source,
                        metric.query or "",
                        metric.sample_count if metric.sample_count is not None else "",
                        metric.note or "",
                    ]
                    for metric in report.metrics
                ],
            ),
            "",
        ]
    else:
        lines += ["No metric records were collected.", ""]

    lines += [
        f"Report schema {_md_inline(report.schema_version)}. No external assets are loaded.",
        "",
    ]
    return "\n".join(lines)


def write_markdown_report(report: DiagnosticsReport, path: str | Path) -> Path:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_markdown(report), encoding="utf-8")
    return destination