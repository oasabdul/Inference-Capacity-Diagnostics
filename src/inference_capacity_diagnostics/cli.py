"""Command-line interface for inference-capacity-diagnostics."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from . import __version__
from .capacity import build_capacity_report
from .checks import build_checks
from .collectors import CollectorRunner
from .config import ConfigError, LoadedConfig, load_config, validate_config_file
from .demo import DemoArtifacts, DemoError, run_demo
from .diagnostics import run_diagnostics
from .history import WINDOW_CHOICES, build_history_report
from .models import DiagnosticsReport, ReportKind, RunMode, Snapshot
from .reports import (
    build_health_report,
    build_report,
    render_json,
    render_terminal,
    write_html_report,
    write_markdown_report,
)
from .utils import redact_text, utc_now_rfc3339

app = typer.Typer(
    name="inference-diagnostics",
    help=(
        "Diagnose NVIDIA GPU inference health and report evidence-based capacity. "
        "Missing evidence is unknown/unavailable, never zero."
    ),
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
console = Console()


def main() -> None:
    app()


def _load(config: Path | None, json_output: bool) -> LoadedConfig:
    if config is None:
        message = "--config is required (or set PAI_CONFIG_FILE)"
        _config_error(message, [], json_output)
    try:
        return load_config(config)
    except ConfigError as exc:
        _config_error(str(exc), [item.model_dump() for item in exc.errors], json_output)


def _config_error(message: str, errors: list[dict[str, str]], json_output: bool) -> None:
    if json_output:
        payload = {
            "schema_version": "1.0",
            "error": {
                "type": "config_error",
                "message": redact_text(message),
                "exit_code": 3,
                "errors": errors,
            },
        }
        import json

        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(f"configuration error: {message}", err=True)
    raise typer.Exit(code=3)


def _collect(loaded: LoadedConfig) -> Snapshot:
    try:
        runner = CollectorRunner()
        return runner.collect(loaded)
    except Exception as exc:  # noqa: BLE001 - CLI boundary should not leak a traceback
        typer.echo(
            f"data collection failed: {redact_text(f'{type(exc).__name__}: {exc}')}",
            err=True,
        )
        raise typer.Exit(code=4) from exc


def _emit(
    report: DiagnosticsReport,
    *,
    json_output: bool,
    html_path: Path | None = None,
    markdown_path: Path | None = None,
) -> None:
    written_html = None
    written_markdown = None
    if html_path is not None:
        try:
            written_html = write_html_report(report, html_path)
        except OSError as exc:
            typer.echo(f"cannot write HTML report: {exc}", err=True)
            raise typer.Exit(code=4) from exc
    if markdown_path is not None:
        try:
            written_markdown = write_markdown_report(report, markdown_path)
        except OSError as exc:
            typer.echo(f"cannot write Markdown report: {exc}", err=True)
            raise typer.Exit(code=4) from exc
    if json_output:
        typer.echo(render_json(report))
        if written_html is not None:
            typer.echo(f"HTML report written to {written_html}", err=True)
        if written_markdown is not None:
            typer.echo(f"Markdown report written to {written_markdown}", err=True)
        return
    render_terminal(report, console)
    if written_html is not None:
        console.print(f"[dim]HTML report written to {written_html}[/dim]")
    if written_markdown is not None:
        console.print(f"[dim]Markdown report written to {written_markdown}[/dim]")


@app.command()
def check(
    config: Path | None = typer.Option(
        None, "--config", "-c", envvar="PAI_CONFIG_FILE", help="DiagnosticsConfig YAML path."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print stable JSON instead of a table."),
    html: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML report."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown report."),
) -> None:
    """Run health checks and print a report."""

    loaded = _load(config, json_output)
    snapshot = _collect(loaded)
    checks = build_checks(loaded.config.spec, snapshot)
    report = build_report(ReportKind.CHECK, loaded, snapshot, checks=checks)
    _emit(report, json_output=json_output, html_path=html, markdown_path=markdown)
    raise typer.Exit(code=report.exit_code)


@app.command()
def diagnose(
    config: Path | None = typer.Option(
        None, "--config", "-c", envvar="PAI_CONFIG_FILE", help="DiagnosticsConfig YAML path."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print stable JSON instead of a table."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown report."),
) -> None:
    """Run diagnostic rules with evidence and remediation."""

    loaded = _load(config, json_output)
    snapshot = _collect(loaded)
    checks = build_checks(loaded.config.spec, snapshot)
    diagnostics = run_diagnostics(loaded.config.spec, snapshot)
    report = build_report(
        ReportKind.DIAGNOSE,
        loaded,
        snapshot,
        checks=checks,
        diagnostics=diagnostics,
    )
    _emit(report, json_output=json_output, markdown_path=markdown)
    raise typer.Exit(code=report.exit_code)


@app.command()
def capacity(
    config: Path | None = typer.Option(
        None, "--config", "-c", envvar="PAI_CONFIG_FILE", help="DiagnosticsConfig YAML path."
    ),
    benchmark: Path | None = typer.Option(
        None,
        "--benchmark",
        help="Validated benchmark evidence (YAML/JSON). Overrides capacity.benchmark_file.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Print stable JSON instead of a table."),
    html: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML report."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown report."),
) -> None:
    """Report current evidence and estimate additional capacity from a benchmark."""

    loaded = _load(config, json_output)
    snapshot = _collect(loaded)
    checks = build_checks(loaded.config.spec, snapshot)
    diagnostics = run_diagnostics(loaded.config.spec, snapshot)
    benchmark_path = _benchmark_path(loaded, benchmark)
    capacity_report = build_capacity_report(loaded, snapshot, benchmark_path)
    report = build_report(
        ReportKind.CAPACITY,
        loaded,
        snapshot,
        checks=checks,
        diagnostics=diagnostics,
        capacity=capacity_report,
    )
    _emit(report, json_output=json_output, html_path=html, markdown_path=markdown)
    raise typer.Exit(code=report.exit_code)


def _benchmark_path(loaded: LoadedConfig, override: Path | None) -> Path | None:
    if override is None:
        return loaded.resolve_benchmark_file()
    path = override.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


@app.command()
def history(
    config: Path | None = typer.Option(
        None, "--config", "-c", envvar="PAI_CONFIG_FILE", help="DiagnosticsConfig YAML path."
    ),
    window: str = typer.Option(
        ...,
        "--window",
        help="Range window: 1h, 6h, 24h, or 7d.",
        case_sensitive=False,
    ),
    json_output: bool = typer.Option(False, "--json", help="Print stable JSON instead of a table."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown report."),
) -> None:
    """Compare current and previous Prometheus range windows."""

    loaded = _load(config, json_output)
    if window not in WINDOW_CHOICES:
        typer.echo(
            f"invalid --window {window!r}; choose one of {', '.join(WINDOW_CHOICES)}",
            err=True,
        )
        raise typer.Exit(code=2)
    snapshot = Snapshot(
        generated_at=utc_now_rfc3339(),
        mode=RunMode.LIVE,
        config_name=loaded.config.metadata.name,
        limitations=[
            "history uses Prometheus query_range only; direct GPU/runtime collectors are not run.",
            "Empty range results are unavailable, not zero.",
        ],
    )
    history_report = build_history_report(loaded, snapshot, window)
    report = build_report(ReportKind.HISTORY, loaded, snapshot, history=history_report)
    _emit(report, json_output=json_output, markdown_path=markdown)
    raise typer.Exit(code=report.exit_code)


@app.command()
def health(
    config: Path | None = typer.Option(
        None, "--config", "-c", envvar="PAI_CONFIG_FILE", help="DiagnosticsConfig YAML path."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print stable JSON instead of a table."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown report."),
) -> None:
    """Probe configured data sources and report source health."""

    loaded = _load(config, json_output)
    snapshot = _collect(loaded)
    report = build_health_report(loaded, snapshot)
    _emit(report, json_output=json_output, markdown_path=markdown)
    raise typer.Exit(code=report.exit_code)


@app.command()
def validate(
    config: Path | None = typer.Option(
        None, "--config", "-c", envvar="PAI_CONFIG_FILE", help="DiagnosticsConfig YAML path."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print a JSON validation report."),
) -> None:
    """Validate configuration structure, URLs, names, engines, and thresholds."""

    if config is None:
        _config_error("--config is required (or set PAI_CONFIG_FILE)", [], json_output)
    validation = validate_config_file(config)
    if json_output:
        typer.echo(render_json(validation))
    elif validation.valid:
        typer.echo(f"configuration valid: {validation.config_name}")
        for warning in validation.warnings:
            typer.echo(f"warning: {warning}")
    else:
        typer.echo("configuration invalid:", err=True)
        for error in validation.errors:
            typer.echo(f"  {error.loc}: {error.message}", err=True)
    raise typer.Exit(code=0 if validation.valid else 3)


@app.command()
def demo(
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Directory for the demo config, benchmark, fixtures, JSON, and HTML reports.",
    ),
) -> None:
    """Run an offline synthetic demo with a local mock HTTP fixture server."""

    try:
        artifacts = run_demo(output)
    except DemoError as exc:
        typer.echo(f"demo failed: {redact_text(str(exc))}", err=True)
        raise typer.Exit(code=4) from exc
    except OSError as exc:
        typer.echo(f"demo failed to write artifacts: {exc}", err=True)
        raise typer.Exit(code=4) from exc
    _demo_output(artifacts, console)
    raise typer.Exit(code=0)


def _demo_output(artifacts: DemoArtifacts, console: Console) -> None:
    render_terminal(artifacts.report, console)
    panel = (
        f"{artifacts.output_dir / 'README.md'}\n"
        f"{artifacts.config_path}\n"
        f"{artifacts.benchmark_path}\n"
        f"{artifacts.json_path}\n"
        f"{artifacts.html_path}\n"
        f"{artifacts.markdown_path}"
    )
    console.print(
        "[bold magenta]DEMO — SYNTHETIC FIXTURES, NOT LIVE MEASUREMENTS[/bold magenta]"
    )
    console.print(
        f"Artifacts written to [bold]{artifacts.output_dir}[/bold]:\n{panel}\n"
        f"Simulated report status: [bold]{artifacts.report.overall_status.value}[/bold] "
        f"(report exit code {artifacts.report.exit_code}); the demo command itself exits 0."
    )


@app.command()
def version() -> None:
    """Print the CLI version."""

    typer.echo(f"inference-diagnostics {__version__}")