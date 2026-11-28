from __future__ import annotations

import json
import time
from pathlib import Path

from tests.support import MockPrometheus, write_valid_config
from typer.main import get_command
from typer.testing import CliRunner

from inference_capacity_diagnostics.cli import app

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "inference-diagnostics 0.1.0" in result.stdout


def test_validate_valid_and_invalid_configuration(tmp_path: Path) -> None:
    valid = write_valid_config(tmp_path)
    result = runner.invoke(app, ["validate", "--config", str(valid.path)])
    assert result.exit_code == 0
    assert "configuration valid" in result.stdout

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(
        "apiVersion: pai/v1\nkind: DiagnosticsConfig\nmetadata:\n  name: bad\nspec: {nope: true}\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        ["validate", "--config", str(invalid_path), "--json"],
        env={"PROMETHEUS_URL": ""},
    )
    assert result.exit_code == 3
    payload = json.loads(result.stdout)
    assert payload["valid"] is False
    assert payload["errors"]


def test_config_error_uses_exit_code_3(tmp_path: Path) -> None:
    result = runner.invoke(app, ["check", "--config", str(tmp_path / "absent.yaml")])
    assert result.exit_code == 3
    assert "configuration error" in result.stderr


def test_check_missing_sources_uses_exit_code_4(tmp_path: Path) -> None:
    config = write_valid_config(
        tmp_path,
        prometheus_url="http://127.0.0.1:9",
        nodes=False,
        inference=False,
        gateway=False,
    )
    result = runner.invoke(
        app,
        ["check", "--config", str(config.path), "--json"],
        env={"PROMETHEUS_URL": "http://127.0.0.1:9", "PAI_CONFIG_FILE": ""},
    )
    assert result.exit_code == 4
    payload = json.loads(result.stdout)
    assert payload["overall_status"] == "unknown"
    assert payload["summary"]["critical_sources_missing"]
    assert payload["exit_code"] == 4


def test_history_command_uses_prometheus_range(tmp_path: Path) -> None:
    def range_result(promql, start, end, step):
        count = int((end - start) / step) + 1
        return [
            {
                "metric": {"job": "test"},
                "values": [[start + i * step, str(10 + i)] for i in range(count)],
            }
        ]

    with MockPrometheus(range_result=range_result) as server:
        config = write_valid_config(tmp_path, prometheus_url=server.url)
        result = runner.invoke(
            app,
            ["history", "--config", str(config.path), "--window", "1h", "--json"],
            env={"PROMETHEUS_URL": server.url, "PAI_CONFIG_FILE": ""},
        )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["kind"] == "history"
    assert payload["history"]["window"] == "1h"
    assert payload["history"]["step_seconds"] == 30
    assert payload["history"]["series"]
    assert payload["history"]["series"][0]["current"]["sample_count"] == 121


def test_history_missing_series_exits_nonzero(tmp_path: Path) -> None:
    with MockPrometheus(range_result=[]) as server:
        config = write_valid_config(tmp_path, prometheus_url=server.url)
        result = runner.invoke(
            app,
            ["history", "--config", str(config.path), "--window", "6h", "--json"],
            env={"PROMETHEUS_URL": server.url, "PAI_CONFIG_FILE": ""},
        )
    assert result.exit_code == 4
    payload = json.loads(result.stdout)
    assert payload["history"]["insufficient_data"] is True


def test_window_argument_is_validated(tmp_path: Path) -> None:
    config = write_valid_config(tmp_path)
    result = runner.invoke(
        app,
        ["history", "--config", str(config.path), "--window", "3h"],
        env={"PROMETHEUS_URL": "", "PAI_CONFIG_FILE": ""},
    )
    assert result.exit_code == 2
    assert "invalid --window" in result.stderr


def test_check_markdown_option_writes_report(tmp_path: Path) -> None:
    config = write_valid_config(
        tmp_path,
        prometheus_url="http://127.0.0.1:9",
        nodes=False,
        inference=False,
        gateway=False,
    )
    output = tmp_path / "reports" / "check.md"
    result = runner.invoke(
        app,
        ["check", "--config", str(config.path), "--markdown", str(output)],
        env={"PROMETHEUS_URL": "http://127.0.0.1:9", "PAI_CONFIG_FILE": ""},
    )
    assert result.exit_code == 4
    assert output.is_file()
    markdown = output.read_text(encoding="utf-8")
    assert markdown.startswith("# Inference diagnostics — check report")
    assert "**Overall status:** unknown" in markdown
    assert "## Sources" in markdown
    assert "Markdown report written to" in result.stdout


def test_json_with_markdown_keeps_stdout_valid(tmp_path: Path) -> None:
    config = write_valid_config(
        tmp_path,
        prometheus_url="http://127.0.0.1:9",
        nodes=False,
        inference=False,
        gateway=False,
    )
    output = tmp_path / "diagnose.md"
    result = runner.invoke(
        app,
        ["diagnose", "--config", str(config.path), "--json", "--markdown", str(output)],
        env={"PROMETHEUS_URL": "http://127.0.0.1:9", "PAI_CONFIG_FILE": ""},
    )
    assert result.exit_code == 4
    payload = json.loads(result.stdout)
    assert payload["kind"] == "diagnose"
    assert "Markdown report written to" in result.stderr
    assert output.is_file()


def test_report_commands_register_markdown_option() -> None:
    commands = get_command(app).commands
    for command in ("check", "diagnose", "capacity", "history", "health"):
        assert command in commands, command
        options = {
            option
            for param in commands[command].params
            for option in getattr(param, "opts", ())
        }
        assert "--markdown" in options, command


def test_demo_command_creates_artifacts(tmp_path: Path) -> None:
    output = tmp_path / "cli-demo"
    started = time.time()
    result = runner.invoke(app, ["demo", "--output", str(output)])
    elapsed = time.time() - started
    assert result.exit_code == 0, result.stdout + result.stderr
    assert elapsed < 30
    assert (output / "report.json").is_file()
    assert (output / "report.html").is_file()
    assert (output / "report.md").is_file()
    assert "SYNTHETIC FIXTURES" in result.stdout
    payload = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "demo"
    assert payload["capacity"]["estimation"]["status"] == "available"