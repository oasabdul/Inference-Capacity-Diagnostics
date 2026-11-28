"""Offline demo: packaged fixtures served by a local mock HTTP server.

The demo runs the real collectors and evidence pipeline against a synthetic
fixture HTTP server. No nvidia-smi, Docker, Prometheus, or GPU is required.
Every artifact is labelled as synthetic demo data.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import yaml

from .capacity import build_capacity_report
from .checks import build_checks
from .collectors import CollectorRunner
from .collectors.host import HostCollector
from .config import DiagnosticsConfig, load_config
from .diagnostics import run_diagnostics
from .models import DiagnosticsReport, ReportKind, RunMode
from .queries import history_definitions, query_definitions
from .reports import build_report, render_html, render_json, render_markdown
from .utils import utc_now_rfc3339

DEMO_DIR = Path("diagnostics-demo")


@dataclass
class DemoArtifacts:
    output_dir: Path
    config_path: Path
    benchmark_path: Path
    json_path: Path
    html_path: Path
    markdown_path: Path
    report: DiagnosticsReport


class DemoError(Exception):
    pass


class _FixtureHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, router: FixtureRouter):
        self.router = router
        super().__init__(address, _FixtureRequestHandler)


class _FixtureRequestHandler(BaseHTTPRequestHandler):
    server_version = "InferenceDiagnosticsDemoFixture/1.0"

    def do_GET(self) -> None:  # noqa: N802
        status, content_type, body = self.server.router.route(self.path)
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class FixtureRouter:
    """Small deterministic HTTP surface for demo and tests."""

    def __init__(
        self,
        prometheus_lookup: dict[str, str],
        series: dict[str, list[dict[str, Any]]],
        ranges: dict[str, dict[str, Any]],
        runtime_metrics: str,
        gateway_metrics: str,
        runtime_models: dict[str, Any],
        runtime_version: str = "0.6.3",
    ):
        self.prometheus_lookup = prometheus_lookup
        self.series = series
        self.ranges = ranges
        self.runtime_metrics = runtime_metrics
        self.gateway_metrics = gateway_metrics
        self.runtime_models = runtime_models
        self.runtime_version = runtime_version
        self.requests_seen = 0

    def route(self, raw_path: str) -> tuple[int, str, str]:
        self.requests_seen += 1
        parsed = urlsplit(raw_path)
        path = parsed.path
        query_params = parse_qs(parsed.query)
        if path == "/api/v1/query":
            return self._prometheus_query(query_params)
        if path == "/api/v1/query_range":
            return self._prometheus_range(query_params)
        if path == "/runtime/health":
            return 200, "application/json", json.dumps({"status": "ok"})
        if path == "/runtime/ready":
            return 200, "application/json", json.dumps({"status": "ready"})
        if path == "/runtime/v1/models":
            return 200, "application/json", json.dumps(self.runtime_models)
        if path == "/runtime/version":
            return 200, "text/plain; charset=utf-8", self.runtime_version
        if path == "/runtime/metrics":
            return 200, "text/plain; charset=utf-8", self.runtime_metrics
        if path == "/gateway/health":
            return 200, "application/json", json.dumps({"status": "ok"})
        if path == "/gateway/ready":
            return 200, "application/json", json.dumps({"status": "ready"})
        if path == "/gateway/metrics":
            return 200, "text/plain; charset=utf-8", self.gateway_metrics
        return 404, "application/json", json.dumps({"error": "not found"})

    def _prometheus_query(self, params: dict[str, list[str]]) -> tuple[int, str, str]:
        promql = params.get("query", [""])[0]
        key = self.prometheus_lookup.get(promql)
        now = time.time()
        result: list[dict[str, Any]] = []
        if key is not None:
            for sample in self.series.get(key, []):
                result.append(
                    {
                        "metric": dict(sample.get("labels", {})),
                        "value": [now, f"{float(sample['value']):.6f}"],
                    }
                )
        body = json.dumps(
            {
                "status": "success",
                "data": {"resultType": "vector", "result": result},
            }
        )
        return 200, "application/json", body

    def _prometheus_range(self, params: dict[str, list[str]]) -> tuple[int, str, str]:
        promql = params.get("query", [""])[0]
        key = self.prometheus_lookup.get(promql)
        try:
            start = float(params.get("start", ["0"])[0])
            end = float(params.get("end", ["0"])[0])
        except ValueError:
            return 400, "application/json", json.dumps({"status": "error"})
        raw_step = params.get("step", ["60"])[0]
        try:
            step = float(raw_step.rstrip("s"))
        except ValueError:
            step = 60.0
        if step <= 0:
            step = 60.0
        result: list[dict[str, Any]] = []
        if key is not None and key in self.ranges:
            pattern = self.ranges[key]
            values: list[list[Any]] = []
            index = 0
            timestamp = start
            while timestamp <= end and index < 2000:
                base = float(pattern.get("base", 0.0))
                amplitude = float(pattern.get("amplitude", 0.0))
                period = max(float(pattern.get("period", 1.0)), 1.0)
                phase = float(pattern.get("phase", 0.0))
                value = base + amplitude * math.sin((index / period) * 2 * math.pi + phase)
                values.append([timestamp, f"{value:.6f}"])
                index += 1
                timestamp += step
            result.append(
                {
                    "metric": dict(pattern.get("labels", {})),
                    "values": values,
                }
            )
        body = json.dumps(
            {
                "status": "success",
                "data": {"resultType": "matrix", "result": result},
            }
        )
        return 200, "application/json", body


class FixtureServer:
    """Run a fixture router on a loopback ephemeral port."""

    def __init__(self, router: FixtureRouter):
        self.router = router
        self._server = _FixtureHTTPServer(("127.0.0.1", 0), router)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="diagnostics-fixture-server", daemon=True
        )
        self._thread.start()

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> FixtureServer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def run_demo(output: str | Path | None = None) -> DemoArtifacts:
    destination = Path(output).expanduser() if output else DEMO_DIR
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    fixtures_dir = destination / "fixtures"
    fixtures_dir.mkdir(exist_ok=True)

    data = files("inference_capacity_diagnostics").joinpath("demo_data")
    config_template = data.joinpath("demo_config.yaml").read_text(encoding="utf-8")
    series_payload = json.loads(
        data.joinpath("prometheus_series.json").read_text(encoding="utf-8")
    )
    ranges_payload = json.loads(
        data.joinpath("prometheus_ranges.json").read_text(encoding="utf-8")
    )
    runtime_metrics_template = data.joinpath("runtime_vllm_metrics.txt").read_text(
        encoding="utf-8"
    )
    gateway_metrics = data.joinpath("gateway_metrics.txt").read_text(encoding="utf-8")
    models_payload = json.loads(
        data.joinpath("runtime_models.json").read_text(encoding="utf-8")
    )
    benchmark_text = data.joinpath("benchmark.json").read_text(encoding="utf-8")

    runtime_metrics = runtime_metrics_template.replace(
        "__PROCESS_START__", f"{time.time() - 45.0:.6f}"
    )
    (fixtures_dir / "runtime_vllm_metrics.txt").write_text(
        runtime_metrics, encoding="utf-8"
    )
    (fixtures_dir / "gateway_metrics.txt").write_text(gateway_metrics, encoding="utf-8")
    (fixtures_dir / "runtime_models.json").write_text(
        json.dumps(models_payload, indent=2), encoding="utf-8"
    )
    (fixtures_dir / "prometheus_series.json").write_text(
        json.dumps(series_payload, indent=2), encoding="utf-8"
    )
    (fixtures_dir / "prometheus_ranges.json").write_text(
        json.dumps(ranges_payload, indent=2), encoding="utf-8"
    )
    benchmark_path = destination / "benchmark.json"
    benchmark_path.write_text(benchmark_text, encoding="utf-8")

    bootstrap_text = config_template.replace("__PORT__", "1")
    bootstrap_payload = yaml.safe_load(bootstrap_text)
    bootstrap_config = DiagnosticsConfig.model_validate(bootstrap_payload)
    lookup = {
        definition.promql: definition.key
        for definition in query_definitions(bootstrap_config.spec)
    }
    for definition in history_definitions(bootstrap_config.spec):
        lookup.setdefault(definition.promql, definition.key)

    router = FixtureRouter(
        prometheus_lookup=lookup,
        series=series_payload["series"],
        ranges=ranges_payload["ranges"],
        runtime_metrics=runtime_metrics,
        gateway_metrics=gateway_metrics,
        runtime_models=models_payload,
    )
    server = FixtureServer(router)
    try:
        actual_text = config_template.replace("__PORT__", str(server.port))
        config_path = destination / "config.yaml"
        config_path.write_text(actual_text, encoding="utf-8")
        try:
            loaded = load_config(config_path)
        except Exception as exc:  # noqa: BLE001 - convert to a demo-specific error
            raise DemoError(f"demo configuration failed to load: {exc}") from exc

        runner = CollectorRunner(host_collector=HostCollector(enabled=False))
        snapshot = runner.collect(
            loaded, mode=RunMode.DEMO, collect_local_host=False
        )
        checks = build_checks(loaded.config.spec, snapshot)
        diagnostics = run_diagnostics(loaded.config.spec, snapshot)
        capacity = build_capacity_report(loaded, snapshot, benchmark_path)
        report = build_report(
            ReportKind.CAPACITY,
            loaded,
            snapshot,
            checks=checks,
            diagnostics=diagnostics,
            capacity=capacity,
        )
        json_path = destination / "report.json"
        html_path = destination / "report.html"
        markdown_path = destination / "report.md"
        json_path.write_text(render_json(report), encoding="utf-8")
        html_path.write_text(render_html(report), encoding="utf-8")
        markdown_path.write_text(render_markdown(report), encoding="utf-8")
        (destination / "README.md").write_text(_demo_readme(destination), encoding="utf-8")
        return DemoArtifacts(
            output_dir=destination,
            config_path=config_path,
            benchmark_path=benchmark_path,
            json_path=json_path,
            html_path=html_path,
            markdown_path=markdown_path,
            report=report,
        )
    finally:
        server.close()


def _demo_readme(destination: Path) -> str:
    return f"""# Inference diagnostics demo artifacts

This directory was produced by `inference-diagnostics demo`.

**All data is synthetic.** The values came from bundled demo fixtures served by
a loopback mock HTTP server and from the sample benchmark file. They are not
measurements of any real GPU, runtime, gateway, or Prometheus server.

Files:

- `report.json` — machine-readable capacity report with checks, diagnostics,
  metrics, sources, and the benchmark-based estimate.
- `report.html` — self-contained HTML version of the same report.
- `report.md` — Markdown version of the same report for tickets and pull requests.
- `config.yaml` — the demonstration configuration. Its `127.0.0.1` URLs pointed
  at an ephemeral mock server that is stopped after the demo; rerun `demo` to
  recreate a live mock environment.
- `benchmark.json` — clearly labelled synthetic benchmark evidence.
- `fixtures/` — the fixture payloads used by the mock server.

The demo was generated at {utc_now_rfc3339()}.
"""


def copy_example_fixtures(source_root: str | Path, destination: str | Path) -> None:
    """Utility used by release checks, not by the demo runtime."""

    source = Path(source_root)
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, target / item.name)
        elif item.is_dir():
            shutil.copytree(item, target / item.name, dirs_exist_ok=True)


def _clone_payload(value: Any) -> Any:
    return copy.deepcopy(value)