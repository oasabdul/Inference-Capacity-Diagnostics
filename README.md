# inference-capacity-diagnostics

Diagnostics and evidence-based capacity reporting for private GPU inference infrastructure.

`inference-diagnostics` collects GPU, host, inference-runtime, gateway, and Prometheus
evidence; runs health checks and diagnostic rules; writes terminal, JSON,
self-contained HTML, and Markdown reports; and estimates additional workload capacity
only when a validated benchmark file supports the claim.

The tool is deliberately conservative: every value carries `measured`, `derived`,
`estimated`, or `unavailable` provenance. Missing data is never rendered as zero and
missing sources never produce a healthy overall status.

## Overview

Private inference deployments fail in ways that a single dashboard rarely explains: a
GPU can be hot or out of framebuffer, a runtime can be unready or restarting, a gateway
can return errors while GPUs look idle, and a queue can grow without a clear throughput
ceiling. This CLI gathers evidence from the places where those facts actually exist:

- local `nvidia-smi` for driver, CUDA, GPU, memory, temperature, power, clocks, topology,
  and XID evidence where the installed driver exposes it;
- the Prometheus HTTP API for DCGM, Node Exporter, vLLM, SGLang, Triton, and gateway
  metric families;
- inference runtime HTTP endpoints (`/health`, `/ready`, model listing, metrics, optional
  version);
- gateway HTTP endpoints;
- optional local `psutil` host metrics.

It then reports health checks, diagnostics with evidence and remediation, current
capacity evidence, historical Prometheus comparisons, and — only with compatible
benchmark evidence — an estimated additional workload capacity.

## Features

- **Real collectors** for nvidia-smi, Prometheus instant/range APIs, runtimes, gateways,
  and optional local hosts.
- **Strict source/status labels**: source, class, query text, sample counts, and
  `ok | warning | error | unknown` health vocabulary.
- **No invented zeros**: empty Prometheus results, missing metric families, absent
  endpoints, and unsupported engine metrics become `unavailable`.
- **Health checks**: GPU availability/driver/XID/ECC/temperature/memory/utilization/power/
  clocks; host CPU/memory/storage/network; runtime health/readiness/models/queue/cache/
  latency/TTFT/ITL/failure/throughput/uptime; gateway health/readiness/upstreams/failure/
  latency/in-flight/request rate; Prometheus/DCGM/Node Exporter availability.
- **Diagnostic rules** for OOM risk, hardware errors, thermal throttling (derived),
  queue+latency pressure, model-loading failure, runtime failure/recent restart,
  connectivity, storage, unexpected GPU utilization, failure-rate spikes, and
  Prometheus/DCGM unavailability.
- **Capacity evidence**: active requests, queue depth, output throughput, GPU utilization/
  memory, historical throughput, latency and failure trends, request/token rates.
- **Benchmark-gated estimation**: requires validated, saturated benchmark evidence with
  matching engine, model/revision, runtime version, GPU model, and GPU count. Refusal
  reasons are explicit.
- **Historical Prometheus comparison**: `query_range` over current and previous windows
  with documented step selection and insufficient-data marking.
- **Reports**: Rich terminal, stable JSON, self-contained HTML, and Markdown. All formats
  use the same report model; credentials in URLs are redacted and Markdown output is
  HTML-escaped.
- **Offline demo** with packaged fixtures and a loopback mock HTTP server; no GPU,
  Docker, or Prometheus needed.

## Architecture

```text
config.yaml (strict Pydantic schema)
        |
        v
CollectorRunner
  +-- nvidia-smi collector
  +-- Prometheus API collector (DCGM / node / runtime / gateway queries)
  +-- runtime HTTP collector (health, ready, models, metrics, version)
  +-- gateway HTTP collector
  +-- optional psutil host collector
        |
        v
Snapshot (GPU / host / runtime / gateway / Prometheus state + SourceStatus)
        |
        +--> health checks ---------+
        +--> diagnostic rules ------+--> report builder --> terminal / JSON / HTML / Markdown
        +--> capacity evidence -----+
        +--> history range queries -+
```

Collectors never mutate an unavailable result into zero. The analysis layer consumes
explicit `MetricValue` objects with a source reference and value class; no arithmetic is
performed on missing values. See [docs/architecture.md](docs/architecture.md).

## Quick start

```bash
uv venv
uv pip install -e '.[dev]'
uv run inference-diagnostics demo
```

The demo writes `diagnostics-demo/report.json`, `diagnostics-demo/report.html`,
`diagnostics-demo/report.md`, `diagnostics-demo/config.yaml`, a synthetic benchmark file,
and fixture copies. Every artifact says **synthetic fixture, not a live measurement**.

For a real deployment:

```bash
cp .env.example .env
export PROMETHEUS_URL=http://prometheus.example:9090
uv run inference-diagnostics validate --config examples/config.example.yaml
uv run inference-diagnostics check --config examples/config.example.yaml
uv run inference-diagnostics diagnose --config examples/config.example.yaml
uv run inference-diagnostics capacity --config examples/config.example.yaml \
  --benchmark examples/fixtures/benchmark.example.json --html capacity-report.html
uv run inference-diagnostics capacity --config examples/config.example.yaml \
  --benchmark examples/fixtures/benchmark.example.json --markdown capacity-report.md
uv run inference-diagnostics history --config examples/config.example.yaml --window 6h
```

## Installation

Requires Python 3.11 or newer.

```bash
uv venv
uv pip install -e '.[dev]'       # development and tests
# or
uv pip install .                 # runtime only
# optional local host metrics
uv pip install '.[host]'
```

The console command is `inference-diagnostics`. See
[docs/installation.md](docs/installation.md).

## Configuration

A YAML `pai/v1` `DiagnosticsConfig` describes Prometheus, nodes, runtimes, gateways,
thresholds, and capacity evidence. Unknown keys are rejected. Environment interpolation
supports `${VAR}` and `${VAR:-default}`; `PROMETHEUS_URL` overrides the configured
Prometheus URL. `PAI_CONFIG_FILE` can supply the default config path.

```yaml
apiVersion: pai/v1
kind: DiagnosticsConfig
metadata:
  name: gpu-01
spec:
  prometheus:
    url: http://prometheus:9090
    timeout_seconds: 10
  nodes:
    - node_id: gpu-01
      nvidia_smi: local
      dcgm_job: dcgm
  inference:
    - name: vllm-main
      engine: vllm
      base_url: http://10.0.0.11:8000
      health_path: /health
      ready_path: /ready
      models_path: /v1/models
      metrics_path: /metrics
      version_path: /version
      model_id: Qwen/Qwen2.5-7B-Instruct
      model_revision: main
  gateway:
    - name: private-gateway
      base_url: http://10.0.0.10:8080
      health_path: /health
      ready_path: /ready
      metrics_path: /metrics
  thresholds:
    gpu_temperature_c: 85
    gpu_memory_free_ratio: 0.05
    gpu_utilization_high: 0.95
    queue_depth_high: 10
    p95_latency_seconds: 30
    failure_rate_high: 0.05
    disk_free_ratio: 0.10
  capacity:
    benchmark_file: null
    confidence: medium
```

See [docs/configuration.md](docs/configuration.md) for every field and validation rule.

## Usage

```text
inference-diagnostics check --config CONFIG [--json] [--html FILE] [--markdown FILE]
inference-diagnostics diagnose --config CONFIG [--json] [--markdown FILE]
inference-diagnostics capacity --config CONFIG [--benchmark FILE] [--json] [--html FILE] [--markdown FILE]
inference-diagnostics history --config CONFIG --window 1h|6h|24h|7d [--json] [--markdown FILE]
inference-diagnostics health --config CONFIG [--json] [--markdown FILE]
inference-diagnostics validate --config CONFIG [--json]
inference-diagnostics demo [--output DIR]
inference-diagnostics version
```

Exit codes:

| Code | Meaning |
|---|---|
| `0` | Healthy or command succeeded without critical/warning/unknown findings |
| `1` | Critical error finding |
| `2` | Warning/degraded or insufficient history data |
| `3` | Configuration error |
| `4` | Critical data source unavailable / overall unknown |

Demo exits `0` after producing its artifacts even if the simulated report shows a warning
or error; the simulated status is printed and stored in the report.

See [docs/usage.md](docs/usage.md).

## Integration

- Metrics are expected in Prometheus text exposition format; custom gateway metrics use
  the `pai_gateway_*` prefix and upstream names are retained.
- Runtime engines supported for direct metric parsing: vLLM, SGLang, Triton. Only
  documented families are queried; unsupported families are unavailable.
- The gateway is assumed to expose `/health`, `/ready`, and `/metrics` (configurable
  paths) plus the `pai_gateway_*` families documented in
  [docs/metrics-and-sources.md](docs/metrics-and-sources.md).
- A validated benchmark document can be produced by `inference-benchmark`; the expected
  schema is documented in [docs/capacity-estimation.md](docs/capacity-estimation.md).
- Prometheus is consumed read-only through `/api/v1/query` and `/api/v1/query_range`.
- See [docs/integration.md](docs/integration.md) for collection-wide mapping.

## Testing

Tests do not require a GPU, Docker, or a live Prometheus. Unit tests use fixtures, respx,
and a loopback mock Prometheus HTTP server. GPU and live-service tests are marked and
skipped by default.

```bash
uv run ruff check .
uv run pytest -m "not integration and not gpu" -q
```

See [docs/testing.md](docs/testing.md).

## Troubleshooting

Start with `inference-diagnostics health --config CONFIG --json`. It reports every source
and its status. Common causes:

- `nvidia-smi` not found or permission denied → local GPU state is `unknown`; use DCGM.
- Prometheus URL unreachable → GPU/host/history data may be unavailable and overall status
  becomes `unknown` when it is a critical source.
- Empty DCGM series → verify `dcgm-exporter` scraping and the configured `dcgm_job`.
- Runtime metrics absent → engine/version may not expose the expected family; do not
  interpret absence as zero requests or zero failures.
- Benchmark refused → read the compatibility table; model revision, runtime version, GPU
  model, or GPU count did not match.

See [docs/troubleshooting.md](docs/troubleshooting.md).

## Documentation

- [Installation](docs/installation.md)
- [Configuration](docs/configuration.md)
- [Architecture](docs/architecture.md)
- [Usage](docs/usage.md)
- [Metrics and sources](docs/metrics-and-sources.md)
- [Diagnostic rules](docs/diagnostics-rules.md)
- [Capacity estimation methodology](docs/capacity-estimation.md)
- [Reports and history](docs/reports-and-history.md)
- [Integration](docs/integration.md)
- [Troubleshooting](docs/troubleshooting.md)
- [FAQ](docs/faq.md)
- [Roadmap](docs/roadmap.md)
- [Development](docs/development.md)
- [Testing](docs/testing.md)
- [Security](docs/security.md)

## Security

- No plaintext credentials in configuration examples; use environment interpolation or a
  secrets manager.
- URL userinfo and credential-like query parameters are redacted from sources and reports.
- Prompt and completion content is never collected. Only operational metrics and model
  IDs are read.
- The demo server binds only to `127.0.0.1` and serves synthetic fixtures.
- Reports can contain infrastructure hostnames and URLs; treat them as internal data.

See [SECURITY.md](SECURITY.md) and [docs/security.md](docs/security.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run the local verification suite before opening a
pull request.

## Licence

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Abdul Rahman.