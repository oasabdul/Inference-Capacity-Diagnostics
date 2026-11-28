# Architecture

## Purpose

`inference-capacity-diagnostics` is a read-only diagnostic CLI. It gathers evidence from NVIDIA
GPUs, hosts, inference runtimes, API gateways, and Prometheus; evaluates health checks and diagnostic
rules; and renders terminal/JSON/HTML/Markdown reports. It does not start models, mutate Prometheus,
change GPU settings, or implement a metrics server.

The central design constraint is provenance honesty:

- Every metric has a source and a `value_class`.
- Missing data is `unavailable`, never zero.
- A report is `unknown` when critical evidence is missing.
- Capacity is never claimed without compatible benchmark evidence.

## Component diagram

```text
                     configuration (strict Pydantic schema)
                                 |
                                 v
+------------------------ CollectorRunner -------------------------+
|                                                                  |
|  NvidiaSmiCollector  --> local GPU state, XID, topology         |
|  PrometheusCollector --> DCGM, Node Exporter, engine/gateway data|
|  RuntimeCollector    --> health/ready/models/metrics/version    |
|  GatewayCollector    --> health/ready/metrics                    |
|  HostCollector       --> optional psutil host state              |
+---------------------------------+--------------------------------+
                                  |
                                  v
                              Snapshot
                                  |
          +-----------------------+-----------------------+
          |                       |                       |
          v                       v                       v
   build_checks()          run_diagnostics()       build_capacity_report()
   (health checks)         (rules + remediation)   (evidence + benchmark)
          |                       |                       |
          +-----------------------+-----------------------+
                                  |
                                  v
                         DiagnosticsReport
                                  |
              +-------------------+-------------------+-------------------+
              |                   |                   |                   |
              v                   v                   v                   v
          Rich terminal       stable JSON       self-contained HTML     Markdown
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | YAML loading, `${VAR}` interpolation, strict validation, redacted config payloads |
| `models.py` | Pydantic contracts for metrics, snapshots, checks, diagnostics, capacity, history, reports |
| `queries.py` | Documented PromQL definitions for instant and range queries |
| `collectors/nvidia_smi.py` | `nvidia-smi --query-gpu`, `-q`, and `topo -m` parsing |
| `collectors/prometheus.py` | HTTP API client, response validation, DCGM GPU/host conversion |
| `collectors/runtime.py` | Runtime endpoints and vLLM/SGLang/Triton metrics parsing |
| `collectors/gateway.py` | Gateway endpoints and `pai_gateway_*` parsing |
| `collectors/host.py` | Optional local psutil host metrics |
| `collectors/metrics_text.py` | Prometheus text exposition parser and histogram quantiles |
| `checks.py` | Health checks and critical-source coverage/exit status |
| `diagnostics.py` | Evidence-based diagnostic rules with remediation |
| `capacity.py` | Current evidence, historical ranges, benchmark compatibility, estimation |
| `history.py` | Prometheus range comparison for history |
| `reports.py` | JSON, terminal, HTML, and Markdown rendering; metric flattening |
| `demo.py` | Offline fixture server and demo orchestration |
| `cli.py` | Typer command surface and exit codes |

## Value provenance

`ValueClass` has exactly four states:

- **measured** — a source reported the value (for example a DCGM gauge or HTTP status).
- **derived** — the tool computed the value from measured inputs (ratio, rate, quantile, sum).
- **estimated** — a capacity estimate derived from benchmark evidence plus current measurements.
- **unavailable** — no usable observation exists. `value` is `None`.

Examples:

- GPU utilization from DCGM is a percent sample; dividing by 100 produces a **derived** ratio.
- A p95 from accumulated histogram buckets is **derived** and may be process-lifetime if no
  Prometheus rate window is used.
- Additional capacity headroom is **estimated**.
- A missing ECC metric is **unavailable**; no zero is inserted.

Benchmark measurements are labelled **measured** with `source_type=benchmark` and a note that they
are evidence from the benchmark's recorded conditions, not live measurements by this run.

## Health/status vocabulary

Checks, sources, and history series use exactly `ok`, `warning`, `error`, `unknown`.

- `ok`: check passed.
- `warning`: degraded but usable.
- `error`: check failed.
- `unknown`: insufficient information, transport failure, or source unavailable.

Overall status is computed conservatively:

1. Any check `error`, or any diagnostic with critical severity → overall `error`.
2. Any critical configured source missing → overall `unknown`.
3. Any warning check/diagnostic → overall `warning`.
4. Any unknown check → overall `unknown`.
5. Otherwise `ok`.

Critical sources are determined from configuration and snapshot coverage:

- GPU telemetry when nodes are configured (nvidia-smi or DCGM series);
- Prometheus when configured;
- every configured runtime;
- every configured gateway.

A reachable source that returns empty series is still reachable, but the resulting checks are
`unknown`. This distinction is visible in source messages and per-check status.

## Capacity flow

```text
Prometheus instant queries ---> active/queued/throughput/latency/failure/GPU evidence
Prometheus query_range ------> 1h historical throughput, latency trend, failure trend
runtime direct gauges -------> active requests, queue, KV-cache, process-lifetime quantiles
benchmark file --------------> validated conditions and measured capacity point
                                         |
                                         v
                              compatibility checks
                                         |
                       +-----------------+-----------------+
                       |                 |                 |
                    refused          unavailable        available
              (incompatible)    (compatible but      (compatible +
                                  current evidence    current evidence)
                                  missing)
```

The only calculation used for an available estimate is:

```text
additional output tokens/s = validated saturated benchmark throughput - current measured throughput
```

Additional request rate and concurrency are shown when complete current evidence exists. No curve,
linear extrapolation, replica count, cost, or future hardware capacity is inferred. See
[capacity-estimation.md](capacity-estimation.md).

## Reports

The report is a single Pydantic object. It contains:

- schema/tool/version/timestamp/config/mode/provenance;
- overall status and exit code;
- summary counts and critical missing sources;
- source statuses with redacted targets;
- health checks, diagnostics, and flattened metric records;
- optional capacity and history sections;
- limitations and warnings.

JSON is the canonical machine format. HTML and Markdown are rendered from the same model; HTML
loads no external assets, and Markdown escapes table content and HTML and redacts credential-like
text at render time. Terminal rendering is a presentation layer only.

## Failure handling

Collector errors never abort a whole report unless the CLI's unexpected-error boundary is reached.
Instead:

- A transport failure produces a source status and unavailable metrics.
- A malformed Prometheus response produces a query error / unavailable series.
- A malformed `/metrics` payload produces a source warning and unavailable families.
- A missing endpoint produces unknown/unavailable checks.
- Prometheus client stops issuing queries after a connection failure to avoid multiplying timeouts.

The CLI maps configuration errors to exit `3`, unavailable critical data/unknown to `4`, warnings to
`2`, and critical findings to `1`.

## Deliberate non-goals

- Implementing Prometheus, DCGM, or an inference engine.
- Inventing metric names for an engine version that does not expose them.
- Converting absent data to a zero or a healthy state.
- Claiming capacity from utilization/memory heuristics without benchmark evidence.
- A long-running daemon, alertmanager integration, or write access to monitored systems.

## Extension points

New collectors should return source-labelled `MetricValue` objects / component state and add a
`SourceStatus`. New checks and rules should include remediation and avoid certainty when evidence is
missing. New PromQL definitions belong in `queries.py` with a unit, class, and aggregation method.
See [development.md](development.md).