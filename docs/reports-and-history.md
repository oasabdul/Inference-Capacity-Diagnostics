# Reports and History

## Report schema

Every command produces a `DiagnosticsReport`, schema version `1.0`:

```json
{
  "schema_version": "1.0",
  "tool_name": "inference-capacity-diagnostics",
  "tool_version": "0.1.0",
  "kind": "check",
  "generated_at": "2026-11-28T12:00:00Z",
  "config_name": "gpu-01",
  "config_source": "/etc/pai/diagnostics.yaml",
  "mode": "live",
  "data_provenance": "Live collection from configured sources; every value retains its provenance label.",
  "overall_status": "warning",
  "exit_code": 2,
  "summary": {},
  "sources": [],
  "checks": [],
  "diagnostics": [],
  "metrics": [],
  "capacity": null,
  "history": null,
  "limitations": [],
  "warnings": []
}
```

`kind` is `check`, `diagnose`, `capacity`, `history`, or `health`.

### Summary

`summary` contains counts by status and:

- `critical_sources_missing`: human-readable critical data gaps;
- `rules_evaluated`, `rules_triggered`, `rules_not_evaluable` for diagnose/capacity.

### Sources

Each `SourceStatus` has name, type, target (redacted), status, message, checked timestamp, and
latency when probed. Source status and check status use the same vocabulary.

### Checks

Every check contains exactly the operational contract:

```json
{
  "id": "gpu.gpu-01.0.temperature",
  "category": "gpu",
  "status": "warning",
  "message": "GPU temperature 82.0 °C is near the limit",
  "remediation": "Inspect airflow, fan policy, power cap, ...",
  "source": "prometheus:dcgm | http://prometheus:9090 | query=DCGM_FI_DEV_GPU_TEMP{job=\"dcgm\"}",
  "source_type": "prometheus",
  "measured": true,
  "value_class": "measured",
  "value": 82.0,
  "threshold": "< 85 °C (warning from 80 °C)",
  "evidence": []
}
```

`measured` is true only for a measured value. Derived values have `measured: false` and
`value_class: "derived"`; estimated values never appear in health checks.

### Diagnostics

Each diagnostic contains `id`, `rule_id`, `severity`, `title`, `message`, `evidence`, `remediation`,
`sources`, `measured`, and `value_class`.

### Metric records

The `metrics` list flattens component metric state and Prometheus query results:

```json
{
  "key": "runtime.vllm.output_tokens_per_second",
  "entity": "prometheus",
  "unit": "tokens/s",
  "value": 1610.0,
  "value_class": "derived",
  "source": "prometheus | http://127.0.0.1:9090",
  "source_type": "prometheus",
  "query": "sum(rate(vllm:generation_tokens_total[5m]))",
  "sample_count": 1,
  "observed_at": "2026-11-28T12:00:00Z",
  "note": "query aggregation: sum"
}
```

Prometheus query records include the query text and number of returned samples. Empty queries have
`value: null`, `value_class: "unavailable"`, and an explanatory note. No zero is substituted.

### Configuration source

`config_source` is the resolved path to the YAML used. The config content is not embedded, avoiding
accidental secret exposure. `validate --json` reports validation, not the full config.

### Data provenance

`mode` is `live`, `demo`, or `fixture`. Demo reports say:

> SYNTHETIC DEMO FIXTURE: ... No value is a live measurement.

The demo also writes a README alongside artifacts. Never redistribute a demo report as evidence of
real deployment capacity.

## Terminal report

Terminal output uses Rich tables and colour-coded statuses. It includes the overall status/exit code,
summary counts, source statuses, health checks, diagnostics, capacity evidence/estimate, history,
collection warnings, and limitations. The full metric list is not printed; use `--json` or `--html`.

Without a TTY, Rich emits plain text. JSON mode never emits Rich markup.

## JSON mode

`--json` prints exactly one JSON document to stdout. With `--json --html FILE` or
`--json --markdown FILE`, the file is written and the path is announced on stderr; stdout remains
valid JSON.

Config errors under `--json` print:

```json
{
  "schema_version": "1.0",
  "error": {
    "type": "config_error",
    "message": "invalid configuration: ...",
    "exit_code": 3,
    "errors": []
  }
}
```

`--json` is intended for automation. Treat the presence/absence of values as meaningful:
`unavailable` is not `0`.

## HTML report

`check`, `capacity` support `--html FILE` (demo writes `report.html`). The HTML is self-contained:

- inline CSS, no external stylesheets, scripts, fonts, or images;
- tables for summary, sources, checks, diagnostics, capacity, history, and metrics;
- escaped values via Jinja2 autoescape;
- credential-redacted source URLs;
- synthetic-fixture banner when the report mode is demo.

HTML uses the exact same report model as JSON. No external assets are fetched.

## Markdown report

`check`, `diagnose`, `capacity`, `history`, and `health` accept `--markdown FILE` (the demo writes
`report.md`). The Markdown is generated from the same `DiagnosticsReport` model as the terminal,
JSON, and HTML outputs, so statuses, evidence, and provenance cannot drift between formats.

It includes:

- overall status, exit code, mode, generation time, and data provenance (with a synthetic-fixture
  warning for demo reports);
- summary counts and critical missing sources;
- a value-provenance table defining `measured`, `derived`, `estimated`, and `unavailable`;
- source statuses;
- health checks with value, class, source, and threshold;
- diagnostics with severity, evidence bullets, remediation, sources, and classification;
- capacity estimation, benchmark compatibility, benchmark evidence, additional estimates, current
  evidence, historical throughput, GPU evidence, observed rates, and trends;
- history, collection warnings, limitations, and the full metric record table.

Every value keeps its class column. Missing observations are printed as `unavailable`, never as
zero. Free text and table cells are HTML-escaped, pipe characters and Markdown control characters
are escaped, and credential-like URLs/Bearer tokens are redacted again at render time. The output is
plain Markdown with no external assets or embedded HTML scripts.

## History

### Window and step

| Window | Step | Expected samples per window |
|---|---|---|
| `1h` | 30s | 121 |
| `6h` | 60s | 361 |
| `24h` | 300s | 289 |
| `7d` | 1800s | 337 |

The current window ends now; the previous window is the immediately preceding equal interval.
Each series is queried separately with `query_range`.

### Metrics queried

- mean DCGM GPU utilization;
- total DCGM framebuffer used;
- host CPU utilization;
- host memory free ratio;
- vLLM output token throughput, p95 latency, waiting requests, failure rate when the metric family
  exists;
- SGLang throughput and queue;
- Triton request throughput and pending requests;
- gateway request rate, failure rate, p95 latency.

Missing families produce unavailable series.

### Comparison

For each series:

- current/previous means, min/max/last, sample counts, start/end timestamps;
- percent change `(current_mean - previous_mean) / abs(previous_mean)`;
- direction: `rising`, `falling`, `flat` (within 5% of the previous mean), or
  `insufficient_data`;
- `data_sufficient`: at least `max(3, 50% of expected samples)` in the current window;
- status `ok`, `warning` (insufficient current data), or `unknown` (no samples).

Overall history status:

- `ok` when all series are sufficient;
- `warning` when at least one series has insufficient samples or no samples;
- `unknown` when all series have no data or Prometheus is unreachable.

Exit codes: `0` all sufficient, `2` partial/insufficient, `4` no usable history data. The report's
`insufficient_data` boolean is true for warning/unknown cases. A series mean is derived from
measured Prometheus samples; it is not presented as a raw measurement.

### History example

```json
{
  "window": "1h",
  "step_seconds": 30,
  "previous_window": "previous 1h",
  "source_name": "prometheus",
  "source_url": "http://prometheus:9090",
  "overall_status": "ok",
  "insufficient_data": false,
  "series": [
    {
      "key": "runtime.vllm.output_tokens_per_second",
      "label": "vLLM output token throughput",
      "query": "sum(rate(vllm:generation_tokens_total[5m]))",
      "current": {"sample_count": 121, "mean": 1604.2, "data_sufficient": true},
      "previous": {"sample_count": 121, "mean": 1540.8, "data_sufficient": true},
      "change_ratio": 0.041,
      "direction": "rising",
      "value_class": "derived",
      "status": "ok"
    }
  ]
}
```

The `method` field explains step selection and sufficiency. `notes` record connection failures or
empty-series behavior.

## Determinism and timestamps

Values come from live sources at collection time. Report `generated_at` is an RFC 3339 UTC
timestamp. Use `--json` for machine comparisons and compare series values rather than expecting
byte-identical reports.