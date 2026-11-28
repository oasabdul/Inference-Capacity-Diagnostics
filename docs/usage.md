# Usage

## Command surface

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

`--config` may be supplied by `PAI_CONFIG_FILE`. `PROMETHEUS_URL` overrides the file's Prometheus
URL when set.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Healthy / no critical or warning findings / validation success / demo success |
| `1` | Critical error finding (check error or critical diagnostic) |
| `2` | Warning/degraded, insufficient history data, or invalid CLI argument value |
| `3` | Configuration error |
| `4` | Critical data source unavailable, all evidence unavailable, or unknown overall |

The demo exits `0` after generating its artifacts. The simulated report inside the demo can carry
`overall_status=warning` and a report `exit_code` of `2`; the demo command itself is successful.

`capacity` exit status reflects infrastructure health checks, not whether a capacity estimate was
possible. Refused/unavailable estimation is reported in `capacity.estimation` (and the HTML/terminal
report) with a reason. It does not by itself convert a healthy check result into a failing exit code.
This avoids treating "no benchmark was supplied" as a production incident. CI or automation that
requires an estimate should inspect `capacity.estimation.status`.

`health` reports source reachability/status. Any source with `error` or `unknown` maps to overall
`unknown` and exit `4`; source warnings map to exit `2`; all sources `ok` maps to `0`.

## `check`

Runs collectors once, builds health checks, and renders the report. Does not run the full diagnostic
rule set.

```bash
inference-diagnostics check --config config.yaml
inference-diagnostics check --config config.yaml --json > check.json
inference-diagnostics check --config config.yaml --html check-report.html
inference-diagnostics check --config config.yaml --markdown check-report.md
```

Use this for a periodic operator snapshot. JSON contains all metric records, sources, checks, query
texts, sample counts, and the overall status. `--markdown` writes the same report model as a
GitHub-flavoured Markdown file suitable for a ticket, pull request, or incident note.

## `diagnose`

Runs health checks and diagnostic rules with evidence and remediation.

```bash
inference-diagnostics diagnose --config config.yaml
inference-diagnostics diagnose --config config.yaml --json > diagnose.json
inference-diagnostics diagnose --config config.yaml --markdown diagnose.md
```

Each diagnostic includes:

- `rule_id` and stable `id`;
- severity (`critical`, `warning`, `info`, `unknown`);
- title and message;
- `evidence` strings with source/class information;
- `remediation`;
- `sources`;
- `measured` boolean and `value_class`.

Rules that cannot be evaluated due missing evidence are counted in the summary
(`rules_not_evaluable`) rather than converted into false negatives or false findings.

## `capacity`

Collects current evidence, queries historical windows (1h/60s step) when Prometheus is available, and
loads benchmark evidence if configured or supplied.

```bash
inference-diagnostics capacity --config config.yaml --json > capacity.json
inference-diagnostics capacity --config config.yaml \
  --benchmark evidence/benchmark.json --html capacity-report.html
inference-diagnostics capacity --config config.yaml \
  --benchmark evidence/benchmark.json --markdown capacity-report.md
```

`--html` and `--markdown` may be combined with each other and with `--json`; when `--json` is used,
stdout remains a single JSON document and written report paths are announced on stderr.

Without benchmark evidence:

```json
{
  "capacity": {
    "estimation": {
      "status": "unavailable",
      "reason": "No benchmark file supplied. capacity_estimation is unavailable because additional capacity cannot be claimed without measured benchmark evidence."
    }
  }
}
```

With incompatible evidence, `estimation.status` is `refused` and `compatibility` lists the failed
condition. See [capacity-estimation.md](capacity-estimation.md).

## `history`

Requires `--window`. Uses only Prometheus `query_range`; does not run GPU/runtime collectors.

```bash
inference-diagnostics history --config config.yaml --window 1h
inference-diagnostics history --config config.yaml --window 6h --json
```

Step selection:

| Window | Step |
|---|---|
| 1h | 30s |
| 6h | 60s |
| 24h | 300s |
| 7d | 1800s |

Queries run over the current window and the immediately preceding equal window. The report includes
per-series sample counts, means/min/max/last, percent change, direction, sufficiency, query text, and
source. Empty series are `unavailable` and mark `insufficient_data: true`. See
[reports-and-history.md](reports-and-history.md).

## `health`

Probes configured sources and prints source-level health. It runs collectors (including runtime and
gateway probes) but does not evaluate threshold checks.

```bash
inference-diagnostics health --config config.yaml --json
```

Use it as the first step when a report is unexpectedly `unknown`.

## `validate`

Strict schema validation without contacting any endpoint.

```bash
inference-diagnostics validate --config config.yaml
inference-diagnostics validate --config config.yaml --json
```

## `demo`

Runs the real pipeline against packaged synthetic fixtures served by a loopback mock HTTP server.
No GPU, Docker, or Prometheus required.

```bash
inference-diagnostics demo
inference-diagnostics demo --output /tmp/diagnostics-demo
```

Default output: `./diagnostics-demo/`.

Artifacts:

- `report.json`, `report.html`, `report.md` — capacity report with checks, diagnostics, metrics,
  sources, and benchmark estimate in machine-readable, HTML, and Markdown form;
- `config.yaml` — demo config (ephemeral loopback mock URLs);
- `benchmark.json` — synthetic validated benchmark evidence;
- `fixtures/` — synthetic payloads used by the mock server;
- `README.md` — provenance reminder.

The report's `data_provenance` says the data is synthetic and no value is a live measurement. The
demo is intended to demonstrate the pipeline and report shapes, not to validate any real model.

## `version`

```bash
inference-diagnostics version
# inference-diagnostics 0.1.0
```

## Reading a report

Every value carries:

- `source`: source name plus target/query when available (credentials redacted);
- `value_class`: `measured`, `derived`, `estimated`, or `unavailable`;
- a sample count for aggregated Prometheus queries;
- a generation timestamp and report schema version.

Important interpretation rules:

1. `unavailable` does **not** mean zero. It means no usable observation.
2. `derived` means the tool computed the number from measurements; the source line identifies the
   measurement path.
3. `estimated` applies to capacity headroom only. It is never a live measurement.
4. A check marked `unknown` means the threshold was not evaluated; do not treat it as passing.
5. Overall `unknown` means at least one critical source or check is missing.

## Example operator workflow

```bash
# 1. Validate.
inference-diagnostics validate --config /etc/pai/diagnostics.yaml

# 2. Confirm sources are reachable.
inference-diagnostics health --config /etc/pai/diagnostics.yaml

# 3. Snapshot and investigate.
inference-diagnostics check --config /etc/pai/diagnostics.yaml --html /var/tmp/check.html
inference-diagnostics diagnose --config /etc/pai/diagnostics.yaml --json > /var/tmp/diagnose.json

# 4. Trend Prometheus evidence.
inference-diagnostics history --config /etc/pai/diagnostics.yaml --window 6h

# 5. Capacity only with validated benchmark evidence.
inference-diagnostics capacity --config /etc/pai/diagnostics.yaml \
  --benchmark /var/lib/pai/benchmarks/current.json --json > /var/tmp/capacity.json
```