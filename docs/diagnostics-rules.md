# Diagnostic Rules

The diagnostic engine runs after collection and health-check construction. Each triggered finding
contains evidence, a value class, source labels, and a concrete remediation. A rule with missing
prerequisite data is counted as not evaluable rather than reported as clean.

## Rule catalogue

| Rule ID | Trigger | Typical severity | Evidence | Remediation |
|---|---|---|---|---|
| `gpu_memory_exhaustion` | GPU free framebuffer ratio below threshold; or near threshold warning band; or runtime KV/GPU cache ≥95% when GPU memory evidence is absent/non-actionable | critical/warning | free ratio, source/class, runtime cache usage | lower max context/concurrency, KV quota, drain before OOM, add capacity only with measured headroom |
| `gpu_hardware_errors` | XID >0, uncorrectable ECC >0, or pending retired pages >0 | critical | per-GPU counts and source | drain/reset, collect `nvidia-smi -q`/kernel logs, hardware case |
| `gpu_thermal_throttling` | temperature within 5 °C of the configured limit or above **and** SM clock below the low-clock ratio | critical/warning, always derived | temperature and clock ratio | inspect airflow/fan/inlet/power cap, compare DCGM thermal violations and a controlled benchmark |
| `model_loading_failure` | readiness error, model-list request error, observed empty model list, or configured model absent | critical | HTTP status/error, model list | inspect model path/revision/permission/GPU memory/tokenizer logs before routing traffic |
| `queue_latency_pressure` | queue ≥ configured threshold and latency above configured p95; if latency evidence is unavailable, a warning says impact is unknown | warning | queue, latency, source/class | reduce arrivals/concurrency, KV pressure, batch balance; add capacity only with measured headroom |
| `runtime_failure` | health probe error/unreachable or runtime source unavailable | critical | probe/transport/source | inspect orchestrator state, OOM/crash logs, port binding, model load; preserve evidence before restart |
| `runtime_restart_loop` | uptime <120s | warning, explicitly not proof of a loop | uptime one-sample | inspect restart counts/events, exit codes, health timeouts |
| `connectivity_failure` | any configured runtime/gateway probe has a transport failure | warning | per-probe unreachable errors | DNS, routes, firewall, TLS, listen address, process state |
| `insufficient_storage` | disk free ratio below threshold (critical) or within the 1.5× warning band | critical/warning | free ratio/source | remove stale caches/logs, expand/move, preserve log headroom |
| `unexpected_gpu_utilization` | high GPU utilization while complete active-request evidence is zero; or all GPUs below 10% with a large queue | warning | utilization, active/queue, sources | identify GPU process, verify routing/scheduler/request metrics, do not kill blindly |
| `failure_rate_spike` | runtime or gateway failure rate above configured threshold | warning | rate/source/class | inspect status codes, errors, timeouts, auth and upstream health |
| `prometheus_or_dcgm_unavailable` | Prometheus API unreachable, or reachable Prometheus without DCGM GPU series | warning | API status or zero-sample query | restore Prometheus / dcgm-exporter scrape and job selector; do not infer healthy GPUs from absence |

## Conservative behavior

- **Thermal rule** requires both high temperature and a low clock. A low clock with normal
  temperature is not labelled thermal. The finding says the combination is "consistent with" and
  explicitly "not proof"; the value class is `derived`.
- **Restart rule** uses one uptime observation. It warns that repeated short uptimes would be
  suspicious and tells the operator to inspect restart counters; it does not assert a loop.
- **Queue rule** can emit a warning when queue depth is high but latency is unavailable, stating
  that latency impact is unknown rather than claiming high latency.
- **Memory rule** with high runtime cache only triggers when there is no actionable GPU
  free-memory finding; it labels cache pressure, not a proven OOM.
- **Unexpected utilization** requires complete active-request evidence. A partial sum across
  runtimes is never used.
- **Failure rate** may come from a recent Prometheus rate (preferred) or a lifetime counter ratio.
  The source/note distinguishes them. Missing failure evidence is `unknown`, never `0%`.

## Overall status and exit

Diagnostics are combined with checks for the report status:

1. Any check error or critical diagnostic → `error` (exit `1`).
2. Any critical source missing → `unknown` (exit `4`).
3. Any warning check/diagnostic → `warning` (exit `2`).
4. Any unknown check → `unknown` (exit `4`).
5. Otherwise `ok` (exit `0`).

A report with partial data still includes all findings gathered. The HTML/JSON summary includes
`rules_evaluated`, `rules_triggered`, `rules_not_evaluable`, and the critical sources missing.

## Example

```json
{
  "rule_id": "queue_latency_pressure",
  "severity": "warning",
  "title": "High queue depth with high request latency",
  "message": "vllm-main has 15 waiting request(s) and p95 latency 40.000s, above the configured 30.000s.",
  "evidence": [
    "waiting=15 (measured; runtime:vllm-main | ...)",
    "p95=40.000s via runtime lifetime (derived)"
  ],
  "remediation": "Reduce arrivals/concurrency, inspect KV-cache pressure and worker utilization, and add capacity only when measured throughput headroom supports it.",
  "value_class": "derived",
  "measured": false
}
```

The exact JSON keys are part of the report schema; see [reports-and-history.md](reports-and-history.md).