# Troubleshooting

Start with:

```bash
inference-diagnostics health --config CONFIG --json
inference-diagnostics check --config CONFIG --json > check.json
```

`health` distinguishes reachable sources from unavailable/unhealthy ones. `check` reports per-metric
checks and source statuses. Overall `unknown` means evidence is missing, not necessarily that the
service is broken.

## Configuration errors

### `configuration error ...` and exit 3

Run `validate --config CONFIG`. Common causes:

- unknown keys (including a typo in `thresholds`);
- missing required `apiVersion`, `kind`, `metadata.name`, or `spec`;
- a URL not beginning with `http://` or `https://`;
- duplicate node IDs or endpoint names across inference+gateway;
- more than one `nvidia_smi: local` node (one diagnostics host only);
- threshold out of range or timeout `>300`/`<=0`;
- `${ENV_VAR}` missing and no default.

### Environment interpolation did not happen

- `${VAR}` is required; `${VAR:-default}` has a fallback.
- `PROMETHEUS_URL` deliberately overrides `spec.prometheus.url` when set.
- Check that `PAI_CONFIG_FILE` is not pointing at a different file than the explicit `--config`.

### Config validates but capacity refuses

Validation checks structure, not benchmark compatibility. Read
`capacity.estimation.compatibility`; model revision, runtime version, GPU model, GPU count, and
validation/saturation must all match. See [capacity-estimation.md](capacity-estimation.md).

## Prometheus

### `Prometheus API unavailable or all queries failed` / overall unknown

- Verify the URL from the diagnostics host: `curl -s "$PROMETHEUS_URL/api/v1/query?query=up"`.
- Check DNS, firewall, TLS, reverse proxy, and timeout.
- The tool does not follow redirects and ignores environment proxies. A URL that only works through
  a proxy will fail.
- Check whether `/api/v1/query` is blocked for the diagnostic identity.

### Prometheus reachable but no DCGM GPU series

- Check dcgm-exporter is running and scraped.
- Check the configured `dcgm_job` matches the Prometheus `job` label. If no `dcgm_job` is set, the
  query is unfiltered; if it is wrong, `DCGM_FI_DEV_*` returns empty.
- Query `DCGM_FI_DEV_GPU_UTIL` manually; an empty vector is unavailable, not a zero reading.
- The report's `prometheus.dcgm` check is `unknown`, and `prometheus_or_dcgm_unavailable` may be
  triggered.

### No Node Exporter host series

- Check node-exporter scrape targets and labels.
- The host checks become unknown; they do not default to healthy.
- Install the optional psutil extra for local host metrics if appropriate.

### Prometheus history has no data

- `history --window` requires a configured Prometheus.
- Check the range query timestamps and Prometheus retention. A 7d window may exceed retention.
- Empty series raise `insufficient_data: true`; the report marks `unknown`/`warning`.
- PromQL uses `rate(...[5m])`; very old/stale samples may not produce a recent rate.
- Step and window are documented in [reports-and-history.md](reports-and-history.md).

## GPU

### `nvidia-smi executable not found`

- Install the NVIDIA driver utilities on the diagnostics host, or set `nvidia_smi: disabled` and use
  Prometheus/DCGM for remote GPU evidence.
- The GPU checks become `unknown`, not healthy. Overall may become `unknown` if GPU telemetry was
  critical.

### `nvidia-smi` permission/driver failure

- Run `nvidia-smi` as the diagnostics user; container environments need the NVIDIA runtime/device
  access. Do not mount the Docker socket just for diagnostics.
- A nonzero exit or timeout is a source error. The report does not attempt to query more GPUs.

### XID/ECC is unavailable

- Some driver versions do not expose XID in `nvidia-smi -q`; the local path leaves it unavailable.
- ECC/retired pages are not parsed from the local nvidia-smi path in `0.1.0`; use DCGM series.
- Do not interpret unavailable as zero. The diagnostic engine marks the hardware rule not evaluable
  when there is no evidence.

### GPU power/clock unknown

- DCGM does not supply power limit or maximum SM clock in the consumed fields. The check says
  unknown when a limit is required.
- nvidia-smi can supply both when local collection is enabled.

## Runtime

### Health/readiness fails

- Inspect the runtime logs and `/health` body. A 200 body with an unhealthy `status` string is
  treated as failed.
- 404 readiness means "not supported/unknown", not necessarily broken; configure `ready_path` only
  where the endpoint exists.
- A transport error means the diagnostics host cannot connect. Check listen address, DNS, TLS, and
  container networking from the diagnostics host specifically.
- The runtime failure diagnostic is critical.

### Model list empty or missing configured model

- Verify the models path. vLLM/SGLang usually expose `/v1/models`; set `models_path` for other
  engines.
- The configured `model_id`/`model_revision` must appear in the runtime response. A base model ID
  without an `@revision` requires configured revision corroboration for benchmark compatibility.
- An empty observed list is an error, not "zero models = fine". A missing/404 endpoint is unknown.

### Requests/queue/latency unavailable

- Check `GET base_url/metrics` and compare family names with
  [metrics-and-sources.md](metrics-and-sources.md).
- vLLM versions may rename cache gauges (`gpu_cache_usage_perc` vs `kv_cache_usage_perc`); the parser
  supports both.
- vLLM output token throughput is not a direct gauge; Prometheus rate queries are needed. Without
  Prometheus, current output throughput is unavailable.
- Direct p95/TTFT/ITL from histograms are process-lifetime and labelled as such.

### Failure rate unavailable

- vLLM does not universally expose a failure counter. Absence is not zero failures.
- Gateway `pai_gateway_*` failures can provide failure evidence. Configure the gateway section.
- The failure-rate check remains unknown if no evidence exists.

## Gateway

- Verify `/health`, `/ready`, and `/metrics`.
- Check upstream health series `pai_gateway_upstream_up`.
- If request counters lack an explicit error-labelled series, lifetime failure rate is unavailable.
  The recent failure rate requires a Prometheus rate query.
- Gateway direct p95 is process-lifetime; recent p95 comes from Prometheus.

## Capacity

### `capacity_estimation: unavailable` with no benchmark

This is expected. Supply `--benchmark FILE` or `spec.capacity.benchmark_file`. Never infer capacity
from utilization.

### `status: refused`

Read the compatibility table. Common reasons:

- validation status is `unvalidated`;
- `measurements.saturated` is false;
- no configured runtime uses the benchmark engine;
- model ID/revision is not observed (or revision is absent from model IDs and configuration);
- runtime version is missing or differs;
- GPU model differs or is missing;
- GPU count differs;
- current measured throughput exceeds the benchmark reference.

Refusal is deliberate. Fix the evidence rather than editing the estimator to "make it work".

### `status: unavailable` despite a benchmark

Compatible evidence requires current measured throughput. Ensure the Prometheus runtime token-rate
query returns data (vLLM/SGLang) or that the engine exposes a throughput gauge (SGLang). Triton lacks
token throughput, so token headroom is unavailable. Complete active/queue evidence is needed for
concurrency headroom; partial sums are not used.

### Estimates look small

The estimator subtracts current throughput from a validated saturated benchmark. It does not model
future optimization, batching, speculative decoding, or a different workload. The number is valid
only under the benchmark conditions and is labelled `estimated`.

## Demo

`inference-diagnostics demo` works offline and needs no GPU, Docker, or Prometheus. If it fails:

- confirm the output directory is writable;
- confirm binding a loopback ephemeral port is allowed;
- run with `--output /tmp/diag-demo` to rule out repository permissions;
- inspect the traceback text; demo failures exit `4`.

The demo report's overall status may be `warning` because the fixtures intentionally include
degraded evidence. The demo command still exits `0`; artifact generation succeeded.

## Reports

- `--json` must be pure JSON; warnings/HTML path messages go to stderr.
- `--html` is self-contained. If a browser renders no styling, the file was likely truncated.
- Credentials in source URLs are redacted, but hostnames, paths, and config paths remain. Treat
  reports as internal data.
- If a report shows `unavailable` for a metric you expect, use the metric's `query` and `source`
  fields to reproduce the query manually.

## Diagnostic quality

The tool avoids false certainty but can still miss a problem when sources are missing. If a rule was
not evaluable, the summary counts it. Do not turn a partial report into an all-clear: inspect
`critical_sources_missing`, `checks_unknown`, and `rules_not_evaluable`.