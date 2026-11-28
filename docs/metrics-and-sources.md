# Metrics and Sources

This page documents exactly which evidence the tool reads and how absent evidence is represented.
It intentionally does not promise metric families that an engine version does not expose.

## Source labels

Every `MetricValue` has a `SourceRef`:

```json
{
  "type": "prometheus",
  "name": "prometheus:dcgm",
  "target": "http://prometheus:9090",
  "query": "DCGM_FI_DEV_GPU_TEMP{job=\"dcgm\"}"
}
```

`type` is one of `nvidia_smi`, `prometheus`, `runtime`, `gateway`, `host`, `benchmark`, `config`,
`derived`, or `fixture`. `target` URLs are redacted (userinfo removed, credential query parameters
masked) at collection time. `query` preserves PromQL text, HTTP path, or nvidia-smi command detail.

## nvidia-smi

Query fields:

```text
index,uuid,name,driver_version,memory.total,memory.used,memory.free,
utilization.gpu,temperature.gpu,power.draw,power.limit,
clocks.current.graphics,clocks.max.graphics
```

The collector runs:

```bash
nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits
nvidia-smi -q
nvidia-smi topo -m
```

Derived metrics:

- `gpu.utilization_ratio = utilization.gpu / 100`
- `gpu.memory_free_ratio = memory.free / (memory.used + memory.free)`

XID errors are parsed from `nvidia-smi -q` when that driver output exposes a numeric XID line. If
the field is absent, `gpu.xid_errors` is `unavailable`, not `0`. ECC and retired-page metrics from
nvidia-smi are not parsed in `0.1.0`; Prometheus DCGM is the supported path for those and the
metrics are explicitly unavailable on the local nvidia-smi path. Topology is stored as a raw
`gpu.topology_matrix` string.

A failed `nvidia-smi` command produces an error source status and no GPU objects. A command that
reports no devices produces a warning source status and no GPU objects. A malformed row is skipped
with a warning; a completely unparsable output is an error.

## Prometheus HTTP API

Endpoints:

- `POST` is not used; read-only `GET /api/v1/query` and `/api/v1/query_range`.
- Timeouts from `spec.prometheus.timeout_seconds`.
- Redirects are not followed.
- Environment proxies are ignored to avoid surprising routing.
- Response `status` must be `"success"` and result type must be `vector`/`matrix`.
- Malformed JSON, API errors, HTTP errors, and timeouts are source/query errors.
- Empty `result` is retained as an empty query with `error` set to "Prometheus returned no series";
  it is never converted to zero.
- Non-finite samples (`NaN`, `±Inf`) are dropped and counted; an all-non-finite result is unavailable.

After the first connection/timeout failure, remaining instant queries are not attempted and are
marked unavailable, preventing repeated timeouts.

### DCGM fields consumed

The job selector is built from configured `dcgm_job` values:

- one job → `{job="dcgm"}`;
- multiple → `{job=~"dcgm-a|dcgm-b"}`;
- none → no selector.

| PromQL metric | Use | Unit/class |
|---|---|---|
| `DCGM_FI_DEV_GPU_UTIL` | GPU utilization | percent; ratio derived |
| `DCGM_FI_DEV_FB_USED` / `DCGM_FI_DEV_FB_FREE` | framebuffer | MiB measured; total/free ratio derived |
| `DCGM_FI_DEV_GPU_TEMP` | temperature | °C measured |
| `DCGM_FI_DEV_POWER_USAGE` | power draw | W measured |
| `DCGM_FI_DEV_XID_ERRORS` | XID count | measured |
| `DCGM_FI_DEV_SM_CLOCK` | SM clock | MHz measured |
| `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` | uncorrectable ECC | measured |
| `DCGM_FI_DEV_RETIRED_PENDING` | retired pages | measured |

GPU model is read from the `modelName` label when present. Node identity uses `node`, `Hostname`,
`hostname`, or `instance` labels. Prometheus and nvidia-smi evidence is merged by GPU UUID when
available; local nvidia-smi values win over unavailable Prometheus values, never over an available
measured value with a different value class without source labels.

Power limit and maximum SM clock are not part of the DCGM fields consumed. When they are absent, the
corresponding power/clock checks are `unknown`, not zero.

### Node Exporter

| Query | Purpose |
|---|---|
| `100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))` | CPU percent → derived ratio |
| `node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes` | memory free ratio |
| `min(node_filesystem_avail_bytes{fstype!~"tmpfs|overlay"} / node_filesystem_size_bytes{...})` | minimum filesystem free ratio |
| `sum(rate(node_network_receive_errs_total[5m])) + sum(rate(node_network_transmit_errs_total[5m]))` | network error rate |
| `sum(rate(node_network_receive_bytes_total[5m]))` | receive bytes/s |
| `sum(rate(node_network_transmit_bytes_total[5m]))` | transmit bytes/s |

The host state name is `prometheus-node-exporter`; aggregations are conservative (min free memory,
min disk free). Missing host queries produce unknown host checks.

### Runtime engine families

Direct runtime collection parses `/metrics` with a strict Prometheus text parser. Direct p95/TTFT/
ITL values from histogram/summary families are **derived and process-lifetime** unless the analysis
falls back to a Prometheus rate-window query. This is noted in metric notes and checks.

#### vLLM

| Family | Use |
|---|---|
| `vllm:num_requests_running` | active requests (measured gauge) |
| `vllm:num_requests_waiting` | queue depth (measured gauge) |
| `vllm:gpu_cache_usage_perc` or `vllm:kv_cache_usage_perc` | KV/GPU cache ratio (version-dependent alias) |
| `vllm:e2e_request_latency_seconds_bucket` | p95 latency (derived) |
| `vllm:time_to_first_token_seconds_bucket` | TTFT p95 (derived) |
| `vllm:inter_token_latency_seconds_bucket` | ITL p95 (derived) |
| `vllm:generation_tokens_total` | engine token counter; recent rate from Prometheus |
| `vllm:prompt_tokens_total` | prompt token counter |
| `vllm:request_success_total` | success counter |
| `vllm:request_failure_total` | optional; absent then lifetime failure is unavailable |
| `process_start_time_seconds` | uptime derived |

vLLM exposes cumulative generation-token counters, not a direct tokens/s gauge. The capacity report
therefore uses the Prometheus rate query `sum(rate(vllm:generation_tokens_total[5m]))`. Direct
`/metrics` cannot produce a recent throughput and the corresponding direct metric is marked
unavailable.

#### SGLang

| Family | Use |
|---|---|
| `sglang:num_running_reqs` | active requests |
| `sglang:num_queue_reqs` | queue depth |
| `sglang:gen_throughput` | output tokens/s gauge |
| `sglang:token_usage` | cache/token usage ratio when exposed |
| `sglang:e2e_request_latency_seconds_bucket` | p95 latency when exposed |
| `sglang:time_to_first_token_seconds_bucket` | TTFT when exposed |
| `sglang:inter_token_latency_seconds_bucket` | ITL when exposed |

SGLang failure counters are not consumed; failure evidence may come from the gateway. Absent
families are unavailable.

#### Triton

| Family | Use |
|---|---|
| `nv_inference_request_success` | success counter → request rate query |
| `nv_inference_request_failure` | failure counter → failure ratio query |
| `nv_inference_pending_request_count` | queue |
| `nv_inference_request_duration_us{quantile="0.95"}` | p95 (summary, µs → s) |
| `nv_inference_queue_duration_us{quantile="0.95"}` | queue p95 |

Triton does not expose token throughput, TTFT, ITL, KV-cache, or running-request families in its
documented Prometheus output. Those metrics are explicitly unavailable; no values are synthesized.

Runtime versions vary. If a family is renamed or removed in your engine build, the tool reports the
family absent rather than guessing a replacement. Set `version_path` when the engine exposes a
version; benchmark compatibility requires an observed version.

### Runtime HTTP endpoints

- `/health` (configurable): 2xx → ok; non-2xx → error; transport failure → unknown.
- `/ready`: 2xx → ok; non-2xx → error; 404 → unknown (not supported).
- `/v1/models`: OpenAI/engine JSON with a `data` or `models` list. A missing/invalid list is
  unknown/warning; an observed empty list is a measured error.
- `/metrics`: parsed families; a 404 means metrics unavailable and source warning.
- `version_path`: optional plain-text/JSON version endpoint; not called unless configured.

Health bodies that contain a `status` string other than `ok/healthy/ready/up` are treated as failed
even on HTTP 200.

### Gateway families

The private gateway is expected to expose:

| Family | Use |
|---|---|
| `pai_gateway_requests_total{status="...",upstream="..."}` | request/error counters |
| `pai_gateway_request_duration_seconds_bucket` (or summary) | p95 latency |
| `pai_gateway_active_requests` | active-request gauge (canonical); `pai_gateway_in_flight_requests` is accepted as a legacy alias |
| `pai_gateway_upstream_up{upstream="..."}` | upstream health |

Direct lifetime failure rate is computed only when an explicitly error-labelled counter series is
present. Absence of an error series is not treated as a measured zero. Recent failure rate and
latency use Prometheus rate queries when available. Direct p95 is labelled process-lifetime.

### Runtime and gateway Prometheus queries

Instant/range queries include:

- vLLM: output token rate, prompt token rate, request rate, running/waiting, e2e/TTFT/ITL p95,
  optional failure ratio.
- SGLang: output throughput gauge, running/queued, latency/TTFT/ITL when exposed.
- Triton: request rate, pending, p95 latency, failure ratio.
- Gateway: request rate, failure rate, p95, in-flight, upstream up/total.

Exact PromQL is stored in the report for every query. See `queries.py` for the canonical definitions.

## Host via psutil (optional)

If the optional `host` extra is installed, the local diagnostics host adds CPU utilization, CPU
count, memory available/total, disk free/total for the filesystem root, and cumulative network
errors/received/sent bytes. Cumulative counters are labelled as cumulative; a rate requires two
observations or Prometheus. Absence of psutil is not an error when Prometheus host evidence exists.

## Benchmark evidence

Benchmark measurements are read only from the supplied YAML/JSON file. They carry
`source_type=benchmark`, a note with the measured-at time, and `value_class=measured` (for the
benchmark's conditions). They are not live measurements by the diagnostics run. See
[capacity-estimation.md](capacity-estimation.md).

## What the tool never does

- Query or store prompts/completions.
- Assume an absent metric family is zero.
- Fabricate engine metric names.
- Use nvidia-smi on remote nodes (local only).
- Compute capacity from utilization alone.
- Write to Prometheus or any monitored service.