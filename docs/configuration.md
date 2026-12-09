# Configuration

## Format

Human-authored configuration is YAML, following the shared `pai/v1` envelope:

```yaml
apiVersion: pai/v1
kind: DiagnosticsConfig
metadata:
  name: gpu-01
spec: {}
```

The schema is a strict Pydantic model in
`src/inference_capacity_diagnostics/config.py`. Unknown keys are rejected at every level. Use
`inference-diagnostics validate` to check a file before running diagnostics.

A complete example is [examples/config.example.yaml](../examples/config.example.yaml).

## Environment interpolation and precedence

String values support:

```yaml
url: ${PROMETHEUS_URL}
url: ${PROMETHEUS_URL:-http://prometheus:9090}
```

- `${VAR}` requires the variable and fails validation when missing.
- `${VAR:-default}` uses the default when the variable is unset.
- `PROMETHEUS_URL` is a shared override; when set it replaces `spec.prometheus.url` and can create a
  Prometheus section when the file omitted one.
- `PAI_CONFIG_FILE` supplies the default path for `--config`.

Effective precedence for the Prometheus URL is: environment variable > configuration file > no
Prometheus. The CLI has no Prometheus URL flag in `0.1.0`.

Secrets belong in environment variables, restricted files, or a secrets manager. Avoid embedding
credentials in committed YAML. If a URL contains userinfo or credential-like query parameters, it is
redacted in report sources. TLS client-certificate configuration is not implemented in `0.1.0`.

## Full field reference

### Top level

| Field | Type | Required | Notes |
|---|---|---|---|
| `apiVersion` | `pai/v1` | yes | Literal. |
| `kind` | `DiagnosticsConfig` | yes | Literal. |
| `metadata.name` | string | yes | 1–128 chars, starts alphanumeric, supports `.`/`_`/`-`. |
| `spec` | object | yes | Strict schema below. |

### `spec.prometheus`

Optional. Without it, history and Prometheus-backed historical capacity evidence are unavailable;
direct nvidia-smi/runtime/gateway checks can still run.

| Field | Type | Default | Notes |
|---|---|---|---|
| `url` | HTTP(S) URL | required | Prometheus base URL. |
| `timeout_seconds` | number | `10` | `0 < timeout <= 300`; applies to each HTTP query. |

The client calls `/api/v1/query` and `/api/v1/query_range`, follows no redirects, and uses no
environment proxies (`trust_env=False`). Credentials in the URL are redacted in reports.

### `spec.nodes`

| Field | Type | Default | Notes |
|---|---|---|---|
| `node_id` | string | required | Stable node identity for reporting. |
| `nvidia_smi` | `local` or `disabled` | `disabled` | At most one node may be `local` (one diagnostics host). |
| `dcgm_job` | string | `null` | Prometheus `job` label(s) used for DCGM queries. |

If no `dcgm_job` is configured, DCGM queries have no job selector. If several nodes configure
different jobs, the selector is `job=~"a|b"`. Duplicate `node_id` is rejected.

### `spec.inference[]`

| Field | Type | Default | Notes |
|---|---|---|---|
| `name` | string | required | Unique across inference and gateway endpoints. |
| `engine` | `vllm`, `sglang`, `triton` | required | Other values are rejected. |
| `base_url` | HTTP(S) URL | required | Base URL; paths are joined by slash. |
| `health_path` | path | `/health` | Must start with `/`; no query/fragment. |
| `ready_path` | path | `/ready` | Optional in the brief schema, implemented for readiness. |
| `models_path` | path | `/v1/models` | OpenAI-compatible model list for vLLM/SGLang; configure for others. |
| `metrics_path` | path | `/metrics` | Prometheus text format. |
| `version_path` | path or null | `null` | Set where the engine exposes a version endpoint (e.g. vLLM `/version`); needed for strict benchmark compatibility. |
| `timeout_seconds` | number | `10` | `0 < timeout <= 300`. |
| `model_id` | string or null | `null` | Expected model for model-readiness checks and benchmark revision corroboration. |
| `model_revision` | string or null | `null` | Expected revision. |

At least one model must be returned by a successful models endpoint for the model check to pass. A
configured model that is absent is an error. An empty observed model list is an error, not zero
models interpreted as healthy.

### `spec.gateway[]`

| Field | Type | Default | Notes |
|---|---|---|---|
| `name` | string | required | Unique endpoint name. |
| `base_url` | HTTP(S) URL | required | Gateway base URL. |
| `health_path` | path | `/health` | |
| `ready_path` | path | `/ready` | |
| `metrics_path` | path | `/metrics` | Expected `pai_gateway_*` families. |
| `timeout_seconds` | number | `10` | |

No gateway metrics are invented. Non-`pai_gateway_*` names are ignored except for recognized alias
labels interpreted in the parser.

### `spec.thresholds`

All fields are optional; defaults are shown. Invalid ranges are rejected.

| Field | Default | Valid range | Meaning |
|---|---|---|---|
| `gpu_temperature_c` | `85` | `(0, 150]` | Error at/above; warning 5 °C below. |
| `gpu_memory_free_ratio` | `0.05` | `[0, 1]` | Error below; warning below `1.5 ×`. |
| `gpu_utilization_high` | `0.95` | `[0, 1]` | Warning above; combined with queue rules. |
| `queue_depth_high` | `10` | `>= 0` | Warning at; error at `2 ×`. |
| `p95_latency_seconds` | `30` | `> 0` | Error above; warning above 80%. |
| `failure_rate_high` | `0.05` | `[0, 1]` | Error above; warning above half. |
| `disk_free_ratio` | `0.10` | `[0, 1]` | Error below; warning below `1.5 ×`. |
| `cpu_utilization_high` | `0.90` | `[0, 1]` | Host CPU warning above. |
| `system_memory_free_ratio` | `0.10` | `[0, 1]` | Host memory error below; warning below `1.5 ×`. |
| `gpu_power_ratio_high` | `0.95` | `[0, 1]` | Power draw / limit warning at. |
| `gpu_clock_ratio_low` | `0.50` | `[0, 1]` | SM clock / max warning below; thermal rule uses it too. |
| `network_errors_per_second` | `1.0` | `>= 0` | Host network error-rate warning above. |
| `ttft_p95_seconds` | `2.0` | `> 0` | Runtime TTFT check error above; warning above 80%. |
| `itl_p95_seconds` | `0.25` | `> 0` | Runtime ITL check error above; warning above 80%. |

The p95 threshold is also used for gateway p95 latency. Missing thresholds for a check that has no
configured limit are labelled "no threshold configured" rather than guessed.

### `spec.capacity`

| Field | Type | Default | Notes |
|---|---|---|---|
| `benchmark_file` | path or null | `null` | Relative paths resolve against the config file directory. |
| `confidence` | `low`, `medium`, `high` | `medium` | Caps benchmark-declared confidence (never raises it). |

`capacity --benchmark FILE` overrides this path; a relative CLI path resolves against the current
working directory.

## Validation rules

Validation rejects:

- unknown keys anywhere;
- malformed URLs or non-HTTP(S) URLs;
- endpoint paths that are not absolute or contain query/fragment;
- unsupported engine values;
- duplicate node IDs and duplicate endpoint names across inference/gateway;
- more than one local nvidia-smi node;
- thresholds outside allowed ranges or timeouts outside `(0, 300]`;
- missing metadata or empty names;
- missing required environment variables without defaults.

`validate` also emits non-fatal warnings for:
- no Prometheus endpoint (history/historical capacity evidence unavailable);
- no local nvidia-smi node (GPU evidence must come from Prometheus);
- no inference runtimes configured;
- inference runtimes without `version_path` (runtime version cannot be observed, so compatible
  benchmark capacity estimation may be refused later).

The version warning is a hint, not an error: set `version_path` when the engine exposes a version
endpoint. If the engine exposes no such endpoint, this release cannot observe the runtime version
and a benchmark compatibility check will refuse rather than guess.

## Validate a configuration

```bash
uv run inference-diagnostics validate --config examples/config.example.yaml
uv run inference-diagnostics validate --config examples/config.example.yaml --json
```

Human output:

```text
configuration valid: gpu-cluster-example
warning: no local nvidia-smi collection configured; GPU evidence must come from Prometheus
```

Exit code `0` for valid, `3` for invalid. JSON is a `ConfigValidationReport` with `valid`, `config`,
`config_name`, `errors`, and `warnings`. No secrets are printed.

## Example

See [examples/config.example.yaml](../examples/config.example.yaml) for a complete annotated-style
document. The demo writes a working configuration with loopback mock URLs in
`diagnostics-demo/config.yaml`.

## Configuration and report security

- URLs in reports are redacted for userinfo and credential-like query parameters.
- Credentials in errors are redacted for URLs and bearer tokens.
- Configuration paths and internal hostnames can still appear in reports. Treat report files as
  internal operational data.
- The tool never logs prompts, completions, API keys, or raw authorization headers.