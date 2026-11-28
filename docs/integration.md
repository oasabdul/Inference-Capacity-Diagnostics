# Integration Guide

The diagnostics repository is independent but consumes contracts from the other repositories in the
private AI infrastructure collection.

## Upstream contracts consumed

| Producer | Contract used | Diagnostics behavior |
|---|---|---|
| 01 `gpu-node-bootstrap` | Node identity/readiness concept | Operator supplies `node_id`; diagnostics does not assume bootstrap success |
| 02 `inference-runtime-manager` | Runtime endpoint: OpenAI-compatible base URL + `/health` + Prometheus metrics | Configure `spec.inference`; readiness and model IDs are probed |
| 03 `private-inference-gateway` | `/health`, `/ready`, `/metrics`, `pai_gateway_*` | Configure `spec.gateway`; upstream/failure/latency evidence |
| 04 `gpu-inference-observability` | Prometheus with DCGM/Node Exporter/engine metrics | `PROMETHEUS_URL` or `spec.prometheus.url`; read-only API |
| 05 `inference-benchmark` | Benchmark result with exact model/runtime/hardware/workload conditions | Capacity evidence file; validated/saturated + compatibility required |
| 06 `inference-model-catalog` | Canonical model ID/revision | `model_id`/`model_revision` match runtime model list and benchmark |
| 09 `private-ai-deployment-kit` | Environment variables/config conventions | Shared `PAI_*` names; no deployment actions |
| 11 `inference-security` | Tenant/key administration | Not consumed; diagnostics reads no prompts/completions |

## Runtime manager -> diagnostics

The runtime manager records a model endpoint. Map it into diagnostics:

```yaml
spec:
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
```

The runtime is only considered healthy if its HTTP probes succeed; an absent model is an error. A
missing metrics family is unavailable, not zero.

## Prometheus -> diagnostics

The observability stack should scrape:

- `dcgm-exporter` with a stable job (configure `dcgm_job`);
- Node Exporter;
- runtime `/metrics` when enabled;
- gateway `/metrics`.

The tool does not write to Prometheus. It uses `/api/v1/query` and `/api/v1/query_range` with
timeouts and no redirects.

## Gateway -> diagnostics

Map the gateway name/URL:

```yaml
spec:
  gateway:
    - name: private-gateway
      base_url: http://10.0.0.10:8080
      health_path: /health
      ready_path: /ready
      metrics_path: /metrics
```

Expect `pai_gateway_requests_total`, `pai_gateway_request_duration_seconds_bucket`,
`pai_gateway_active_requests` (with `pai_gateway_in_flight_requests` accepted as a legacy alias),
and `pai_gateway_upstream_up` for full evidence. Missing families become unavailable checks; they
are not fabricated.

## Benchmark -> diagnostics

A benchmark recorded by repository 05 should be transformable into the documented
`CapacityBenchmark` schema (or emitted in it). It must include:

- benchmark ID/source/measured-at;
- model ID and revision;
- runtime engine/version;
- GPU model/count and optional node count;
- workload input/output/context/concurrency/request shape;
- measured output throughput, request rate, p95 latency, optional TTFT/ITL/memory;
- saturation, duration, repetitions;
- validation status/method/time;
- confidence level/method/uncertainty.

Example: [examples/fixtures/benchmark.example.json](../examples/fixtures/benchmark.example.json)
(synthetic demo). Diagnostics refuses the estimate if any required compatibility check fails. See
[capacity-estimation.md](capacity-estimation.md).

## Composition recipe

```bash
# 1. Validate the diagnostics config.
inference-diagnostics validate --config /etc/pai/diagnostics.yaml

# 2. Confirm source reachability.
inference-diagnostics health --config /etc/pai/diagnostics.yaml

# 3. Investigate.
inference-diagnostics check --config /etc/pai/diagnostics.yaml
inference-diagnostics diagnose --config /etc/pai/diagnostics.yaml --json
inference-diagnostics history --config /etc/pai/diagnostics.yaml --window 6h

# 4. Estimate additional workload capacity only with validated evidence.
inference-diagnostics capacity --config /etc/pai/diagnostics.yaml \
  --benchmark /var/lib/pai/benchmarks/current.json
```

## Configuration and environment variables

- `PAI_CONFIG_FILE` supplies the config path.
- `PROMETHEUS_URL` overrides `spec.prometheus.url`.
- `GATEWAY_URL`/`OPENAI_BASE_URL` in `.env.example` are used by wrapper scripts; diagnostics uses
  explicit endpoint URLs from YAML. If you want gateway URL environment precedence, generate the
  YAML with interpolation: `base_url: ${GATEWAY_URL}`.
- `NVIDIA_VISIBLE_DEVICES` affects nvidia-smi visibility in containers.

## Not implemented

- Prometheus service discovery/label filtering beyond `dcgm_job`;
- remote node execution of nvidia-smi;
- log ingestion from runtimes;
- automatic benchmark generation;
- control actions (drain, restart, throttle, scale);
- authentication to Prometheus beyond URL credentials.

These are deliberate non-goals for `0.1.0`.