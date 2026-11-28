# Capacity Estimation Methodology

## Core rule

The tool will not claim additional capacity without **measured benchmark evidence** that is
validated, saturated, and compatible with the observed deployment. If that is not available, the
capacity report says `unavailable` or `refused` with a reason. Current observations are still
reported.

## Capacity evidence report

`capacity` collects and reports, each with source and class:

- current active requests (per runtime and a complete-only total);
- current queue depth (per runtime; total only when every runtime exposes it);
- current output token throughput from recent Prometheus rates or an engine gauge;
- historical output throughput from a Prometheus `query_range` over **1h with 60s step**;
- per-GPU utilization, memory used, free ratio, temperature, and complete-only mean utilization;
- recent p95 latency trend over 1h;
- recent failure-rate trend over 1h;
- observed request/token rates for runtimes and gateway.

Partial sums are not emitted. If one runtime does not expose queue depth, the total queue is
`unavailable`, not a sum of the others. If one engine lacks token throughput (Triton), the aggregate
output-token rate is unavailable.

## Benchmark document schema

YAML or JSON, strict Pydantic validation:

```yaml
apiVersion: pai/v1
kind: CapacityBenchmark
metadata:
  name: h100-vllm-7b
spec:
  benchmark_id: bench_9f1e0c6d2a7b48c3a1f5e9d0b7c26431
  source: inference-benchmark
  measured_at: "2026-11-27T02:00:00Z"
  model:
    id: Qwen/Qwen2.5-7B-Instruct
    revision: main
  runtime:
    engine: vllm          # vllm | sglang | triton
    version: 0.6.3
  hardware:
    gpu_model: NVIDIA H100 80GB HBM3
    gpu_count: 2
    node_count: 2         # optional
  workload:
    input_tokens: 512
    output_tokens: 256
    context_tokens: 768
    concurrency: 40
    request_shape: chat completion with 512 input / 256 output tokens
  measurements:
    output_tokens_per_second: 1850.0
    requests_per_second: 7.4
    p95_latency_seconds: 1.05
    ttft_p95_seconds: 0.28
    itl_p95_seconds: 0.04
    gpu_memory_used_gib: 146.0
    saturated: true
    duration_seconds: 600
    repetitions: 3
  validation:
    status: validated     # validated | unvalidated
    method: three 10-minute steady-state repetitions; p95 variance below 5%
    validated_at: "2026-11-27T03:30:00Z"
    notes: synthetic example
  confidence:
    level: high           # low | medium | high
    method: repeated steady-state measurements with recorded variance
    uncertainty: approximately ±8% output throughput at benchmark conditions
```

Required semantics:

- `validation.status` must be `validated`.
- `measurements.saturated` must be `true` for additional-headroom estimation. A non-saturated
  benchmark point does not establish a ceiling.
- `benchmark_id`, `source`, model ID/revision, engine/version, hardware, workload assumptions,
  throughput/latency measurements, validation, and confidence/uncertainty are all required.
- `gpu_memory_used_gib`, TTFT, and ITL are optional; absent optional measurements are shown as
  unavailable evidence.

## Compatibility requirements

The estimator refuses if any of these fail:

| Check | Requirement |
|---|---|
| validation | `validation.status == "validated"` |
| saturation | `measurements.saturated == true` |
| runtime engine | an observed runtime uses `runtime.engine` |
| model/revision | an observed runtime model equals the benchmark ID with the benchmark revision (or configured revision corroborates a base ID) |
| runtime version | an observed runtime version equals the benchmark version (leading `v` normalized); missing version refuses |
| GPU model | normalized observed GPU model equals benchmark `gpu_model`; missing GPU model refuses |
| GPU count | observed GPU count exactly equals benchmark `gpu_count` |
| current throughput | available and not greater than benchmark throughput; greater is refused as non-comparable |
| node count | optional; if present, shown as a **warning** because node count is not independently verified |

Compatibility evidence is included in `estimation.compatibility` with `ok`, `warning`, or `refused`.
A warning does not block estimation; a refusal does. `model`, `runtime_version`, and `gpu_model` are
deliberately strict because extrapolating from a different model/version/GPU is unsafe.

## Estimation method

Method id: `validated-benchmark-headroom-v1`.

Only when compatibility passes and current measured output throughput exists:

```text
additional output tokens/s = benchmark.output_tokens_per_second - current measured output tokens/s
```

Values are clamped at zero. If current throughput exceeds the benchmark reference, the estimate is
refused rather than treated as zero headroom.

When complete current evidence exists, the report also computes:

```text
additional requests/s = benchmark.requests_per_second - current measured request rate
additional concurrent requests = benchmark.workload.concurrency
                                  - (current active requests + current queue depth)
```

Each additional value is labelled `estimated`. The benchmark measurements remain `measured` under
their recorded conditions. Current measurements remain `measured` or `derived`.

## Confidence and uncertainty

The estimate's confidence is the lower of:

- benchmark-declared confidence;
- configuration `spec.capacity.confidence` (a cap, never an upgrade).

`confidence.method` describes both the benchmark's validation method and the headroom method.
`confidence.uncertainty` includes the benchmark's declared uncertainty plus a statement that the
headroom subtraction is a single-point estimate. No statistical confidence interval is fabricated.

## Statements and limitations

Every available/refused/unavailable estimate includes a statement, and available/refused estimates
include:

- benchmark ID and source;
- model and revision;
- runtime and version;
- hardware configuration;
- workload assumptions (input/output/context/concurrency/request shape);
- benchmark throughput/latency measurements;
- confidence/uncertainty and method;
- the explicit statement that **extrapolation beyond validated conditions is not guaranteed**;
- that no replica count, cost, or future hardware capacity is claimed.

## Statuses

| Status | Meaning |
|---|---|
| `available` | Compatible validated evidence and required current measurements exist; at least one estimated headroom dimension is present. |
| `unavailable` | No benchmark was supplied, or a compatible benchmark exists but current measurements needed for headroom are missing. |
| `refused` | Benchmark evidence is invalid/unvalidated/unsaturated, incompatible, or current throughput is non-comparable. |

`capacity_estimation: unavailable` with reason is printed when no benchmark is supplied. The CLI
still reports current/historical evidence. Capacity estimation status is separate from the process
exit code, which reflects health checks. Automation must inspect the status explicitly.

## Why not use utilization headroom?

A simple `100% - utilization` calculation ignores workload shape, latency objectives, memory
capacity, batching, and saturation effects. It would produce a precise-looking number without
evidence. This tool refuses that approach.

## Historical throughput

`capacity` queries Prometheus `query_range` for throughput over the last hour with 60s steps. The
report shows the window mean, sample count, min/max in the note, query text, and source. If the range
API is unreachable or returns no samples, the historical value is `unavailable`; current instant
measurements may still be available.

## Benchmark-refusal example

```json
{
  "status": "refused",
  "reason": "no configured runtime uses engine sglang",
  "compatibility": [
    {"id": "validation", "status": "ok", "message": "benchmark validation is validated"},
    {"id": "saturation", "status": "ok", "message": "benchmark declares a saturated, steady-state measurement"},
    {"id": "runtime_engine", "status": "refused", "message": "no configured runtime uses engine sglang"}
  ],
  "statement": "capacity_estimation: refused — the supplied benchmark is not compatible with observed conditions. No capacity number is produced."
}
```

See [examples/fixtures/benchmark.example.json](../examples/fixtures/benchmark.example.json) for a
synthetic demo document. It is labelled synthetic and is not evidence about any real deployment.