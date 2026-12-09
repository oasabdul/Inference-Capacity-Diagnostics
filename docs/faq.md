# Frequently asked questions

## What does this tool actually do?

`inference-diagnostics` collects read-only evidence from GPU, host, inference-runtime, gateway,
and Prometheus sources; runs health checks and diagnostic rules; and renders the result as
terminal, JSON, HTML, or Markdown. It also reports capacity evidence and, only when a validated
benchmark supports it, an estimated amount of additional workload capacity.

It does not deploy, restart, scale, or mutate inference workloads.

## Which sources are supported?

- Local `nvidia-smi` for GPU model, driver, CUDA, memory, utilization, temperature, power,
  clocks, topology, and XID evidence where the installed driver exposes it.
- The Prometheus HTTP API (`/api/v1/query` and `/api/v1/query_range`) for DCGM, Node Exporter,
  vLLM, SGLang, Triton, and `pai_gateway_*` families.
- Inference runtime endpoints for health, readiness, model listing, metrics, and an optional
  version path.
- Gateway endpoints for health, readiness, metrics, upstream health, and latency.
- Optional local `psutil` host metrics when the `host` extra is installed.

Only documented metric families and configured endpoints are queried. See
[metrics-and-sources.md](metrics-and-sources.md).

## Do I need a GPU, Prometheus, or network access to try it?

No. `inference-diagnostics demo` runs entirely offline against synthetic fixtures and a loopback
server. It writes a report that is explicitly labelled synthetic, not a live measurement.

A real deployment normally needs at least one configured source. If no source is reachable, the
report says `unknown` rather than `ok`.

## Why is a value `unavailable` instead of `0`?

Because zero is an observation and missing data is not. An empty Prometheus result, absent metric
family, timeout, 404 endpoint, or malformed response is recorded as unavailable with a note
describing why. Treating that as zero would silently turn a blind spot into a healthy-looking
number.

## What do `measured`, `derived`, `estimated`, and `unavailable` mean?

| Class | Meaning |
|---|---|
| `measured` | Read directly from a source sample, such as a DCGM gauge or a counter value. |
| `derived` | Calculated from observed samples, such as a ratio, sum, or histogram quantile. |
| `estimated` | Produced by the benchmark-headroom method; not a direct observation. |
| `unavailable` | No usable observation exists. `value` is `None`, never zero. |

Every report record also carries a source, and usually a query or note, so an operator can
reproduce the number.

## Why is the overall status `unknown` when a source is unreachable?

`unknown` means evidence is missing, not that the service is definitely broken. If a critical
source such as Prometheus or the runtime cannot be reached, the tool refuses to claim health.
See [usage.md](usage.md) for exit codes.

## Why did capacity estimation refuse my benchmark?

The estimator requires all of the following before it produces a number:

- the benchmark declares `validation.status: validated`;
- the measurement is marked saturated and steady-state;
- engine, model/revision, runtime version, GPU model, and GPU count match what this run observed;
- current measured output throughput is available and does not exceed the benchmark reference.

A refusal lists each compatibility check and its evidence. Fix the mismatch or supply a compatible
benchmark; the tool does not guess around it. See [capacity-estimation.md](capacity-estimation.md).

## Is the capacity estimate a maximum, a replica count, or a forecast?

No. It is a single-point headroom subtraction:

```text
additional tokens/s = validated benchmark throughput - current measured throughput
```

Request and concurrency headroom are calculated the same way from complete observations. The
estimate does not extrapolate a curve, predict future hardware, count replicas, or claim a
guaranteed ceiling. Those limitations are included in the report.

## Why does direct vLLM output not show a recent tokens/s rate?

vLLM exposes cumulative generation-token counters. A recent rate needs a time window, so the
direct runtime collector marks throughput unavailable and points to the Prometheus
`rate(...)` query instead. This is deliberate; a difference between two scrapes is not
substituted for a real rate.

## Why are TTFT, ITL, or KV-cache values unavailable for Triton?

Triton's documented Prometheus output does not expose those families in the form this tool
consumes. Unsupported values stay unavailable instead of being approximated from unrelated
metrics. Use Prometheus or a source that documents the family if you need them.

## What does `history` compare?

`history` issues Prometheus range queries for a selected window (`1h`, `6h`, `24h`, or `7d`) and
compares the current window with the immediately previous window of the same length. It reports
sample counts, step size, direction, and an `insufficient_data` flag when fewer than three samples
exist. History is not run by `check` or `capacity`; those commands use their own range queries for
supported capacity trends.

See [reports-and-history.md](reports-and-history.md).

## Which report format should I use?

- Terminal for an interactive operator snapshot.
- JSON for automation, storage, or diffing. The schema is versioned (`schema_version: "1.0"`).
- HTML for a self-contained artifact that can be attached to a ticket without external assets.
- Markdown for pull requests, incident notes, and GitHub comments.

All formats come from the same report model, so statuses, provenance, and evidence should agree.

## Are credentials, prompts, or completions collected?

No prompt or completion content is read. URLs are requested read-only, and URL userinfo,
credential-like query parameters, authorization headers in error text, and common token patterns
are redacted at render time. Reports can still contain internal hostnames and metric labels; treat
them as private operational data.

## Can I use an authenticated Prometheus or custom TLS setup?

This release does not configure Prometheus auth headers or custom CAs. Use a local reverse proxy
or an authenticated scrape endpoint that the diagnostics host can reach without embedding
credentials in the config. See [security.md](security.md).

## Why does `nvidia-smi` show less detail than DCGM?

The local collector is limited to what `nvidia-smi` exposes for one diagnostics host. ECC and
retired-page detail are read from DCGM Prometheus families when available. Use DCGM for fleet-wide
GPU evidence.

## How do I add a new metric, check, or diagnostic rule?

Read [CONTRIBUTING.md](../CONTRIBUTING.md) and [diagnostics-rules.md](diagnostics-rules.md). New
evidence needs a documented source, a value class, an unavailable path, and a test for present,
missing, malformed, and partial data. Capacity changes additionally need benchmark evidence.

## Where do I report a bug or a security issue?

Bugs and feature requests use the GitHub issue forms. Security issues should follow
[SECURITY.md](../SECURITY.md) and must not be posted publicly.
