# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Markdown report output via `--markdown FILE` for `check`, `diagnose`, `capacity`, `history`, and
  `health`, plus `report.md` in demo artifacts. Markdown uses the same report model as terminal,
  JSON, and HTML output and includes overall/source statuses, checks, diagnostics with
  severity/evidence/remediation, capacity and benchmark evidence, provenance classes, history, and
  limitations. Values are HTML-escaped and credentials are redacted at render time.

### Changed

- `validate` now warns when an inference runtime has no `version_path`. Runtime version evidence is
  required for benchmark compatibility, so the warning explains why a later capacity estimate may
  be refused.

### Tests

- Cover a Prometheus range-query HTTP failure in capacity collection: historical throughput and
  latency/failure trends are `unavailable` with the failure reason, not zero or empty trends.


## [0.1.0] - 2026-11-28

### Added

- Initial `inference-diagnostics` CLI with `check`, `diagnose`, `capacity`, `history`, `health`,
  `validate`, `demo`, and `version` commands.
- Strict `pai/v1` `DiagnosticsConfig` schema with environment interpolation, unknown-key rejection,
  URL/path/name/threshold validation, and `PROMETHEUS_URL` override.
- Local `nvidia-smi` collector for GPU, memory, utilization, temperature, power, clocks, driver,
  CUDA, XID (where available), and topology evidence.
- Prometheus HTTP API collectors for DCGM, Node Exporter, vLLM, SGLang, Triton, and
  `pai_gateway_*` metric families, with explicit empty/malformed/timeout handling.
- Runtime collectors for health, readiness, model listing, metrics, and optional version.
- Gateway collectors for health, readiness, `pai_gateway_*` metrics, upstream health, and latency.
  `pai_gateway_active_requests` is the canonical in-flight gauge; `pai_gateway_in_flight_requests`
  is accepted as a legacy alias.
- Optional psutil host collection.
- Health checks for GPU, host, storage, network, runtime, gateway, and Prometheus/exporters.
- Diagnostic rules with evidence and remediation for memory exhaustion, hardware errors, thermal
  throttling, model-loading failure, queue/latency pressure, runtime failure, recent restart,
  connectivity, storage, unexpected utilization, failure spikes, and Prometheus/DCGM availability.
- Capacity evidence report with active/queued requests, output throughput, historical throughput,
  latency/failure trends, observed rates, and per-GPU utilization/memory.
- Benchmark-gated capacity estimation requiring validated, saturated, compatible evidence; explicit
  refusal/unavailable reasons; confidence/uncertainty and non-extrapolation statements.
- Prometheus `query_range` history with documented step selection, current/previous window
  comparison, sample counts, and insufficient-data marking.
- Stable JSON report schema `1.0`, Rich terminal reports, and self-contained HTML reports.
- Credential redaction for URLs, query parameters, errors, and config validation payloads.
- Offline `demo` with packaged synthetic fixtures, a loopback mock HTTP server, a synthetic
  benchmark, and JSON/HTML/config/fixture artifacts.
- Unit tests with fixtures, respx, and a local mock Prometheus server; marked/skipped live
  integration and GPU tests.
- Documentation, CI matrix for Python 3.11/3.12/3.13, Makefile, Apache-2.0 licence, security policy,
  contributing guide, `.env.example`, and `.gitignore`.

### Known limitations

- TLS custom CA/mTLS and authenticated Prometheus auth headers are not configurable in this
  release.
- Local nvidia-smi collection is limited to one diagnostics host and does not parse ECC/retired
  pages; use DCGM for those.
- vLLM direct metrics do not expose a recent tokens/s rate; Prometheus is required for that.
- Triton does not expose token throughput, TTFT/ITL, or KV-cache families in its documented
  Prometheus output; those values are unavailable.
- Capacity estimation is a single-point headroom subtraction from a saturated benchmark, not a
  performance model.
- No automatic retries, no log ingestion, and no control actions.

[Unreleased]: https://github.com/oasabdul/Inference-Capacity-Diagnostics/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/oasabdul/Inference-Capacity-Diagnostics/releases/tag/v0.1.0