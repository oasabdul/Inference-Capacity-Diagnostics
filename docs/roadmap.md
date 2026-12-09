# Roadmap

This roadmap describes honest near-term improvements, not commitments or dates. Priorities can
change when operators report a concrete failure mode. Anything that weakens the project's evidence
rules is out of scope, regardless of convenience.

The current release is `0.1.0`. The default offline suite, the demo, and the conservative
benchmark-gated estimator are stable.

## Near-term candidates

### Prometheus authentication and TLS

**Problem:** a Prometheus instance behind bearer-token auth or a private CA cannot be used today
without a proxy.

**Proposed shape:** optional auth and CA settings that read secrets from environment variables or
files, never from committed configuration; keep redirects disabled and redaction at the report
boundary. Tests would cover a token header, a custom CA path, and a TLS failure that remains
`unavailable` rather than becoming a healthy status.

### Benchmark evidence validation helper

**Problem:** a capacity refusal is often caused by a typo in a benchmark document, and the current
feedback arrives during a full capacity run.

**Proposed shape:** a read-only command that validates benchmark schema, freshness, saturation,
and compatibility fields against a configuration, then prints the same compatibility checks the
estimator uses. It must not produce a capacity number on its own.

### Report comparison and trend snapshots

**Problem:** operators can compare history windows, but not two saved reports from different
times.

**Proposed shape:** a comparison mode that reads two JSON reports and shows changed checks,
diagnostics, source statuses, and capacity evidence with provenance preserved. Missing values stay
missing; the comparison must not invent a delta from an unavailable field.

### More precise uncertainty on capacity estimates

**Problem:** the estimator reports a single headroom point with benchmark-declared uncertainty.

**Proposed shape:** accept optional repeated benchmark observations and report a bounded range
only when the benchmark supplies enough evidence. A range is not a guarantee, and the existing
single-point method remains the fallback.

### Better operator ergonomics

Small, testable improvements:

- clearer validation warnings when a configured runtime cannot expose a version or model list,
  which currently makes capacity estimation refuse later;
- a documented `--fail-on` threshold so automation can choose whether warnings fail a job;
- consistent redaction of command output when a report path cannot be written;
- example configurations for common vLLM, SGLang, and Triton topologies.

### Coverage for error paths

The suite already covers malformed JSON, HTTP failures, timeouts, partial series, missing metrics,
and benchmark refusals. Remaining gaps include unsupported Prometheus result types, partial range
responses, and multi-endpoint collection where one endpoint fails and another succeeds. New tests
should assert `unavailable`/`unknown` and exit codes, not only log text.

## Explicitly not planned

- Control actions: restarting, scaling, draining, or reconfiguring workloads.
- Log ingestion, prompt/completion storage, or request-content analysis.
- Automatic remediation without an operator decision.
- Capacity claims without a validated, saturated, compatible benchmark.
- Extrapolating throughput, latency, or replica counts beyond measured conditions.
- Non-NVIDIA GPU support in the current collector design.

## How to influence the roadmap

Open a feature request with the operator problem, the evidence source, how missing data should
appear, and what action the result would enable. Concrete reproduction beats a broad request.
Security issues follow [SECURITY.md](../SECURITY.md).
