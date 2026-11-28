# Testing

## Default command

```bash
uv venv
uv pip install -e '.[dev]'
uv run pytest -m "not integration and not gpu" -q
```

No GPU, Docker, live Prometheus, psutil, or external network access is required. The suite uses:

- synthetic fixture snapshots;
- nvidia-smi text/CSV fixtures;
- Prometheus text exposition fixtures;
- `respx` for runtime/gateway HTTP responses;
- a loopback Prometheus stub HTTP server for success, empty, malformed, partial, HTTP-error, and
  timeout cases;
- the packaged demo fixture server for end-to-end demo tests;
- Typer `CliRunner` for CLI behavior.

## Markers

- `@pytest.mark.integration` — live external service (Prometheus). Skipped by default.
- `@pytest.mark.gpu` — real NVIDIA hardware / `nvidia-smi`. Skipped by default.

Run all hardware/service tests explicitly:

```bash
PROMETHEUS_URL=http://prometheus:9090 uv run pytest -m integration -q
uv run pytest -m gpu -q
```

If prerequisites are absent, the tests skip rather than fail.

## What is covered

| Area | Examples |
|---|---|
| Config | valid load, unknown keys, URLs, paths, duplicate names, thresholds, engines, env interpolation, env override, validation report, redaction |
| nvidia-smi | CSV parsing, optional `[N/A]` values, `-q` driver/CUDA/XID parsing, topology, command failure, missing binary, timeout, no devices |
| Prometheus client/parser | vector/matrix parsing, empty result, malformed JSON, API error, HTTP 503, timeout, non-finite samples, fixtures |
| Metric families | Prometheus text labels/escapes, counters, histograms, summary quantiles, vLLM/SGLang/Triton, gateway |
| Collectors | Prometheus GPU/host conversion, source status, missing series, runtime health/ready/models/metrics/version, gateway health/metrics, partial/missing metrics |
| Checks | statuses, thresholds, missing data → unknown/unavailable, sources, remediation, overall/exit codes |
| Diagnostics | memory, hardware errors, thermal (derived/hedged), queue+latency, runtime failure, storage, utilization, failure spike, not-evaluable rules, no false findings |
| Capacity | no benchmark unavailable, compatible estimate, condition/confidence/uncertainty, incompatible engine/GPU/count/model/version, unvalidated/unsaturated refusal, missing current throughput, current > benchmark refusal, historical ranges |
| History | current vs previous windows, step selection, insufficient data, missing series, timeout |
| Reports | JSON schema/provenance, unavailable not zero, self-contained HTML, Markdown content/escaping/redaction, terminal, capacity estimates, redaction |
| CLI/demo | version, validate, config error exit 3, missing sources exit 4, history, window validation, demo artifacts and synthetic labelling |
| Security | URL userinfo/query redaction, bearer redaction, redacted config payload |

## Test layout

```text
tests/unit/             # offline default suite
tests/integration/      # live Prometheus tests (marked, skipped)
tests/gpu/              # hardware parser tests plus live nvidia-smi (marked, skipped)
tests/fixtures/         # malformed and partial payloads
examples/fixtures/      # realistic synthetic sample data used by tests/demo
```

Fixtures under `examples/fixtures` are synthetic. Tests must not present them as live measurements.

## Expected result

At the `0.1.0` baseline:

```text
117 passed, 3 deselected
```

The deselected tests are the two live Prometheus integration tests and the live nvidia-smi test.
Run the exact command above to confirm the count in your checkout. Test counts can increase with
future coverage; the important condition is zero failures and no collection errors.

## Determinism

- Report timestamps come from runtime clock; tests assert structure/provenance, not fixed dates
  except when passing explicit `now` to history.
- Demo fixture values are deterministic except process uptime and server ports; assertions target
  capacities/classes/report structure rather than port values.
- Local mock server ports are ephemeral and must be read from the fixture object, never hardcoded.

## Writing tests

- Prefer unit tests with explicit snapshots over real services.
- Always test both present and absent/malformed evidence.
- For absent data, assert `value is None` and `value_class == unavailable`; never assert zero.
- For capacity refusals, assert the reason and no numeric estimate.
- For HTML, assert self-containment (no `<script`/`<link`) and demo provenance.
- For Markdown, assert required sections, escaped HTML/table separators, empty/partial rendering,
  unavailable values, and credential redaction.
- Use `MockPrometheus`/`respx` rather than contacting public URLs.
- Mark any hardware or live-service test and include skip conditions.

## CI

CI runs the same default suite on Python 3.11, 3.12, and 3.13, plus `ruff`, config validation, demo
execution, and package build. GPU and integration tests are intentionally excluded from CI.