# Development

## Setup

```bash
uv venv
uv pip install -e '.[dev]'
uv run pre-commit --version  # optional; no pre-commit config is required
```

Recommended baseline before every change:

```bash
uv run ruff check .
uv run pytest -m "not integration and not gpu" -q
```

Optional local host tests/extra:

```bash
uv pip install -e '.[host,dev]'
```

## Repository layout

```text
inference-capacity-diagnostics/
  pyproject.toml          # package metadata, dependencies, ruff/pytest config
  VERSION                 # 0.1.0
  src/inference_capacity_diagnostics/
    config.py             # strict schema, env interpolation, validation
    models.py             # contracts and enums
    queries.py            # documented PromQL definitions
    collectors/           # nvidia-smi, Prometheus, runtime, gateway, host, text parser
    checks.py             # health checks
    diagnostics.py        # rules with remediation
    capacity.py           # evidence + benchmark estimator
    history.py            # query_range comparison
    reports.py            # Rich/JSON/HTML/Markdown rendering
    demo.py               # offline fixture server
    cli.py                # Typer commands
    demo_data/            # packaged synthetic fixtures
  tests/unit/             # default-offline tests
  tests/integration/      # live Prometheus, skipped by default
  tests/gpu/              # live nvidia-smi, skipped by default
  tests/fixtures/         # malformed/partial payload fixtures
  examples/               # example config, benchmark, and realistic fixtures
  docs/                   # operator and contributor documentation
  .github/workflows/ci.yml
```

## Tooling

- Python 3.11+; StrEnum and `datetime.UTC` are used.
- `ruff` with E/F/I/B/UP rules; line length 100.
- `pytest`; default markers exclude integration and GPU tests.
- `mypy` is available but not required for basic contribution. Type annotations are on public
  modules.
- `uv` manages the virtual environment; CI uses the same install path.

## Code patterns

### Adding a metric

1. Add a PromQL definition or direct parser extraction.
2. Attach a `SourceRef` with type/name/target/query.
3. Choose `measured` vs `derived`; formula notes belong in `note`.
4. Never substitute zero for an absent sample.
5. Add a unit test for present and absent/malformed cases.
6. Document the family/version caveat in `docs/metrics-and-sources.md`.

### Adding a collector

Return component state and a `SourceStatus`. Catch transport/parse failures and convert them to
`unknown`/`error` statuses with redacted messages. Do not raise into the CLI report path. Add source
status counts and checks.

### Adding a check

`CheckResult` requires id, category, status, message, remediation, source, source type, measured
boolean, value class, value, and threshold. When evidence is missing, use status `unknown`, value
`None`, class `unavailable`, and a remediation that says what evidence is needed.

### Adding a diagnostic rule

Add a rule to `run_diagnostics`, track evaluability, emit evidence and remediation, and never claim
certainty from a derived correlation (thermal/restart). If a rule has insufficient evidence, add it
to `not_evaluable` rather than emitting a clean or failing result. Update
`docs/diagnostics-rules.md` and tests for real, missing, and false-positive scenarios.

### Benchmark schema changes

Update the Pydantic benchmark models, compatibility logic, schema docs, example fixture, and
capacity tests. Preserve the rule that estimation requires validated, saturated, compatible
evidence. Version report schema if JSON shape changes incompatibly.

## Git and versioning

- Semantic Versioning; update `VERSION` and `pyproject.toml` together.
- Update `CHANGELOG.md` under Keep a Changelog.
- Commit once per coherent change. Do not commit generated `.venv`, `dist`, reports, or demo output.
- Never commit credentials, prompts, completions, or real production metrics.
- Do not modify global Git configuration. Use repository-local identity only when needed.

## CI

`.github/workflows/ci.yml` runs Python 3.11/3.12/3.13:

- install with `uv pip install -e '.[dev]'`;
- `ruff check .`;
- `pytest -m "not integration and not gpu"`;
- configuration validation;
- demo execution;
- package build (`uv build`).

GPU tests and live Prometheus tests are not run in CI.

## Release checklist

1. `uv run ruff check .`
2. `uv run pytest -m "not integration and not gpu" -q`
3. `uv run inference-diagnostics demo --output /tmp/diag-demo`
4. `uv build`
5. Update `CHANGELOG.md`, `VERSION`, `pyproject.toml`.
6. Tag `v0.1.0` locally. This repository is not pushed automatically.
7. Verify wheel metadata and bundled `demo_data/`.

## Troubleshooting development

- If tests cannot import `tests.support`, ensure `pythonpath = ["."]` remains in
  `[tool.pytest.ini_options]`, or run `pythonpath=. uv run pytest`.
- If a local mock server test hangs, check `ThreadingHTTPServer.daemon_threads` and ensure the
  server context manager closes.
- If a Rich test is environment-dependent, pass `Console(record=True, force_terminal=False)` and
  assert plain text, not ANSI codes.
- If editable install fails with "Readme file does not exist", ensure `README.md` exists before
  building. The package build includes it.