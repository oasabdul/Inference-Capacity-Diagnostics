# Contributing

Contributions are welcome. This repository is one part of a collection of independent private AI
infrastructure projects; keep changes scoped here.

## Development environment

```bash
uv venv
uv pip install -e '.[dev]'
uv run ruff check .
uv run pytest -m "not integration and not gpu" -q
uv run inference-diagnostics demo --output /tmp/diagnostics-demo
```

No GPU, Docker, live Prometheus, or external network access is required for the default suite.
`uv.lock` pins development dependencies.

Optional local hooks mirror the lint rules on changed files:

```bash
uvx pre-commit install
uvx pre-commit run --all-files   # first run formats existing files
```

The hooks run `ruff --fix` and `ruff-format`; the verification commands above remain the
authoritative repository-wide check.

## Principles

1. **Never invent data.** Missing observations are `unavailable`/`unknown`, never zero or healthy.
2. **Preserve provenance.** Every new metric needs a source and `measured`/`derived`/`estimated`/
   `unavailable` class.
3. **Capacity requires evidence.** Do not add heuristics that claim capacity without a validated,
   saturated, compatible benchmark.
4. **Do not invent metric families.** Query only documented engine/exporter families; empty results
   stay unavailable.
5. **Include remediation.** Health checks and diagnostics should tell an operator what to do next.
6. **Avoid false certainty.** Derived correlations (thermal, restart) must be labelled as such.
7. **No secrets.** Use placeholders and environment interpolation; never commit credentials or real
   production data.

## Change workflow

- Create a focused branch or worktree.
- Add unit tests for present, missing, malformed, and partial evidence.
- Add integration/GPU tests only when prerequisites can be documented; mark them.
- Update docs for configuration, metrics, rules, capacity, or report shape changes.
- Update `CHANGELOG.md` under `[Unreleased]`.
- Run the verification commands.
- Keep commits coherent. Do not commit `.venv`, `dist/`, reports, or demo artifacts.
- Do not modify global Git configuration or push to remotes you do not own.

## Style

- Python 3.11+, 100-column lines.
- Ruff rules E/F/I/B/UP must pass.
- Use type annotations for new public functions.
- Pydantic models are strict (`extra="forbid"`); config changes must reject unknown fields.
- Tests use `pytest`; default tests stay offline.
- Avoid `print` in library modules; the CLI owns terminal output.
- Redact user-visible errors with helpers in `utils.py`.

## Adding tests

Place unit tests in `tests/unit`. Use synthetic snapshots/helpers from `tests/support.py` rather than
real services. For runtime/gateway HTTP use `respx`; for Prometheus use `MockPrometheus` or packaged
demo fixtures. Mark live services `integration` and NVIDIA hardware `gpu`, with skip conditions.

For unavailable data assertions:

```python
assert metric.value is None
assert metric.value_class == ValueClass.UNAVAILABLE
```

Do not assert a numeric zero for missing data.

## Reporting issues

Include the command, version (`inference-diagnostics version`), redacted configuration shape,
expected behavior, actual behavior, and whether data sources were reachable. Do not paste API keys,
tokens, prompts, completions, or raw authorization headers.

## Security issues

Do not open a public issue. Follow [SECURITY.md](SECURITY.md).

## Code of conduct

This project follows the [Contributor Covenant 2.1](CODE_OF_CONDUCT.md). Be respectful and
constructive, assume good faith, focus on evidence, and avoid publishing infrastructure
details from private deployments. Report unacceptable behavior privately to
[@oasabdul](https://github.com/oasabdul) rather than in a public issue.