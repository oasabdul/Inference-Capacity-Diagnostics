# Installation

## Requirements

- Python **3.11 or newer**.
- Network access to the Prometheus HTTP API and configured runtime/gateway endpoints when running
  live diagnostics.
- NVIDIA driver and `nvidia-smi` on the diagnostics host for local GPU collection. DCGM through
  Prometheus is sufficient for remote nodes; local GPU collection is optional.
- No GPU, Docker, or Prometheus is needed for the test suite or the demo.

Supported operating systems for the CLI: Linux and macOS. Live `nvidia-smi` collection is
Linux/NVIDIA-specific. The demo and tests run on any platform supported by Python 3.11+.

## Install with uv (recommended)

From the repository root:

```bash
uv venv
uv pip install -e '.[dev]'
uv run inference-diagnostics version
```

For a runtime-only environment:

```bash
uv venv
uv pip install .
uv run inference-diagnostics version
```

Optional local host metrics use psutil:

```bash
uv pip install -e '.[host]'
```

psutil is optional. When it is absent, local host metrics are not collected and host evidence can
still come from Prometheus Node Exporter. The CLI reports this situation without treating missing
host data as zero.

## Install with pip

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
inference-diagnostics version
```

## Container use

This repository does not publish a container image and does not include a Dockerfile. Run the CLI
from a trusted operator environment with read access to the configured endpoints. Do not mount host
secrets or Docker sockets into ad-hoc diagnostics containers.

## Build the distribution

```bash
uv build
```

The wheel and source distribution are written to `dist/`. Bundled demo fixtures are package data
and are included in the wheel, so `inference-diagnostics demo` works from an installed wheel without
the repository checkout.

## Verify the installation

```bash
uv run inference-diagnostics validate --config examples/config.example.yaml
uv run inference-diagnostics demo --output /tmp/inference-diagnostics-demo
```

The example configuration points at placeholder hostnames and is intended for validation. The demo
is fully offline: it binds a local fixture HTTP server to an ephemeral loopback port, runs the real
collectors and analysis pipeline against synthetic data, writes JSON/HTML reports, and exits `0`
after the demo workflow succeeds.

## Upgrade

The project follows Semantic Versioning. The initial release is `0.1.0`. Check
[CHANGELOG.md](../CHANGELOG.md) for interface or report-schema changes before upgrading. The JSON
report carries `schema_version` (`1.0`) so consumers can pin behavior.

## Uninstall

```bash
uv pip uninstall inference-capacity-diagnostics
```

No daemon, system service, database, or persistent state is installed.