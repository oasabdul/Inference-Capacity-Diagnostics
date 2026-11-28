from __future__ import annotations

import tomllib
from importlib.resources import files
from pathlib import Path

from inference_capacity_diagnostics import __version__

ROOT = Path(__file__).resolve().parents[2]


def test_version_is_consistent() -> None:
    assert __version__ == "0.1.0"
    assert (ROOT / "VERSION").read_text(encoding="utf-8").strip() == __version__
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == __version__
    assert pyproject["project"]["requires-python"] == ">=3.11"


def test_console_script_and_demo_data_are_packaged() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert (
        pyproject["project"]["scripts"]["inference-diagnostics"]
        == "inference_capacity_diagnostics.cli:main"
    )
    demo_data = files("inference_capacity_diagnostics").joinpath("demo_data")
    assert demo_data.joinpath("benchmark.json").is_file()
    assert demo_data.joinpath("prometheus_series.json").is_file()
    assert demo_data.joinpath("runtime_vllm_metrics.txt").is_file()


def test_required_documentation_files_exist() -> None:
    required = [
        "README.md",
        "LICENSE",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "SECURITY.md",
        ".env.example",
        ".gitignore",
        ".github/workflows/ci.yml",
        "docs/installation.md",
        "docs/configuration.md",
        "docs/architecture.md",
        "docs/usage.md",
        "docs/troubleshooting.md",
        "docs/development.md",
        "docs/testing.md",
        "docs/security.md",
        "docs/metrics-and-sources.md",
        "docs/diagnostics-rules.md",
        "docs/capacity-estimation.md",
        "docs/reports-and-history.md",
        "docs/integration.md",
        "examples/config.example.yaml",
        "examples/fixtures/benchmark.example.json",
    ]
    for relative in required:
        assert (ROOT / relative).is_file(), relative