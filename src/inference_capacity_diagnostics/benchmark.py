"""Capacity benchmark loading and evidence validation."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from .models import BenchmarkDocument


class BenchmarkError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def load_benchmark(path: str | Path) -> BenchmarkDocument:
    benchmark_path = Path(path).expanduser()
    if not benchmark_path.is_file():
        raise BenchmarkError(f"benchmark file not found: {benchmark_path}")
    try:
        text = benchmark_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchmarkError(f"cannot read benchmark file: {exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise BenchmarkError(f"benchmark file is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise BenchmarkError("benchmark root must be a YAML/JSON mapping")
    try:
        return BenchmarkDocument.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()[:6]
        )
        raise BenchmarkError(f"benchmark evidence failed schema validation: {details}") from exc