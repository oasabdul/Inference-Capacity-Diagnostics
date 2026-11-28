"""Strict parser for the Prometheus text exposition format.

The parser is deliberately small: it supports the sample grammar used by vLLM,
SGLang, Triton, and the gateway metrics endpoint. It never guesses a metric that
is absent and never converts malformed/NaN samples into zero.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>.*)\})?"
    r"\s+(?P<value>\S+)"
    r"(?:\s+(?P<timestamp>\S+))?\s*$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
_ESCAPE_RE = re.compile(r"\\(.)")


class MetricsParseError(ValueError):
    pass


@dataclass
class TextSample:
    name: str
    labels: dict[str, str]
    value: float
    timestamp: float | None = None


@dataclass
class TextMetrics:
    samples: list[TextSample] = field(default_factory=list)
    invalid_lines: int = 0
    nonfinite_samples: int = 0
    errors: list[str] = field(default_factory=list)

    def find(self, name: str) -> list[TextSample]:
        return [sample for sample in self.samples if sample.name == name]

    def value(self, name: str) -> float | None:
        samples = self.find(name)
        return samples[0].value if samples else None

    def sum(self, name: str) -> float | None:
        samples = self.find(name)
        if not samples:
            return None
        return float(sum(sample.value for sample in samples))


def _unescape_label(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        char = match.group(1)
        if char == "n":
            return "\n"
        return char

    return _ESCAPE_RE.sub(replace, value)


def _parse_labels(raw: str) -> dict[str, str] | None:
    labels: dict[str, str] = {}
    position = 0
    raw = raw.strip()
    while position < len(raw):
        while position < len(raw) and raw[position] in " ,":
            position += 1
        if position >= len(raw):
            break
        match = _LABEL_RE.match(raw, position)
        if not match:
            return None
        labels[match.group(1)] = _unescape_label(match.group(2))
        position = match.end()
    return labels


def parse_metrics_text(text: str) -> TextMetrics:
    result = TextMetrics()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _SAMPLE_RE.match(stripped)
        if not match:
            result.invalid_lines += 1
            continue
        labels: dict[str, str] = {}
        raw_labels = match.group("labels")
        if raw_labels is not None:
            parsed = _parse_labels(raw_labels)
            if parsed is None:
                result.invalid_lines += 1
                continue
            labels = parsed
        try:
            value = float(match.group("value"))
        except ValueError:
            result.invalid_lines += 1
            continue
        if not math.isfinite(value):
            result.nonfinite_samples += 1
            continue
        timestamp = None
        if match.group("timestamp") is not None:
            try:
                timestamp = float(match.group("timestamp"))
            except ValueError:
                timestamp = None
        result.samples.append(TextSample(match.group("name"), labels, value, timestamp))
    if not result.samples and result.invalid_lines:
        result.errors.append("no valid metric samples found")
    return result


def _finite_le(value: str) -> float | None:
    if value in {"+Inf", "Inf", "inf"}:
        return math.inf
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else math.inf


def histogram_quantile(metrics: TextMetrics, base_name: str, quantile: float) -> float | None:
    """Compute an approximate quantile from cumulative histogram buckets.

    Buckets are aggregated across all label sets other than ``le``. This is
    appropriate for a single runtime whose metric labels may include a model
    name. If there is no finite bucket evidence, the result is ``None``.
    """

    buckets: dict[float, float] = {}
    for sample in metrics.find(base_name + "_bucket"):
        raw_le = sample.labels.get("le")
        if raw_le is None:
            continue
        boundary = _finite_le(raw_le)
        if boundary is None:
            continue
        buckets[boundary] = buckets.get(boundary, 0.0) + sample.value
    if not buckets:
        return None
    ordered = sorted(buckets.items())
    total = None
    for boundary, count in ordered:
        if boundary == math.inf:
            total = count
    if total is None:
        total = ordered[-1][1]
    if total <= 0:
        return None
    rank = quantile * total
    previous_boundary = 0.0
    previous_count = 0.0
    for boundary, count in ordered:
        if count >= rank and boundary != math.inf:
            bucket_count = count - previous_count
            if bucket_count <= 0:
                return boundary
            fraction = (rank - previous_count) / bucket_count
            fraction = min(max(fraction, 0.0), 1.0)
            return previous_boundary + (boundary - previous_boundary) * fraction
        if boundary == math.inf:
            return previous_boundary
        previous_boundary = boundary
        previous_count = count
    return None


def summary_quantile(metrics: TextMetrics, name: str, quantile: str) -> float | None:
    for sample in metrics.find(name):
        if sample.labels.get("quantile") == quantile:
            return sample.value
    return None