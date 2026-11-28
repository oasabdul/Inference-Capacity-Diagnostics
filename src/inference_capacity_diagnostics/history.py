"""Prometheus range-query history with current/previous window comparison."""

from __future__ import annotations

import time
from datetime import UTC, datetime

from .collectors.prometheus import PrometheusClient, PrometheusError, RangeResult
from .config import LoadedConfig
from .models import (
    CheckStatus,
    HistoryReport,
    HistorySeries,
    HistoryWindow,
    Snapshot,
    SourceType,
    ValueClass,
)
from .queries import history_definitions
from .utils import redact_url, rfc3339

WINDOW_CONFIG: dict[str, tuple[int, int]] = {
    "1h": (3600, 30),
    "6h": (21600, 60),
    "24h": (86400, 300),
    "7d": (604800, 1800),
}

WINDOW_CHOICES = tuple(WINDOW_CONFIG)


def build_history_report(
    loaded: LoadedConfig,
    snapshot: Snapshot,
    window: str,
    *,
    now: float | None = None,
) -> HistoryReport:
    if window not in WINDOW_CONFIG:
        raise ValueError(f"unsupported history window: {window}")
    seconds, step = WINDOW_CONFIG[window]
    now_value = time.time() if now is None else now
    definitions = history_definitions(loaded.config.spec)
    generated_at = snapshot.generated_at
    if loaded.config.spec.prometheus is None:
        return HistoryReport(
            generated_at=generated_at,
            window=window,
            step_seconds=step,
            previous_window=f"previous {window}",
            source_name="prometheus",
            source_url=None,
            overall_status=CheckStatus.UNKNOWN,
            insufficient_data=True,
            series=[],
            method=_method(seconds, step),
            notes=["No Prometheus endpoint is configured; history is unavailable."],
        )

    url = str(loaded.config.spec.prometheus.url)
    redacted = redact_url(url)
    series: list[HistorySeries] = []
    notes: list[str] = []
    connection_failed = False
    connection_error = ""
    with PrometheusClient(url, loaded.config.spec.prometheus.timeout_seconds) as client:
        for definition in definitions:
            current_start = now_value - seconds
            current_end = now_value
            previous_start = current_start - seconds
            previous_end = current_start
            current_result: RangeResult | None = None
            previous_result: RangeResult | None = None
            error: str | None = None
            if not connection_failed:
                try:
                    current_result = client.query_range(
                        definition.promql, current_start, current_end, step
                    )
                except PrometheusError as exc:
                    error = str(exc)
                    if exc.kind in {"connection", "timeout"}:
                        connection_failed = True
                        connection_error = error
            if not connection_failed:
                try:
                    previous_result = client.query_range(
                        definition.promql, previous_start, previous_end, step
                    )
                except PrometheusError as exc:
                    error = str(exc)
                    if exc.kind in {"connection", "timeout"}:
                        connection_failed = True
                        connection_error = error
            current_values = _values(current_result)
            previous_values = _values(previous_result)
            expected_samples = max(1, seconds // step + 1)
            current_window = _window(
                current_values,
                current_start,
                current_end,
                expected_samples,
            )
            previous_window = _window(
                previous_values,
                previous_start,
                previous_end,
                expected_samples,
            )
            change_ratio: float | None = None
            direction = "insufficient_data"
            status = CheckStatus.UNKNOWN
            value_class = ValueClass.UNAVAILABLE
            if current_window.mean is not None and previous_window.mean is not None:
                if previous_window.mean != 0:
                    change_ratio = (current_window.mean - previous_window.mean) / abs(
                        previous_window.mean
                    )
                    threshold = max(abs(previous_window.mean) * 0.05, 1e-9)
                    delta = current_window.mean - previous_window.mean
                    direction = (
                        "flat"
                        if abs(delta) <= threshold
                        else "rising"
                        if delta > 0
                        else "falling"
                    )
                else:
                    direction = "rising" if current_window.mean > 0 else "flat"
                value_class = ValueClass.DERIVED
            if current_window.sample_count == 0:
                status = CheckStatus.UNKNOWN
            elif not current_window.data_sufficient:
                status = CheckStatus.WARNING
            else:
                status = CheckStatus.OK
            note = error
            if connection_failed and error is None:
                note = connection_error
            series.append(
                HistorySeries(
                    key=definition.key,
                    label=definition.label,
                    unit=definition.unit,
                    query=definition.promql,
                    step_seconds=step,
                    current=current_window,
                    previous=previous_window,
                    change_ratio=change_ratio,
                    direction=direction,  # type: ignore[arg-type]
                    status=status,
                    value_class=value_class,
                    source="prometheus",
                    source_type=SourceType.PROMETHEUS,
                    note=note,
                )
            )
    if connection_failed:
        notes.append(f"Prometheus connection failed; remaining queries were not attempted: {connection_error}")
    if any(item.status == CheckStatus.UNKNOWN for item in series):
        notes.append("At least one query returned no samples; no zero value is implied.")
    overall = _overall(series)
    return HistoryReport(
        generated_at=generated_at,
        window=window,
        step_seconds=step,
        previous_window=f"previous {window}",
        source_name="prometheus",
        source_url=redacted,
        overall_status=overall,
        insufficient_data=any(
            not item.current.data_sufficient or item.status != CheckStatus.OK for item in series
        )
        or not series,
        series=series,
        method=_method(seconds, step),
        notes=notes,
    )


def _values(result: RangeResult | None) -> list[float]:
    if result is None:
        return []
    return [
        sample.value for series in result.series for sample in series.samples
    ]


def _window(
    values: list[float],
    start: float,
    end: float,
    expected_samples: int,
) -> HistoryWindow:
    sufficient = len(values) >= max(3, int(expected_samples * 0.5))
    if not values:
        return HistoryWindow(
            start=_timestamp(start),
            end=_timestamp(end),
            sample_count=0,
            data_sufficient=False,
        )
    return HistoryWindow(
        start=_timestamp(start),
        end=_timestamp(end),
        sample_count=len(values),
        mean=sum(values) / len(values),
        minimum=min(values),
        maximum=max(values),
        last=values[-1],
        data_sufficient=sufficient,
    )


def _timestamp(epoch: float) -> str:
    return rfc3339(datetime.fromtimestamp(epoch, tz=UTC))


def _overall(series: list[HistorySeries]) -> CheckStatus:
    if not series:
        return CheckStatus.UNKNOWN
    if all(item.status == CheckStatus.UNKNOWN for item in series):
        return CheckStatus.UNKNOWN
    if any(item.status in {CheckStatus.WARNING, CheckStatus.UNKNOWN} for item in series):
        return CheckStatus.WARNING
    return CheckStatus.OK


def _method(seconds: int, step: int) -> str:
    return (
        f"Prometheus query_range over the current {seconds}s window and the immediately "
        f"preceding {seconds}s window, step={step}s. Sufficient data requires at least "
        f"max(3, 50% of expected samples) per window. Comparison uses window means; "
        "empty series are unavailable, never zero."
    )