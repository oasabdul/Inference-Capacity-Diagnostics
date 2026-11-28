from __future__ import annotations

import time
from pathlib import Path

import pytest
from tests.support import (
    MockPrometheus,
    make_snapshot,
    write_valid_config,
)

from inference_capacity_diagnostics.history import WINDOW_CONFIG, build_history_report
from inference_capacity_diagnostics.models import CheckStatus


def range_values(promql: str, start: float, end: float, step: float, now: float, window: int):
    count = int((end - start) / step) + 1
    base = 100.0 if start > now - window * 1.5 else 50.0
    return [
        {
            "metric": {"job": "test"},
            "values": [
                [start + index * step, str(base + index)]
                for index in range(count)
            ],
        }
    ]


def test_history_current_vs_previous_window(tmp_path: Path) -> None:
    now = 1_700_000_000.0
    window = 3600
    with MockPrometheus(
        range_result=lambda promql, start, end, step: range_values(
            promql, start, end, step, now, window
        )
    ) as server:
        loaded = write_valid_config(tmp_path, prometheus_url=server.url)
        snapshot = make_snapshot()
        report = build_history_report(loaded, snapshot, "1h", now=now)
    assert report.step_seconds == 30
    assert report.series
    assert all(series.current.sample_count == 121 for series in report.series)
    assert all(series.current.data_sufficient for series in report.series)
    assert report.overall_status == CheckStatus.OK
    assert report.insufficient_data is False
    assert report.series[0].change_ratio is not None
    assert report.series[0].change_ratio > 0
    assert report.series[0].direction == "rising"
    assert "query_range" in report.method
    assert report.source_url and "REDACTED" not in report.source_url


def test_history_missing_series_is_unknown_and_marked_insufficient(tmp_path: Path) -> None:
    with MockPrometheus(range_result=[]) as server:
        loaded = write_valid_config(tmp_path, prometheus_url=server.url)
        report = build_history_report(loaded, make_snapshot(), "6h", now=1_700_000_000.0)
    assert report.overall_status == CheckStatus.UNKNOWN
    assert report.insufficient_data is True
    assert report.step_seconds == 60
    assert all(series.status == CheckStatus.UNKNOWN for series in report.series)
    assert all(series.current.sample_count == 0 for series in report.series)
    assert report.notes


def test_history_insufficient_samples_is_warning(tmp_path: Path) -> None:
    def short_range(promql, start, end, step):
        return [
            {
                "metric": {},
                "values": [[start + index * step, str(index)] for index in range(2)],
            }
        ]

    with MockPrometheus(range_result=short_range) as server:
        loaded = write_valid_config(tmp_path, prometheus_url=server.url)
        report = build_history_report(loaded, make_snapshot(), "1h", now=1_700_000_000.0)
    assert report.overall_status == CheckStatus.WARNING
    assert report.insufficient_data is True
    series = report.series[0]
    assert series.current.sample_count == 2
    assert series.current.data_sufficient is False
    assert series.status == CheckStatus.WARNING


def test_history_prometheus_timeout_is_unknown(tmp_path: Path) -> None:
    with MockPrometheus(delay=0.8) as server:
        loaded = write_valid_config(tmp_path, prometheus_url=server.url)
        start = time.time()
        report = build_history_report(loaded, make_snapshot(), "1h", now=1_700_000_000.0)
        elapsed = time.time() - start
    assert elapsed < 20
    assert report.overall_status == CheckStatus.UNKNOWN
    assert report.insufficient_data is True
    assert any("connection failed" in note.lower() for note in report.notes)


@pytest.mark.parametrize("window,step", [("1h", 30), ("6h", 60), ("24h", 300), ("7d", 1800)])
def test_history_step_selection(window: str, step: int) -> None:
    assert WINDOW_CONFIG[window][1] == step


def test_history_has_query_text_and_source(tmp_path: Path) -> None:
    with MockPrometheus(
        range_result=lambda promql, start, end, step: [
            {
                "metric": {},
                "values": [[start + i * step, str(10 + i)] for i in range(121)],
            }
        ]
    ) as server:
        loaded = write_valid_config(tmp_path, prometheus_url=server.url)
        report = build_history_report(loaded, make_snapshot(), "1h", now=1_700_000_000.0)
    assert report.source_name == "prometheus"
    assert all(series.query for series in report.series)
    assert all(series.source_type.value == "prometheus" for series in report.series)
    assert all(series.step_seconds == 30 for series in report.series)