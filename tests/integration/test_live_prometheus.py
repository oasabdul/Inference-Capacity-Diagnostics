from __future__ import annotations

import os

import pytest

from inference_capacity_diagnostics.collectors.prometheus import PrometheusClient


@pytest.mark.integration
def test_live_prometheus_api_is_reachable() -> None:
    """Requires PROMETHEUS_URL and a reachable Prometheus server."""

    url = os.environ.get("PROMETHEUS_URL")
    if not url:
        pytest.skip("PROMETHEUS_URL is not set")
    with PrometheusClient(url, timeout_seconds=5) as client:
        samples, _ = client.query("up")
    assert isinstance(samples, list)


@pytest.mark.integration
def test_live_prometheus_range_query() -> None:
    """Requires PROMETHEUS_URL and a reachable Prometheus server with a scrape."""

    url = os.environ.get("PROMETHEUS_URL")
    if not url:
        pytest.skip("PROMETHEUS_URL is not set")
    with PrometheusClient(url, timeout_seconds=5) as client:
        result = client.query_range("up", 1700000000, 1700003600, 60)
    assert result.series is not None