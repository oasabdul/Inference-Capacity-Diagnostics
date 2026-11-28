"""Optional local host collection through psutil.

psutil is an optional dependency. Its absence is not a hardware failure: host
checks can still be satisfied by Prometheus Node Exporter evidence.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from types import ModuleType

from ..models import (
    CheckStatus,
    HostState,
    SourceStatus,
    SourceType,
    derived_metric,
    measured_metric,
)
from .http import make_source


@dataclass
class HostCollection:
    hosts: list[HostState] = field(default_factory=list)
    sources: list[SourceStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class HostCollector:
    def __init__(self, psutil_module: ModuleType | None = None, enabled: bool = True):
        self.enabled = enabled
        self.psutil = psutil_module
        if self.psutil is None and enabled:
            try:
                import psutil  # type: ignore

                self.psutil = psutil
            except ImportError:
                self.psutil = None

    def collect(self, observed_at: str) -> HostCollection:
        if not self.enabled:
            return HostCollection()
        if self.psutil is None:
            return HostCollection(
                warnings=[
                    "psutil is not installed; local host metrics are unavailable "
                    "(install the 'host' extra or use Node Exporter evidence)"
                ]
            )
        try:
            cpu_percent = float(self.psutil.cpu_percent(interval=0.1))
            memory = self.psutil.virtual_memory()
            disk = self.psutil.disk_usage(os.path.abspath(os.sep))
            net = self.psutil.net_io_counters()
        except (AttributeError, OSError, RuntimeError) as exc:
            return HostCollection(
                sources=[
                    SourceStatus(
                        name="host:local",
                        type=SourceType.HOST,
                        target="local",
                        status=CheckStatus.ERROR,
                        message=f"psutil host collection failed: {type(exc).__name__}: {exc}",
                        checked_at=observed_at,
                    )
                ],
                warnings=["local host metrics could not be collected"],
            )

        hostname = socket.gethostname()
        source = make_source(SourceType.HOST, "host:local", target=hostname)
        metrics = {}
        metrics["host.cpu_utilization_ratio"] = derived_metric(
            cpu_percent / 100.0,
            source,
            observed_at,
            unit="ratio",
            note="psutil.cpu_percent divided by 100",
        )
        metrics["host.cpu_count"] = measured_metric(
            self.psutil.cpu_count(logical=True) or 0,
            source,
            observed_at,
            unit="logical CPUs",
        )
        if getattr(memory, "total", 0):
            metrics["host.memory_total_bytes"] = measured_metric(
                float(memory.total), source, observed_at, unit="bytes"
            )
            metrics["host.memory_available_bytes"] = measured_metric(
                float(memory.available), source, observed_at, unit="bytes"
            )
            metrics["host.memory_free_ratio"] = derived_metric(
                float(memory.available) / float(memory.total),
                source,
                observed_at,
                unit="ratio",
                sample_count=2,
                note="psutil available / total",
            )
        if getattr(disk, "total", 0):
            metrics["host.disk_path"] = measured_metric(
                os.path.abspath(os.sep), source, observed_at
            )
            metrics["host.disk_total_bytes"] = measured_metric(
                float(disk.total), source, observed_at, unit="bytes"
            )
            metrics["host.disk_free_bytes"] = measured_metric(
                float(disk.free), source, observed_at, unit="bytes"
            )
            metrics["host.disk_free_ratio"] = derived_metric(
                float(disk.free) / float(disk.total),
                source,
                observed_at,
                unit="ratio",
                sample_count=2,
                note="psutil disk free / total",
            )
        if net is not None:
            metrics["host.network_errors_total"] = measured_metric(
                int(net.errin + net.errout),
                source,
                observed_at,
                unit="errors",
                note="cumulative since boot; a rate requires two observations or Prometheus",
            )
            metrics["host.network_bytes_received_total"] = measured_metric(
                int(net.bytes_recv), source, observed_at, unit="bytes"
            )
            metrics["host.network_bytes_sent_total"] = measured_metric(
                int(net.bytes_sent), source, observed_at, unit="bytes"
            )
        state = HostState(
            name="local",
            node_id=None,
            metrics=metrics,
        )
        source_status = SourceStatus(
            name="host:local",
            type=SourceType.HOST,
            target=hostname,
            status=CheckStatus.OK,
            message=f"local host metrics collected through psutil ({len(metrics)} metrics)",
            checked_at=observed_at,
        )
        return HostCollection(hosts=[state], sources=[source_status])