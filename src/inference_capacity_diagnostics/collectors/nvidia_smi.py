"""Local NVIDIA GPU collection through nvidia-smi.

Only documented nvidia-smi query fields are requested. XID errors are parsed
from ``nvidia-smi -q`` when that output exposes them; otherwise the metric is
explicitly unavailable. No synthetic zero values are emitted.
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field

from ..models import (
    CheckStatus,
    GpuState,
    SourceStatus,
    SourceType,
    derived_metric,
    measured_metric,
    unavailable_metric,
)
from ..utils import redact_text
from .http import make_source

CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]

QUERY_FIELDS = [
    "index",
    "uuid",
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "clocks.current.graphics",
    "clocks.max.graphics",
]
QUERY_COMMAND = [
    "nvidia-smi",
    "--query-gpu=" + ",".join(QUERY_FIELDS),
    "--format=csv,noheader,nounits",
]

_UNKNOWN_VALUES = {
    "",
    "n/a",
    "[n/a]",
    "[not supported]",
    "not supported",
    "[unknown error]",
    "unknown",
    "[insufficient permissions]",
}
_XID_RE = re.compile(r"(?i)\bxid(?:\s+errors)?\s*:\s*(\d+)\b")
_DRIVER_RE = re.compile(r"(?im)^\s*Driver Version\s*:\s*(\S+)\s*$")
_CUDA_RE = re.compile(r"(?im)^\s*CUDA Version\s*:\s*(\S+)\s*$")
_GPU_SECTION_RE = re.compile(r"^\s*GPU\s+[0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]\s*$")


class NvidiaSmiParseError(ValueError):
    pass


@dataclass
class GpuRecord:
    index: int
    uuid: str | None
    name: str | None
    driver_version: str | None
    memory_total_mib: float | None
    memory_used_mib: float | None
    memory_free_mib: float | None
    utilization_percent: float | None
    temperature_c: float | None
    power_w: float | None
    power_limit_w: float | None
    sm_clock_mhz: float | None
    max_sm_clock_mhz: float | None


@dataclass
class NvidiaSmiDetails:
    driver_version: str | None = None
    cuda_version: str | None = None
    xid_by_index: dict[int, int] = field(default_factory=dict)


def _number(value: str) -> float | None:
    cleaned = value.strip()
    if cleaned.lower() in _UNKNOWN_VALUES:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_query_output(text: str) -> tuple[list[GpuRecord], list[str]]:
    """Parse ``nvidia-smi --query-gpu`` CSV output.

    Malformed rows are skipped with a warning; a completely malformed output is
    not converted into healthy or zero-valued GPU data.
    """

    records: list[GpuRecord] = []
    warnings: list[str] = []
    reader = csv.reader(io.StringIO(text.strip()))
    for line_number, row in enumerate(reader, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue
        if row[0].strip().lower() == "index":
            continue
        if len(row) != len(QUERY_FIELDS):
            warnings.append(
                f"nvidia-smi row {line_number} has {len(row)} columns, expected "
                f"{len(QUERY_FIELDS)}; row skipped"
            )
            continue
        try:
            index = int(row[0].strip())
        except ValueError:
            warnings.append(f"nvidia-smi row {line_number} has a non-numeric GPU index; row skipped")
            continue
        records.append(
            GpuRecord(
                index=index,
                uuid=row[1].strip() or None,
                name=row[2].strip() or None,
                driver_version=row[3].strip() or None,
                memory_total_mib=_number(row[4]),
                memory_used_mib=_number(row[5]),
                memory_free_mib=_number(row[6]),
                utilization_percent=_number(row[7]),
                temperature_c=_number(row[8]),
                power_w=_number(row[9]),
                power_limit_w=_number(row[10]),
                sm_clock_mhz=_number(row[11]),
                max_sm_clock_mhz=_number(row[12]),
            )
        )
    if not records and warnings:
        raise NvidiaSmiParseError("; ".join(warnings))
    return records, warnings


def parse_q_output(text: str) -> NvidiaSmiDetails:
    """Extract driver/CUDA version and per-GPU XID counts from ``nvidia-smi -q``."""

    details = NvidiaSmiDetails()
    driver_match = _DRIVER_RE.search(text)
    if driver_match:
        details.driver_version = driver_match.group(1)
    cuda_match = _CUDA_RE.search(text)
    if cuda_match:
        details.cuda_version = cuda_match.group(1)

    current_index: int | None = None
    for line in text.splitlines():
        if _GPU_SECTION_RE.match(line):
            current_index = 0 if current_index is None else current_index + 1
            continue
        match = _XID_RE.search(line)
        if match:
            index = current_index if current_index is not None else 0
            details.xid_by_index[index] = details.xid_by_index.get(index, 0) + int(
                match.group(1)
            )
    return details


def parse_topology_output(text: str) -> str:
    return text.strip()


def _default_runner(command: list[str], timeout_seconds: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )


class NvidiaSmiCollector:
    def __init__(self, runner: CommandRunner | None = None, timeout_seconds: float = 10.0):
        self.runner = runner or _default_runner
        self.timeout_seconds = timeout_seconds

    def collect(
        self, node_ids: list[str], observed_at: str
    ) -> tuple[list[GpuState], list[SourceStatus], list[str]]:
        if not node_ids:
            return [], [], []
        if len(node_ids) > 1:
            return (
                [],
                [
                    SourceStatus(
                        name="nvidia-smi",
                        type=SourceType.NVIDIA_SMI,
                        status=CheckStatus.ERROR,
                        message="multiple local nvidia-smi nodes configured",
                        checked_at=observed_at,
                    )
                ],
                [],
            )
        node_id = node_ids[0]
        name = f"nvidia-smi:{node_id}"
        warnings: list[str] = []
        try:
            result = self.runner(QUERY_COMMAND, self.timeout_seconds)
        except FileNotFoundError:
            return (
                [],
                [
                    SourceStatus(
                        name=name,
                        type=SourceType.NVIDIA_SMI,
                        target="local",
                        status=CheckStatus.ERROR,
                        message="nvidia-smi executable not found",
                        checked_at=observed_at,
                    )
                ],
                [],
            )
        except subprocess.TimeoutExpired:
            return (
                [],
                [
                    SourceStatus(
                        name=name,
                        type=SourceType.NVIDIA_SMI,
                        target="local",
                        status=CheckStatus.ERROR,
                        message="nvidia-smi query timed out",
                        checked_at=observed_at,
                    )
                ],
                [],
            )
        except OSError as exc:
            return (
                [],
                [
                    SourceStatus(
                        name=name,
                        type=SourceType.NVIDIA_SMI,
                        target="local",
                        status=CheckStatus.ERROR,
                        message=redact_text(f"nvidia-smi failed: {exc}"),
                        checked_at=observed_at,
                    )
                ],
                [],
            )

        if result.returncode != 0:
            stderr = (result.stderr or "").strip().splitlines()
            message = stderr[-1] if stderr else f"nvidia-smi exited with {result.returncode}"
            return (
                [],
                [
                    SourceStatus(
                        name=name,
                        type=SourceType.NVIDIA_SMI,
                        target="local",
                        status=CheckStatus.ERROR,
                        message=redact_text(message),
                        checked_at=observed_at,
                    )
                ],
                [],
            )

        output = result.stdout or ""
        if "No devices were found" in output or not output.strip():
            return (
                [],
                [
                    SourceStatus(
                        name=name,
                        type=SourceType.NVIDIA_SMI,
                        target="local",
                        status=CheckStatus.WARNING,
                        message="nvidia-smi reported no GPU devices",
                        checked_at=observed_at,
                    )
                ],
                [],
            )
        try:
            records, parse_warnings = parse_query_output(output)
        except NvidiaSmiParseError as exc:
            return (
                [],
                [
                    SourceStatus(
                        name=name,
                        type=SourceType.NVIDIA_SMI,
                        target="local",
                        status=CheckStatus.ERROR,
                        message=f"nvidia-smi output could not be parsed: {exc}",
                        checked_at=observed_at,
                    )
                ],
                [],
            )
        warnings.extend(parse_warnings)

        details = NvidiaSmiDetails()
        try:
            q_result = self.runner(["nvidia-smi", "-q"], self.timeout_seconds)
            if q_result.returncode == 0 and q_result.stdout:
                details = parse_q_output(q_result.stdout)
            else:
                warnings.append("nvidia-smi -q details unavailable; CUDA and XID evidence missing")
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            warnings.append("nvidia-smi -q details unavailable; CUDA and XID evidence missing")

        topology = ""
        try:
            topo_result = self.runner(["nvidia-smi", "topo", "-m"], self.timeout_seconds)
            if topo_result.returncode == 0 and topo_result.stdout:
                topology = parse_topology_output(topo_result.stdout)
            else:
                warnings.append("nvidia-smi topology unavailable")
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            warnings.append("nvidia-smi topology unavailable")

        gpus = [
            self._to_state(record, node_id, observed_at, details, topology)
            for record in records
        ]
        status = CheckStatus.OK
        message = f"{len(records)} GPU(s) collected"
        if warnings:
            status = CheckStatus.WARNING
            message += f"; {len(warnings)} optional detail item(s) unavailable"
        source = SourceStatus(
            name=name,
            type=SourceType.NVIDIA_SMI,
            target="local",
            status=status,
            message=message,
            checked_at=observed_at,
        )
        return gpus, [source], warnings

    @staticmethod
    def _to_state(
        record: GpuRecord,
        node_id: str,
        observed_at: str,
        details: NvidiaSmiDetails,
        topology: str,
    ) -> GpuState:
        source = make_source(
            SourceType.NVIDIA_SMI,
            f"nvidia-smi:{node_id}",
            target="local",
            query="--query-gpu=" + ",".join(QUERY_FIELDS),
        )
        detail_source = make_source(
            SourceType.NVIDIA_SMI,
            f"nvidia-smi:{node_id}",
            target="local",
            query="nvidia-smi -q",
        )
        topo_source = make_source(
            SourceType.NVIDIA_SMI,
            f"nvidia-smi:{node_id}",
            target="local",
            query="nvidia-smi topo -m",
        )
        metrics = {}

        def string_metric(key: str, value: str | None, metric_source=source) -> None:
            if value is not None:
                metrics[key] = measured_metric(value, metric_source, observed_at)
            else:
                metrics[key] = unavailable_metric(
                    metric_source, observed_at, note="not reported by nvidia-smi"
                )

        def numeric_metric(
            key: str,
            value: float | None,
            unit: str,
            *,
            metric_source=source,
            note: str | None = None,
        ) -> None:
            if value is not None:
                metrics[key] = measured_metric(
                    value, metric_source, observed_at, unit=unit, note=note
                )
            else:
                metrics[key] = unavailable_metric(
                    metric_source,
                    observed_at,
                    unit=unit,
                    note=note or "value not supported or not reported by nvidia-smi",
                )

        string_metric("gpu.model", record.name)
        numeric_metric("gpu.driver_version", None, "")
        if record.driver_version:
            metrics["gpu.driver_version"] = measured_metric(
                record.driver_version, source, observed_at
            )
        if details.driver_version and not record.driver_version:
            metrics["gpu.driver_version"] = measured_metric(
                details.driver_version, detail_source, observed_at
            )
        if details.cuda_version:
            metrics["gpu.cuda_version"] = measured_metric(
                details.cuda_version, detail_source, observed_at
            )
        else:
            metrics["gpu.cuda_version"] = unavailable_metric(
                detail_source, observed_at, note="CUDA version not available from nvidia-smi -q"
            )

        numeric_metric("gpu.memory_total_mib", record.memory_total_mib, "MiB")
        numeric_metric("gpu.memory_used_mib", record.memory_used_mib, "MiB")
        numeric_metric("gpu.memory_free_mib", record.memory_free_mib, "MiB")
        if record.utilization_percent is not None:
            metrics["gpu.utilization_ratio"] = derived_metric(
                record.utilization_percent / 100.0,
                source,
                observed_at,
                unit="ratio",
                note="nvidia-smi utilization percent divided by 100",
            )
        else:
            metrics["gpu.utilization_ratio"] = unavailable_metric(
                source, observed_at, unit="ratio", note="utilization unavailable"
            )
        numeric_metric("gpu.temperature_c", record.temperature_c, "°C")
        numeric_metric("gpu.power_w", record.power_w, "W")
        numeric_metric("gpu.power_limit_w", record.power_limit_w, "W")
        numeric_metric("gpu.sm_clock_mhz", record.sm_clock_mhz, "MHz")
        numeric_metric("gpu.max_sm_clock_mhz", record.max_sm_clock_mhz, "MHz")

        if (
            record.memory_used_mib is not None
            and record.memory_free_mib is not None
            and record.memory_used_mib + record.memory_free_mib > 0
        ):
            ratio = record.memory_free_mib / (record.memory_used_mib + record.memory_free_mib)
            metrics["gpu.memory_free_ratio"] = derived_metric(
                ratio,
                make_source(
                    SourceType.DERIVED,
                    f"derived:nvidia-smi:{node_id}",
                    target="local",
                    query="memory.free / (memory.used + memory.free)",
                ),
                observed_at,
                unit="ratio",
                sample_count=2,
            )
        else:
            metrics["gpu.memory_free_ratio"] = unavailable_metric(
                make_source(SourceType.DERIVED, f"derived:nvidia-smi:{node_id}", target="local"),
                observed_at,
                unit="ratio",
                note="insufficient memory readings to derive a free ratio",
            )

        xid = details.xid_by_index.get(record.index)
        if xid is None:
            metrics["gpu.xid_errors"] = unavailable_metric(
                detail_source,
                observed_at,
                unit="errors",
                note="XID count not exposed in nvidia-smi -q output on this driver",
            )
        else:
            metrics["gpu.xid_errors"] = measured_metric(
                xid, detail_source, observed_at, unit="errors"
            )
        metrics["gpu.ecc_uncorrected"] = unavailable_metric(
            detail_source,
            observed_at,
            unit="errors",
            note="not collected by this nvidia-smi path; DCGM evidence may be available",
        )
        metrics["gpu.retired_pages_pending"] = unavailable_metric(
            detail_source,
            observed_at,
            unit="pages",
            note="not collected by this nvidia-smi path; DCGM evidence may be available",
        )
        if topology:
            metrics["gpu.topology_matrix"] = measured_metric(
                topology,
                topo_source,
                observed_at,
                note="raw nvidia-smi topo -m matrix",
            )
        return GpuState(
            node_id=node_id,
            index=record.index,
            uuid=record.uuid,
            metrics=metrics,
            attributes={"gpu_name": record.name or "", "collection": "nvidia-smi"},
        )