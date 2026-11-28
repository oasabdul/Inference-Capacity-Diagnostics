from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from inference_capacity_diagnostics.collectors.nvidia_smi import (
    NvidiaSmiCollector,
    NvidiaSmiParseError,
    parse_q_output,
    parse_query_output,
    parse_topology_output,
)
from inference_capacity_diagnostics.models import CheckStatus, SourceType, ValueClass

FIXTURES = Path(__file__).resolve().parents[2] / "examples" / "fixtures"


def test_parse_query_csv() -> None:
    records, warnings = parse_query_output((FIXTURES / "nvidia-smi-query.csv").read_text())
    assert warnings == []
    assert len(records) == 2
    first = records[0]
    assert first.index == 0
    assert first.uuid and first.uuid.startswith("GPU-")
    assert first.memory_total_mib == 81559
    assert first.temperature_c == 82
    assert first.power_limit_w == 700
    assert first.max_sm_clock_mhz == 1980
    assert records[1].temperature_c is None


def test_parse_q_details_and_xid() -> None:
    details = parse_q_output((FIXTURES / "nvidia-smi-q.txt").read_text())
    assert details.driver_version == "535.129.03"
    assert details.cuda_version == "12.2"
    assert details.xid_by_index == {0: 0, 1: 1}


def test_topology_parser() -> None:
    topo = parse_topology_output((FIXTURES / "nvidia-smi-topo.txt").read_text())
    assert "NV18" in topo
    assert "GPU0" in topo


def test_malformed_rows_are_skipped_with_warning() -> None:
    records, warnings = parse_query_output(
        "0, GPU-1, NVIDIA H100, 535, 80000, 1000\n"
        "1, GPU-2, NVIDIA H100, 535, 80000, 1000, 79000, 70, 65, 400, 700, 1900, 1980\n"
    )
    assert len(records) == 1
    assert records[0].index == 1
    assert warnings and "row skipped" in warnings[0]


def test_completely_malformed_output_raises() -> None:
    with pytest.raises(NvidiaSmiParseError):
        parse_query_output("not,nvidia,smi,output\n")


def _runner_result(command: list[str], code: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(command, code, stdout=stdout, stderr=stderr)


def test_collector_builds_gpu_state_with_sources() -> None:
    csv_text = (FIXTURES / "nvidia-smi-query.csv").read_text()
    q_text = (FIXTURES / "nvidia-smi-q.txt").read_text()
    topo_text = (FIXTURES / "nvidia-smi-topo.txt").read_text()

    def runner(command, timeout):
        if command[0] == "nvidia-smi" and command[1].startswith("--query-gpu="):
            return _runner_result(command, stdout=csv_text)
        if command == ["nvidia-smi", "-q"]:
            return _runner_result(command, stdout=q_text)
        if command == ["nvidia-smi", "topo", "-m"]:
            return _runner_result(command, stdout=topo_text)
        raise AssertionError(command)

    gpus, sources, warnings = NvidiaSmiCollector(runner=runner).collect(
        ["gpu-01"], "2026-11-28T12:00:00Z"
    )
    assert warnings == []
    assert sources[0].status == CheckStatus.OK
    assert len(gpus) == 2
    first = gpus[0]
    assert first.node_id == "gpu-01"
    assert first.metrics["gpu.temperature_c"].value == 82
    assert first.metrics["gpu.temperature_c"].source.type == SourceType.NVIDIA_SMI
    assert first.metrics["gpu.temperature_c"].value_class == ValueClass.MEASURED
    assert first.metrics["gpu.utilization_ratio"].value == pytest.approx(0.96)
    assert first.metrics["gpu.utilization_ratio"].value_class == ValueClass.DERIVED
    assert first.metrics["gpu.memory_free_ratio"].value_class == ValueClass.DERIVED
    assert first.metrics["gpu.xid_errors"].value == 0
    assert gpus[1].metrics["gpu.xid_errors"].value == 1
    assert first.metrics["gpu.cuda_version"].value == "12.2"
    assert first.metrics["gpu.topology_matrix"].available


def test_collector_marks_missing_temperature_unavailable() -> None:
    csv_text = (FIXTURES / "nvidia-smi-query.csv").read_text()

    def runner(command, timeout):
        if command[0] == "nvidia-smi" and command[1].startswith("--query-gpu="):
            return _runner_result(command, stdout=csv_text)
        return _runner_result(command, code=1, stderr="optional detail failure")

    gpus, sources, warnings = NvidiaSmiCollector(runner=runner).collect(
        ["gpu-01"], "2026-11-28T12:00:00Z"
    )
    assert sources[0].status == CheckStatus.WARNING
    assert warnings
    assert gpus[1].metrics["gpu.temperature_c"].value is None
    assert gpus[1].metrics["gpu.temperature_c"].value_class == ValueClass.UNAVAILABLE
    assert gpus[0].metrics["gpu.xid_errors"].value_class == ValueClass.UNAVAILABLE


def test_collector_nonzero_exit_is_error_status() -> None:
    def runner(command, timeout):
        return _runner_result(command, code=9, stderr="NVIDIA driver not loaded")

    gpus, sources, warnings = NvidiaSmiCollector(runner=runner).collect(
        ["gpu-01"], "2026-11-28T12:00:00Z"
    )
    assert gpus == []
    assert sources[0].status == CheckStatus.ERROR
    assert "driver" in sources[0].message


def test_collector_missing_binary_is_error_status() -> None:
    def runner(command, timeout):
        raise FileNotFoundError("nvidia-smi")

    gpus, sources, warnings = NvidiaSmiCollector(runner=runner).collect(
        ["gpu-01"], "2026-11-28T12:00:00Z"
    )
    assert gpus == []
    assert sources[0].status == CheckStatus.ERROR
    assert "not found" in sources[0].message


def test_collector_timeout_is_error_status() -> None:
    def runner(command, timeout):
        raise subprocess.TimeoutExpired(command, timeout)

    gpus, sources, warnings = NvidiaSmiCollector(runner=runner).collect(
        ["gpu-01"], "2026-11-28T12:00:00Z"
    )
    assert gpus == []
    assert sources[0].status == CheckStatus.ERROR
    assert "timed out" in sources[0].message


def test_collector_no_devices_is_warning() -> None:
    def runner(command, timeout):
        return _runner_result(command, stdout="No devices were found\n")

    gpus, sources, warnings = NvidiaSmiCollector(runner=runner).collect(
        ["gpu-01"], "2026-11-28T12:00:00Z"
    )
    assert gpus == []
    assert sources[0].status == CheckStatus.WARNING


@pytest.mark.gpu
def test_live_nvidia_smi_parses() -> None:
    """Requires a local NVIDIA GPU; skipped in normal CI."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,memory.free,"
        "utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.current.graphics,"
        "clocks.max.graphics",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pytest.skip("nvidia-smi is not available")
    if result.returncode != 0 or "No devices" in result.stdout:
        pytest.skip("no NVIDIA GPU available")
    records, _ = parse_query_output(result.stdout)
    assert records