from __future__ import annotations

from pathlib import Path

from tests.support import (
    NOW,
    derived,
    make_gpu,
    make_host,
    make_runtime,
    make_snapshot,
    prom_query,
    write_valid_config,
)

from inference_capacity_diagnostics.checks import (
    build_checks,
    critical_sources_missing,
    report_exit_code,
    summarize_checks,
)
from inference_capacity_diagnostics.diagnostics import run_diagnostics
from inference_capacity_diagnostics.models import (
    CheckStatus,
    Severity,
    SourceStatus,
    SourceType,
    ValueClass,
)


def check_by_id(checks, suffix):
    for check in checks:
        if check.id.endswith(suffix):
            return check
    raise AssertionError(f"check {suffix} not found: {[check.id for check in checks]}")


def healthy_snapshot(tmp_path: Path):
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(queue=2)])
    runtime = snapshot.runtimes[0].model_copy(deep=True)
    runtime.metrics["runtime.failure_rate_lifetime"] = derived(
        0.001, "runtime:vllm-main", SourceType.RUNTIME, unit="ratio"
    )
    snapshot.runtimes = [runtime]
    return loaded, snapshot


def test_check_contract_fields_and_healthy_report(tmp_path: Path) -> None:
    loaded, snapshot = healthy_snapshot(tmp_path)
    checks = build_checks(loaded.config.spec, snapshot)
    assert checks
    for check in checks:
        assert check.id and check.category and check.message and check.remediation
        assert check.source and check.source_type
        assert isinstance(check.measured, bool)
        assert check.value_class in ValueClass
    overall = summarize_checks(checks, snapshot.sources, critical_sources_missing(loaded.config.spec, snapshot))
    assert overall == CheckStatus.OK
    assert report_exit_code(overall) == 0
    assert not critical_sources_missing(loaded.config.spec, snapshot)


def test_gpu_temperature_memory_thresholds(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[make_gpu(temperature=90, free_ratio=0.03)],
        runtimes=[make_runtime(queue=2)],
    )
    checks = build_checks(loaded.config.spec, snapshot)
    temperature = check_by_id(checks, ".temperature")
    memory = check_by_id(checks, ".memory")
    assert temperature.status == CheckStatus.ERROR
    assert temperature.value == 90
    assert "temperature" in temperature.message.lower()
    assert temperature.remediation
    assert memory.status == CheckStatus.ERROR
    assert memory.value_class == ValueClass.DERIVED
    assert memory.measured is False


def test_missing_gpu_temperature_is_unknown_with_none_value(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[make_gpu(temperature=None, free_ratio=None)],
        runtimes=[make_runtime(queue=2)],
    )
    checks = build_checks(loaded.config.spec, snapshot)
    temperature = check_by_id(checks, ".temperature")
    memory = check_by_id(checks, ".memory")
    assert temperature.status == CheckStatus.UNKNOWN
    assert temperature.value is None
    assert temperature.value_class == ValueClass.UNAVAILABLE
    assert temperature.measured is False
    assert memory.status == CheckStatus.UNKNOWN
    assert memory.value is None


def test_queue_warning_and_critical(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    warning_snapshot = make_snapshot(runtimes=[make_runtime(queue=12)])
    warning_check = check_by_id(build_checks(loaded.config.spec, warning_snapshot), ".queue")
    assert warning_check.status == CheckStatus.WARNING
    critical_snapshot = make_snapshot(runtimes=[make_runtime(queue=25)])
    critical_check = check_by_id(build_checks(loaded.config.spec, critical_snapshot), ".queue")
    assert critical_check.status == CheckStatus.ERROR


def test_gpu_xid_error_is_critical_exit(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(gpus=[make_gpu(xid=1)], runtimes=[make_runtime(queue=2)])
    checks = build_checks(loaded.config.spec, snapshot)
    xid = check_by_id(checks, ".xid")
    assert xid.status == CheckStatus.ERROR
    overall = summarize_checks(checks, snapshot.sources, critical_sources_missing(loaded.config.spec, snapshot))
    assert overall == CheckStatus.ERROR
    assert report_exit_code(overall) == 1


def test_prometheus_unavailable_makes_overall_unknown_exit_4(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[],
        runtimes=[make_runtime(queue=2)],
        gateways=[],
        prometheus=False,
        sources=[
            SourceStatus(
                name="prometheus",
                type=SourceType.PROMETHEUS,
                target="http://prometheus.test",
                status=CheckStatus.ERROR,
                message="connection refused",
                checked_at=NOW,
            )
        ],
    )
    missing = critical_sources_missing(loaded.config.spec, snapshot)
    assert "Prometheus" in missing
    checks = build_checks(loaded.config.spec, snapshot)
    overall = summarize_checks(checks, snapshot.sources, missing)
    assert overall == CheckStatus.UNKNOWN
    assert report_exit_code(overall) == 4
    assert any(check.status == CheckStatus.UNKNOWN for check in checks)


def test_missing_gateway_and_runtime_sources_are_critical_missing(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        runtimes=[],
        gateways=[],
        sources=[],
    )
    missing = critical_sources_missing(loaded.config.spec, snapshot)
    assert any("runtime" in item for item in missing)
    assert any("gateway" in item for item in missing)


def test_diagnostics_gpu_memory_rule(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[make_gpu(free_ratio=0.02)], runtimes=[make_runtime(queue=2)]
    )
    result = run_diagnostics(loaded.config.spec, snapshot)
    memory = [item for item in result.diagnostics if item.rule_id == "gpu_memory_exhaustion"]
    assert memory
    assert memory[0].severity == Severity.CRITICAL
    assert memory[0].evidence
    assert memory[0].remediation
    assert memory[0].value_class == ValueClass.DERIVED
    assert memory[0].measured is False


def test_diagnostics_hardware_error_rule(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(gpus=[make_gpu(xid=2)], runtimes=[make_runtime(queue=2)])
    result = run_diagnostics(loaded.config.spec, snapshot)
    hardware = [item for item in result.diagnostics if item.rule_id == "gpu_hardware_errors"]
    assert hardware
    assert hardware[0].severity == Severity.CRITICAL
    assert "XID" in " ".join(hardware[0].evidence)


def test_diagnostics_thermal_rule_is_derived_and_hedged(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    gpu = make_gpu(temperature=88)
    gpu.metrics["gpu.sm_clock_mhz"] = derived(500, "nvidia-smi:gpu-01", SourceType.NVIDIA_SMI, unit="MHz")
    snapshot = make_snapshot(gpus=[gpu], runtimes=[make_runtime(queue=2)])
    result = run_diagnostics(loaded.config.spec, snapshot)
    thermal = [item for item in result.diagnostics if item.rule_id == "gpu_thermal_throttling"]
    assert thermal
    assert thermal[0].value_class == ValueClass.DERIVED
    assert "not proof" in thermal[0].message
    assert "consistent with" in thermal[0].message


def test_diagnostics_queue_latency_rule(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(queue=15, latency=40.0)])
    result = run_diagnostics(loaded.config.spec, snapshot)
    pressure = [item for item in result.diagnostics if item.rule_id == "queue_latency_pressure"]
    assert pressure
    assert pressure[0].severity == Severity.WARNING
    assert "waiting" in pressure[0].message


def test_diagnostics_runtime_failure_rule(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(health=CheckStatus.ERROR, queue=2)])
    result = run_diagnostics(loaded.config.spec, snapshot)
    failures = [item for item in result.diagnostics if item.rule_id == "runtime_failure"]
    assert failures
    assert failures[0].severity == Severity.CRITICAL


def test_diagnostics_storage_rule(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(hosts=[make_host(disk_free=0.03)], runtimes=[make_runtime(queue=2)])
    result = run_diagnostics(loaded.config.spec, snapshot)
    storage = [item for item in result.diagnostics if item.rule_id == "insufficient_storage"]
    assert storage
    assert storage[0].severity == Severity.CRITICAL


def test_diagnostics_unexpected_gpu_utilization(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[make_gpu(utilization=0.99)],
        runtimes=[make_runtime(running=0.0, queue=2)],
    )
    result = run_diagnostics(loaded.config.spec, snapshot)
    unexpected = [
        item for item in result.diagnostics if item.rule_id == "unexpected_gpu_utilization"
    ]
    assert unexpected
    assert "zero active requests" in unexpected[0].message


def test_diagnostics_failure_spike_rule(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(queue=2)])
    snapshot.prometheus.queries["gateway.failure_rate"] = prom_query(
        "gateway.failure_rate", 0.2, aggregation="max"
    )
    result = run_diagnostics(loaded.config.spec, snapshot)
    spikes = [item for item in result.diagnostics if item.rule_id == "failure_rate_spike"]
    assert spikes
    assert spikes[0].severity == Severity.WARNING


def test_diagnostics_does_not_invent_findings_from_missing_data(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(
        gpus=[],
        hosts=[],
        runtimes=[],
        gateways=[],
        prometheus=False,
        sources=[],
    )
    result = run_diagnostics(loaded.config.spec, snapshot)
    assert result.diagnostics == []
    assert result.rules_not_evaluable > 0
    assert result.rules_triggered == 0


def test_diagnostics_rule_counts(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    snapshot = make_snapshot(runtimes=[make_runtime(queue=2)])
    result = run_diagnostics(loaded.config.spec, snapshot)
    assert result.rules_evaluated >= 5
    assert result.rules_triggered >= 0
    assert result.rules_not_evaluable >= 0

def test_diagnostics_cache_pressure_without_gpu_free_memory(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path)
    runtime = make_runtime(queue=2)
    runtime.metrics["runtime.gpu_cache_usage_ratio"] = derived(
        0.97, "runtime:vllm-main", SourceType.RUNTIME, unit="ratio"
    )
    snapshot = make_snapshot(gpus=[], runtimes=[runtime])
    result = run_diagnostics(loaded.config.spec, snapshot)
    memory = [item for item in result.diagnostics if item.rule_id == "gpu_memory_exhaustion"]
    assert memory
    assert memory[0].severity == Severity.WARNING
    assert "cache" in memory[0].title.lower()
    assert memory[0].value_class == ValueClass.DERIVED
