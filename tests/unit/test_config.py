from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.support import write_valid_config

from inference_capacity_diagnostics.config import (
    ConfigError,
    load_config,
    validate_config_file,
)

VALID_CONFIG = """
apiVersion: pai/v1
kind: DiagnosticsConfig
metadata:
  name: gpu-01
spec:
  prometheus:
    url: http://prometheus:9090
    timeout_seconds: 10
  nodes:
    - node_id: gpu-01
      nvidia_smi: local
      dcgm_job: dcgm
    - node_id: gpu-02
      nvidia_smi: disabled
      dcgm_job: dcgm
  inference:
    - name: vllm-main
      engine: vllm
      base_url: http://10.0.0.11:8000
      health_path: /health
      ready_path: /ready
      models_path: /v1/models
      metrics_path: /metrics
  gateway:
    - name: private-gateway
      base_url: http://10.0.0.10:8080
      health_path: /health
      metrics_path: /metrics
  thresholds:
    gpu_temperature_c: 85
    gpu_memory_free_ratio: 0.05
    gpu_utilization_high: 0.95
    queue_depth_high: 10
    p95_latency_seconds: 30
    failure_rate_high: 0.05
    disk_free_ratio: 0.10
  capacity:
    benchmark_file: null
    confidence: medium
"""


def write_config(tmp_path: Path, text: str, name: str = "config.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_config_loads(tmp_path: Path) -> None:
    loaded = load_config(write_config(tmp_path, VALID_CONFIG), environ={})
    assert loaded.config.metadata.name == "gpu-01"
    assert len(loaded.config.spec.nodes) == 2
    assert loaded.config.spec.inference[0].engine == "vllm"
    assert loaded.config.spec.thresholds.queue_depth_high == 10


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("  capacity:\n", "  invented_setting: true\n  capacity:\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(write_config(tmp_path, text), environ={})
    assert "invented_setting" in str(excinfo.value)


def test_unknown_nested_endpoint_key_is_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("      metrics_path: /metrics\n  gateway:", "      metrics_path: /metrics\n      magic: true\n  gateway:")
    with pytest.raises(ConfigError, match="magic"):
        load_config(write_config(tmp_path, text), environ={})


def test_invalid_url_is_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("url: http://prometheus:9090", "url: not-a-url")
    with pytest.raises(ConfigError, match="url"):
        load_config(write_config(tmp_path, text), environ={})


def test_duplicate_endpoint_names_are_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        '    - name: private-gateway\n      base_url: http://10.0.0.10:8080',
        '    - name: vllm-main\n      base_url: http://10.0.0.10:8080',
    )
    with pytest.raises(ConfigError, match="duplicate endpoint"):
        load_config(write_config(tmp_path, text), environ={})


def test_duplicate_node_ids_are_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("node_id: gpu-02", "node_id: gpu-01")
    with pytest.raises(ConfigError, match="duplicate node_id"):
        load_config(write_config(tmp_path, text), environ={})


def test_multiple_local_nvidia_smi_nodes_are_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("nvidia_smi: disabled", "nvidia_smi: local")
    with pytest.raises(ConfigError, match="at most one node"):
        load_config(write_config(tmp_path, text), environ={})


def test_unsupported_engine_is_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("engine: vllm", "engine: llama-cpp")
    with pytest.raises(ConfigError, match="engine"):
        load_config(write_config(tmp_path, text), environ={})


def test_invalid_threshold_is_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("gpu_memory_free_ratio: 0.05", "gpu_memory_free_ratio: 1.5")
    with pytest.raises(ConfigError, match="gpu_memory_free_ratio"):
        load_config(write_config(tmp_path, text), environ={})


def test_invalid_endpoint_path_is_rejected(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("health_path: /health", "health_path: health")
    with pytest.raises(ConfigError, match="health_path"):
        load_config(write_config(tmp_path, text), environ={})


def test_environment_interpolation_and_default(tmp_path: Path) -> None:
    text = """
apiVersion: pai/v1
kind: DiagnosticsConfig
metadata:
  name: env-test
spec:
  prometheus:
    url: ${TEST_PROM_URL}
  nodes:
    - node_id: gpu-01
      nvidia_smi: ${LOCAL_MODE:-disabled}
  thresholds: {}
"""
    loaded = load_config(
        write_config(tmp_path, text), environ={"TEST_PROM_URL": "http://prom.local:9090"}
    )
    assert str(loaded.config.spec.prometheus.url).rstrip("/") == "http://prom.local:9090"
    assert loaded.config.spec.nodes[0].nvidia_smi == "disabled"


def test_missing_environment_variable_is_a_config_error(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace("url: http://prometheus:9090", "url: ${MISSING_URL}")
    with pytest.raises(ConfigError, match="MISSING_URL"):
        load_config(write_config(tmp_path, text), environ={})


def test_prometheus_url_environment_override(tmp_path: Path) -> None:
    loaded = load_config(
        write_config(tmp_path, VALID_CONFIG),
        environ={"PROMETHEUS_URL": "http://override.local:9090"},
    )
    assert str(loaded.config.spec.prometheus.url).rstrip("/") == "http://override.local:9090"


def test_prometheus_url_override_can_create_missing_endpoint(tmp_path: Path) -> None:
    text = """
apiVersion: pai/v1
kind: DiagnosticsConfig
metadata:
  name: no-prom
spec:
  nodes: []
  inference: []
  gateway: []
"""
    loaded = load_config(
        write_config(tmp_path, text),
        environ={"PROMETHEUS_URL": "http://override.local:9090"},
    )
    assert loaded.config.spec.prometheus is not None
    assert str(loaded.config.spec.prometheus.url).rstrip("/") == "http://override.local:9090"


def test_invalid_yaml_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="YAML"):
        load_config(write_config(tmp_path, "apiVersion: [\n"), environ={})


def test_validate_config_report(tmp_path: Path) -> None:
    report = validate_config_file(write_config(tmp_path, VALID_CONFIG), environ={})
    assert report.valid is True
    assert report.config_name == "gpu-01"
    invalid = write_config(tmp_path, VALID_CONFIG.replace("queue_depth_high: 10", "queue_depth_high: -1"), "bad.yaml")
    bad_report = validate_config_file(invalid, environ={})
    assert bad_report.valid is False
    assert bad_report.errors


def test_validate_warns_when_runtime_version_is_unobservable(tmp_path: Path) -> None:
    report = validate_config_file(write_config(tmp_path, VALID_CONFIG), environ={})
    assert report.valid is True
    assert any(
        "version_path" in warning and "vllm-main" in warning for warning in report.warnings
    )

    with_version = VALID_CONFIG.replace(
        "      metrics_path: /metrics\n  gateway:",
        "      metrics_path: /metrics\n      version_path: /version\n  gateway:",
    )
    configured = validate_config_file(
        write_config(tmp_path, with_version, "with-version.yaml"), environ={}
    )
    assert configured.valid is True
    assert not any("version_path" in warning for warning in configured.warnings)



def test_benchmark_path_resolution_relative_to_config(tmp_path: Path) -> None:
    loaded = write_valid_config(tmp_path, benchmark_file="evidence/benchmark.json")
    resolved = loaded.resolve_benchmark_file()
    assert resolved == tmp_path / "evidence" / "benchmark.json"
    override = loaded.resolve_benchmark_file("other.json")
    assert override == tmp_path / "other.json"


def test_redacted_payload_removes_url_credentials(tmp_path: Path) -> None:
    text = VALID_CONFIG.replace(
        "url: http://prometheus:9090",
        "url: http://user:password@prometheus:9090/path?token=supersecret&safe=1",
    )
    loaded = load_config(write_config(tmp_path, text), environ={})
    payload = loaded.redacted_payload
    rendered = str(payload)
    assert "password" not in rendered
    assert "supersecret" not in rendered
    assert "REDACTED" in rendered


def test_yaml_round_trip_metadata(tmp_path: Path) -> None:
    path = write_config(tmp_path, VALID_CONFIG)
    data = yaml.safe_load(path.read_text())
    assert data["kind"] == "DiagnosticsConfig"