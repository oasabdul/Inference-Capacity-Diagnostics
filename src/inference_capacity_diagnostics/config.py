"""Configuration loading and validation.

The public schema is the Pydantic model tree below. Unknown keys are rejected at
every level, and ``inference-diagnostics validate`` exposes the same validation
that the runtime uses.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    field_validator,
    model_validator,
)

from .models import ConfigValidationReport, ValidationErrorItem
from .utils import redact_url, redact_value

SUPPORTED_ENGINES = ("vllm", "sglang", "triton")
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(Exception):
    """A safe, user-facing configuration error."""

    def __init__(self, message: str, errors: list[ValidationErrorItem] | None = None):
        super().__init__(message)
        self.message = message
        self.errors = errors or [ValidationErrorItem(loc="config", message=message)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Metadata(StrictModel):
    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class PrometheusConfig(StrictModel):
    url: HttpUrl
    timeout_seconds: float = Field(default=10.0, gt=0, le=300)


def _validate_path(value: str) -> str:
    if not value.startswith("/"):
        raise ValueError("must be an absolute HTTP path beginning with '/'")
    if "://" in value or value.startswith("//"):
        raise ValueError("must be a path, not a URL")
    if "?" in value or "#" in value:
        raise ValueError("must not contain a query string or fragment")
    return value


class NodeConfig(StrictModel):
    node_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
    nvidia_smi: Literal["local", "disabled"] = "disabled"
    dcgm_job: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]+$")


class InferenceConfig(StrictModel):
    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
    engine: Literal["vllm", "sglang", "triton"]
    base_url: HttpUrl
    health_path: str = "/health"
    ready_path: str = "/ready"
    models_path: str = "/v1/models"
    metrics_path: str = "/metrics"
    version_path: str | None = None
    timeout_seconds: float = Field(default=10.0, gt=0, le=300)
    model_id: str | None = None
    model_revision: str | None = None

    _paths = field_validator("health_path", "ready_path", "models_path", "metrics_path")(
        _validate_path
    )

    @field_validator("version_path")
    @classmethod
    def _validate_optional_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_path(value)


class GatewayConfig(StrictModel):
    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
    base_url: HttpUrl
    health_path: str = "/health"
    ready_path: str = "/ready"
    metrics_path: str = "/metrics"
    timeout_seconds: float = Field(default=10.0, gt=0, le=300)

    _paths = field_validator("health_path", "ready_path", "metrics_path")(_validate_path)


class Thresholds(StrictModel):
    gpu_temperature_c: float = Field(default=85.0, gt=0, le=150)
    gpu_memory_free_ratio: float = Field(default=0.05, ge=0, le=1)
    gpu_utilization_high: float = Field(default=0.95, ge=0, le=1)
    queue_depth_high: int = Field(default=10, ge=0)
    p95_latency_seconds: float = Field(default=30.0, gt=0)
    failure_rate_high: float = Field(default=0.05, ge=0, le=1)
    disk_free_ratio: float = Field(default=0.10, ge=0, le=1)
    cpu_utilization_high: float = Field(default=0.90, ge=0, le=1)
    system_memory_free_ratio: float = Field(default=0.10, ge=0, le=1)
    gpu_power_ratio_high: float = Field(default=0.95, ge=0, le=1)
    gpu_clock_ratio_low: float = Field(default=0.50, ge=0, le=1)
    network_errors_per_second: float = Field(default=1.0, ge=0)
    ttft_p95_seconds: float = Field(default=2.0, gt=0)
    itl_p95_seconds: float = Field(default=0.25, gt=0)


class CapacityConfig(StrictModel):
    benchmark_file: str | None = None
    confidence: Literal["low", "medium", "high"] = "medium"


class Spec(StrictModel):
    prometheus: PrometheusConfig | None = None
    nodes: list[NodeConfig] = Field(default_factory=list)
    inference: list[InferenceConfig] = Field(default_factory=list)
    gateway: list[GatewayConfig] = Field(default_factory=list)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    capacity: CapacityConfig = Field(default_factory=CapacityConfig)

    @model_validator(mode="after")
    def _validate_references(self) -> Spec:
        local_nodes = [node for node in self.nodes if node.nvidia_smi == "local"]
        if len(local_nodes) > 1:
            raise ValueError("at most one node may use nvidia_smi: local on a diagnostics host")
        node_ids = [node.node_id for node in self.nodes]
        duplicates = sorted({item for item in node_ids if node_ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate node_id values: {', '.join(duplicates)}")
        endpoint_names = [item.name for item in self.inference] + [item.name for item in self.gateway]
        duplicates = sorted({item for item in endpoint_names if endpoint_names.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate endpoint names: {', '.join(duplicates)}")
        return self


class DiagnosticsConfig(StrictModel):
    apiVersion: Literal["pai/v1"]
    kind: Literal["DiagnosticsConfig"]
    metadata: Metadata
    spec: Spec


@dataclass(frozen=True)
class LoadedConfig:
    path: Path
    config: DiagnosticsConfig

    @property
    def directory(self) -> Path:
        return self.path.parent

    @property
    def redacted_payload(self) -> dict[str, object]:
        return redact_value("config", self.config.model_dump(mode="json"))  # type: ignore[return-value]

    def resolve_benchmark_file(self, override: str | None = None) -> Path | None:
        value = override or self.config.spec.capacity.benchmark_file
        if not value:
            return None
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = self.directory / candidate
        return candidate


def interpolate_env(text: str, environ: dict[str, str] | None = None) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` without exposing secrets."""

    env = os.environ if environ is None else environ

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise ConfigError(f"environment variable {name} is required by the configuration")

    return _ENV_PATTERN.sub(replace, text)


def _format_validation_errors(exc: ValidationError) -> list[ValidationErrorItem]:
    items: list[ValidationErrorItem] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "config"
        items.append(ValidationErrorItem(loc=location, message=error["msg"]))
    return items


def _apply_prometheus_env(raw: dict[str, object], env: dict[str, str]) -> None:
    override = env.get("PROMETHEUS_URL")
    if not override:
        return
    spec = raw.setdefault("spec", {})
    if not isinstance(spec, dict):
        return
    prometheus = spec.get("prometheus")
    if prometheus is None:
        spec["prometheus"] = {"url": override}
    elif isinstance(prometheus, dict):
        prometheus["url"] = override


def load_config(
    path: str | Path,
    *,
    environ: dict[str, str] | None = None,
    apply_env_overrides: bool = True,
) -> LoadedConfig:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ConfigError(f"configuration file not found: {config_path}")
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file: {exc}") from exc

    env = dict(os.environ if environ is None else environ)
    interpolated = interpolate_env(text, env)
    try:
        raw = yaml.safe_load(interpolated)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be a YAML mapping")
    if apply_env_overrides:
        _apply_prometheus_env(raw, env)
    try:
        config = DiagnosticsConfig.model_validate(raw)
    except ValidationError as exc:
        errors = _format_validation_errors(exc)
        summary = "; ".join(f"{item.loc}: {item.message}" for item in errors[:6])
        raise ConfigError(f"invalid configuration: {summary}", errors) from exc
    return LoadedConfig(path=config_path.resolve(), config=config)


def validate_config_file(
    path: str | Path, *, environ: dict[str, str] | None = None
) -> ConfigValidationReport:
    try:
        loaded = load_config(path, environ=environ)
    except ConfigError as exc:
        return ConfigValidationReport(
            valid=False,
            config=str(path),
            errors=exc.errors,
        )
    warnings: list[str] = []
    if loaded.config.spec.prometheus is None:
        warnings.append(
            "no Prometheus endpoint configured; history and historical capacity evidence "
            "will be unavailable"
        )
    if not any(node.nvidia_smi == "local" for node in loaded.config.spec.nodes):
        warnings.append(
            "no local nvidia-smi collection configured; GPU evidence must come from Prometheus"
        )
    if not loaded.config.spec.inference:
        warnings.append("no inference runtimes configured; runtime health checks will be unknown")
    versionless = [
        endpoint.name
        for endpoint in loaded.config.spec.inference
        if endpoint.version_path is None
    ]
    if versionless:
        warnings.append(
            "runtime(s) without version_path: "
            f"{', '.join(versionless)}; runtime version cannot be observed and compatible "
            "benchmark capacity estimation may be refused"
        )
    return ConfigValidationReport(
        valid=True,
        config=str(path),
        config_name=loaded.config.metadata.name,
        warnings=warnings,
    )


def redacted_config_json(loaded: LoadedConfig) -> dict[str, object]:
    """Return a JSON-safe config view with credentials redacted."""

    payload = loaded.config.model_dump(mode="json")
    redacted = redact_value("config", payload)
    assert isinstance(redacted, dict)
    if loaded.config.spec.prometheus is not None:
        redacted["spec"]["prometheus"]["url"] = redact_url(
            str(loaded.config.spec.prometheus.url)
        )
    return redacted