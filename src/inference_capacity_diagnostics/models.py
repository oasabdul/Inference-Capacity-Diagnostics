"""Data contracts shared by collectors, analysis, reporting, and the CLI.

The vocabulary follows the collection conventions:

* check/source health: ``ok | warning | error | unknown``;
* value provenance: ``measured | derived | estimated | unavailable``.

Missing observations are represented with ``value=None`` and
``value_class="unavailable"``. They are never converted to zero.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DiagnosticsModel(BaseModel):
    """Base model with strict extra-key rejection."""

    model_config = ConfigDict(extra="forbid")


class CheckStatus(StrEnum):
    OK = "ok"
    WARNING = "warning"
    ERROR = "error"
    UNKNOWN = "unknown"


class Severity(StrEnum):
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"
    UNKNOWN = "unknown"


class ValueClass(StrEnum):
    MEASURED = "measured"
    DERIVED = "derived"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class SourceType(StrEnum):
    NVIDIA_SMI = "nvidia_smi"
    PROMETHEUS = "prometheus"
    RUNTIME = "runtime"
    GATEWAY = "gateway"
    HOST = "host"
    BENCHMARK = "benchmark"
    CONFIG = "config"
    DERIVED = "derived"
    FIXTURE = "fixture"


class ReportKind(StrEnum):
    CHECK = "check"
    DIAGNOSE = "diagnose"
    CAPACITY = "capacity"
    HISTORY = "history"
    HEALTH = "health"


class RunMode(StrEnum):
    LIVE = "live"
    DEMO = "demo"
    FIXTURE = "fixture"


STATUS_RANK: dict[CheckStatus, int] = {
    CheckStatus.OK: 0,
    CheckStatus.UNKNOWN: 1,
    CheckStatus.WARNING: 2,
    CheckStatus.ERROR: 3,
}

STATUS_EXIT_CODES: dict[CheckStatus, int] = {
    CheckStatus.OK: 0,
    CheckStatus.ERROR: 1,
    CheckStatus.WARNING: 2,
    CheckStatus.UNKNOWN: 4,
}


def worst_status(statuses: list[CheckStatus]) -> CheckStatus:
    """Return the highest-severity status, treating an empty list as unknown."""

    if not statuses:
        return CheckStatus.UNKNOWN
    return max(statuses, key=lambda status: STATUS_RANK[status])


def exit_code_for_status(status: CheckStatus) -> int:
    return STATUS_EXIT_CODES[status]


class SourceRef(DiagnosticsModel):
    """A source label attached to every metric and check."""

    type: SourceType
    name: str
    target: str | None = None
    query: str | None = None

    @property
    def label(self) -> str:
        parts = [self.name]
        if self.target:
            parts.append(self.target)
        if self.query:
            parts.append(f"query={self.query}")
        return " | ".join(parts)


class MetricValue(DiagnosticsModel):
    value: float | int | str | None = None
    value_class: ValueClass = ValueClass.UNAVAILABLE
    source: SourceRef
    unit: str = ""
    observed_at: str
    sample_count: int | None = None
    note: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.value_class != ValueClass.UNAVAILABLE and self.value is not None

    def numeric(self) -> float | None:
        if isinstance(self.value, bool) or self.value is None:
            return None
        if isinstance(self.value, (int, float)):
            return float(self.value)
        return None


def unavailable_metric(
    source: SourceRef,
    observed_at: str,
    *,
    note: str | None = None,
    unit: str = "",
) -> MetricValue:
    return MetricValue(
        value=None,
        value_class=ValueClass.UNAVAILABLE,
        source=source,
        unit=unit,
        observed_at=observed_at,
        note=note,
    )


def measured_metric(
    value: float | int | str,
    source: SourceRef,
    observed_at: str,
    *,
    unit: str = "",
    sample_count: int | None = 1,
    note: str | None = None,
    labels: dict[str, str] | None = None,
) -> MetricValue:
    return MetricValue(
        value=value,
        value_class=ValueClass.MEASURED,
        source=source,
        unit=unit,
        observed_at=observed_at,
        sample_count=sample_count,
        note=note,
        labels=labels or {},
    )


def derived_metric(
    value: float | int,
    source: SourceRef,
    observed_at: str,
    *,
    unit: str = "",
    sample_count: int | None = None,
    note: str | None = None,
    labels: dict[str, str] | None = None,
) -> MetricValue:
    return MetricValue(
        value=value,
        value_class=ValueClass.DERIVED,
        source=source,
        unit=unit,
        observed_at=observed_at,
        sample_count=sample_count,
        note=note,
        labels=labels or {},
    )


class ProbeResult(DiagnosticsModel):
    name: str
    url: str
    status: CheckStatus
    http_status: int | None = None
    latency_ms: float | None = None
    error: str | None = None
    checked_at: str


class SourceStatus(DiagnosticsModel):
    name: str
    type: SourceType
    target: str | None = None
    status: CheckStatus = CheckStatus.UNKNOWN
    message: str
    checked_at: str
    latency_ms: float | None = None


class GpuState(DiagnosticsModel):
    node_id: str
    index: int
    uuid: str | None = None
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    attributes: dict[str, str] = Field(default_factory=dict)

    @property
    def entity(self) -> str:
        return f"{self.node_id}/gpu:{self.index}"

    def metric(self, key: str) -> MetricValue | None:
        return self.metrics.get(key)

    def numeric(self, key: str) -> float | None:
        metric = self.metric(key)
        return metric.numeric() if metric else None


class HostState(DiagnosticsModel):
    name: str
    node_id: str | None = None
    metrics: dict[str, MetricValue] = Field(default_factory=dict)

    def metric(self, key: str) -> MetricValue | None:
        return self.metrics.get(key)

    def numeric(self, key: str) -> float | None:
        metric = self.metric(key)
        return metric.numeric() if metric else None


class RuntimeState(DiagnosticsModel):
    name: str
    engine: str
    base_url: str
    probes: dict[str, ProbeResult] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    attributes: dict[str, str] = Field(default_factory=dict)

    def metric(self, key: str) -> MetricValue | None:
        return self.metrics.get(key)

    def numeric(self, key: str) -> float | None:
        metric = self.metric(key)
        return metric.numeric() if metric else None


class GatewayState(DiagnosticsModel):
    name: str
    base_url: str
    probes: dict[str, ProbeResult] = Field(default_factory=dict)
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    attributes: dict[str, str] = Field(default_factory=dict)

    def metric(self, key: str) -> MetricValue | None:
        return self.metrics.get(key)

    def numeric(self, key: str) -> float | None:
        metric = self.metric(key)
        return metric.numeric() if metric else None


class PromSample(DiagnosticsModel):
    labels: dict[str, str] = Field(default_factory=dict)
    value: float
    timestamp: float | None = None


class PromQuery(DiagnosticsModel):
    key: str
    promql: str
    unit: str = ""
    value_class: ValueClass = ValueClass.MEASURED
    aggregation: Literal["sum", "avg", "max", "min", "first", "last"] = "avg"
    samples: list[PromSample] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float | None = None

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def available(self) -> bool:
        return bool(self.samples) and self.error is None

    def aggregated(self) -> float | None:
        values = [sample.value for sample in self.samples]
        if not values:
            return None
        if self.aggregation == "sum":
            return float(sum(values))
        if self.aggregation == "avg":
            return float(sum(values) / len(values))
        if self.aggregation == "max":
            return float(max(values))
        if self.aggregation == "min":
            return float(min(values))
        if self.aggregation == "first":
            return float(values[0])
        return float(values[-1])


class PrometheusState(DiagnosticsModel):
    url: str
    timeout_seconds: float
    reachable: bool = False
    error: str | None = None
    queries: dict[str, PromQuery] = Field(default_factory=dict)

    def query(self, key: str) -> PromQuery | None:
        return self.queries.get(key)

    def value(self, key: str) -> float | None:
        query = self.query(key)
        if query is None:
            return None
        return query.aggregated()

    def sample_count(self, key: str) -> int | None:
        query = self.query(key)
        if query is None:
            return None
        return query.sample_count

    def has(self, key: str) -> bool:
        query = self.query(key)
        return bool(query and query.available)


class Snapshot(DiagnosticsModel):
    generated_at: str
    mode: RunMode = RunMode.LIVE
    config_name: str
    gpus: list[GpuState] = Field(default_factory=list)
    hosts: list[HostState] = Field(default_factory=list)
    runtimes: list[RuntimeState] = Field(default_factory=list)
    gateways: list[GatewayState] = Field(default_factory=list)
    prometheus: PrometheusState | None = None
    sources: list[SourceStatus] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    def source(self, name: str) -> SourceStatus | None:
        for source in self.sources:
            if source.name == name:
                return source
        return None


class CheckResult(DiagnosticsModel):
    id: str
    category: str
    status: CheckStatus
    message: str
    remediation: str
    source: str
    source_type: SourceType
    measured: bool
    value_class: ValueClass
    value: float | int | str | bool | None = None
    threshold: str | None = None
    evidence: list[str] = Field(default_factory=list)


class Diagnostic(DiagnosticsModel):
    id: str
    rule_id: str
    severity: Severity
    title: str
    message: str
    evidence: list[str] = Field(default_factory=list)
    remediation: str
    sources: list[str] = Field(default_factory=list)
    measured: bool
    value_class: ValueClass


class MetricRecord(DiagnosticsModel):
    key: str
    entity: str
    unit: str = ""
    value: float | int | str | None = None
    value_class: ValueClass = ValueClass.UNAVAILABLE
    source: str
    source_type: SourceType
    query: str | None = None
    sample_count: int | None = None
    observed_at: str
    note: str | None = None


class ReportSummary(DiagnosticsModel):
    checks_total: int = 0
    checks_ok: int = 0
    checks_warning: int = 0
    checks_error: int = 0
    checks_unknown: int = 0
    diagnostics_total: int = 0
    diagnostics_critical: int = 0
    diagnostics_warning: int = 0
    sources_total: int = 0
    sources_ok: int = 0
    sources_warning: int = 0
    sources_error: int = 0
    sources_unknown: int = 0
    critical_sources_missing: list[str] = Field(default_factory=list)
    rules_evaluated: int = 0
    rules_triggered: int = 0
    rules_not_evaluable: int = 0


class BenchmarkModelRef(DiagnosticsModel):
    id: str = Field(min_length=1)
    revision: str = Field(min_length=1)


class BenchmarkRuntimeRef(DiagnosticsModel):
    engine: str = Field(min_length=1)
    version: str = Field(min_length=1)


class BenchmarkHardware(DiagnosticsModel):
    gpu_model: str = Field(min_length=1)
    gpu_count: int = Field(ge=1)
    node_count: int | None = Field(default=None, ge=1)


class BenchmarkWorkload(DiagnosticsModel):
    input_tokens: int = Field(ge=1)
    output_tokens: int = Field(ge=1)
    context_tokens: int = Field(ge=1)
    concurrency: int = Field(ge=1)
    request_shape: str | None = None


class BenchmarkMeasurements(DiagnosticsModel):
    output_tokens_per_second: float = Field(gt=0)
    requests_per_second: float = Field(gt=0)
    p95_latency_seconds: float = Field(gt=0)
    ttft_p95_seconds: float | None = Field(default=None, gt=0)
    itl_p95_seconds: float | None = Field(default=None, gt=0)
    gpu_memory_used_gib: float | None = Field(default=None, ge=0)
    saturated: bool
    duration_seconds: float = Field(gt=0)
    repetitions: int = Field(ge=1)


class BenchmarkValidation(DiagnosticsModel):
    status: Literal["validated", "unvalidated"]
    method: str = Field(min_length=1)
    validated_at: str | None = None
    notes: str | None = None


class BenchmarkConfidence(DiagnosticsModel):
    level: Literal["low", "medium", "high"]
    method: str = Field(min_length=1)
    uncertainty: str = Field(min_length=1)


class BenchmarkSpec(DiagnosticsModel):
    benchmark_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    measured_at: str
    model: BenchmarkModelRef
    runtime: BenchmarkRuntimeRef
    hardware: BenchmarkHardware
    workload: BenchmarkWorkload
    measurements: BenchmarkMeasurements
    validation: BenchmarkValidation
    confidence: BenchmarkConfidence


class BenchmarkDocument(DiagnosticsModel):
    apiVersion: Literal["pai/v1"]
    kind: Literal["CapacityBenchmark"]
    metadata: dict[str, str]
    spec: BenchmarkSpec


class CompatibilityCheck(DiagnosticsModel):
    id: str
    status: Literal["ok", "warning", "refused"]
    message: str
    evidence: str | None = None


class ConfidenceStatement(DiagnosticsModel):
    level: Literal["low", "medium", "high"]
    method: str
    uncertainty: str


class CapacityValue(DiagnosticsModel):
    key: str
    label: str
    value: float | int | str | None = None
    unit: str = ""
    value_class: ValueClass = ValueClass.UNAVAILABLE
    source: str
    source_type: SourceType
    query: str | None = None
    sample_count: int | None = None
    window: str | None = None
    note: str | None = None


class TrendValue(DiagnosticsModel):
    key: str
    label: str
    sample_count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    first: float | None = None
    last: float | None = None
    direction: Literal["rising", "falling", "flat", "insufficient_data"] = "insufficient_data"
    value_class: ValueClass = ValueClass.UNAVAILABLE
    source: str = ""
    source_type: SourceType = SourceType.PROMETHEUS
    query: str | None = None
    window: str | None = None
    note: str | None = None


class CapacityEstimate(DiagnosticsModel):
    status: Literal["available", "refused", "unavailable"]
    reason: str
    method: str | None = None
    benchmark_id: str | None = None
    benchmark_source: str | None = None
    benchmark_measurements: list[CapacityValue] = Field(default_factory=list)
    compatibility: list[CompatibilityCheck] = Field(default_factory=list)
    conditions: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    additional_output_tokens_per_second: CapacityValue | None = None
    additional_requests_per_second: CapacityValue | None = None
    additional_concurrent_requests: CapacityValue | None = None
    confidence: ConfidenceStatement | None = None
    limitations: list[str] = Field(default_factory=list)
    statement: str


class CapacityReport(DiagnosticsModel):
    generated_at: str
    window: str
    current: list[CapacityValue] = Field(default_factory=list)
    gpu: list[CapacityValue] = Field(default_factory=list)
    historical_throughput: list[CapacityValue] = Field(default_factory=list)
    latency_trend: TrendValue | None = None
    failure_trend: TrendValue | None = None
    observed_rates: list[CapacityValue] = Field(default_factory=list)
    estimation: CapacityEstimate
    limitations: list[str] = Field(default_factory=list)


class HistoryWindow(DiagnosticsModel):
    start: str
    end: str
    sample_count: int = 0
    mean: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    last: float | None = None
    data_sufficient: bool = False


class HistorySeries(DiagnosticsModel):
    key: str
    label: str
    unit: str = ""
    query: str
    step_seconds: int
    current: HistoryWindow
    previous: HistoryWindow | None = None
    change_ratio: float | None = None
    direction: Literal["rising", "falling", "flat", "insufficient_data"] = "insufficient_data"
    status: CheckStatus = CheckStatus.UNKNOWN
    value_class: ValueClass = ValueClass.UNAVAILABLE
    source: str = "prometheus"
    source_type: SourceType = SourceType.PROMETHEUS
    note: str | None = None


class HistoryReport(DiagnosticsModel):
    generated_at: str
    window: str
    step_seconds: int
    previous_window: str
    source_name: str
    source_url: str | None
    overall_status: CheckStatus
    insufficient_data: bool
    series: list[HistorySeries] = Field(default_factory=list)
    method: str
    notes: list[str] = Field(default_factory=list)


class DiagnosticsReport(DiagnosticsModel):
    schema_version: str = "1.0"
    tool_name: str = "inference-capacity-diagnostics"
    tool_version: str
    kind: ReportKind
    generated_at: str
    config_name: str
    config_source: str
    mode: RunMode
    data_provenance: str
    overall_status: CheckStatus
    exit_code: int
    summary: ReportSummary = Field(default_factory=ReportSummary)
    sources: list[SourceStatus] = Field(default_factory=list)
    checks: list[CheckResult] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    metrics: list[MetricRecord] = Field(default_factory=list)
    capacity: CapacityReport | None = None
    history: HistoryReport | None = None
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ValidationErrorItem(DiagnosticsModel):
    loc: str
    message: str


class ConfigValidationReport(DiagnosticsModel):
    valid: bool
    config: str
    config_name: str | None = None
    errors: list[ValidationErrorItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


JsonObject = dict[str, Any]