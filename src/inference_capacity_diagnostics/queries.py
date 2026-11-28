"""Documented PromQL query definitions.

Only metric families that the engine/exporter is documented to expose are
queried. An empty result is retained as unavailable; it is never replaced with
zero. The DCGM job selector is derived from configured nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Spec
from .models import ValueClass


@dataclass(frozen=True)
class QueryDefinition:
    key: str
    promql: str
    unit: str = ""
    value_class: ValueClass = ValueClass.MEASURED
    aggregation: str = "avg"


@dataclass(frozen=True)
class HistoryDefinition:
    key: str
    label: str
    promql: str
    unit: str = ""
    value_class: ValueClass = ValueClass.DERIVED
    aggregation: str = "avg"


GPU_QUERY_KEYS = {
    "utilization": "gpu.utilization_percent",
    "memory_used": "gpu.memory_used_mib",
    "memory_free": "gpu.memory_free_mib",
    "temperature": "gpu.temperature_c",
    "power": "gpu.power_w",
    "xid": "gpu.xid_errors",
    "sm_clock": "gpu.sm_clock_mhz",
    "ecc_uncorrected": "gpu.ecc_uncorrected_total",
    "retired_pages": "gpu.retired_pages_pending",
}


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def dcgm_job_selector(spec: Spec) -> str:
    jobs = sorted({node.dcgm_job for node in spec.nodes if node.dcgm_job})
    if not jobs:
        return ""
    if len(jobs) == 1:
        return f'{{job="{_escape_label(jobs[0])}"}}'
    values = "|".join(_escape_label(job) for job in jobs)
    return f'{{job=~"{values}"}}'


def query_definitions(spec: Spec) -> list[QueryDefinition]:
    """Return the instant-query set for one configuration."""

    definitions: list[QueryDefinition] = []
    if spec.prometheus is not None:
        selector = dcgm_job_selector(spec)
        definitions.extend(
            [
                QueryDefinition(
                    GPU_QUERY_KEYS["utilization"],
                    f"DCGM_FI_DEV_GPU_UTIL{selector}",
                    "%",
                    ValueClass.MEASURED,
                    "avg",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["memory_used"],
                    f"DCGM_FI_DEV_FB_USED{selector}",
                    "MiB",
                    ValueClass.MEASURED,
                    "sum",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["memory_free"],
                    f"DCGM_FI_DEV_FB_FREE{selector}",
                    "MiB",
                    ValueClass.MEASURED,
                    "sum",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["temperature"],
                    f"DCGM_FI_DEV_GPU_TEMP{selector}",
                    "°C",
                    ValueClass.MEASURED,
                    "max",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["power"],
                    f"DCGM_FI_DEV_POWER_USAGE{selector}",
                    "W",
                    ValueClass.MEASURED,
                    "sum",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["xid"],
                    f"DCGM_FI_DEV_XID_ERRORS{selector}",
                    "errors",
                    ValueClass.MEASURED,
                    "sum",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["sm_clock"],
                    f"DCGM_FI_DEV_SM_CLOCK{selector}",
                    "MHz",
                    ValueClass.MEASURED,
                    "max",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["ecc_uncorrected"],
                    f"DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{selector}",
                    "errors",
                    ValueClass.MEASURED,
                    "sum",
                ),
                QueryDefinition(
                    GPU_QUERY_KEYS["retired_pages"],
                    f"DCGM_FI_DEV_RETIRED_PENDING{selector}",
                    "pages",
                    ValueClass.MEASURED,
                    "sum",
                ),
                QueryDefinition(
                    "host.cpu_utilization_percent",
                    '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))',
                    "%",
                    ValueClass.DERIVED,
                    "avg",
                ),
                QueryDefinition(
                    "host.memory_free_ratio",
                    "node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes",
                    "ratio",
                    ValueClass.DERIVED,
                    "min",
                ),
                QueryDefinition(
                    "host.disk_free_ratio_min",
                    'min(node_filesystem_avail_bytes{fstype!~"tmpfs|overlay"} / '
                    'node_filesystem_size_bytes{fstype!~"tmpfs|overlay"})',
                    "ratio",
                    ValueClass.DERIVED,
                    "min",
                ),
                QueryDefinition(
                    "host.network_errors_per_second",
                    "sum(rate(node_network_receive_errs_total[5m])) + "
                    "sum(rate(node_network_transmit_errs_total[5m]))",
                    "errors/s",
                    ValueClass.DERIVED,
                    "sum",
                ),
                QueryDefinition(
                    "host.network_receive_bytes_per_second",
                    "sum(rate(node_network_receive_bytes_total[5m]))",
                    "bytes/s",
                    ValueClass.DERIVED,
                    "sum",
                ),
                QueryDefinition(
                    "host.network_transmit_bytes_per_second",
                    "sum(rate(node_network_transmit_bytes_total[5m]))",
                    "bytes/s",
                    ValueClass.DERIVED,
                    "sum",
                ),
            ]
        )

        for engine in sorted({inference.engine for inference in spec.inference}):
            definitions.extend(_runtime_queries_for_engine(engine))

        if spec.gateway:
            definitions.extend(
                [
                    QueryDefinition(
                        "gateway.requests_per_second",
                        "sum(rate(pai_gateway_requests_total[5m]))",
                        "requests/s",
                        ValueClass.DERIVED,
                        "sum",
                    ),
                    QueryDefinition(
                        "gateway.failure_rate",
                        "sum(rate(pai_gateway_requests_total"
                        '{status=~"error|failure|failed"}[5m])) / '
                        "clamp_min(sum(rate(pai_gateway_requests_total[5m])), 0.000001)",
                        "ratio",
                        ValueClass.DERIVED,
                        "max",
                    ),
                    QueryDefinition(
                        "gateway.p95_latency_seconds",
                        "histogram_quantile(0.95, sum by (le) "
                        "(rate(pai_gateway_request_duration_seconds_bucket[5m])))",
                        "s",
                        ValueClass.DERIVED,
                        "max",
                    ),
                    QueryDefinition(
                        "gateway.in_flight_requests",
                        "sum(pai_gateway_active_requests) or "
                        "sum(pai_gateway_in_flight_requests)",
                        "requests",
                        ValueClass.MEASURED,
                        "sum",
                    ),
                    QueryDefinition(
                        "gateway.upstreams_up",
                        "sum(pai_gateway_upstream_up)",
                        "upstreams",
                        ValueClass.MEASURED,
                        "sum",
                    ),
                    QueryDefinition(
                        "gateway.upstreams_total",
                        "count(pai_gateway_upstream_up)",
                        "upstreams",
                        ValueClass.MEASURED,
                        "first",
                    ),
                ]
            )
    return definitions


def _runtime_queries_for_engine(engine: str) -> list[QueryDefinition]:
    prefix = f"runtime.{engine}"
    if engine == "vllm":
        return [
            QueryDefinition(
                f"{prefix}.output_tokens_per_second",
                "sum(rate(vllm:generation_tokens_total[5m]))",
                "tokens/s",
                ValueClass.DERIVED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.prompt_tokens_per_second",
                "sum(rate(vllm:prompt_tokens_total[5m]))",
                "tokens/s",
                ValueClass.DERIVED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.requests_per_second",
                "sum(rate(vllm:request_success_total[5m]))",
                "requests/s",
                ValueClass.DERIVED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.requests_waiting",
                "sum(vllm:num_requests_waiting)",
                "requests",
                ValueClass.MEASURED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.requests_running",
                "sum(vllm:num_requests_running)",
                "requests",
                ValueClass.MEASURED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.p95_latency_seconds",
                "histogram_quantile(0.95, sum by (le) "
                "(rate(vllm:e2e_request_latency_seconds_bucket[5m])))",
                "s",
                ValueClass.DERIVED,
                "max",
            ),
            QueryDefinition(
                f"{prefix}.ttft_p95_seconds",
                "histogram_quantile(0.95, sum by (le) "
                "(rate(vllm:time_to_first_token_seconds_bucket[5m])))",
                "s",
                ValueClass.DERIVED,
                "max",
            ),
            QueryDefinition(
                f"{prefix}.itl_p95_seconds",
                "histogram_quantile(0.95, sum by (le) "
                "(rate(vllm:inter_token_latency_seconds_bucket[5m])))",
                "s",
                ValueClass.DERIVED,
                "max",
            ),
            QueryDefinition(
                f"{prefix}.failure_rate",
                "sum(rate(vllm:request_failure_total[5m])) / "
                "clamp_min(sum(rate(vllm:request_success_total[5m])) + "
                "sum(rate(vllm:request_failure_total[5m])), 0.000001)",
                "ratio",
                ValueClass.DERIVED,
                "max",
            ),
        ]
    if engine == "sglang":
        return [
            QueryDefinition(
                f"{prefix}.output_tokens_per_second",
                "sum(sglang:gen_throughput)",
                "tokens/s",
                ValueClass.MEASURED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.requests_waiting",
                "sum(sglang:num_queue_reqs)",
                "requests",
                ValueClass.MEASURED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.requests_running",
                "sum(sglang:num_running_reqs)",
                "requests",
                ValueClass.MEASURED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.p95_latency_seconds",
                "histogram_quantile(0.95, sum by (le) "
                "(rate(sglang:e2e_request_latency_seconds_bucket[5m])))",
                "s",
                ValueClass.DERIVED,
                "max",
            ),
            QueryDefinition(
                f"{prefix}.ttft_p95_seconds",
                "histogram_quantile(0.95, sum by (le) "
                "(rate(sglang:time_to_first_token_seconds_bucket[5m])))",
                "s",
                ValueClass.DERIVED,
                "max",
            ),
            QueryDefinition(
                f"{prefix}.itl_p95_seconds",
                "histogram_quantile(0.95, sum by (le) "
                "(rate(sglang:inter_token_latency_seconds_bucket[5m])))",
                "s",
                ValueClass.DERIVED,
                "max",
            ),
        ]
    if engine == "triton":
        return [
            QueryDefinition(
                f"{prefix}.requests_per_second",
                "sum(rate(nv_inference_request_success[5m])) + "
                "sum(rate(nv_inference_request_failure[5m]))",
                "requests/s",
                ValueClass.DERIVED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.requests_waiting",
                "sum(nv_inference_pending_request_count)",
                "requests",
                ValueClass.MEASURED,
                "sum",
            ),
            QueryDefinition(
                f"{prefix}.p95_latency_seconds",
                'max(nv_inference_request_duration_us{quantile="0.95"}) / 1e6',
                "s",
                ValueClass.DERIVED,
                "max",
            ),
            QueryDefinition(
                f"{prefix}.failure_rate",
                "sum(rate(nv_inference_request_failure[5m])) / "
                "clamp_min(sum(rate(nv_inference_request_success[5m])) + "
                "sum(rate(nv_inference_request_failure[5m])), 0.000001)",
                "ratio",
                ValueClass.DERIVED,
                "max",
            ),
        ]
    return []


def history_definitions(spec: Spec) -> list[HistoryDefinition]:
    """Queries used by ``history`` and by capacity trend evidence."""

    definitions: list[HistoryDefinition] = []
    if spec.prometheus is None:
        return definitions
    selector = dcgm_job_selector(spec)
    definitions.extend(
        [
            HistoryDefinition(
                "gpu.utilization_percent",
                "Mean GPU utilization",
                f"avg(DCGM_FI_DEV_GPU_UTIL{selector})",
                "%",
                ValueClass.DERIVED,
                "avg",
            ),
            HistoryDefinition(
                "gpu.memory_used_mib",
                "Total GPU framebuffer used",
                f"sum(DCGM_FI_DEV_FB_USED{selector})",
                "MiB",
                ValueClass.DERIVED,
                "sum",
            ),
            HistoryDefinition(
                "host.cpu_utilization_percent",
                "Host CPU utilization",
                '100 * (1 - avg(rate(node_cpu_seconds_total{mode="idle"}[5m])))',
                "%",
                ValueClass.DERIVED,
                "avg",
            ),
            HistoryDefinition(
                "host.memory_free_ratio",
                "Host memory available ratio",
                "node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes",
                "ratio",
                ValueClass.DERIVED,
                "min",
            ),
        ]
    )
    for engine in sorted({inference.engine for inference in spec.inference}):
        if engine == "vllm":
            definitions.extend(
                [
                    HistoryDefinition(
                        "runtime.vllm.output_tokens_per_second",
                        "vLLM output token throughput",
                        "sum(rate(vllm:generation_tokens_total[5m]))",
                        "tokens/s",
                        ValueClass.DERIVED,
                        "sum",
                    ),
                    HistoryDefinition(
                        "runtime.vllm.p95_latency_seconds",
                        "vLLM request p95 latency",
                        "histogram_quantile(0.95, sum by (le) "
                        "(rate(vllm:e2e_request_latency_seconds_bucket[5m])))",
                        "s",
                        ValueClass.DERIVED,
                        "max",
                    ),
                    HistoryDefinition(
                        "runtime.vllm.requests_waiting",
                        "vLLM waiting requests",
                        "sum(vllm:num_requests_waiting)",
                        "requests",
                        ValueClass.MEASURED,
                        "sum",
                    ),
                    HistoryDefinition(
                        "runtime.vllm.failure_rate",
                        "vLLM failure rate",
                        "sum(rate(vllm:request_failure_total[5m])) / "
                        "clamp_min(sum(rate(vllm:request_success_total[5m])) + "
                        "sum(rate(vllm:request_failure_total[5m])), 0.000001)",
                        "ratio",
                        ValueClass.DERIVED,
                        "max",
                    ),
                ]
            )
        elif engine == "sglang":
            definitions.extend(
                [
                    HistoryDefinition(
                        "runtime.sglang.output_tokens_per_second",
                        "SGLang output token throughput",
                        "sum(sglang:gen_throughput)",
                        "tokens/s",
                        ValueClass.MEASURED,
                        "sum",
                    ),
                    HistoryDefinition(
                        "runtime.sglang.requests_waiting",
                        "SGLang queued requests",
                        "sum(sglang:num_queue_reqs)",
                        "requests",
                        ValueClass.MEASURED,
                        "sum",
                    ),
                ]
            )
        elif engine == "triton":
            definitions.extend(
                [
                    HistoryDefinition(
                        "runtime.triton.requests_per_second",
                        "Triton request throughput",
                        "sum(rate(nv_inference_request_success[5m])) + "
                        "sum(rate(nv_inference_request_failure[5m]))",
                        "requests/s",
                        ValueClass.DERIVED,
                        "sum",
                    ),
                    HistoryDefinition(
                        "runtime.triton.requests_waiting",
                        "Triton pending requests",
                        "sum(nv_inference_pending_request_count)",
                        "requests",
                        ValueClass.MEASURED,
                        "sum",
                    ),
                ]
            )
    if spec.gateway:
        definitions.extend(
            [
                HistoryDefinition(
                    "gateway.requests_per_second",
                    "Gateway request throughput",
                    "sum(rate(pai_gateway_requests_total[5m]))",
                    "requests/s",
                    ValueClass.DERIVED,
                    "sum",
                ),
                HistoryDefinition(
                    "gateway.failure_rate",
                    "Gateway failure rate",
                    "sum(rate(pai_gateway_requests_total"
                    '{status=~"error|failure|failed"}[5m])) / '
                    "clamp_min(sum(rate(pai_gateway_requests_total[5m])), 0.000001)",
                    "ratio",
                    ValueClass.DERIVED,
                    "max",
                ),
                HistoryDefinition(
                    "gateway.p95_latency_seconds",
                    "Gateway p95 latency",
                    "histogram_quantile(0.95, sum by (le) "
                    "(rate(pai_gateway_request_duration_seconds_bucket[5m])))",
                    "s",
                    ValueClass.DERIVED,
                    "max",
                ),
            ]
        )
    return definitions