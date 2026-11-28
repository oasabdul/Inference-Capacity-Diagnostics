"""Collector orchestration."""

from __future__ import annotations

from ..config import LoadedConfig
from ..models import (
    GpuState,
    RunMode,
    Snapshot,
    SourceStatus,
)
from ..utils import utc_now_rfc3339
from .gateway import GatewayCollector
from .host import HostCollector
from .nvidia_smi import NvidiaSmiCollector
from .prometheus import PrometheusCollector
from .runtime import RuntimeCollector


class CollectorRunner:
    """Run every configured collector and merge evidence without filling gaps."""

    def __init__(
        self,
        *,
        nvidia_collector: NvidiaSmiCollector | None = None,
        prometheus_collector: PrometheusCollector | None = None,
        runtime_collector: RuntimeCollector | None = None,
        gateway_collector: GatewayCollector | None = None,
        host_collector: HostCollector | None = None,
    ):
        self.nvidia = nvidia_collector or NvidiaSmiCollector()
        self.prometheus = prometheus_collector or PrometheusCollector()
        self.runtime = runtime_collector or RuntimeCollector()
        self.gateway = gateway_collector or GatewayCollector()
        self.host = host_collector or HostCollector(enabled=True)

    def collect(
        self,
        loaded: LoadedConfig,
        *,
        mode: RunMode = RunMode.LIVE,
        collect_local_host: bool = True,
    ) -> Snapshot:
        observed_at = utc_now_rfc3339()
        config = loaded.config
        sources: list[SourceStatus] = []
        warnings: list[str] = []

        local_nodes = [
            node.node_id for node in config.spec.nodes if node.nvidia_smi == "local"
        ]
        local_gpus, nvidia_sources, nvidia_warnings = self.nvidia.collect(
            local_nodes, observed_at
        )
        sources.extend(nvidia_sources)
        warnings.extend(nvidia_warnings)

        prometheus_state, prom_sources, prom_gpus, prom_hosts = self.prometheus.collect(
            config.spec, observed_at
        )
        sources.extend(prom_sources)

        hosts = list(prom_hosts)
        if collect_local_host and self.host.enabled:
            host_collection = self.host.collect(observed_at)
            hosts.extend(host_collection.hosts)
            sources.extend(host_collection.sources)
            warnings.extend(host_collection.warnings)

        runtime_collection = self.runtime.collect(config.spec.inference, observed_at)
        sources.extend(runtime_collection.sources)
        warnings.extend(runtime_collection.warnings)

        gateway_collection = self.gateway.collect(config.spec.gateway, observed_at)
        sources.extend(gateway_collection.sources)
        warnings.extend(gateway_collection.warnings)

        gpus = _merge_gpus(local_gpus, prom_gpus)
        limitations = [
            "Unavailable values are missing observations, not zero.",
            "GPU evidence can come from nvidia-smi and/or Prometheus DCGM; sources are labelled per value.",
            "Runtime direct p95/TTFT/ITL values are process-lifetime quantiles unless a Prometheus rate query is available.",
            "Capacity is estimated only when a supplied benchmark file passes validation and compatibility checks.",
        ]
        if mode == RunMode.DEMO:
            limitations.insert(
                0,
                "Demo mode uses synthetic fixtures served by a local mock HTTP server; "
                "no value is a live measurement.",
            )
        return Snapshot(
            generated_at=observed_at,
            mode=mode,
            config_name=config.metadata.name,
            gpus=gpus,
            hosts=hosts,
            runtimes=runtime_collection.runtimes,
            gateways=gateway_collection.gateways,
            prometheus=prometheus_state,
            sources=sources,
            warnings=warnings,
            limitations=limitations,
        )


def _merge_gpus(local: list[GpuState], prometheus: list[GpuState]) -> list[GpuState]:
    merged: dict[str, GpuState] = {}
    for gpu in prometheus:
        key = _gpu_key(gpu)
        merged[key] = gpu.model_copy(deep=True)
    for gpu in local:
        key = _gpu_key(gpu)
        existing = merged.get(key)
        if existing is None:
            merged[key] = gpu.model_copy(deep=True)
            continue
        combined = existing.model_copy(deep=True)
        for metric_key, metric in gpu.metrics.items():
            current = combined.metrics.get(metric_key)
            if current is None or not current.available or metric.available:
                combined.metrics[metric_key] = metric
        combined.attributes.update(gpu.attributes)
        if gpu.uuid:
            combined.uuid = gpu.uuid
        merged[key] = combined
    return sorted(merged.values(), key=lambda item: (item.node_id, item.index))


def _gpu_key(gpu: GpuState) -> str:
    if gpu.uuid:
        return f"uuid:{gpu.uuid}"
    return f"node:{gpu.node_id}:{gpu.index}"