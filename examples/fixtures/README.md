# Example fixtures

**Synthetic sample data for demonstrations and tests. Not live measurements.**

- `benchmark.example.json` — a clearly labelled synthetic validated benchmark used by
  capacity examples. It is not evidence about any real deployment.
- `prometheus-series.json` — instant-vector sample values for DCGM, Node Exporter, vLLM,
  and `pai_gateway_*` metric families.
- `prometheus-ranges.json` — deterministic synthetic range patterns for demo/query_range
  tests.
- `vllm.metrics.txt`, `gateway.metrics.txt`, `runtime-models.json` — synthetic HTTP
  fixture payloads.
- `nvidia-smi-query.csv`, `nvidia-smi-q.txt`, `nvidia-smi-topo.txt` — realistic
  `nvidia-smi` output shapes captured for parser tests. Values are synthetic.

No fixture in this directory should be represented as a live measurement.
