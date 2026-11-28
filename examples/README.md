# Examples

- [config.example.yaml](config.example.yaml) — a complete strict `DiagnosticsConfig` using
  environment interpolation and placeholder endpoints. Validate it without contacting services:

  ```bash
  uv run inference-diagnostics validate --config examples/config.example.yaml
  ```

- [fixtures/](fixtures/) — synthetic sample data for tests and documents:
  - a validated synthetic benchmark;
  - Prometheus instant/range samples for DCGM, Node Exporter, vLLM, and gateway families;
  - vLLM/gateway HTTP metric payloads and model listing;
  - nvidia-smi CSV, `-q`, and topology outputs.

**All fixtures are synthetic. They are not live measurements and must not be presented as evidence
about a real deployment.**

The offline demo is the easiest end-to-end example:

```bash
uv run inference-diagnostics demo --output /tmp/diagnostics-demo
```

It serves packaged fixtures from a loopback mock server and writes terminal, JSON, and HTML reports
including a benchmark-based capacity estimate.