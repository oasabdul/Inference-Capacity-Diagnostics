# Test fixtures

Small malformed / partial payloads used by parser and CLI tests. All values are
synthetic and none represents a live measurement.

- `prometheus-malformed.json` — invalid JSON.
- `prometheus-api-error.json` — Prometheus `status:error` envelope.
- `prometheus-empty.json` — valid empty vector.
- `prometheus-partial.json` — one valid vector series and one non-finite sample.
