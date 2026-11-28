# Security

## Threat model

`inference-capacity-diagnostics` is a read-only operator CLI. It runs on a trusted diagnostics host
inside the private infrastructure network, reads operational endpoints, and writes report files
chosen by the operator. It is not a network service, does not have an admin API, and does not accept
untrusted tenant traffic.

In scope:

- accidental credential disclosure in reports, logs, or errors;
- unsafe assumptions from partial data leading to false healthy/capacity claims;
- connecting to unintended endpoints through configuration mistakes;
- malicious or malformed metrics/HTTP payloads causing unsafe parsing behavior;
- report files exposing internal topology/latency information.

Out of scope:

- protection against a compromised host, root user, or malicious local operator;
- authentication/authorization between the CLI and Prometheus/runtimes (no credentials management
  beyond URL/header configuration);
- mTLS client certificate configuration (not implemented in `0.1.0`);
- side-channel attacks;
- physical or tenant isolation guarantees.

## Secrets and redaction

- No plaintext secrets are stored in source, tests, examples, or packaged fixtures.
- Configuration examples use placeholder hostnames and `.env.example` safe placeholders.
- Environment interpolation supports `${VAR}` for secrets from the environment. Do not commit a YAML
  file containing real values.
- URLs are sanitized before being placed in sources and reports:
  - userinfo (`user:password@host`) is replaced with `REDACTED@host`;
  - credential-like query parameters (`token`, `api_key`, `secret`, `signature`, etc.) are masked;
  - fragments are dropped.
- Free-form errors pass through URL/bearer-token redaction before display.
- Prompt, completion, request body, and authorization-header content is never collected.
- The CLI does not print configuration contents; `validate` prints only paths/errors/warnings.

Limits:

- Redaction is pattern-based. A credential embedded in an unusual label, path segment, or custom
  error not matching the patterns may not be masked. Treat reports as sensitive internal data.
- `config_source` exposes a filesystem path. Source targets expose internal hostnames after
  credential removal.
- HTTP error bodies are truncated and redacted, but may still contain infrastructure details.

## Filesystem

- Report/HTML/demo outputs are written only to operator-supplied paths.
- The demo writes into `./diagnostics-demo/` by default, which is `.gitignore`d.
- HTML creation makes parent directories as needed. Run the CLI with the filesystem permissions you
  intend; it does not change permissions of existing directories.
- No temporary credential files are created. The demo writes synthetic config/benchmark/fixtures.
- The mock server binds to `127.0.0.1` on an ephemeral port only and serves synthetic data.

## Network behavior

- Outbound HTTP/HTTPS only; no inbound listener in normal commands.
- No redirects followed (`follow_redirects=False`).
- TLS certificate verification is left to httpx defaults (enabled). Certificate pinning and custom
  CA configuration are not exposed in `0.1.0`.
- Environment proxies are ignored (`trust_env=False`) to prevent unexpected routing of internal
  requests through an external proxy.
- Configurable per-endpoint timeouts; bounded retry: none. The tool does not retry automatically.
- Prometheus access is read-only (`GET /api/v1/query`, `GET /api/v1/query_range`).
- Runtime/gateway access is limited to configured health/readiness/models/metrics/version paths.

## Credentials in URLs

The schema accepts `http(s)` URLs with userinfo to support environments that place basic-auth
credentials in endpoints, but this is discouraged. Prefer a local reverse proxy, a secrets manager,
or read-only service credentials that do not appear in YAML. Reports redact userinfo, but the config
file itself still contains the secret.

## Output handling

- Do not publish reports to public artifact stores. They can contain hostnames, GPU UUIDs, model IDs,
  latency, failure rates, and Prometheus queries.
- Demo reports are synthetic and labelled, but should still be identified as demo when shared.
- HTML reports are self-contained and do not load external resources; embedded content is escaped
  with Jinja2 autoescape.
- JSON mode writes only JSON to stdout; diagnostics messages go to stderr.

## Dependencies and supply chain

- Runtime dependencies: `typer`, `pydantic`, `PyYAML`, `httpx`, `jinja2`, `rich`.
- Optional dev: `pytest`, `pytest-asyncio`, `respx`, `ruff`, `mypy`.
- Optional host: `psutil`.
- `uv.lock` records resolved versions for reproducible development.
- CI installs from the project and runs lint/tests/build. Dependency scanning/vulnerability gating is
  not enabled in `0.1.0`; add a scanner before publishing binaries publicly.
- The demo never downloads images/models.

## Known security limitations

- No authentication for the CLI itself; protect it with host access controls.
- TLS custom CA/mTLS not implemented.
- No rate limiting against monitored services beyond sequential queries and client timeouts.
- No sandboxing of report HTML beyond content escaping; it is static, no scripts/network assets.
- Redaction is best-effort and not a data-loss-prevention control.
- Software/tool isolation is not described as equivalent to physical isolation.

## Reporting a vulnerability

Do not open a public issue. Use a private GitHub security advisory for
`oasabdul/Inference-Capacity-Diagnostics` or contact the repository owner through the private
infrastructure channel. Include the version, affected command, configuration shape (secrets
redacted), and a minimal reproduction. See [SECURITY.md](../SECURITY.md).