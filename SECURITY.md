# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| `0.1.x` | yes |

## Reporting a vulnerability

Do not open a public issue for a security vulnerability. Use a private GitHub security advisory for
`oasabdul/inference-capacity-diagnostics`, or contact the repository owner through the private
infrastructure channel. Include:

- affected version and command;
- configuration shape with secrets redacted;
- reproduction steps and expected/actual behavior;
- impact assessment (credential exposure, unsafe capacity claim, report disclosure, etc.).

Do not include API keys, tokens, prompts, completions, raw authorization headers, or live production
metrics.

## Scope

In scope:

- credential leakage in reports/logs/errors;
- unsafe default behavior that could misrepresent unavailable data as healthy or zero;
- capacity claims without benchmark evidence;
- unsafe handling of malformed Prometheus/runtime/gateway responses;
- report HTML escaping/self-containment issues.

Out of scope:

- a compromised diagnostics host or root-level attacker;
- Prometheus/runtime/gateway authentication and authorization (owned by those services);
- mTLS/custom CA support (not implemented in `0.1.0`);
- denial of service against monitored services (the CLI is an operator tool, not a server);
- physical isolation claims.

## Security design summary

- Read-only: no writes to Prometheus, runtimes, gateways, GPUs, or configuration.
- No prompts/completions/request bodies collected.
- URL userinfo and credential-like query parameters redacted; bearer tokens redacted in errors.
- Secrets must come from environment interpolation or external secret management.
- Demo binds only to loopback and serves packaged synthetic fixtures.
- Missing data is not treated as healthy/zero; capacity requires validated benchmark evidence.
- HTML reports load no external assets and use autoescaping.

## Known limitations

- Redaction is pattern-based, not a data-loss-prevention control.
- Reports contain internal hostnames/paths and operational performance data; handle as internal.
- TLS custom CA, mTLS, and auth headers are not configurable.
- No vulnerability scanner or signed releases are configured in `0.1.0`.
- Software isolation is not equivalent to physical isolation.

See [docs/security.md](docs/security.md) for details.