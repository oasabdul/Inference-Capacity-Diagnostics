# Pull request

## Summary

<!-- What changes, and why is it useful to operators or contributors? -->

## Related issue

<!-- Link an issue, or write "none". -->

## Type of change

- [ ] Bug fix
- [ ] New collector, check, diagnostic rule, or capacity evidence
- [ ] Report or CLI improvement
- [ ] Configuration or validation change
- [ ] Documentation
- [ ] Tests, CI, or maintenance

## Evidence and provenance

<!-- Complete the parts that apply. -->

- [ ] New or changed values carry a source and a `measured` / `derived` / `estimated` /
      `unavailable` class.
- [ ] Missing, empty, or malformed data stays `unavailable` or `unknown`; it is not coerced to
      zero or healthy.
- [ ] Any capacity claim requires validated, saturated, compatible benchmark evidence and states
      its limitations.
- [ ] New metric families are documented and only queried when the source documents them.
- [ ] Checks and diagnostics include remediation or a clear next step.
- [ ] User-visible errors are redacted and contain no credentials, prompts, or completions.
- [ ] Fixtures or examples are synthetic and contain no production data.

## Verification

```bash
uv run ruff check .
uv run pytest -m "not integration and not gpu" -q
```

<!-- Add command output, screenshots, or a sample redacted report section if useful. -->

- [ ] I ran the checks above locally.
- [ ] I updated documentation for configuration, metrics, rules, capacity, or report changes.
- [ ] I added or updated a `CHANGELOG.md` entry for code or test changes.
- [ ] I did not include `.venv`, `dist/`, generated reports, or secrets in this pull request.
