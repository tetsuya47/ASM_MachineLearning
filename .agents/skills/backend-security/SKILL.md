---
name: backend-security
description: Review or implement security controls for the ASM_MachineLearning backend and MCP boundary, including input validation, authentication/authorization integration, secrets, safe errors, rate limits, audit logging, and artifact-loading protections.
---

# Backend Security Skill

## Purpose

Apply least privilege and safe-by-default controls to FastAPI, inference services, provider adapters and MCP tools.

## Scope and authority

- Read `AGENTS.md` and the security/governance sections of `PROJECT_ARCHITECTURE.md`.
- Do not invent an authentication provider, role system, secret manager or deployment topology without a project decision.
- During Phase 0, audit only; do not modify files or install security packages.
- Never access `data/processed/`.
- Security work does not authorize broad filesystem inspection or external scanning.

## Threat boundaries

Treat as untrusted:
- HTTP request bodies, query/path parameters and headers;
- market/news provider responses;
- RSS/HTML content;
- uploaded files;
- model manifests and serialized artifacts;
- MCP tool arguments and AI-client content;
- environment/config values not validated at startup.

## Input and API protections

- Validate types, lengths, ranges, enumerations and allowed ticker/horizon values.
- Bound request body size and collection sizes.
- Reject unknown/unsafe fields where appropriate.
- Prevent path traversal by never accepting arbitrary filesystem paths from clients.
- Do not interpolate user input into shell commands, SQL, file paths, dynamic imports or Python evaluation.
- Use explicit timeouts and request limits for outbound provider calls.
- Apply rate limiting where required by the approved deployment/auth design.
- Avoid returning internal exceptions, tracebacks, paths, tokens or provider response dumps.

## Authentication and authorization

- Reuse the approved auth mechanism if one exists.
- Enforce authorization at the service/use-case boundary for sensitive operations, not only by hiding UI controls.
- Apply least privilege to read, predict, register, approve, report and administrative actions.
- Do not assume every user can access model registry administration or raw data.
- If auth requirements are not specified, document the decision needed instead of creating a speculative system.

## Secrets and configuration

- Never commit API keys, access tokens, passwords, cookies, private certificates or live credentials.
- Do not put secrets in logs, exception messages, screenshots, sample files or test fixtures.
- Use the project's approved environment/config mechanism.
- Validate required settings at startup without printing secret values.
- If a secret is exposed, report the location/type without reproducing it and recommend rotation through the credential owner.

## Model artifact security

- Load only approved artifacts through the registry boundary.
- Verify provenance, manifest, version and integrity metadata where available.
- Never allow API/MCP clients to supply arbitrary model paths, Python class names or serialized estimator bytes.
- Do not dynamically import code or execute deserialization from untrusted locations.
- Restrict artifact directories and write permissions according to the deployment model.
- Separate candidate training artifacts from approved inference artifacts.

## MCP-specific controls

- Expose narrow, named tools with strict schemas.
- No arbitrary shell, unrestricted filesystem read/write, eval, Python execution or arbitrary model loading.
- Require explicit permission for state-changing operations.
- Set timeouts and bounded outputs.
- Validate every tool argument server-side.
- Record safe audit metadata for sensitive tool invocations.
- Do not expose Test Firewall through MCP.

## Logging and audit

- Log actor/request correlation, operation, outcome and safe identifiers.
- Do not log credentials, authorization headers, full sensitive payloads or raw content unnecessarily.
- Ensure error logs do not accidentally include secret-bearing configuration.
- Keep audit events distinct from diagnostic logs where the architecture requires it.

## Security test cases

Use synthetic inputs to test:
- path traversal and arbitrary path rejection;
- oversized/malformed request;
- invalid ticker/horizon;
- secret redaction;
- generic internal error response;
- unauthorized operation;
- model path/class injection;
- MCP unknown/extra arguments;
- timeout and resource-limit behavior.

Never test against `data/processed/`.

## Review checklist

- [ ] Trust boundaries are explicit.
- [ ] Input validation and limits exist.
- [ ] No arbitrary path/shell/eval/dynamic loading.
- [ ] Secrets are external and redacted.
- [ ] Authorization is enforced at the correct boundary.
- [ ] Artifact loading is registry-controlled.
- [ ] MCP tools are narrow and audited.
- [ ] Errors are safe.
- [ ] Tests use synthetic data only.
