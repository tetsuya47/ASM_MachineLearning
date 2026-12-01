---
name: backend-observability
description: Design or review safe operational visibility for ASM_MachineLearning services, including structured logs, health/readiness checks, metrics, correlation IDs, model/data freshness signals, and alert conditions.
---

# Backend Observability Skill

## Purpose

Make backend and inference behavior diagnosable without leaking secrets, protected data or misleading users about system health.

## Constraints

- Read `AGENTS.md` and operational sections of `PROJECT_ARCHITECTURE.md`.
- Do not install or deploy a monitoring stack without approval.
- During Phase 0, audit only; no new files or runtime instrumentation.
- Never access `data/processed/`.
- Do not claim real-time monitoring exists unless it is implemented and verified.

## Observability dimensions

### Structured logs

Use structured, machine-readable logs with appropriate levels:
- DEBUG: local diagnostics only; avoid production sensitive payloads.
- INFO: lifecycle, request outcome, run/model identifiers.
- WARNING: degraded state, stale data, recoverable provider issue.
- ERROR: failed request/use case, model/provider failure.
- CRITICAL: process-level condition requiring immediate action.

Useful safe fields may include:
- timestamp;
- service/component;
- environment;
- request/correlation ID;
- run ID;
- ticker and horizon where appropriate;
- model/feature version;
- provider identifier;
- operation and outcome;
- stable error code;
- latency/duration.

Never log secrets, auth headers, cookies, raw credentials, full sensitive request payloads or unnecessary news article content.

### Health, liveness and readiness

Keep meanings separate:
- **Liveness:** process is alive and event loop/runtime can respond.
- **Readiness:** service can safely accept the relevant class of requests.
- **Dependency status:** model registry, approved model bundle, market provider or news source availability.

A generic HTTP 200 must not imply all data providers and models are healthy. Readiness should report safe component statuses without exposing internal secrets or paths.

### Metrics

Candidate metrics, only where meaningful and implemented:
- request count/error count/latency;
- inference duration;
- provider request duration/error/timeout;
- market data freshness age;
- snapshot validation failures;
- model availability/version mismatch;
- Base Model success/failure count;
- Meta-model inference failure;
- no-trade/degraded/insufficient-data rates;
- news ingestion delay and processing delay;
- queue/backlog only if a queue actually exists.

Use bounded label cardinality. Avoid labels containing article titles, arbitrary user input, request IDs or unbounded identifiers.

### Tracing and correlation

- Propagate a correlation/request ID through API → service → adapters → inference.
- Propagate run ID and snapshot identity where relevant.
- Keep trace payloads free of secrets.
- Do not add distributed tracing infrastructure unless justified; a modular monolith may begin with request correlation and structured logs.

## ML/data operational signals

Distinguish:
- provider has no new data;
- provider request failed;
- data is stale;
- data is invalid;
- news has no relevant item;
- news ingestion is delayed/failed;
- model is unavailable;
- model output is invalid;
- prediction was intentionally no-trade.

Do not collapse all states into a generic “healthy” or “empty” result.

For news, preserve the timestamp semantics from the architecture (`published_at`, `first_seen_at`, `retrieved_at`, `available_at`, `prediction_as_of`). For market data, expose freshness and quality state.

## Alert design

Alerts should be actionable and tied to a threshold/condition approved by the project:
- repeated provider timeouts;
- market snapshot stale beyond configured limit during trading session;
- model registry/manifest incompatibility;
- elevated inference failures;
- repeated schema validation failures;
- news processing delay beyond accepted window.

Do not invent operational thresholds. Make them configurable and document their rationale.

## Privacy and security

- Redact secrets before log emission.
- Restrict access to operational logs and reports.
- Avoid logging raw data or full news content unless explicitly needed and approved.
- Ensure health endpoints do not disclose filesystem paths, environment secrets, internal hostnames or stack traces.

## Testing

Use synthetic events and fake clocks/providers. Verify:
- correlation ID propagation;
- secret redaction;
- health/readiness state mapping;
- stale vs unavailable distinction;
- metric labels remain bounded;
- errors do not leak internal detail.

Never access protected test data.

## Completion checklist

- [ ] Logs are structured and safe.
- [ ] Correlation/run IDs propagate.
- [ ] Liveness/readiness/dependency status are distinct.
- [ ] Metrics have defined semantics and bounded labels.
- [ ] Stale, missing, failed and no-news states are distinct.
- [ ] Thresholds are approved/configurable.
- [ ] No sensitive payloads or secrets are logged.
