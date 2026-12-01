---
name: fastapi-backend
description: Design, audit, or implement the ASM_MachineLearning FastAPI backend using the approved modular-monolith boundaries. Use for routers, dependencies, services, application lifecycle, API composition, and backend integration. Do not use to bypass AGENTS.md, Test Firewall, or Phase 0 restrictions.
---

# FastAPI Backend Skill

## Purpose

Build or review the HTTP backend for `ASM_MachineLearning` using Python 3.12 and FastAPI. The target is a modular monolith, not a collection of independently deployed microservices.

This Skill is procedural guidance only. It does not authorize source changes, dependency installation, data access, or execution. `AGENTS.md` remains mandatory.

## Before starting

1. Read repository `AGENTS.md` and the relevant sections of `PROJECT_ARCHITECTURE.md`.
2. Identify the approved project phase. During Phase 0, perform read-only audit only.
3. Inspect existing backend entry points, routers, services, schemas, settings, tests and dependencies outside `data/processed/`.
4. Do not recursively scan repository paths if the scan could enter `data/processed/`.
5. Reuse existing conventions where sound; do not create duplicate routers, app factories, settings modules or service layers.
6. State the proposed file changes and test plan before implementation when the task is more than a trivial scoped edit.

## Target boundaries

Prefer these responsibilities, adapting to the actual repository rather than creating this exact tree blindly:

- `api/`: HTTP composition, routers, dependencies, exception handlers and app factory.
- `api/schemas/` or equivalent: Pydantic request/response contracts.
- `api/services/` or application layer: use-case orchestration.
- Domain/application modules: prediction, registry, market/news use cases.
- Infrastructure adapters: provider clients, artifact storage, persistence and external integrations.
- `configs/`: validated configuration, without secrets committed to Git.

Do not move existing modules solely to match a diagram. First map current files to target responsibilities.

## FastAPI design rules

- Keep route handlers thin: parse/validate request, call an application service, translate result to HTTP response.
- Do not put model training, feature engineering, complex business rules or provider scraping directly in route handlers.
- Use dependency injection for shared services, settings and controlled adapters.
- Prefer an explicit application factory/lifespan for startup and shutdown. Avoid loading all model artifacts or making network calls at import time.
- Keep synchronous and asynchronous I/O consistent with the actual client/library; do not block the event loop with long synchronous operations in `async` routes.
- Define timeouts for outbound calls and handle cancellation/timeout paths.
- Use explicit status codes and stable error codes.
- Keep API versioning under `/api/v1` as specified by project architecture.
- Use `response_model` or equivalent schema enforcement for public responses.
- Avoid returning raw exception text, stack traces, filesystem paths, credentials or internal implementation details.
- Do not expose arbitrary file paths, Python class names, import paths, model artifact paths or shell commands as request parameters.

## Prediction API boundary

The frontend calls the central Prediction Service/API. It must not call individual Base Models directly.

A prediction use case should orchestrate, not reimplement:
1. Request and ticker/horizon validation.
2. Data/model/feature readiness checks.
3. Selection of an approved model bundle through the registry boundary.
4. Feature snapshot retrieval with correct `as_of` semantics.
5. Base-model and Meta-model inference through the inference service.
6. Decision Engine policy.
7. Result metadata and prediction history publication, if approved.

Do not run training or model acceptance inside an HTTP prediction request. Do not allow a request to select arbitrary unregistered artifacts.

## Reliability and failure handling

Represent expected failures explicitly, for example:
- invalid ticker or horizon;
- missing feature snapshot;
- stale market data;
- news source unavailable;
- model not registered or incompatible;
- inference timeout;
- insufficient model consensus;
- degraded/no-trade decision.

Do not convert failures into plausible-looking default probabilities. Preserve the distinction between no news, news provider failure, no market update and stale market data.

## Configuration and lifecycle

- Validate settings at startup.
- Keep secrets outside committed source and sample configs.
- Avoid mutable global singleton state unless the existing architecture explicitly requires it.
- Initialize only resources needed by the running process.
- Provide graceful shutdown for clients and background resources.
- Do not add a scheduler, queue, database or cache without an approved use case.

## Security baseline

Follow `backend-security` for authentication/authorization, input validation, rate limiting, secrets, safe errors and audit. Never implement ad hoc auth in a route without a project decision.

## Testing

Use `pytest-engineering` and test:
- route success and response schema;
- invalid request and unknown ticker/horizon;
- service error mapping;
- provider/model timeout;
- missing/stale feature data;
- model unavailable/version mismatch;
- startup/shutdown behavior where applicable.

Use dependency overrides or injected fakes. Tests must not read `data/processed/`.

## Completion checklist

- [ ] Scope and phase are approved.
- [ ] Existing modules were audited; no duplicate responsibility introduced.
- [ ] Routes remain thin and versioned.
- [ ] Services own use-case orchestration.
- [ ] Schemas and error responses are explicit.
- [ ] No training or arbitrary artifact loading in request path.
- [ ] Timeouts and degraded states are handled.
- [ ] Tests are scoped away from Test Firewall.
- [ ] Report exact files and actual test outcomes.
