---
name: api-contract-design
description: Design or review REST API contracts for ASM_MachineLearning, including FastAPI request/response schemas, Pydantic validation, endpoint versioning, error formats, and OpenAPI consistency. Use when defining or changing API behavior.
---

# API Contract Design Skill

## Purpose

Create stable, explicit contracts between the dashboard/client and the central backend. The contract is the boundary; it must not expose internal model classes, artifact paths or storage implementation.

## Required reading and constraints

- Read `AGENTS.md` and the API sections of `PROJECT_ARCHITECTURE.md`.
- Respect the current phase. Phase 0 is read-only and prohibits file creation/modification.
- Confirm the actual existing schemas and routes before proposing new ones.
- Do not access `data/processed/` in any way.
- Do not invent endpoints as implemented; architecture examples are proposed contracts unless verified in source.

## Contract principles

1. Version public endpoints under `/api/v1`.
2. Use Pydantic schemas (or the repository's established equivalent) for all public request and response bodies.
3. Separate public API schemas from internal domain objects and sklearn/model result objects.
4. Use stable field names, types, nullability and enumerated values.
5. Define units, timezone, timestamp semantics, precision and allowed ranges.
6. Make errors machine-readable with stable `code`, safe `message`, and optional `request_id`; do not leak stack traces.
7. Document pagination, sorting, filtering and limits where applicable.
8. Avoid breaking changes within an API version. Introduce a new version or a documented migration for incompatible changes.
9. Do not expose internal paths, secrets, provider tokens, arbitrary class names or model artifact filenames.
10. Treat all external/provider/tool payloads as untrusted input.

## Candidate endpoint surface

The architecture identifies these endpoint families as target design, not proof of implementation:

- `GET /api/v1/stocks`
- `GET /api/v1/stocks/{ticker}`
- `POST /api/v1/predictions`
- `GET /api/v1/predictions/{id}`
- `GET /api/v1/predictions/history`
- `GET /api/v1/models`
- `GET /api/v1/models/{id}`
- `GET /api/v1/metrics`
- `GET /api/v1/health`

Before adding any endpoint, inspect whether an equivalent route already exists and confirm the user-approved scope.

## Prediction request contract

A minimal request may identify:
- `ticker`: allowlisted ticker, normalized consistently;
- `horizon`: explicitly supported horizon such as `1d` or a separately approved intraday horizon;
- optional request correlation/idempotency metadata only if the project needs it.

Do not allow clients to send:
- local filesystem paths;
- arbitrary model IDs that bypass registry policy;
- raw Python objects or serialized estimators;
- shell commands;
- unbounded feature payloads;
- timestamps that falsely claim data availability.

Daily and intraday horizons must remain distinct. Do not silently default an unknown horizon to daily.

## Prediction response contract

The public response should make the result interpretable and traceable. Candidate fields, subject to the approved architecture and implementation, include:

- prediction identifier;
- ticker and horizon;
- `as_of` / prediction timestamp;
- direction and probability fields;
- decision status (`predicted`, `no-trade`, `insufficient-data`, `degraded`, or the agreed enum);
- ensemble model identity and participating/successful model counts;
- data quality status and missing-feature indicators;
- model version, feature version and run ID;
- safe explanation metadata.

Do not promise a probability field if the selected model cannot produce a calibrated probability. Document whether a value is raw, calibrated, or unavailable.

## Timestamp and financial-domain semantics

- Use timezone-aware timestamps.
- Use `Asia/Ho_Chi_Minh` for Vietnam market display and document serialization convention (normally ISO 8601 with offset or UTC).
- Distinguish `event_time`, `published_at`, `first_seen_at`, `retrieved_at`, `available_at` and `prediction_as_of`.
- Never infer publication time from retrieval time.
- For news-derived features, enforce `available_at <= prediction_as_of`.
- Define how incomplete candles are represented; do not label an unfinished candle close as final.
- Define currency/price/volume units explicitly where returned.

## Error contract

Define stable categories for:
- request validation failure;
- unsupported ticker/horizon;
- unavailable or stale market data;
- unavailable news provider;
- feature snapshot not ready;
- model not registered/incompatible;
- inference timeout/failure;
- policy decision of no-trade;
- internal unexpected failure.

Use correct HTTP status semantics. A valid request that results in a no-trade decision is not automatically a server error. A failed provider is not the same as “no news”.

## OpenAPI and compatibility

- Ensure OpenAPI matches actual runtime schemas.
- Provide examples that are clearly labeled illustrative.
- Do not publish fake sample IDs or claim sample values are live.
- For changes, identify breaking/non-breaking impact and consumers affected.
- Keep generated clients/docs aligned only after contract approval.

## Review checklist

- [ ] Endpoint and method are approved and not duplicated.
- [ ] Request/response schemas are explicit.
- [ ] Validation and error codes are stable.
- [ ] Timestamp and unit semantics are documented.
- [ ] Daily/intraday contracts are distinct.
- [ ] No internal path, secret or arbitrary model-loading input is exposed.
- [ ] OpenAPI reflects actual behavior.
- [ ] Contract tests cover success and failure cases.
