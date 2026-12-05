# Phase 7 — API, MCP & Dashboard

**Checkpoint:** 2026-12-05  
**Result:** `IMPLEMENTED` and `TESTED` for the bounded offline software surface; `INTEGRATION_READY` for production/frontend market integration is **BLOCKED**.  
**Scope:** inventory existing implementations, document their actual contracts, add integration/release handoff docs, and run explicit synthetic/offline tests. No API semantics, source code, dependencies, data or runtime gates were changed.

## 1. Baseline and disposition

Phase 7 building blocks substantially existed before this task. The source tree had FastAPI, shared application services, 12 MCP tools, a Core Streamlit metadata console, and contract tests. This task added the missing integration/contract/release documentation instead of duplicating routes, MCP services, or dashboard implementations.

The standalone Dash product under `frontend/` and the Core Streamlit console under `src/asm_ml/dashboard/` are distinct applications. The Dash market adapter still does not match Core routes or payload schemas. Core exposes metadata and blocked Daily requests; it does not expose live market prices/history, news, monitoring HTTP routes, auth, or production inference.

## 2. Acceptance matrix

| Hạng mục | Implementation | Tests | Integration Ready | Blocker |
|---|---|---|---|---|
| FastAPI | `IMPLEMENTED` — 14 versioned metadata/blocked routes, strict Pydantic v2 schemas, OpenAPI, body/deadline bounds, safe errors/request IDs | `TESTED` — ASGI/OpenAPI/validation/error paths included in focused selection | `BLOCKED` for production/front-end market integration | Daily response remains `BLOCKED`; no market/news API, auth policy, or compatible Dash market contract |
| MCP | `IMPLEMENTED` — 12 bounded tools through shared app services and actual SDK stdio adapter | `TESTED` — dispatch, schemas, permissions, audit, timeout and MCP runtime/protocol cases | `BLOCKED` for untrusted/external clients | Authorization callback optional/trusted-host boundary; no common identity policy or real-data tools |
| Dashboard | `IMPLEMENTED` — Core Streamlit offline metadata/readiness/evaluation/blocked-request console; standalone Dash demo remains separate | `TESTED` — dashboard projections and Streamlit runtime cases in focused selection | `BLOCKED` as a REST-backed Market Overview/Forecast/News dashboard | Existing Dash adapter is incompatible; no real prices/news/inference; Core console owns its application service instance |
| API Contract | `IMPLEMENTED` — actual route/schema/error contract in [`API_CONTRACT.md`](API_CONTRACT.md) | `TESTED` — OpenAPI/route/schema/runtime tests | `BLOCKED` for current Dash API mode | Frontend shapes and requested market data do not match deployed Core surface; contract changes need review |
| API–MCP–Dashboard integration guide | `IMPLEMENTED` — local offline boundaries/startup, auth/CORS/timeout and known mismatches in [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md) | `TESTED` by referenced runtime selections; document path itself manually reviewed | `BLOCKED` for market/prediction production handoff | No shared auth, persistence, provider/data/model readiness or compatible market API |
| Authentication/permissions | `IMPLEMENTED` only as frontend account cookie/CSRF/role boundary and optional MCP host authorization hook | `TESTED` in separate account/tool tests where selected; not a common identity integration | `BLOCKED` | No Owner-approved identity propagation or public/private Core API decision |

## 3. REST/API implementation evidence

Current route inventory is 14 paths under `/api/v1`: health, project status, readiness, providers, universe/stock metadata, model candidates/details, evaluations/metrics, prediction history/details, Daily prediction and bounded batch prediction. `src/asm_ml/api/app.py` calls central `ApplicationServices`; it does not implement a second inference engine.

The prediction schema requires the validated ticker, model identity/version, run ID and timezone-aware `prediction_as_of`; horizon is `1d`. A syntactically valid request still returns `503` with `RUNTIME_GATE_BLOCKED`, no prediction and null probability. Invalid fields receive a safe `422` response. This result is expected current policy, not a server defect to bypass.

Pagination is bounded to `limit=1..100` and REST `offset=0..1,000,000`. Query parameters other than `limit` and `offset` on page operations are rejected. OpenAPI is served as JSON at `/api/v1/openapi.json`; interactive docs are disabled. REST generates `X-Request-ID`; the Core API does not currently share frontend account auth.

## 4. MCP implementation evidence

The actual MCP adapter exposes 12 fixed tools in a single stdio server, dispatched through shared application services. Tool input/output schemas, size bounds, timeout/cancellation, audit, and an injectable `authorize` hook exist. Tool pagination offset currently caps at 10,000 while REST permits up to 1,000,000; this mismatch is documented and left unchanged pending contract compatibility review.

No arbitrary filesystem, shell, model-loading or training tool exists. The missing authorize callback does not create external authentication; the current deployment assumption is a trusted local host. No MCP tool bypasses the Daily blocked runtime gate.

## 5. Dashboard and frontend boundary

The Core Streamlit dashboard distinguishes liveness from data readiness, labels synthetic candidates/evaluations, and displays blocked Daily requests. It has no price/chart/news/collector integration.

The separate `frontend/` Dash app defaults to deterministic mock data. Its current API adapter requests `/api/v1/market/latest`, sends only ticker+horizon to predictions and expects different stock/model/metric/history response shapes. Keep `USE_MOCK=true` for that demo; do not enable API mode against Core as a way to bridge these mismatches. Account cookies/CSRF are only for its own account API and are not forwarded to Core.

## 6. Tests run

The guarded, explicit-file regression selected 18 relevant files:

`tests/unit/test_daily_evaluation.py`, `test_model_comparison.py`, `test_prospective_evaluation.py`, `test_offline_monitoring.py`, `test_model_acceptance.py`, `test_inference_governance.py`, `test_api_surface.py`, `test_mcp_tools.py`, `test_dashboard.py`; `tests/contract/test_phase6_offline_workflow.py`, `test_interface_workflow.py`, `test_api_contracts.py`, `test_mcp_contracts.py`, `test_dashboard_contracts.py`, `test_end_to_end_offline.py`; and `tests/framework/test_fastapi_runtime.py`, `test_mcp_runtime.py`, `test_streamlit_runtime.py`.

Result: **710 passed, 0 failed, 0 skipped**, exit 0, 433.47 seconds. A separate scoped OOF/Intraday selection recorded in [`PHASE_8_REPORT.md`](PHASE_8_REPORT.md) passed **387/387**. Both used `.venv-interfaces`, explicit test paths, repository isolation guard, disabled pytest plugin autoload/cache/logging, `-B -W error`, `--rootdir=tests --confcutdir=tests`, sys capture and a temporary fixture directory outside the repository. No provider or external API was called; no credentials or `data/processed/` were accessed.

These are offline component/contract tests. They do not test live data, a deployed two-process API/Dash integration, public auth, public CORS, production inference or external MCP authorization.

`frontend/tests/` was not included: its current tests cover the separate account/customer API, and there is no test that verifies `ApiMarketService` against the Core ASGI contract. No browser-launched Dash integration test was run.

## 7. Files created in this task

- `docs/API_CONTRACT.md`
- `docs/MCP_CONTRACT.md`
- `docs/INTEGRATION_GUIDE.md`
- `docs/RELEASE_GUIDE.md`
- `docs/RELEASE_MANIFEST.json`
- `docs/PHASE_7_REPORT.md`
- `docs/PHASE_8_REPORT.md`

No source, frontend, configuration, test, dependency manifest or data file was edited. Earlier workspace modifications/untracked files were preserved; nothing was staged, committed, pushed, merged or deployed.

## 8. Decisions still required

- Complete/formally accept the Phase 6 review and approve this bounded Phase 7/8 offline evidence as Owner-reviewed scope; Phase 1 remains `PARTIAL`, architecture Phase 2 remains `NO`.
- Decide if Core metadata panels should be integrated into the standalone Dash UI, and approve the compatible API/response contract before changing client or public API.
- Define Core API public/authenticated policy, common identity, roles, user-history ownership and audit requirements.
- Resolve shared-state/persistence and frontend/Core environment/dependency topology before multi-process deployment.
- Approve any new market/news/monitoring/intraday route or schema only with the corresponding provider/data/model permissions and acceptance.

Until those decisions and evidence exist, Phase 7 is complete only as an offline interface/documentation checkpoint, not a production integration release.
