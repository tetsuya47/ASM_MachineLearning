# Phase 8 — Evaluation & Release

**Checkpoint:** 2026-12-05  
**Result:** offline/synthetic evaluation and release handoff are `IMPLEMENTED` and selected parts are `TESTED`; real-data acceptance, 20-session market evaluation and production release remain `BLOCKED`.  
**Scope:** audit/reuse existing evaluation software, record scoped test evidence and create offline release guide/manifest. No data, source, dependencies or governance gates changed.

## 1. Existing evaluation and release surface

The repository already contains:

- Daily train/validation/test temporal splits, expanding walk-forward OOF predictions, OOF-only stacking, fixed-policy metrics and candidate comparisons under `src/asm_ml/forecasting/`.
- Append-only prospective prediction/outcome tracking under `forecasting/prospective.py`; current evidence is synthetic and does not verify market closes.
- Feature/probability drift comparison under `serving/monitoring.py`; current monitoring inputs are explicit offline observations, not an operational live monitoring service.
- Strict validation, readiness summaries, lineage binding and reproducibility/model artifact integrity contracts. Candidate review/acceptance does not promote a model into production.
- Existing test firewall/isolation guard in `tests/conftest.py`; this task ran only explicitly selected files through that guard.
- Existing Docker and Compose config-check only. No production API container or deployment stack exists.

The “20 new sessions” market-performance acceptance cannot run: there is no accepted real dataset/authorized evaluation scope, `data/processed/` remains forbidden, provider permissions/operational bounds/mappings/coverage are unresolved, and synthetic outcomes cannot substitute. No performance claim is made.

## 2. Acceptance matrix

| Hạng mục | Implementation | Tests | Integration Ready | Blocker |
|---|---|---|---|---|
| Walk-forward / OOF evaluation | `IMPLEMENTED` for offline synthetic Daily candidate workflows | `TESTED` — OOF/stacking and Phase 6 workflow selections passed | `BLOCKED` for real-market model acceptance | No accepted real dataset; current candidate evidence stays synthetic/offline |
| Prospective prediction/outcome tracking | `IMPLEMENTED` as bounded in-memory synthetic ledger | `TESTED` — maturity/as-of/isolation contracts passed | `BLOCKED` for real outcomes | Explicit outcomes are synthetic assertions; no verified close/calendar source |
| Model comparison / metrics | `IMPLEMENTED` for selected offline candidate evaluations | `TESTED` — comparison/evaluation tests passed | `BLOCKED` for production metrics | No approved production model or accepted market performance evidence |
| Data quality evaluation | `IMPLEMENTED` offline through validators/readiness reports | `TESTED` within selected governed workflow coverage | `BLOCKED` for real dataset acceptance | Provider permission, B7/B9–B12 data evidence and Owner acceptance remain open |
| Model lineage / reproducibility | `IMPLEMENTED` in offline contracts, manifests, digests and artifact integrity workflow | `TESTED` in existing offline workflow selection | `BLOCKED` for production registry authority | Artifact/acceptance metadata is not model promotion or production registry policy |
| Real 20-session evaluation | `BLOCKED` | `BLOCKED` — intentionally not run | `BLOCKED` | Requires authorized eligible real market data and Owner-approved evaluation scope; Test Firewall remains closed |
| Test Firewall compliance | Guard `IMPLEMENTED` in pytest configuration/conftest | `TESTED` for these selected guarded runs: isolation hooks remained active; 0 protected data access | `BLOCKED` as a claim of OS/native-code security certification | Python guard is a safety boundary, not hostile native-code/OS security certification |
| Release manifest / guide / checklist | `IMPLEMENTED` as offline handoff artifacts in this task | `TESTED` via JSON parse/required field check and linked focused test evidence | `BLOCKED` for deployment/public release | No approved production environment, package lock, auth/shared-state design or deployment approval |
| Realtime | `NOT_IMPLEMENTED` as a live transport/service | `TESTED` only for offline Intraday contracts in the separate selection | `BLOCKED` | No authorized/verified realtime provider, polling/WebSocket, latency/session contract or accepted Intraday model |
| Intraday | `IMPLEMENTED` as independent offline candle/horizon/freshness contracts only | `TESTED` — selected synthetic Intraday contract/unit tests passed | `BLOCKED` | No polling/provider, Intraday model, accepted data or permission; no Daily fallback |

`RELEASE_MANIFEST.json` describes an offline software checkpoint only. It deliberately has no release commit, production artifact, dataset, signed package or deployment image reference.

## 3. Current-run tests

### Group A — API/MCP/Dashboard/evaluation and Phase 6 workflow

Explicit selection: 18 files under `tests/unit`, `tests/contract`, and `tests/framework`, listed in [`PHASE_7_REPORT.md`](PHASE_7_REPORT.md).

Actual result: **710 passed, 0 failed, 0 skipped**, exit code 0, 433.47 seconds.

### Group B — OOF/stacking and Intraday offline contracts

Explicit files:

- `tests/unit/test_daily_oof.py`
- `tests/unit/test_daily_stacking.py`
- `tests/unit/test_intraday_contracts.py`
- `tests/unit/test_intraday_freshness.py`
- `tests/unit/test_intraday_market_data.py`
- `tests/unit/test_intraday_features.py`
- `tests/unit/test_intraday_dataset.py`
- `tests/unit/test_intraday_calendar.py`

Actual result: **387 passed, 0 failed, 0 skipped**, exit code 0, 22.59 seconds.

Both groups used `E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTHONDONTWRITEBYTECODE=1`, removed inherited pytest override variables, `-B -W error`, `-c pyproject.toml`, `--rootdir=tests --confcutdir=tests`, `--capture=sys`, `-p no:cacheprovider -p no:logging`, explicit target files and `--basetemp` outside the repository. No broad test discovery, external service, credentials, provider or protected data were used.

These are two separate selected runs, not a full repository result and not evidence of real market performance. Tests not selected and live/provider/deployment tests were not run.

## 4. Deliverables created

- [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json): source/package/environment evidence and explicit production blockers.
- [`RELEASE_GUIDE.md`](RELEASE_GUIDE.md): offline pre-release, localhost lifecycle, checklist, stop/rollback and production exit criteria.
- [`API_CONTRACT.md`](API_CONTRACT.md), [`MCP_CONTRACT.md`](MCP_CONTRACT.md), and [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md) provide the adjacent interface handoff.

No existing files, code, tests, dependencies, raw datasets or historical artifacts were changed. No Docker build, production deployment, evaluation on Test or provider request was run in this task.

## 5. Governance and unresolved release blockers

Current states remain Data Readiness `NOT_READY`, Phase 1 `PARTIAL`, architecture Phase 2 `NO`, provider selection `null`, real readiness `false`, real dataset acceptance `NOT_VERIFIABLE` and production runtime `BLOCKED`.

`docs/PHASE_6_REPORT.md` says formal Owner review is pending and stops before a next phase. The current task enabled work on the independent offline documentation/test scope; it does not itself record formal acceptance of Phase 6 or close Phase 1/5 acceptance items. Owner review should confirm phase sequencing before the next implementation increment.

Before a production release, Owner decisions/evidence are required for:

1. Phase 6 formal review and approved next-phase scope.
2. Written provider permissions, real transport operational limits, instrument/exchange/session mapping, units/adjustments/availability, accepted five-year coverage and dataset quality.
3. Approved production model acceptance, artifact registry/promotion and runtime-gate policy.
4. API/dashboard response contract, public/private Core API policy, identity/roles, user-history ownership, persistence and audit.
5. Compatible approved dependency lock and deployment topology; current standalone frontend requirements conflict with Core API optional pins if combined in one environment.
6. Real 20-session evaluation on permitted, eligible data, with prospective timestamps and reports reviewed by Owner.

No part of this report opens provider/data/model/deployment gates or converts offline test evidence into a production acceptance.
