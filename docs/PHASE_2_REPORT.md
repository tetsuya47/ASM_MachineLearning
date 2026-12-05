# Phase 2 — Daily Data Pipeline

**Audit/plan checkpoint:** 2026-12-04T20:01:45+07:00 (Asia/Bangkok)
**Repository:** `E:\ASM_MachineLearning`, branch `main`, HEAD `ef12879` at entry.
**Authorization:** Owner request for Daily synthetic/offline pipeline implementation.
**Implementation status:** OFFLINE_IMPLEMENTATION_VERIFIED (PASS); real-data/production gates unchanged.

This is the sole Phase 2 report. No module READMEs, milestone Markdown reports,
new architecture document, or other new documentation will be created.

## 1. Scope and audit

Required Phase 1 documents, `pyproject.toml`, data/provider/contracts/validation,
lineage/readiness/panel, features/forecasting/research source and relevant tests
were reviewed before creating this plan or editing source. Existing untracked
runtime-verification evidence was left in place; it is not current-run evidence.

The latest approved provider policy is provider-neutral; the task's historical
Vietstock-primary wording does not select or promote any provider. No provider
permission/configuration, universe, Data Contract, ML strategy, API or Test
Firewall change is authorized here. Phase 0's original audit restriction has
been superseded for this specific offline software scope by the Owner request.

| Module | Current source evidence | Remaining work | Dependencies | Completion criterion |
|---|---|---|---|---|
| `data.providers` | Typed bounded request/batch, abstract provider, controlled acquisition and fail-closed real transport | Compose an injected synthetic/mock provider with pipeline execution; no factory or live selection | Existing `MarketDataProvider`, `DailyMarketRequest`, `ProviderBatch` | Explicit requests, statuses/errors, identity/scope/record bound checks; zero live calls |
| `data.contracts`, `provenance` | Immutable raw values and v1/v2 contracts; explicit source/retrieval/availability | Preserve original batch and positional metadata in each run | Existing typed contracts | Raw unchanged; no fabricated clocks/units or silent repair |
| `data.validation` | Strict v2 normalization, full 17-field identity, quarantine and accepted/raw index mapping | Gate assembly on complete strict result, not accepted rows alone | Explicit metadata/calendar/cutoff policy | Invalid, missing, duplicate, late, mixed-source data prevent usable dataset |
| `data.lineage` | Immutable record sidecars/catalogs, raw digest and transformation evidence | Carry existing catalog and full validation with pipeline result | Strict v2 normalized records | Inspectable normalized-to-raw binding; unknown stays unknown |
| `data.readiness` | Quality, five-year coverage, coherent offline assessment and evidence | Reuse quality report; summarize requested-window dimensions without claiming five-year acceptance | Strict validation and explicit sessions | PASS/FAIL/UNKNOWN remains explicit; real readiness NOT_READY |
| `data.panel` | Canonical Daily assembly, duplicate/series/gap checks and content digest | Invoke only after acquisition/validation/quality gates pass | Typed accepted v2 rows and caller sessions | Stable deterministic panel, no gap filling or future rows |
| `features`, `forecasting`, `research` | Causal features/context, labels, temporal datasets and EDA already implemented | No reimplementation; preserve compatible panel output and regression | `DailyPanel` | Existing Phase 1 contracts/tests retained |
| Storage/versioning | Immutable in-memory snapshots/dataset digests; no dataset persistence engine | Minimal append-only per-instance run and dataset-version accounting | Explicit run/dataset/version IDs | No overwritten run/version; deterministic evidence; no filesystem storage |

Strict validation intentionally requires the approved 10 stocks and 6 indices.
A narrower acquisition request remains representable, but missing required
instruments/sessions prevent successful full-scope assembly. No ignored strict
errors, fake calendar or manufactured five-year history will be used to produce
PASS. Stock currency remains VND; normalized index currency remains None under
the existing v2 contract. Market timezone is Asia/Ho_Chi_Minh, known output clocks
are UTC, and frequency/horizon remain Daily/one next supplied session.

## 2. Implementation plan and dependency order

1. Add `src/asm_ml/data/pipeline.py` only for orchestration, execution snapshots,
   request-window quality summary and process-local append-only run/version
   accounting. Reuse existing provider contracts, strict validator, quality
   report, `DailyPanel` and canonical digests. Accept injected providers only;
   declare SYNTHETIC evidence explicitly and reject other origins before dispatch.
   No provider construction, credential/environment loading, I/O, training,
   inference or acceptance promotion in the entrypoint.
2. Add a deterministic shared fixture in `tests/unit/pipeline_fixtures.py` and
   focused `tests/unit/test_daily_pipeline.py`; cover acquisition/status/error,
   raw fidelity, strict rejection, provenance/lineage, missing sessions/cutoff,
   quality UNKNOWN and immutable run/version accounting.
3. Add `tests/contract/test_daily_pipeline_contracts.py` and
   `tests/integration/test_daily_pipeline_offline.py` for boundary/whole-flow
   verification. No live integration method or protected fixture is selected.
4. Run focused tests, then one reviewed explicit Phase 1 regression selection
   with existing firewall, plugin autoload/cache/logging disabled, `-B -W error`,
   external temporary fixtures and new-run JUnit output. Review source before
   selecting tests; do not weaken guards/assertions.
5. Run bounded AST/trailing-whitespace and Git diff/status checks. Update this
   same report with actual commands/counts/exits and acceptance outcomes. Add
   only a minimal README link/status note if needed for discoverability and to
   distinguish this authorization from the historical Phase 2-not-started text.

Planned public boundary: `DailyPipelineRequest` with explicit run/dataset/version,
`DailyMarketRequest` and SYNTHETIC origin; `DailyDataPipeline(provider, policy)`
with `execute(request, metadata=..., exceptions=...)`; immutable
`DailyPipelineResult` with status, safe error codes, original batch/strict result,
quality, optional panel, request/input/result digests and summary. Repeated IDs
or dataset versions must fail before another acquisition. Exceptions omitted
from review stay unknown, as in the current quality contract.

The minimal storage proposal is an **in-memory execution/version catalog only**,
consistent with the current architecture. No database, file writer, scheduler,
broker or persistent history is being introduced. It cannot promise durability,
shared state across processes, verified external origin or real data readiness.

## 3. Milestones and changed files

| Milestone | Status | Source/tests and evidence |
|---|---|---|
| Audit and GAP analysis | COMPLETE (read-only) | Findings and plan above; no tests executed during audit |
| Orchestration and focused tests | COMPLETE | New module + fixture/unit tests; included in the focused 65-case run below |
| Contract/offline integration | COMPLETE | New contract and offline integration files; included in the same focused run |
| Regression, static/diff verification and handoff | COMPLETE (offline) | 2,804 passed, 0 failed/errors/skipped, exit 0; static/diff checks below |

At the original plan checkpoint, only this report existed and no source/data
had been modified. Implementation changes are listed at the milestone below.

## 4. Verification and acceptance

At the pre-implementation plan checkpoint these criteria were NOT_RUN.
Current-run acceptance evidence and the final offline conclusion are recorded
in section 8; no historical test result substitutes for a current result.

## 5. Data Readiness and unresolved boundaries

Real Data Readiness remains **NOT_READY**; selected_provider_id remains **null**;
real_readiness_eligible remains **false**; real dataset acceptance remains
**NOT_VERIFIABLE**; production runtime remains **BLOCKED**. Phase 1 remains
**PARTIAL**. Existing public interface/readiness governance gates are not changed
by the Owner's separate offline Phase 2 software authorization.

B7 real transport bounds, B9 permission/Owner evidence, B10 full mapping/calendar,
B11 units/adjustment/availability and B12 five-year real coverage/quality/acceptance
remain unresolved. No real provider, network/DNS, credentials, `.env`, protected
data, real-data training/inference or Git staging/history operation is part of this work.

## 6. Implementation milestone — 2026-12-04T20:10:55+07:00

Created: `src/asm_ml/data/pipeline.py`, `tests/unit/pipeline_fixtures.py`,
`tests/unit/test_daily_pipeline.py`, `tests/contract/test_daily_pipeline_contracts.py`,
`tests/integration/test_daily_pipeline_offline.py`, and this sole report.
Modified: `README.md` only to link this report and clarify the Owner's new offline
authorization; no API/runtime governance fields or old source contracts changed.
Deleted: none. No additional Markdown file was created.

Completed flow: injected `MarketDataProvider` acquisition -> immutable raw batch
and positional metadata -> actual strict v2 normalization/validation -> existing
quality report plus seven requested-window dimensions -> existing `DailyPanel`.
Data is never sorted before strict ordering checks, filled, deduplicated, scaled
implicitly or written to storage. Dataset/version and run IDs are explicit;
per-instance history rejects reuse before another fetch. Output binds request,
context (policy/metadata/exception review), acquired batch, validation and panel
with separate canonical digests. Input origin is a caller assertion and not a
license or cryptographic proof of synthetic origin.

Review corrected two defects in the new source before tests: successful results
now reconcile request/batch/validation/canonical panel and digest refs; malformed
nested metadata and caller-owned universe lists are detached before history is
recorded. Six contract cases cover those defects. No Phase 1 assertion, contract,
guard or existing implementation was weakened.

Focused run: **65 passed, 0 failed, 0 errors, 0 skipped, exit 0**, **3.14s**.
By file (one selection, not additional totals): `{'test_daily_pipeline': 46, 'test_daily_pipeline_contracts': 11, 'test_daily_pipeline_offline': 8}`.
Start: `2026-12-04T20:09:08.7905442+07:00`; end: `2026-12-04T20:09:12.3098315+07:00`.
Static convention: **135 Python files**, **0 AST errors**,
**0 trailing-whitespace errors**, **exit 0**. No configured
Ruff/Black/mypy formatter/linter exists; these tools are NOT_RUN, not installed.

At that milestone the 61-target explicit regression was still RUNNING (now completed below). There is
no Phase 2 completion claim until it and final diff/document checks have output.
The focused count will not be added to the full regression count.

Current evidence is external to the repository: `C:\Users\Admin\AppData\Local\Temp\asm-phase2-daily-20261204-947361e4bf454a668061fc12a1721aea`
(`focused-output.txt`, `focused-junit.xml`, `focused-execution.json`,
`static-selection.txt`, `static-summary.json`, `regression-selection.txt`).

## 7. Pipeline usage and verification commands

The single Python entrypoint is `asm_ml.data.pipeline.DailyDataPipeline.execute`.
There is no new route, CLI, service, scheduler or implicit config/provider loader.
Supply an already constructed **synthetic/mock** `MarketDataProvider`, a strict
`SecurityValidationPolicy`, positional `SecurityRecordMetadata`, explicit dates,
and reviewed exception input. Never pass a live adapter under a synthetic label.
The provider boundary remains responsible for its operational limits; injecting
an adapter is not approval or evidence of real transport safety.

```python
from asm_ml.data.pipeline import DailyDataPipeline, DailyPipelineRequest, PipelineStatus
from asm_ml.data.providers import DailyMarketRequest

# synthetic_provider, strict_policy and positional_metadata are explicit
# caller-supplied in-memory fixture objects; no file/env/provider discovery.
pipeline = DailyDataPipeline(provider=synthetic_provider, policy=strict_policy)
request = DailyPipelineRequest(
    run_id="synthetic-daily-run-001",
    dataset_id="synthetic-daily",
    dataset_version="1",
    acquisition=DailyMarketRequest(
        tickers=tuple(strict_policy.universe.all_tickers),
        start_date=explicit_start_date,
        end_date=explicit_end_date,
        max_records=10000,
    ),
)
result = pipeline.execute(request, metadata=positional_metadata, exceptions=())
if result.status is PipelineStatus.SUCCEEDED:
    panel = result.panel  # existing DailyPanel for downstream features/datasets
summary = result.summary  # bounded metadata; no raw provider payload
```

`exceptions=()` declares that the caller reviewed an empty exception set;
`None` preserves UNKNOWN and blocks assembly. Explicit sessions must cover the
strict full16 scope. No production defaults fill missing calendar, timestamp,
units, exchange or mapping facts. Every attempt records a new run/version in the
same pipeline instance; reuse is rejected even when an earlier attempt failed.
A fresh process has no history: this is neither persistence nor shared state.
Request, context (policy/metadata/exception review), acquired input, panel and
result digests are distinct. Hashing supplied values does not prove origin,
provider permission or real five-year completeness. The timezone resolver is an
explicit trusted callable excluded by the existing canonical evidence contract;
its implementation is not independently version-verified by this pipeline.

Exact focused command used (PowerShell, run from `E:\ASM_MachineLearning`):

```powershell
$asmPhase2Run = 'C:\Users\Admin\AppData\Local\Temp\asm-phase2-daily-20261204-947361e4bf454a668061fc12a1721aea'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
& 'E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest -c 'E:\ASM_MachineLearning\pyproject.toml' --rootdir='E:\ASM_MachineLearning\tests' --confcutdir='E:\ASM_MachineLearning\tests' --capture=sys -p no:cacheprovider -p no:logging --basetemp (Join-Path $asmPhase2Run 'focused-fixtures') --junitxml (Join-Path $asmPhase2Run 'focused-junit.xml') 'E:\ASM_MachineLearning\tests\unit\test_daily_pipeline.py' 'E:\ASM_MachineLearning\tests\contract\test_daily_pipeline_contracts.py' 'E:\ASM_MachineLearning\tests\integration\test_daily_pipeline_offline.py' -q -rs 2>&1 | Tee-Object -FilePath (Join-Path $asmPhase2Run 'focused-output.txt')
$asmTestExit = $LASTEXITCODE
```

Exact regression selection and invocation used:

```powershell
$asmRegressionSelection = @(
    Get-ChildItem -LiteralPath 'E:\ASM_MachineLearning\tests\unit' -File -Filter 'test_*.py' | Sort-Object Name | ForEach-Object FullName
    Get-ChildItem -LiteralPath 'E:\ASM_MachineLearning\tests\contract' -File -Filter 'test_*.py' | Sort-Object Name | ForEach-Object FullName
    Get-ChildItem -LiteralPath 'E:\ASM_MachineLearning\tests\framework' -File -Filter 'test_*.py' | Sort-Object Name | ForEach-Object FullName
    'E:\ASM_MachineLearning\tests\integration\test_dnse_api.py::TestDNSELiveGateOffline'
    'E:\ASM_MachineLearning\tests\integration\test_daily_pipeline_offline.py'
)
& 'E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest -c 'E:\ASM_MachineLearning\pyproject.toml' --rootdir='E:\ASM_MachineLearning\tests' --confcutdir='E:\ASM_MachineLearning\tests' --capture=sys -p no:cacheprovider -p no:logging --basetemp (Join-Path $asmPhase2Run 'regression-fixtures') --junitxml (Join-Path $asmPhase2Run 'regression-junit.xml') @asmRegressionSelection -q -rs 2>&1 | Tee-Object -FilePath (Join-Path $asmPhase2Run 'regression-output.txt')
$asmTestExit = $LASTEXITCODE
```

Only the named offline class is selected from the mixed DNSE integration module;
its live smoke function is NOT_RUN. Existing synthetic model tests run solely
for Phase 1 regression, not as a new training/model development milestone.
No real training, inference, transport, provider permission, five-year dataset,
artifact acceptance, deployment or production behavior is verified.

Static invocation used `rg --files --hidden --no-ignore src tests scripts` with
`*.py`, cache/credential-name exclusions, saving `static-selection.txt`; the
explicit selection was piped to the existing interpreter with `-B -` for stdlib
`tokenize.open`, `ast.parse` and line-ending spaces/tabs checks. It did not import
or execute those Python files, scan a data directory or generate bytecode.

## 8. Final verification and acceptance — 2026-12-04T20:18:35+07:00

**Phase 2 Daily Pipeline offline implementation: PASS.** This is completion of
the authorized synthetic software scope, not real-data acceptance, deployment,
provider approval or a promotion of the existing governance/runtime gates.
Owner review/acceptance remains a human decision; no Git commit or push was made.

| Current-run check | Result | Exit code |
|---|---|---|
| Focused pipeline unit/contract/offline integration | 65 passed; 0 failed, 0 errors, 0 skipped; 3.14s | 0 |
| Single combined reviewed regression, 61 explicit targets | **2,804 passed; 0 failed, 0 errors, 0 skipped; 471.66s** | **0** |
| AST + trailing spaces/tabs, bounded `src`/`tests`/`scripts` selection | 135 Python files; 0 AST errors, 0 whitespace errors | 0 |
| Bounded tracked `git diff --check` | No whitespace errors; README LF-to-CRLF warning only | 0 |
| Established contracts/policies/firewall diff verification | No changes in the explicit protected source/config/governance boundaries listed below | 0 |

Regression start: `2026-12-04T20:09:38.5152098+07:00`; end: `2026-12-04T20:17:31.9690502+07:00`.
JUnit directly confirms **65 new pipeline cases and 2,739 existing cases in this
same invocation**. The focused 65-case count is included in 2,804; it is not
added again. All three optional framework files executed without skips in this
existing environment. No dependency was installed, upgraded or removed.

The tracked boundary check used `git diff --exit-code --no-ext-diff --no-textconv`
on `AGENTS.md`, `PROJECT_ARCHITECTURE.md`, `pyproject.toml`, `configs`,
`tests/conftest.py`, existing data contracts/provenance/providers/validation/
lineage/panel/readiness, features, forecasting and research. Its exit 0 confirms
these established files were not modified. README contains only the minimal
new offline authorization/report link. Historical untracked runtime evidence
files remain untouched and are not evidence for this result.

Because new files are untracked, their full contents were additionally checked
with `git diff --no-index --check --no-ext-diff --no-textconv -- /dev/null <file>`
for each of the six new files. Git no-index returns 1 for added-file differences
even when whitespace is clean. The initial report check returned 3 and identified
two trailing-space Markdown hard breaks; only those report spaces were removed.
The final check output is retained externally and was inspected for whitespace
errors; LF-to-CRLF warnings were not normalized in unrelated Owner files.

Actual tracked Git commands (bounded allowlist; no data, credentials or local
environments in the scan):

```powershell
$asmGitPaths = @('AGENTS.md','PROJECT_ARCHITECTURE.md','README.md','README_SKILLS.md','pyproject.toml','Dockerfile','compose.yaml','.dockerignore','.gitignore','src','tests','configs','docs','scripts','licenses','.agents','.vscode')
git --no-optional-locks -c core.fsmonitor=false -c core.untrackedCache=false diff --check --no-ext-diff --no-textconv -- @asmGitPaths
git --no-optional-locks -c core.fsmonitor=false -c core.untrackedCache=false status --short --untracked-files=all -- @asmGitPaths
```

### Acceptance criteria (offline evidence only)

| Criterion | Outcome and evidence |
|---|---|
| Synthetic/mock Daily execution | PASS: injected in-memory provider, no factory/config/environment I/O contract test |
| Acquisition through dataset assembly | PASS: real strict normalization, quality report and DailyPanel in offline E2E |
| Existing Data Contract compliance | PASS: v2 normalized rows and existing Phase 1 regression retained |
| Strict validation | PASS: invalid OHLC/numeric/missing/duplicate/order/identity/cutoff cases rejected |
| Provenance and lineage | PASS: exact raw IDs/digests, full17 identity and source clocks retained; event_time not invented |
| Accurate quality dimensions | PASS: seven PASS/FAIL/UNKNOWN dimensions, accepted/raw/quarantine accounting; unknown review blocks assembly |
| Missing sessions | PASS: explicit per-symbol calendars; missing accepted sessions reported, no fill or bridging |
| Temporal/isolation integrity | PASS: late retrieval/availability rejected, independent symbol sessions and existing causal/purge regression |
| Error handling | PASS: unavailable preflight, AVAILABLE empty rejection, stable sanitized error codes and scope/limit checks |
| Offline E2E | PASS: 8 integration cases within the focused/combined runs |
| Test Firewall preserved | PASS: unchanged conftest, existing isolation tests in the combined regression; no real protected-path probe |
| No unauthorized live request | PASS within reviewed execution: fake provider only, firewall guarded imports/tests, no real API/network/DNS |
| Provider permission unchanged | PASS: registry/config/provider implementations unchanged, provider null and real runtime still blocked |
| Documentation | PASS: this sole Phase 2 report contains audit/plan/milestones/architecture/usage/results/limits; minimal README link |
| Phase 1 compatibility | PASS: 2,739 existing test cases in the same combined run |

### Final changed-file inventory

Created (6 files):
- `src/asm_ml/data/pipeline.py`
- `tests/unit/pipeline_fixtures.py`
- `tests/unit/test_daily_pipeline.py`
- `tests/contract/test_daily_pipeline_contracts.py`
- `tests/integration/test_daily_pipeline_offline.py`
- `docs/PHASE_2_REPORT.md` (the only new Markdown file)

Modified (1): `README.md` (minimal status/link correction). Deleted: none.
The prior 14 untracked runtime-verification evidence paths remain present;
bounded status contains 1 tracked modification, 20 untracked paths, 0 staged.
No Owner change was reverted, overwritten, staged or committed.

### Remaining boundaries and conclusion

Real provider permission/transport, full16 real mapping/calendar/unit/adjustment/
availability, actual five-year coverage, market dataset acceptance, durable or
multi-process history, real training/inference, accepted artifacts and production
are **NOT_RUN / NOT_VERIFIABLE / BLOCKED as applicable**. B7 and B9–B12 remain open.
The short synthetic calendar demonstrates software behavior, not five-year market
coverage. Input origin, metadata/finality/calendar facts and exception review are
caller declarations; they are not converted into independent real evidence.

Real Data Readiness = **NOT_READY**; selected_provider_id = **null**;
real_readiness_eligible = **false**; Real dataset acceptance = **NOT_VERIFIABLE**;
Production runtime = **BLOCKED**; Phase 1 = **PARTIAL**. Existing interface and
readiness `phase_2 = NO` governance fields remain unchanged. The separate result
here is **offline Daily Pipeline software verified**, not a real-data gate change.

No additional feature work is required or proposed by this report. No extra
Markdown, backend/API, provider, model, database/storage engine, dependency,
Intraday or News implementation was added. No real data, `.env` or actual
credentials were used; no `data/` or Test Firewall content was accessed; no Git
staging/history mutation occurred.

External current-run evidence: `regression-output.txt`, `regression-junit.xml`,
`regression-execution.json`, `regression-selection.txt`, focused/static evidence,
`tracked-diff-check.txt`, `tracked-git-summary.json`, `git-status.txt`,
`untracked-diff-check-initial.json` and final added-file/document verification
output in `C:\Users\Admin\AppData\Local\Temp\asm-phase2-daily-20261204-947361e4bf454a668061fc12a1721aea`. These are local evidence files, not a new Markdown report.
