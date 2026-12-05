# Phase 5 — Intraday Market Data

**Date:** 2026-12-05 (Asia/Bangkok).
**Status: OFFLINE IMPLEMENTATION VERIFIED — formal Owner acceptance pending.**
**Scope:** Owner-authorized offline/synthetic foundation only. This is the sole
official Phase 5 Markdown report; no readiness or production gate is opened.

## 1. Executive Summary

Implemented synthetic raw Intraday input -> normalization -> validation/quality
-> causal Intraday features -> provisional dataset contract. Latest outcomes for
**626 unique selected tests: 626 passed, 0 failed, 0 errors, 0 skipped**. This
comprises 239 Phase 5 tests and 387 reviewed regression tests. Repeated runs are
not added to the unique count. Static/import/preservation checks passed.

No live source, scheduler, model training, API/UI or integration into Daily
inference is allowed. Software verification does not close governance phases or
constitute production/data acceptance. The earlier report referred to 12 Owner
acceptance criteria without recording their original wording; their exact formal
mapping remains unverified. Section 13 identifies the verified scope explicitly.

### Repository and resume checkpoint

- Root: `E:\ASM_MachineLearning`; branch: `main`.
- HEAD: `ef128793f5c9c1220c8c2d294794bf4b6f8da250`; no commit/push performed.
- Scoped Git status: 2 preexisting tracked modifications, 56 untracked files,
  no staged changes/deletions in the checked scope. Of the untracked files,
  38 predate Phase 5 and 18 belong to Phase 5.
- Preexisting tracked modifications: `README.md` and
  `src/asm_ml/forecasting/training.py`; preserved exactly as entered.
- Status was deliberately limited to explicit source/test/docs/config/script/
  license/skill paths and known root files. Protected data, credentials and
  unrelated data-bearing directories were not inspected for Git completeness.
- Original status is retained at the external evidence root below in
  `entry-status.txt` (40 lines). Current status contains exactly those 40 lines
  plus the 18 new files listed in section 6; no original status line disappeared.
- At the resume checkpoint, eight new source modules, eight test/helper files
  and this report existed; `pipeline.py` was missing. The report said tests
  `NOT_RUN`, static/regression `PENDING`. Only the baseline/status files existed
  in its declared external evidence directory. No earlier Phase 5 pass count
  or test command could be recovered; no historical result is invented here.
- Continuation implemented the missing pipeline, reviewed the existing new
  modules, fixed native-resolution/error-boundary gaps, and executed the tests
  and checks recorded below. Completed implementation was not recreated.

External evidence root, referenced as `$phase5Evidence` below:

`C:\Users\Admin\AppData\Local\Temp\asm-phase5-intraday-b7ec496d7a2f44dda1c3c7542e2738a4`

## 2. Initial Repository Audit

Read current AGENTS, architecture, Phase 1–4 reports, configuration, existing
Intraday contracts/tests, Daily provider/validation/pipeline, provenance/lineage,
core errors, canonical evidence and pytest pre-collection guard. Applied local
data-validation and pytest-engineering skills. Source confirms Python3.12.10,
pytest9.2.0 and existing Asia/Ho_Chi_Minh timezone support; no install is required.

Entry contains prior README/training.py modifications and earlier untracked
deliverables. All are preserved. A SHA-256 baseline of 217 existing allowlisted
source/test/config/document files is retained outside the repository at
`C:\Users\Admin\AppData\Local\Temp\asm-phase5-intraday-b7ec496d7a2f44dda1c3c7542e2738a4`.
No historical data, credentials or environment file is included.

## 3. Existing Architecture & GAP Analysis

| Existing evidence | GAP/action |
|---|---|
| Closed-only IntradayCandle, 1m/5m interval, independent horizon and snapshot | Reuse exact existing types; add raw/status/provenance/batch boundaries |
| Legacy snapshot uses candle-end age | Add separate availability/event-age policy without changing old behavior |
| Caller-supplied session anchors and starts | Add explicit synthetic session/segments/breaks calendar abstraction |
| Generic RawMarketRecord, ProviderProvenance, RecordLineage and typed errors | Compose them; do not reuse Daily date-keyed lineage catalog for multiple bars |
| Daily fetch_daily/date-only validator/pipeline | Reuse pure primitives/patterns, not Daily requests/labels/features |
| No Intraday normalization/quality/features/dataset path | Add in-memory modules and synthetic tests, with per-row causal cutoffs |

The historical Phase5 roadmap also describes live verification, collectors,
scheduling, storage and model training. The latest Owner request narrows this
execution to the offline foundation. Those broader roadmap capabilities remain
unimplemented/BLOCKED, and the roadmap is not rewritten.

## 4. Approved Scope

In-memory plan established after read-only audit and before implementation:

1. Add schema, provider, calendar, freshness, normalization and validation modules,
   composing existing types and retaining immutable raw evidence.
2. Add features, provisional horizon/dataset contracts and pipeline orchestration.
   Require explicit per-row cutoffs; never bridge missing bars or segment breaks.
3. Add separate synthetic fixtures and unit/contract/integration tests; retain
   existing isolation and every Phase1–4 file unchanged.
4. Run focused tests and reviewed regression, static/import/whitespace/preservation
   checks and reconcile unique JUnit identities. Record all outcomes here.

Only new Intraday modules, new tests and this report may be written. No network,
DNS/HTTP, real provider, credentials/.env, historical/Test data, dependency change,
Intraday model, API/dashboard, real scheduler/service, commit/push or phase advance.

## 5. Implementation Details

Implementation complete for the retained offline scope. Defined semantics:
event_time is candle start;
end_time is explicitly supplied completion; UTC storage and Vietnam session date;
freshness gates both availability age and candle-end age, never retrieval refresh.
Returns/windows reset at breaks/gaps. Native5m cannot supply return_1m or five
one-minute-return volatility. Missing features retain None and reason codes.
session_progress uses declared active duration excluding breaks. Market context
is opt-in, exact interval/session/time and known by each stock row's cutoff.
Horizon is explicit/configurable/provisional; labels/models are not computed.

The independent provider/calendar ports are caller-injected trusted fixture
dependencies. The pipeline checks SYNTHETIC evidence, provider identity/status,
session scope, feature cutoffs and horizon interval before fetching. Returned
batches are validated afresh; it does not accept a caller's prebuilt quality
report as executed evidence. REJECTED/QUARANTINED quality stops the path before
features/datasets. Provider timeout/unavailability and unexpected failures have
explicit safe codes. Unknown calendar/provider error details are suppressed.
Results are immutable and bind run/request/batch/quality/features/dataset digests.

Native source resolution must equal the requested 1m/5m interval. No aggregation
or resampling is implemented, so a 5m/unknown source cannot masquerade as native
1m data. Original raw payload, source identity, clocks and lineage stay retained.

Architecture decisions and reasons:

- Reuse existing IntradayCandle/CandleInterval/IntradayHorizon objects and legacy
  exports unchanged, avoiding duplicate candle contracts and import breakage.
- Compose RawMarketRecord, ProviderProvenance and RecordLineage; avoid the Daily
  date-keyed catalog because multiple bars share a trading date.
- Keep freshness additive: existing snapshot behavior remains unchanged; the new
  policy checks both availability age and candle-end age. New retrieval cannot
  make an old candle fresh.
- Use explicit synthetic sessions/segments and UTC instants with Vietnam session
  dates. Calendar digests bind declarations; they do not verify exchange facts.
- Require a decision cutoff for every stock row; retain only dependencies known
  by that cutoff, including retrieval/availability/finalization clocks. Windows
  reset at breaks and never bridge missing bars or change source identity.
- Keep None plus reason codes for unavailable features, distinct from observed
  zero. Native5m cannot fabricate 1m returns or five 1m-return volatility.
- Keep Intraday feature/horizon/dataset namespaces independent of Daily. Dataset
  rows remain unlabeled and provisional; no outcome calculation or model work.
- Use existing stdlib/runtime packages and in-memory orchestration; no dependency,
  infrastructure, storage, scheduler or framework addition is necessary.

## 6. Files Created / Modified / Deleted

All paths below are relative to the repository root. **18 Phase 5 files created;
0 preexisting files modified/deleted.** Files already new at resume were continued
in place; the report was updated in place. No second Phase 5 Markdown report was
created. The entry baseline in section 8 distinguishes preexisting untracked work
from Phase 5 work.

| New file | Main responsibility |
|---|---|
| `src/asm_ml/intraday/schema.py` | Immutable raw/provenance/request/batch/normalized/quality contracts and bindings |
| `src/asm_ml/intraday/calendar.py` | Explicit sessions, segments/breaks, closed grids and active progress |
| `src/asm_ml/intraday/freshness.py` | Separate event-end/availability freshness and explicit stale reasons |
| `src/asm_ml/intraday/provider.py` | Abstract independent injected Intraday provider port; no real adapter |
| `src/asm_ml/intraday/normalization.py` | Canonical representations, native resolution, raw/source/session checks |
| `src/asm_ml/intraday/validation.py` | Retained outcomes, duplicates/order/gaps/clocks/freshness; no repair/fallback |
| `src/asm_ml/intraday/features.py` | Seven causal features, exact optional index context, nullable reasoned output |
| `src/asm_ml/intraday/datasets.py` | Configurable provisional horizon and explicitly unlabeled bound dataset |
| `src/asm_ml/intraday/pipeline.py` | Gate -> fetch fixture -> validate -> features -> dataset, safe statuses/errors |
| `tests/unit/intraday_fixtures.py` | Generated raw/session/provider fixtures independent of historical data |
| `tests/unit/test_intraday_market_data.py` | Raw/normalization/provenance/quality/causality/resolution behavior |
| `tests/unit/test_intraday_calendar.py` | Session/grid/break/clock contract behavior |
| `tests/unit/test_intraday_freshness.py` | Fresh/stale/unknown/future clocks and retrieval not refreshing event age |
| `tests/unit/test_intraday_features.py` | Hand calculations, cutoffs, windows, zeros, 5m limitations and index context |
| `tests/unit/test_intraday_dataset.py` | Provisional target, no computed labels, interval/schema/digest isolation |
| `tests/contract/test_intraday_pipeline_contracts.py` | Immutable workflow, no external/config/model operations, legacy identities |
| `tests/integration/test_intraday_pipeline_offline.py` | End-to-end 1m/5m plus blocked/rejected/quarantined/provider failures |
| `docs/PHASE_5_REPORT.md` | Sole official report and continuation checkpoint |

Preexisting untracked deliverables preserved include Phase 2–4 reports, runtime
verification evidence, Daily pipeline/modeling/artifact/inference modules and
their tests. Neither this task nor its checks rewrote them.

## 7. Test Results

At the earlier audit/plan checkpoint tests were NOT_RUN. These are the actual
continuation runs; all use the existing `.venv-interfaces` Python 3.12.10 and
pytest 9.2.0 with warnings treated as errors:

| Run directory under external evidence root | Pass | Fail | Error | Skip | Exit | Duration |
|---|---:|---:|---:|---:|---:|---:|
| `focused-20261205-01` | 236 | 3 | 0 | 0 | 1 | 46.56s |
| `focused-20261205-02` | 239 | 0 | 0 | 0 | 0 | 41.93s |
| `regression-20261205-01` | 387 | 0 | 0 | 0 | 0 | 7.63s |

Each directory retains `pytest-output.txt` and `junit.xml`; external fixtures use
its `fixtures` child. `verification-summary.json` reconciles the latest result for
each JUnit `(classname, name)` pair, with no duplicate identity within a run.
**626 unique tests have latest PASS; unresolved failures/errors/skips: 0.**
The repeated focused run replaces earlier outcomes rather than adding 239 tests.
This is the selected synthetic/regression scope, not the entire repository suite.

Initial failures (all repaired and verified by the second full focused run):

- `test_pipeline_rejects_bad_raw_without_constructing_feature_or_dataset`
- `test_pipeline_quarantines_missing_intervals_without_filling_or_model_fallback`
- `test_open_raw_candle_cannot_supply_final_close_to_features`

Cause: new pipeline code compared severity values to uppercase `"ERROR"`, while
the reused enum has lowercase `"error"`; an empty error-code tuple caused the
result contract to fall back to FAILED. Fixed by comparing `Severity.ERROR`
directly. Assertions were retained. No failing test was excluded or skipped.

Complete PowerShell command template and the exact three run selections used:

```powershell
Set-Location -LiteralPath 'E:\ASM_MachineLearning'
$phase5Evidence = 'C:\Users\Admin\AppData\Local\Temp\asm-phase5-intraday-b7ec496d7a2f44dda1c3c7542e2738a4'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue

$phase5Focused = @(
  'tests/unit/test_intraday_calendar.py'
  'tests/unit/test_intraday_freshness.py'
  'tests/unit/test_intraday_market_data.py'
  'tests/unit/test_intraday_features.py'
  'tests/unit/test_intraday_dataset.py'
  'tests/contract/test_intraday_pipeline_contracts.py'
  'tests/integration/test_intraday_pipeline_offline.py'
)
$phase5Regression = @(
  'tests/unit/test_intraday_contracts.py'
  'tests/unit/test_provenance.py'
  'tests/unit/test_validation.py'
  'tests/unit/test_isolation.py'
  'tests/unit/test_daily_pipeline.py'
  'tests/unit/test_inference_governance.py'
  'tests/contract/test_record_lineage.py'
  'tests/contract/test_daily_pipeline_contracts.py'
  'tests/integration/test_daily_pipeline_offline.py'
)

# Exact run-directory/selection pairs executed, in order of dispatch:
# focused-20261205-01    $phase5Focused    (before the severity fix)
# focused-20261205-02    $phase5Focused    (after the severity fix)
# regression-20261205-01 $phase5Regression
# The last two ran independently against the same final Python sources.
# This block documents commands already executed; use a NEW directory if
# changed code later requires rerunning. Do not recreate completed runs.

# For each executed pair, $phase5Run was its absolute external directory and
# $phase5Selection its explicit list above. The exact invocation was:
New-Item -ItemType Directory -Path $phase5Run -ErrorAction Stop | Out-Null
& '.\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest `
  -c 'E:\ASM_MachineLearning\pyproject.toml' `
  --rootdir 'E:\ASM_MachineLearning\tests' `
  --confcutdir 'E:\ASM_MachineLearning\tests' `
  --capture=sys -p no:cacheprovider -p no:logging `
  --basetemp (Join-Path $phase5Run 'fixtures') `
  --junitxml (Join-Path $phase5Run 'junit.xml') `
  @phase5Selection -q -rs 2>&1 |
  Tee-Object -FilePath (Join-Path $phase5Run 'pytest-output.txt')
# Shell process returned $LASTEXITCODE unchanged.
```

## 8. Static and Regression Verification

Completed against final Python sources:

- Reviewed regression: 387 passed in the nine explicit files in section 7;
  legacy Intraday imports/types, shared provenance/raw/lineage, Daily pipeline
  behavior and blocked inference governance remain covered.
- AST parse and whitespace checks: PASS for the nine new source modules and
  eight new test/helper files (17 Python files), with no trailing whitespace,
  tabs or missing final newlines.
- Import smoke: PASS for all nine new Intraday modules, using `python -B -`
  with the unchanged `tests/conftest.py` audit hook installed before imports.
- Import boundary inspection: no network/subprocess/model/Daily feature/serving/
  API/MCP dependencies in new source. Shared data primitives remain reused.
- Actual static output is retained in external `static-output.txt` (exit 0).
- Scoped `git diff --check` exited 0. Git printed an existing README LF-to-CRLF
  warning; README content was not changed by Phase 5. Untracked new Python files
  are covered by the explicit whitespace/AST check rather than Git diff alone.
- Rehashed only the 217 explicit allowlisted files from `entry-baseline.json`:
  **217 unchanged, 0 changed**. No protected/historical data was hashed or probed.
  An initial verification-helper path rule rejected the legitimate
  `src/asm_ml/data/` path before reading it; correcting that overbroad lexical
  rule to the explicit safe-root allowlist allowed the successful check. This
  was a verification-helper failure, not a source/test failure or data probe.
- Scoped status comparison: 40 original lines retained, exactly 18 Phase 5
  untracked additions, no original entry removed. HEAD/branch unchanged.

The Git checks used `-c core.fsmonitor=false -c core.untrackedCache=false
--no-optional-locks`, with explicit path arguments only:

```powershell
$phase5GitPaths = @('src','tests','docs','configs','scripts','licenses','.agents',
  'AGENTS.md','PROJECT_ARCHITECTURE.md','README.md','README_SKILLS.md',
  'pyproject.toml','.gitignore','.dockerignore','compose.yaml','Dockerfile','.env.example')
git -c core.fsmonitor=false -c core.untrackedCache=false --no-optional-locks diff --check -- @phase5GitPaths
git -c core.fsmonitor=false -c core.untrackedCache=false --no-optional-locks status --short --untracked-files=all -- @phase5GitPaths
```

## 9. Test Firewall Verification

Existing guard remains unchanged. Exploration uses explicit safe source/test/docs/
config paths only. No protected-content probe, root recursion or historical data
access occurred. Synthetic tests used disabled plugins/cache/logging, explicit
test paths, bytecode disabled and external temporary fixtures/JUnit/output.
The unchanged guard was active before collection and blocks data/results/logs/
artifacts, repository writes/root discovery, recursive discovery, subprocesses
and network/DNS. Negative isolation tests use lexical/monkeypatched rejection;
they do not test the firewall by touching actual protected content.
The existing guard documents its Python-level scope; it is not an OS sandbox
for hostile native code. Injected synthetic providers remain trusted test doubles.

## 10. Data Readiness & Production Readiness

Data Readiness NOT_READY; Phase1 PARTIAL; governance Phase2 NO; provider selection
null; real_readiness_eligible false; real dataset acceptance NOT_VERIFIABLE;
Production BLOCKED. Offline software evidence cannot promote these gates.

## 11. Known Limitations

All provider identities, calendar sessions, units and clocks are supplied fixture
assertions, not independently verified permission or production market facts.
Horizon remains provisional. No live transport, durable store, production calendar,
Intraday training/inference or Daily routing is implemented. SYNTHETIC declarations
and content digests do not independently authenticate provider permission,
exchange facts or production evidence. No real source has been selected.

Public quality constructors validate structural/digest consistency; the supported
pipeline obtains quality only by executing the validator on its actual batch.
Callers must not present arbitrarily constructed reports/digests as independent
proof of source validation or permission.

## 12. NOT_RUN

Live providers/network/DNS/HTTP, credentials, real/historical/Test datasets,
Intraday training/evaluation, production services/scheduler/API/UI and dependencies.
No broad repository test suite, real DNSE smoke test, coverage-plugin discovery,
build/deploy, Daily/Intraday model execution or additional dependency operation
was run. Those actions are outside this offline scope or lack a safe reviewed
selection. No Test evaluation, tuning, calibration or threshold selection ran.

## 13. Acceptance Criteria Matrix

The previous checkpoint only stated "All12 Owner acceptance criteria" without
their actual text. The following 12 groups are **verification of the retained
scope**, not a reconstructed quotation or formal closure of those missing
criteria. Owner review must confirm any exact original criterion mapping.

| Verified scope group | Actual evidence/outcome |
|---|---|
| 1. Synthetic-only source and bounded request/batch contracts | Phase 5 units/contracts/integration PASS; non-synthetic blocked before fetch |
| 2. Reuse legacy Intraday contracts and isolate Daily path | Legacy type identities, Intraday and Daily regression PASS |
| 3. Raw retention, provenance and lineage | Raw/source/digest/clock tests PASS; no payload overwrite |
| 4. Native 1m/5m normalization | Both end-to-end intervals PASS; mismatched/unknown source resolution quarantined |
| 5. Explicit calendar, sessions, breaks, closed candles | Calendar, missing-grid and open-candle cases PASS; no production calendar claim |
| 6. Temporal validation, duplicates/order, malformed/missing fields | Unit and integration rejection/quarantine cases PASS |
| 7. Availability and event-age freshness | Freshness tests PASS; recent retrieval cannot refresh stale candle age |
| 8. Seven causal features and native-resolution limitations | Hand calculations, warmup, zeros, break reset and 5m limits PASS |
| 9. Exact optional market context and per-row decision clocks | Context and delayed stock/index dependency tests PASS; no future leakage |
| 10. Provisional horizon/dataset with no computed labels/models | Dataset/contracts PASS; targets None, production approval false |
| 11. Orchestration success and explicit failure behavior | Pipeline contracts/integration PASS; safe provider/calendar errors |
| 12. Regression, static checks, preservation and firewall | 387 regression PASS; 17-file AST, 9 imports, 217 baseline files unchanged |

## 14. Final Conclusion

The implemented offline scope has verified software evidence: 239 focused tests,
387 reviewed regression tests and the static/preservation checks above. No known
unresolved failure remains in that selected scope. Formal Owner acceptance of
the original 12 criteria remains PENDING because their exact wording was not
retained in the recoverable checkpoint. This report does not declare overall
Phase 5 acceptance/closure. Data Readiness and Production Readiness remain as
section 10; live/production capabilities remain BLOCKED/NOT_RUN.

## 15. Recommended Next Step

Completed: initial audit/GAP/plan, all nine new source modules, synthetic fixtures,
unit/contract/integration coverage, selected regression, static/import/whitespace,
baseline preservation, unique JUnit reconciliation and this sole official report.
No implementation or verification job remains running.

Exact next step: Owner reviews this report and confirms the original 12-criterion
mapping/acceptance. Until then, retain the verified implementation and evidence;
do not recreate modules, rerun passing tests without a code change/new failure,
or create another Phase 5 report. If a later change is authorized, review the
affected source and run only its justified safe synthetic/regression selection
using a fresh external output directory, updating this same report.

Do not start Phase 6, select a real provider or production horizon, open readiness,
connect real data, install dependencies, commit/push or change preserved files.
