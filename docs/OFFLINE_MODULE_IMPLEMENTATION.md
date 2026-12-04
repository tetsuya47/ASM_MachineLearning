# Offline Module Implementation — ASM_MachineLearning

**Task:** IMPLEMENT ALL REMAINING MODULES, Owner request 2026-12-03
**Scope:** software implementation and isolated synthetic tests only. This task authorizes the offline software work listed below; it does not approve provider access, real-data processing/training, deployment or advancement of governance phases.

**Current interface checkpoint (2026-12-03):** REST, Dashboard and MCP source already existed on resume and were extended in place. See [INTERFACE_IMPLEMENTATION.md](INTERFACE_IMPLEMENTATION.md) for the current source inventory, exact verification results and remaining runtime limits. Earlier framework-pending statements below describe historical checkpoints, not the current source inventory.

**Latest lineage/context completion (2026-12-03):** the interrupted task is now
complete for its offline scope: 17-field versioned lineage, six-index Daily
join, provider import direction and shared-state proposal. One final regression
passed **2324 tests, 0 failed, 0 skipped, 0 warnings**, exit 0, in **227.58s**.
This supersedes the 2201-test checkpoint below. See
[DATA_LINEAGE_MARKET_CONTEXT.md](DATA_LINEAGE_MARKET_CONTEXT.md) for mappings,
join rules, file inventory and remaining limits, and
[RUNTIME_VERIFICATION.md](RUNTIME_VERIFICATION.md) for commands/JUnit evidence.
Shared state remains process-local; real-data and production gates stay blocked.

**Final stabilization (2026-12-03):** one guarded combined regression now reports
**2201 passed, 0 failed, 0 skipped, 0 warnings**, exit 0, with real ASGI,
native AppTest and MCP SDK. Both earlier lifecycle problems are fixed. This
supersedes dependency/runtime-pending and earlier test totals below, which remain
historical records. Full evidence and task file inventory are in
[RUNTIME_VERIFICATION.md](RUNTIME_VERIFICATION.md#final-stabilization-and-architecture-audit--2026-12-03).

## Governance retained

- Data Readiness: NOT_READY.
- Phase 1: PARTIAL; Phase 2: NO.
- selected_provider_id: null.
- Provider permission: NEEDS_PROVIDER_CONFIRMATION.
- Runtime gate: BLOCKED.
- Synthetic evidence is not market performance, dataset acceptance or provider permission.
- No live API/market/news collection, protected data access, credentials, dependency installation or Git staging/commit/push.

## Audit and reuse

Inspected AGENTS.md, PROJECT_ARCHITECTURE.md, README_SKILLS.md, ASM requirements/contracts/source policy/readiness specification, scoped src/tests/configs and relevant repository skills. The modern source package contains config, errors and market-data contracts/provenance/providers/validation/readiness. Explicit checks of target legacy source directories and root Python files found no equivalent implementations to extend for A–M. This is a bounded source audit, not a scan of protected directories.

Reuse FoundationConfig/UniverseConfig, NormalizedDailySecurityRecord v2, ProviderProvenance, ContractError, strict Daily validation, readiness assessment/evidence and existing test isolation. A normalized record alone does not prove accepted/authorized data.

## Dependency evidence

Python 3.12.10 distribution metadata reported NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, joblib 1.6.0, HTTPX 0.29.0, Plotly 7.1.0 and pytest 9.2.0. These are installed metadata observations, not package-import or model-performance proof.

FastAPI, Pydantic/pydantic-core, Starlette, Uvicorn, Streamlit and Python MCP SDK were not installed in the inspected Python environment. Pydantic v2 and analysis dependencies already appear as optional project declarations. No package was installed. Framework execution must be reported separately from tested domain services/adapters; no replacement framework or fake runtime is permitted.

## Ordered implementation record

| Order | Group | Status |
|---|---|---|
| 1 | Repository audit and gap analysis | COMPLETE |
| 2 | A — Daily labels and explicit panel/session contracts | COMPLETE; 35 focused tests passed |
| 3 | C — Causal Daily features | COMPLETE; 146 focused feature tests passed after resumed formula/warm-up review |
| 4 | D — Temporal dataset builder | COMPLETE; 61 focused synthetic tests passed |
| 5 | B — Normalized-input EDA | COMPLETE; 27 focused synthetic tests passed |
| 6 | E/F — sklearn training and evaluation | COMPLETE for fixed synthetic candidates and metrics; final regression recorded below |
| 7 | G — OOF/meta-model/registry | OOF + meta-model + base candidate metadata IMPLEMENTED; production approval/artifact registry remains pending |
| 8 | H — Governed Daily inference | Blocked serving foundation COMPLETE; production inference remains BLOCKED |
| 9 | I — FastAPI adapter/services | Source implemented: shared services, 14 routes and typed schemas; actual framework runtime pending dependencies |
| 10 | J — Streamlit dashboard | Source implemented: five native sections, pagination and request details; actual UI runtime pending Streamlit |
| 11 | K — News foundation | COMPLETE as revision/availability contracts; no source transport or NLP |
| 12 | L — Intraday extension contracts | COMPLETE as candle/horizon/snapshot contracts; no polling or models |
| 13 | M — MCP adapter/tools | Source implemented: 12 bounded tools and SDK v2 adapter; actual SDK runtime/protocol verification pending |
| 14 | Full reviewed offline integration/regression | COMPLETE for 31 explicit unit/contract files; 1736 passed |
| 15 | Architecture/source consistency and final review | COMPLETE for delivered offline scope; framework/production gaps explicit below |

## Verification log

- Existing offline baseline: Python3.12, 19 reviewed unit/contract files, **1068 passed in 6.39s**, exit 0; no failures/skips.
- Guard: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1; PYTEST_ADDOPTS/PYTEST_PLUGINS/PYTHONPATH cleared without displaying values; -B, --capture=sys, -p no:cacheprovider, -p no:logging, --rootdir=tests, --confcutdir=tests, unique temp outside repository. No integration-directory discovery.
- Group A: 35 passed in 0.19s, exit 0, new test_daily_labels.py; no failures/skips. New DailyPanel preserves normalized input/provenance and explicit session scopes; labels track target end/availability/retrieval independently. A standalone review found no material gap.
- Group C: 168 passed in 0.46s across test_daily_features.py (133) and test_daily_labels.py (35), exit 0. Separately, 7 cross-module contracts passed in 0.17s. Features are causal and per-series; warm-up/undefined ratios remain None, with documented SMA-seeded EMA, Wilder RSI and population-volatility conventions. These scopes overlap and are not additive suite totals.
- Commands/results for subsequent groups and final file inventory will be recorded as implementation completes.

## Resumed workspace review — 2026-12-03

Scoped Git status and tracked diffs were inspected before editing. The workspace
contained earlier tracked modifications plus untracked offline implementation;
the actual cross-module file is `tests/contract/test_offline_research_contracts.py`,
not a root `contract/` directory. Existing changes were retained in place. No
reset, clean, checkout, stash, staging, commit or push was performed.

The previous verification counts above are historical reports. The first actual
resumed run selected Features, Labels, Dataset and research contracts: **221
passed in 1.27s**, exit 0, no failures/skips. Dataset source and 46 existing
dataset tests already existed despite its unfinished documentation status.
No failure was reproduced in that initial scope. This run did not establish
that the entire old baseline had been rerun.

## Group C — formula and warm-up completion

- Edited `tests/unit/test_daily_features.py`; the existing feature source was
  retained after review found no arithmetic defect.
- Added independent three-observation hand calculations, the first valid
  observation of every default feature (MACD signal/histogram index 33),
  irregular supplied-session warm-up and configured volume lag/zero cases.
- Focused run: **146 passed in 0.41s**, exit 0, no failures/skips.
- The convention remains SMA-seeded EMA, Wilder RSI, population standard
  deviation and explicit `None` before a feature is defined.

## Group D — temporal dataset completion

- Edited `src/asm_ml/forecasting/datasets.py` and
  `tests/unit/test_temporal_dataset.py` without replacing the existing module.
- Bind split dates to the declared ratio/date rule over unfiltered global
  dates; reconcile canonical, disjoint dropped-row membership and retained
  source/successor accounting; enforce consistent provider lineage.
- Added default-config integration on 120 supplied sessions and two stocks;
  warm-up starts at observation 33 and does not move the 60/90 date splits.
- Independent review found hindsight eligibility: late feature retrieval could
  otherwise occur after the next outcome was available. Retained `Sample`
  contracts now require `feature_decision_at < target_available_at`; the builder
  explicitly drops equality/late cases as
  `FEATURE_DECISION_NOT_BEFORE_OUTCOME`, retaining other purge reasons.
- Final focused run: **61 passed in 3.33s**, exit 0, no failures/skips.

## Group B — normalized-input EDA

- Created `src/asm_ml/research/__init__.py`,
  `src/asm_ml/research/eda.py`, `tests/unit/test_daily_eda.py`.
- `summarize_daily_panel` reports per-instrument/source OHLCV statistics,
  expected/observed/missing sessions, unknown availability, numeric volume
  semantics and simple returns. Correlations require identical start/end
  return intervals and explicitly report insufficient pairs/zero variance.
- Decimal50 population statistics are unannualized. Reports are descriptive;
  they do not establish as-of eligibility or accepted market-data coverage.
- Focused run: **27 passed in 0.21s**, exit 0, no failures/skips.

## Groups E/F — fixed sklearn candidates and evaluation

- Created `src/asm_ml/forecasting/training.py`,
  `src/asm_ml/forecasting/evaluation.py`,
  `tests/unit/test_daily_training.py`, `tests/unit/test_daily_evaluation.py`.
- Actual installed sklearn Logistic Regression, KNN, Decision Tree and Random
  Forest execute with separate Train-fitted median imputers/scalers and fixed,
  bounded settings. Outer Validation/Test cannot fit candidates or preprocessing.
  Real-market and unspecified development evidence are blocked; only generated
  `SYNTHETIC` partitions execute. No model is accepted or persisted.
- Manifest/prediction contracts bind schema/version, run, source identities,
  Train keys/digest, dependency versions, outcome and knowledge cutoffs. Held-out
  decisions must follow training outcomes and knowledge. Missing features,
  single-class Train, convergence/model failure and version mismatches are
  explicit errors, never fabricated probability 0.5.
- `evaluate_binary` implements Accuracy, Confusion Matrix, Precision/Recall/F1,
  Balanced Accuracy, Brier Score and tie-aware ROC-AUC. Undefined single-class
  AUC/Balanced Accuracy remain `None` with a reason. Batch reports bind exact
  candidate/prediction identity and include per-stock metrics at fixed 0.5.
- Initial real sklearn run: **23 passed in 91.99s**, exit 0; additional
  validation/failure/report tests were then added. Core metric run: **72 passed
  in 0.20s**, exit 0. Final counts are recorded in the final regression section.

## Group G — expanding walk-forward and OOF-only stacking

- Created `src/asm_ml/forecasting/oof.py`,
  `src/asm_ml/forecasting/stacking.py`, `tests/unit/test_daily_oof.py`,
  `tests/unit/test_daily_stacking.py`.
- Explicit held-out global-date fold ranges expand only within outer Train.
  Each fold purges overlapping outcomes and knowledge, fits four fresh sklearn
  pipelines and records the exact held-out keys, snapshots and model manifests.
- Logistic meta-model fits exactly four OOF probability columns. Final Base
  Models must use the bound full outer Train and the same configuration/schema;
  all four held-out batches must align on keys, targets, clocks and snapshots.
  Missing/version-incompatible Base Models fail closed. No calibration,
  threshold tuning, model selection, artifact loading or production approval.
- Combined OOF/stacking run: **51 passed in 7.01s**, exit 0, no failures/skips.
  These overlap their focused 28/23 test scopes and must not be added again.

## Group K — News foundation

- Created `src/asm_ml/news/__init__.py`, `src/asm_ml/news/contracts.py`,
  `src/asm_ml/news/alignment.py`, `tests/unit/test_news_alignment.py`.
- Immutable bounded revisions retain source, URL, fingerprint, symbols and
  separate publication/first-seen/retrieval/processing-status/availability clocks.
  `align_news` selects the latest revision eligible at the explicit prediction
  cutoff, preserving earlier eligible revisions when newer revisions are not
  available. Source health is also evaluated at that cutoff.
- Unknown/future availability and future processing status cannot enter a
  historical snapshot. No-news, unavailable source, pending and failed
  processing are distinct. No fetching, sentiment or NLP model is simulated.
- Independent output-contract review additionally found public reconstruction
  could accept a future selected revision or mutable list after hashing.
  `NewsAlignment` now freezes sequences/keys and validates cutoff eligibility,
  source/decision identity, selected decisions, ticker/window and derived status.
  Raw source completeness and newest-eligible selection are established by
  `align_news` on its complete supplied inputs; an output alone cannot prove
  that the caller omitted no source revisions.
- Final focused run: **83 passed in 0.23s**, exit 0, no failures/skips.

## Group L — Intraday extension contracts

- Created `src/asm_ml/intraday/__init__.py`,
  `src/asm_ml/intraday/contracts.py`, `tests/unit/test_intraday_contracts.py`.
- Independent namespaced 1m/5m horizon/candle/snapshot contracts validate Decimal
  OHLCV, closed candles, explicit session bounds, source identity and freshness.
  Exact caller-supplied expected starts account for breaks; no exchange calendar
  is inferred. Open, missing, stale, future and availability-unknown candles fail
  with explicit errors. A recent retrieval cannot disguise an old candle.
- Independent review additionally found conflicting overlapping session anchors
  could shift a 5m grid within one series. Snapshots now reject these scopes as
  `INTRADAY_SESSION_SCOPE_CONFLICT`; identical, touching or disjoint explicit
  sessions remain valid.
- Final focused run: **111 passed in 0.13s**, exit 0, no failures/skips.

## Groups G/H — candidate catalog and blocked serving foundation

- Created `src/asm_ml/registry/__init__.py`,
  `src/asm_ml/registry/candidates.py`, `src/asm_ml/serving/__init__.py`,
  `src/asm_ml/serving/daily.py`, `tests/unit/test_candidate_registry.py`.
- A bounded in-memory append-only catalog registers factory-produced Base Model
  candidate manifests with exact Validation report bindings and caller-supplied
  registration identity/time. Immutable entries/audit events do not retain or
  load estimators. Duplicate IDs/model-version-run identities cannot overwrite
  a previous registration. Train/Test reports cannot support registration.
- This is candidate metadata only, not production artifact storage or approval.
  No promotion operation exists; production resolution always returns
  `MODEL_NOT_APPROVED`. Meta-model release registration is not implemented.
- Typed Daily requests reject unknown stocks/models, paths, naive cutoff clocks
  and incompatible horizons. The current immutable runtime gate returns
  `RUNTIME_GATE_BLOCKED` with no prediction/probability before registry, provider
  or model calls. This is a blocked serving foundation, not working production
  inference or an HTTP API.
- Focused run: **41 passed in 2.37s**, exit 0, no failures/skips.

## Cross-module verification during continuation

`src/asm_ml/forecasting/__init__.py` exports the new pure import interfaces;
`tests/contract/test_offline_research_contracts.py` was extended in place for
shared EDA/panel identity and Dataset -> four models -> evaluation, then
OOF -> meta-model -> aligned held-out evaluation. Research imports do not
eagerly import sklearn or start any runtime.

An intermediate eight-file run (before the hindsight fix and final meta
integration) reported **399 passed in 10.01s**, exit 0, no failures/skips.
This is a scoped regression, not an additional total to add to focused runs.

The subsequent eleven-file research run after the hindsight fix and meta
integration reported **602 passed in 13.42s**, exit 0, no failures/skips.
It preceded the final News output-contract and Intraday session-scope reviews
and does not include candidate-registry tests.

## Remaining work and limits

- I/J/M remain pending: FastAPI/Pydantic/Starlette/Uvicorn, Streamlit and Python
  MCP SDK metadata were rechecked in Python 3.12 and are **NOT_INSTALLED**.
  No dependency was installed. No replacement framework or fake HTTP/MCP/
  dashboard runtime was added or claimed as tested.
- G/H production work remains blocked: accepted real training data, model
  acceptance policy, release/approved artifact registry, artifact integrity
  loading, calibration/threshold policy and actual governed production
  prediction are not implemented by the synthetic candidate catalog/gate.
- The training implementation uses per-stock technical features. A market-context
  feature join, learned feature selection/tuning and performance acceptance are
  not implied by computing standalone features for all six indices.
- News source transport/NLP and Intraday polling/providers/features/labels/models
  remain future work. Their contracts do not prove provider permission,
  capability, freshness of external sources or market performance.
- Live provider/integration smoke, real dataset evaluation, the protected Test
  set/20-session market evaluation and deployment were not run: all are outside
  this task's offline/synthetic authorization.
- No data, provider selection, Data Readiness or phase status was changed.

## Final reviewed regression — 2026-12-03

The first all-file attempt found **1 collection error**, exit 1, before running
tests: Contract collected before Unit could not import `unit.research_fixtures`
under importlib mode. Earlier selected scopes happened to load Unit first.
`pyproject.toml` now explicitly includes both `src` and `tests` in pytest
`pythonpath`; test helpers no longer depend on collection order. This changes
test import configuration only, not runtime dependencies or provider config.

The exact rerun command below selected **31 explicit files**, with Contract
sorted before Unit, and reported **1736 passed in 21.77s, 0 failed, 0 skipped,
exit 0**. The original 19-file offline baseline is included. Focused and earlier
regression counts in this log overlap this result; do not sum them.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
$asmTestTemp = Join-Path ([System.IO.Path]::GetTempPath()) ('asm-full-offline-fixed-' + [guid]::NewGuid().ToString('N'))
$asmTestFiles = @(Get-ChildItem -LiteralPath tests/unit,tests/contract -File -Filter 'test_*.py' | Sort-Object FullName | Select-Object -ExpandProperty FullName)
Write-Output ('Explicit reviewed test files: ' + $asmTestFiles.Count)
py -3.12 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --capture=sys -p no:cacheprovider -p no:logging --basetemp $asmTestTemp @asmTestFiles -q
```

This flat file inventory only visits `tests/unit` and `tests/contract`; it does
not recursively discover the repository or enter `tests/integration`. The
reviewed conftest guards were active before collection, rejecting protected
paths, repository writes, network/DNS and subprocesses. Temp fixtures remained
outside the repository. Tests use synthetic credentials passed explicitly to
old fake-transport tests; no actual credentials or `.env` were read. No market
or news API, download, protected data or historical results were accessed.

Focused runs above used the same interpreter, plugin/capture/isolation flags
and unique external temp directories, replacing `$asmTestFiles` with the
explicit corresponding test file(s). `git diff --check` was also run over
bounded source/test/doc/config paths; final static file checks are separate
from pytest results.

Final static verification: **52 explicitly scoped Python files** passed AST
parsing and trailing-whitespace checks; bounded `git diff --check` exited **0**.
Git reported existing Windows LF/CRLF conversion notices, with no whitespace
errors. No source changed after the successful 1736-test regression; only this
verification record was appended.

## File inventory for this continuation

Earlier workspace files outside this inventory were retained. There were no
deletions, renames or replacement copies.

| Group | Existing files edited in place | New files |
|---|---|---|
| C | `tests/unit/test_daily_features.py` | None; feature source retained |
| D | `src/asm_ml/forecasting/datasets.py`, `tests/unit/test_temporal_dataset.py` | None |
| B | None | `src/asm_ml/research/__init__.py`, `src/asm_ml/research/eda.py`, `tests/unit/test_daily_eda.py` |
| E/F | None | `src/asm_ml/forecasting/training.py`, `src/asm_ml/forecasting/evaluation.py`, `tests/unit/test_daily_training.py`, `tests/unit/test_daily_evaluation.py` |
| G OOF/meta | None | `src/asm_ml/forecasting/oof.py`, `src/asm_ml/forecasting/stacking.py`, `tests/unit/test_daily_oof.py`, `tests/unit/test_daily_stacking.py` |
| G/H catalog/gate | None | `src/asm_ml/registry/__init__.py`, `src/asm_ml/registry/candidates.py`, `src/asm_ml/serving/__init__.py`, `src/asm_ml/serving/daily.py`, `tests/unit/test_candidate_registry.py` |
| K | None | `src/asm_ml/news/__init__.py`, `src/asm_ml/news/contracts.py`, `src/asm_ml/news/alignment.py`, `tests/unit/test_news_alignment.py` |
| L | None | `src/asm_ml/intraday/__init__.py`, `src/asm_ml/intraday/contracts.py`, `tests/unit/test_intraday_contracts.py` |
| Integration/docs | `src/asm_ml/forecasting/__init__.py`, `tests/contract/test_offline_research_contracts.py`, `pyproject.toml`, `PROJECT_ARCHITECTURE.md`, `docs/OFFLINE_MODULE_IMPLEMENTATION.md` | None |

The next framework group is I (FastAPI adapter over typed services), followed
by J/M (Dashboard/MCP) once the actual framework dependencies are available
under an approved dependency plan. The production gate must continue to remain
blocked independently of completing those software adapters. No Owner
decision was inferred from synthetic metrics or from module existence.

## Interface continuation checkpoint — 2026-12-03

The historical next-group statement above is superseded by the implemented I/J/M
source described in [INTERFACE_IMPLEMENTATION.md](INTERFACE_IMPLEMENTATION.md).
All three adapters retain the central application boundary and blocked Daily
runtime. No package was installed and no governance or provider setting changed.
The dedicated report distinguishes exercised application contracts from pending
HTTP/Pydantic/OpenAPI, Streamlit UI and MCP SDK/protocol execution.

Final guarded regression for this interface continuation selected 42 explicit
unit/contract/framework files: **2034 passed, 0 failed, 8 skipped in 22.95s,
exit 0**. All eight skip records concern absent actual framework runtimes;
the FastAPI skip is module-level and does not count its uncollected HTTP tests.

## Final stabilization and complete synthetic workflow — 2026-12-03

Implemented real fixes rather than adding new product modules: async task/
generator shutdown in the test loop; owned empty-directory AppTest cleanup;
DNSE HTTPError response-handle closure; readiness assessment digest/nested safety
validation; stable currency type errors; bounded Decimal metadata formatting.
Filesystem/network isolation and production gates remain unchanged.

New `tests/contract/test_end_to_end_offline.py` uses existing approved fixture
templates for 1024 records, 16 instruments and 64 explicit synthetic sessions.
It connects strict validation, labels/features/EDA, temporal dataset,
train-only preprocessing, four Base Models, purged OOF, meta-model, Validation
metrics, Base Model registry candidates and blocked serving. Real ASGI and
Dashboard/MCP projections read the same injected application state. This proves
offline module composition, not production inference or accepted data/models.

The final **single** run includes 1990 unit + 94 contract + 96 framework + 21
offline integration preflight tests = **2201 unique passing cases in 40.08s**.
Focused/reproduction runs are not added. The live DNSE smoke function is excluded
because no real provider request/credential read is authorized. AST/whitespace
checks passed on 109 bounded Python files; pip check passed and the recorded
65-distribution runtime inventory is unchanged. No dependencies were installed.

Architecture audit covered all source groups. Remaining concrete gaps:

- Strict metadata's full 17-part lineage is not retained by normalized records
  and downstream four-field series identities. Different service/normalization
  versions can yield equal panel digests. A versioned propagation fix is required
  before real-data use; the current batch-level strict checks remain active.
- Index features are computed but not joined to stock training features. A causal
  as-of/calendar join is not implemented.
- Registry stores Base Model candidate metadata only; meta registration,
  artifact loading/promotion and production inference remain unsupported.
- News/Intraday are contracts and alignment foundations, not source transport,
  NLP, polling or models. Calibration/operational Decision Engine are unverified.
- One structural provider package/adapter import cycle remains; current imports
  pass. Shared interface state is process-local/injected, not persistent across
  independently launched services.

The earlier COMPLETE labels apply only to those delivered offline foundations.
No real permission/calendar/units/availability/five-year dataset acceptance or
market performance was established. Governance remains NOT_READY / PARTIAL /
Phase 2 NO / provider null / ineligible / BLOCKED / NEEDS_PROVIDER_CONFIRMATION.
Owner decisions and exact file inventory are recorded in the runtime report.
