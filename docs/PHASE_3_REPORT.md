# Phase 3 — Daily Modeling

**Audit/plan checkpoint:** 2026-12-04T20:33:45+07:00 (Asia/Bangkok)
**Workspace:** `E:\ASM_MachineLearning`; branch `main`, HEAD `ef12879` at entry.
**Scope:** Owner-authorized Daily synthetic/offline modeling on Phase 2 output.
**Status:** OFFLINE_IMPLEMENTATION_VERIFIED / PASS; Owner review remains pending.

This is the only new Phase 3 Markdown file. Phase 2 source/tests/report and the
Owner's existing changes are preserved. No standalone README/progress/milestone
Markdown is created. No credentials, `.env`, provider, network/DNS, real data,
protected `data/`, dependency installation, staging/commit/push is authorized.

## 1. Audit and GAP analysis

Reviewed AGENTS, architecture/roadmap and approved continuations, ASM requirements,
Data Contract/Source Policy, Phase 2 report, current configs/manifest, and actual
labels/features/context/datasets/training/evaluation/comparison/registry code and
related tests before source edits. Existing Phase 2 counts are historical and
will not substitute for Phase 3 test evidence.

| Module | Current evidence | Phase 3 GAP / action | Acceptance |
|---|---|---|---|
| Phase 2 `data.pipeline` / `DailyPanel` | Strict synthetic acquisition-to-panel, raw/lineage and run/version digests | Consume a checked successful result; preserve dataset version and source refs | Revalidate result digest and exact panel/source binding before modeling |
| `forecasting.labels` | Next supplied session, stock-only binary labels, terminal/missing successor unlabeled | Reuse; no new label builder | No calendar-day successor, no index target |
| `features.daily` / `context` | 17 causal technical columns; opt-in six-index context; explicit missing/availability | Reuse and pass explicit context cutoffs | Future append cannot affect past; None stays missing |
| `forecasting.datasets` | Shared global-date split, no shuffle, target/knowledge purge and lineage closure | Reuse; map insufficient-data reasons to BLOCKED | Same actual Train/Validation/Test for every baseline |
| `forecasting.training` | LR/KNN/DT/RF, Train-only imputer/scaler, strict source/manifest/predict guards | Add separate optional Gradient Boosting kind/config/factory using existing machinery | Keep `ModelKind` and mandatory-four behavior/API/OOF unchanged |
| `forecasting.evaluation` | Pooled/per-ticker accuracy, precision, recall, F1, AUC, confusion matrix and undefined reasons | Reuse; actual held-out target availability must also precede evaluation instant | No future outcome evaluation; no fabricated undefined metric |
| `forecasting.comparison` | Exact-four + OOF/meta comparison | Leave unchanged; new baseline-only workflow report without master/OOF | Shared Validation observations and fixed policy, no winner/threshold tuning |
| Model metadata | ModelManifest has config, versions, schema/train/panel/lineage, but trained_through is a data frontier | Sidecar with explicit training-recorded clock and Phase 2 dataset version/source refs | OFFLINE_CANDIDATE, synthetic provenance, no acceptance/promotion |
| Class imbalance | Both Train classes required; no resampling or class-weight tuning | Explicit report-only policy and partition counts; block one-class/insufficient Train | No use of Test to choose treatment or hyperparameters |

Installed dependency metadata/source confirms existing scikit-learn 1.9.1 has
`GradientBoostingClassifier`; no new library/environment is required. Plain
Gradient Boosting is used as requested, not silently replaced with HistGradient
Boosting. Its internal random validation/early stopping stays disabled.

## 2. Implementation plan

1. Extend only `forecasting/training.py` with separate optional GB kind/config and
   fixed factory. Preserve the four-member `ModelKind`, legacy `TrainingConfig`,
   `_runtime()` tuple contract, `fit_asm_candidates`, API/registry/serving and
   OOF/stacking/comparison iteration semantics. Widen model manifest validation
   only for the exact optional kind/config pair, retaining all old bindings.
2. Add `forecasting/modeling.py`: checked Phase2 result -> existing labels/features
   -> actual temporal dataset -> all four required ASM candidates plus GB ->
   fixed-policy Validation/Test evaluation. No model selection, tuning, master,
   acceptance, artifact I/O or real execution. Metadata binds pipeline run/input/
   result, dataset version, feature/schema, Train, configs, explicit clock and
   evaluation refs. Class-imbalance policy is report-only, with no resampling.
3. Add deterministic `tests/unit/modeling_fixtures.py`, GB/workflow unit tests,
   one modeling contract file and one offline integration file. All execution
   stays under the unchanged pre-collection Test Firewall with explicit paths.
4. Run focused tests and a single explicit combined regression; static/diff and
   preservation checks; record actual counts/exits and a generated synthetic
   baseline comparison in this report. A minimal existing README link is allowed.

Planned public boundary: `DailyModelingRequest` (explicit run/training/evaluation
clocks, feature/split/training/GB/evaluation configs and optional context cutoffs)
and `DailyModelingWorkflow.execute(source_result, request)`. Output records status,
reasons, labels/features/dataset, in-memory candidate mappings, held-out predictions,
evaluations and sidecar metadata. Only synthetic successful Phase2 input is allowed.
Insufficient dates/eligible rows/classes remain BLOCKED with explicit reason;
windows/splits/thresholds are never silently adjusted to force a result.

Planned source: one new modeling module, additive existing training change.
Planned tests: `test_gradient_boosting.py`, `test_daily_modeling.py`,
`test_daily_modeling_contracts.py`, `test_daily_modeling_offline.py`, and one shared
Python fixture helper. Only this new report, plus a minimal README change, is
planned for documentation. Existing Phase 2 files are baseline-hashed externally.

## 3. Data readiness and boundaries

Data Readiness NOT_READY; provider selection null; real_readiness_eligible false;
real dataset acceptance NOT_VERIFIABLE; production BLOCKED. Existing governance
fields are not promoted by synthetic modeling. All candidates stay offline.
No API, Dashboard, master model, News, Intraday, provider integration or production
deployment is added. The upcoming Test evaluation is synthetic software evidence
only and is not used for selection, calibration, tuning or threshold adjustment.

## 4. Verification and acceptance

At the initial audit checkpoint, new GB/workflow tests, label/feature/split
integration, baseline comparison, regression and static/diff checks were NOT_RUN.
They have since completed; sections 7–10 record the actual results and final
offline acceptance. Historical checkpoint results are not added to these counts.

External current-run evidence directory: `C:\Users\Admin\AppData\Local\Temp\asm-phase3-modeling-20261204-3gb74aga`.

## 5. Implemented workflow and feature definitions

Implemented source: additive GB support in `forecasting/training.py` and the new
`forecasting/modeling.py`. Four new test modules and one shared Python fixture
cover the supplemental model and complete Phase2-to-modeling flow. There is no
new label, indicator, split, metrics, provider, API, master/OOF or storage engine.
ModelKind remains exactly LR/KNN/DT/RF; supplemental Gradient Boosting is separate.
Existing `fit_asm_candidates`, OOF/stacking/comparison, public API/registry and
serving allowlists remain mandatory-four. No mandatory ASM model was dropped.

The workflow takes only a checked successful synthetic `DailyPipelineResult`.
It revalidates its digest/panel before using the panel, reuses causal builders
and global-date purged split, checks Train classes/observed features/row counts
and recorded clock, then verifies every held-out outcome is available by the
evaluation instant **before fitting**. All five candidates share the same actual
Train/Validation/Test. No resampling or policy adaptation is performed; class
counts are reported. Invalid/insufficient data produce BLOCKED plus reason codes,
not adjusted windows, fake metrics, zero-filled features or probability0.5.

Every successful result binds requested feature/split/context/training policies,
pipeline input/result/run, dataset version, trained source partition, candidate
manifest, exact held-out keys/targets/decision clocks/snapshots, fixed evaluation
policy and report digests. Metadata keeps the actual source lineage catalog via
the manifest. Estimators stay private in memory; history is per instance only.
There is no serialization, artifact loading, promotion, auto-registration or
winner selection. Test metrics are descriptive under predeclared settings.

| Existing feature family | Definition / convention | Missing and availability rule |
|---|---|---|
| Simple/log returns | close[t]/close[t-window]-1; log(close[t])-log(close[t-window]) | None during warm-up; observed sessions only |
| Moving means | Default SMA5/20; EMA12/26 with SMA seed, alpha2/(window+1) | None until defined; no backfill |
| Momentum | Wilder RSI14; flat50/gains100/losses0 | None until seed window; causal prefix |
| MACD | EMA12-EMA26, SMA-seeded signal9, histogram=line-signal | Default all-column warm-up ends at observation index33 |
| Bollinger | Rolling mean20 +/-2 population standard deviations | None until complete window |
| Volatility | Population std of daily simple returns, unannualized | None until complete window |
| Volume/liquidity proxy | volume[t]/volume[t-window]-1 | Prior zero =>None, never fabricated zero |
| Lags | close lag and one-session simple-return lag | None before exact lag exists |
| Six-index context (opt-in) | Same-session requested index features; exact per-stock/session cutoff | No cross-date/provider fallback; unknown/late/missing retain None or explicit configured error |

Default technical schema has17 columns; schema digest also binds explicit window
configuration. Every feature retains its complete causal instrument prefix,
source IDs/provenance/lineage, availability and retrieval separately. Availability
is known only if every prefix member is known; retrieval never replaces it.
Context requires both index-prefix availability and retrieval before the stock's
cutoff. The dataset's Train-only median imputer/scaler fits only eligible Train;
retained missing values may be imputed only under the declared warm-up policy.
Indices remain context, never target examples. Terminal next-session label is
None, not0. Split dates come from original global stock dates, never shuffled or
shifted after warm-up; crossing target/knowledge dependencies are purged.

The comparison fixture intentionally uses32 explicitly supplied synthetic dates,
small declared indicator windows and bounded small estimators for software tests.
Its generated dates are not a real exchange calendar; its prices/performance are
not market evidence. Default feature windows on short data are separately tested
to return INSUFFICIENT_DATA rather than silently shrinking windows.

Model metadata records algorithm/version1.0.0 plus run identity, Phase2 dataset
version, feature/schema, Train digest/config and dependency versions, evaluation
refs, and separate `training_recorded_at` / `trained_through` clocks. The former
is an explicit caller-provided aware execution-record assertion (fixed simulated
clocks in tests), not a timestamp inferred from a trading date or measured by the
trainer. The latter is the checked data-knowledge frontier, not wall-clock fitting
time. Actual pytest invocation clocks are recorded separately in verification.

## 6. How to run

The only modeling entrypoint is Python `DailyModelingWorkflow.execute`; no new
API/CLI/service is installed. `phase2_result` must be the actual successful
synthetic result; `explicit_feature_config`, `explicit_split_config` and the two
aware clocks are caller-supplied. No implicit provider/config/environment lookup.

```python
from asm_ml.forecasting.modeling import DailyModelingRequest, DailyModelingWorkflow
from asm_ml.forecasting.training import GradientBoostingConfig, TrainingConfig

request = DailyModelingRequest(
    run_id="synthetic-modeling-run-001",
    training_recorded_at=explicit_training_record_instant,
    evaluation_as_of=explicit_evaluation_instant,
    feature_config=explicit_feature_config,
    split_config=explicit_split_config,
    training_config=TrainingConfig(),
    gradient_boosting_config=GradientBoostingConfig(),
)
result = DailyModelingWorkflow().execute(phase2_result, request)
# Optional market context: declare FeatureConfig.market_context and provide
# context_cutoffs=((stock_symbol, trading_date, aware_cutoff), ...) for every
# observed stock/session. No cutoff is inferred from the final acquisition time.
# result.evaluations[model_id]['validation'/'test'] contains pooled + by_symbol.
```

Focused command actually started in this run (PowerShell):

```powershell
$asmPhase3Run = 'C:\Users\Admin\AppData\Local\Temp\asm-phase3-modeling-20261204-3gb74aga'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
& 'E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest -c 'E:\ASM_MachineLearning\pyproject.toml' --rootdir='E:\ASM_MachineLearning\tests' --confcutdir='E:\ASM_MachineLearning\tests' --capture=sys -p no:cacheprovider -p no:logging --basetemp (Join-Path $asmPhase3Run 'focused-fixtures') --junitxml (Join-Path $asmPhase3Run 'focused-junit.xml') 'E:\ASM_MachineLearning\tests\unit\test_gradient_boosting.py' 'E:\ASM_MachineLearning\tests\unit\test_daily_modeling.py' 'E:\ASM_MachineLearning\tests\contract\test_daily_modeling_contracts.py' 'E:\ASM_MachineLearning\tests\integration\test_daily_modeling_offline.py' -q -rs 2>&1 | Tee-Object -FilePath (Join-Path $asmPhase3Run 'focused-output.txt')
$asmTestExit = $LASTEXITCODE
```

Static checks already executed:141 explicit Python files selected only under
`src`, `tests`, `scripts`; stdlib AST parsing + trailing spaces/tabs, no imports
or bytecode. Result0 AST errors,0 whitespace errors, exit0. Six Phase2 source/test/
report files match their entry SHA256 baselines. No configured Ruff/Black/mypy
exists, so those tools are NOT_RUN/not configured; no installation was attempted.
Focused and combined results are now recorded below, using this Phase 3 run's
evidence rather than an earlier checkpoint's counts.

## 7. Current-run focused tests and actual synthetic model comparison

Focused selection: **76 passed, 0 failed, 0 errors, 0 skipped, exit0**, **328.86s**.
Actual cases by file: GB unit43, modeling unit25, contract6, offline integration2.
Start: `2026-12-04T20:43:05.1651601+07:00`;
end: `2026-12-04T20:48:34.6775967+07:00`.
This count will be included in, not added to, the combined regression result.
Combined regression completed on 65 explicit targets: **2,880 passed, 0 failed,
0 errors, 0 skipped, exit 0**. See section 8 for execution times and coverage.

The table below is copied from actual integration output at
`C:\Users\Admin\AppData\Local\Temp\asm-phase3-modeling-20261204-3gb74aga\focused-fixtures\test_real_offline_daily_workfl0\model-comparison.json`
and the detached local evidence `model-comparison.json` under this run directory.
It is a **small deterministic synthetic repeated-cycle fixture**, not a real
market dataset or an estimate of financial predictive performance. All algorithms
happen to separate this toy task perfectly. This is not model acceptance, evidence
of generalization, algorithm ranking or a reason to select a winner. No Test
result was used to alter configs, thresholds, feature windows or this fixture.

Shared fixture/split:32 explicit synthetic dates,10 target stocks+6 context
instruments,15 small-window technical columns. Train130 samples (class0=90,
class1=40); Validation70 (50/20); Test70 (40/30). All models use the same bound
partitions, median imputer/scaler fit only on Train, report-only imbalance policy,
seed42 and threshold0.5. The separate context test verifies21 feature columns
(15 technical+6 context) using explicit stock/date cutoff triples.

Model version1.0.0; dataset version `1`.
Executed dependency versions: `{'numpy': '2.5.4', 'scikit-learn': '1.9.1'}`.
Mandatory-four config: `{'forest_estimators': 4, 'knn_neighbors': 3, 'logistic_max_iter': 500, 'schema_version': '1.0.0', 'seed': 42, 'tree_max_depth': 2}`.
Supplemental GB config: `{'learning_rate': 0.1, 'max_depth': 3, 'min_samples_leaf': 1, 'n_estimators': 4, 'schema_version': '1.0.0', 'seed': 42}`.

| Model | Val accuracy | Val precision | Val recall | Val F1 | Val ROC-AUC | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| KNN | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Decision Tree | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Random Forest | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Gradient Boosting | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

All pooled confusion matrices are Validation `[[50,0],[0,20]]` and Test
`[[40,0],[0,30]]`, in `[[TN,FP],[FN,TP]]` order. Per-ticker numbers in the next
table were checked equal across the five algorithms in the generated artifact;
for this fixture all per-ticker accuracy/precision/recall/F1/ROC-AUC are1.0.
Undefined metrics in other inputs stay None plus existing reason codes; no zero
or perfect result is substituted for an undefined denominator/AUC.

| Ticker | Validation n | Validation confusion | Test n | Test confusion |
|---|---|---|---|---|
| BID | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| CTG | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| GAS | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| HPG | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| MBB | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| TCB | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| VCB | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| VHM | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| VIC | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |
| VPB | 7 | `[[5, 0], [0, 2]]` | 7 | `[[4, 0], [0, 3]]` |

Full pooled/per-ticker metrics, undefined-reason fields, configs, split/class
counts, source/model/evaluation digests and dependencies are retained in the
external JSON. No estimator/artifact, dataset or new Markdown was written to
storage by the workflow. Only the integration test writes this bounded synthetic
comparison JSON to its permitted temporary directory.

The focused run also verifies same-symbol next-session labels and unlabeled
terminals, causal prefixes/future-append invariance, global disjoint splits and
purge, Train-only preprocessing, one-class/short/default-warmup/KNN-bound blocking,
explicit clocks, immutable history/source/config bindings, six-index context,
mandatory-four enum preservation and no config/provider/env/file/network/master
operation by the new workflow's application logic. Phase2 file baselines match.

## 8. Final verification and regression

**Phase 3 Daily Modeling offline implementation: PASS.** The continuation
recovered the completed Phase 3 invocation's console, JUnit and execution JSON;
it did not launch a second regression or substitute a Phase 1/2 test result.
The previous chat stopped before recording final acceptance in this report.
Current static, preservation and bounded Git checks were run on
**2026-12-04 at 21:18:39 +07:00 (Asia/Bangkok)**.

| Check | Actual result | Exit code |
|---|---|---|
| Focused GB/workflow unit, contract and offline integration | 76 passed; 0 failed/errors/skipped; 328.86s | 0 |
| Single combined regression, 65 explicit targets | **2,880 passed; 0 failed/errors/skipped; 1,582.18s** | **0** |
| Continuation AST and trailing spaces/tabs | 141 Python files under `src`, `tests`, `scripts`; 0 errors | 0 |
| Phase 2 preservation against entry SHA256 baseline | All 6 source/test/report files match; 0 changed | 0 |
| Bounded tracked `git diff --check` | No whitespace errors; one README LF-to-CRLF warning | 0 |
| Bounded Git inventory and tracked scope | 2 tracked modifications, 27 untracked, 0 staged; no unexpected tracked change | 0 |
| Individual added-file whitespace checks | All 7 Phase 3 files clean; LF-to-CRLF warnings only | 1 each: added-file difference, not whitespace failure |

Regression start: `2026-12-04T20:49:15.6662765+07:00`;
end: `2026-12-04T21:15:38.9079344+07:00`.
Console duration is 1,582.18s; JUnit records 1,582.165s.
All 2,880 individual JUnit cases are present. In that same invocation, 76 cases
are Phase 3 additions (43 GB unit, 25 workflow unit, 6 contract, 2 integration)
and 2,804 are pre-existing cases. The focused count is included in 2,880 and
must not be added again. Existing labels (35), features (146), temporal datasets
(61), evaluation (86), training (31) and training-boundary (35) tests passed.
Existing API (76), MCP (17) and Streamlit (7) framework cases also passed;
running their existing regression tests does not add a new interface.

Combined command actually executed in this Phase 3 run, using the environment
flags and cleanup of pytest override variables shown in section 6:

```powershell
$asmPhase3Run = 'C:\Users\Admin\AppData\Local\Temp\asm-phase3-modeling-20261204-3gb74aga'
$asmRegressionSelection = @(
    Get-ChildItem -LiteralPath 'E:\ASM_MachineLearning\tests\unit' -File -Filter 'test_*.py' | Sort-Object Name | ForEach-Object FullName
    Get-ChildItem -LiteralPath 'E:\ASM_MachineLearning\tests\contract' -File -Filter 'test_*.py' | Sort-Object Name | ForEach-Object FullName
    Get-ChildItem -LiteralPath 'E:\ASM_MachineLearning\tests\framework' -File -Filter 'test_*.py' | Sort-Object Name | ForEach-Object FullName
    'E:\ASM_MachineLearning\tests\integration\test_dnse_api.py::TestDNSELiveGateOffline'
    'E:\ASM_MachineLearning\tests\integration\test_daily_pipeline_offline.py'
    'E:\ASM_MachineLearning\tests\integration\test_daily_modeling_offline.py'
)
& 'E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest -c 'E:\ASM_MachineLearning\pyproject.toml' --rootdir='E:\ASM_MachineLearning\tests' --confcutdir='E:\ASM_MachineLearning\tests' --capture=sys -p no:cacheprovider -p no:logging --basetemp (Join-Path $asmPhase3Run 'regression-fixtures') --junitxml (Join-Path $asmPhase3Run 'regression-junit.xml') @asmRegressionSelection -q -rs 2>&1 | Tee-Object -FilePath (Join-Path $asmPhase3Run 'regression-output.txt')
$asmTestExit = $LASTEXITCODE
```

Only the named offline class is selected from the mixed DNSE integration file;
its live smoke function is NOT_RUN. The unchanged pre-collection isolation
guard is active. Plugin autoload, bytecode, pytest cache and logging plugins
are disabled; generated fixtures/evidence stay in the external run directory.
No actual data, credentials, provider request, network or DNS is required.

Continuation static selection used bounded `rg --files --hidden --no-ignore
src tests scripts` with the Python/cache/credential-name filters from the
existing convention, followed by `tokenize.open`, `ast.parse` and trailing
spaces/tabs checks in the existing interpreter with `-B -`. It parsed files
without importing or executing them. Ruff/Black/mypy are NOT_RUN because the
project does not configure them. No package or environment was changed.

Git commands actually executed, with an allowlist excluding data, credentials,
local environments and protected runtime output directories:

```powershell
$asmGitPaths = @('AGENTS.md','PROJECT_ARCHITECTURE.md','README.md','README_SKILLS.md','pyproject.toml','Dockerfile','compose.yaml','.dockerignore','.gitignore','src','tests','configs','docs','scripts','licenses','.agents','.vscode')
git --no-optional-locks -c core.fsmonitor=false -c core.untrackedCache=false diff --check --no-ext-diff --no-textconv -- @asmGitPaths
git --no-optional-locks -c core.fsmonitor=false -c core.untrackedCache=false status --short --untracked-files=all -- @asmGitPaths
git --no-optional-locks diff --name-only --no-ext-diff --no-textconv -- @asmGitPaths
```

Tracked differences are limited to `README.md` and
`src/asm_ml/forecasting/training.py`. All six existing Phase 2 deliverables match
the baseline captured before Phase 3 edits. Earlier untracked evidence and
Phase 2 files remain in the inventory. Tracked diff checking alone does not
cover untracked files; the Python static check covers all new Python files.
The seven Phase 3 added files also receive individual added-file whitespace
checks with `git diff --no-index --check --no-ext-diff --no-textconv --
/dev/null <explicit-file>`. At 21:20:08 +07:00 all seven were clean; exit 1
denotes the added-file difference and there were no whitespace diagnostics.
The final report is read back after updating it.

Evidence remains outside the repository in the section 4 run directory:
`focused-output.txt`, `focused-junit.xml`, `focused-execution.json`,
`focused-summary.json`, `regression-output.txt`, `regression-junit.xml`,
`regression-execution.json`, `regression-selection.txt`, `model-comparison.json`,
`phase2-baseline.json`, `static-summary.json`, `resume-static-selection.txt`,
`resume-static-summary.json`, `resume-tracked-diff-check.txt`,
`resume-git-status.txt`, `resume-git-summary.json`,
`resume-added-file-diff-check.json` and `resume-final-verification.json`.

## 9. Acceptance criteria and changed files

| Criterion | Offline outcome and evidence |
|---|---|
| Consume Phase 2 DailyPanel and preserve source version | PASS: successful pipeline result/digest is checked; result, dataset and metadata bindings are tested |
| Next-session stock-only labels; terminal unlabeled | PASS: existing label tests and workflow integration; indices remain context |
| Defined causal features and explicit missing behavior | PASS: feature regression, future-append invariant, warm-up and six-index cutoff cases |
| Temporal split, overlap/leakage and Train-only preprocessing | PASS: existing dataset/boundary tests plus workflow/GB guards; shared partitions for all five models |
| Controlled class imbalance and insufficient-data handling | PASS: report-only counts; one-class, short, warm-up and KNN-bound inputs block explicitly |
| Requested baselines and mandatory ASM models | PASS: LR/RF/GB plus KNN/DT on the same split; four-member ModelKind remains unchanged |
| Pooled/per-ticker metrics and undefined conditions | PASS: evaluation regression and generated comparison; undefined values retain reasons |
| Versioned metadata, explicit training clock and lineage | PASS: exact source/config/manifest/evaluation contracts; no inferred market timestamp |
| Unit/contract/offline integration and compatibility | PASS: all 2,880 cases in the combined invocation; no failures, errors or skips |
| Test Firewall and approved scope | PASS for reviewed execution: unchanged isolation guard, synthetic inputs, no new API/provider/master model or dependency |
| Documentation | PASS: this is the sole new Phase 3 Markdown; README only adds the report link |
| Real dataset/model acceptance and production | NOT_VERIFIABLE / BLOCKED; not an offline software acceptance criterion |

Created by Phase 3 (7 files):

- `src/asm_ml/forecasting/modeling.py`
- `tests/unit/modeling_fixtures.py`
- `tests/unit/test_gradient_boosting.py`
- `tests/unit/test_daily_modeling.py`
- `tests/contract/test_daily_modeling_contracts.py`
- `tests/integration/test_daily_modeling_offline.py`
- `docs/PHASE_3_REPORT.md` (the only new Markdown file)

Modified by Phase 3: `src/asm_ml/forecasting/training.py` (supplemental GB contract
and factory) and `README.md` (minimal report link, preserving its Phase 2 edit).
Deleted: none. The resumed chat only finalizes this report and writes external
verification evidence; it makes no additional source/test/config change.
No Owner change was reverted, staged, committed or pushed.

## 10. Known limitations, conclusion and next phase

The verified result is **Daily Modeling synthetic/offline software PASS**.
Owner review/acceptance is still a human decision. Toy metrics are not evidence
of market performance or model quality on a real accepted dataset. No winner,
threshold, calibration, hyperparameters or features were selected using Test.

History, candidates and estimators remain in memory in one workflow instance;
there is no durable artifact store, loading, registry promotion or shared state.
The execution-record timestamp is a caller assertion; tests use explicit
simulated clocks. Calendars, source/availability facts and lineage declarations
must be supplied and do not become independently verified real evidence.
Default-window behavior is tested for insufficient data; the small comparison
uses explicitly configured small windows and estimators for software coverage.
Class imbalance handling is limited to reporting and Train eligibility checks;
there is no resampling, weighting search or strategy selection.

Real provider transport/permission, actual 16-instrument mappings and calendars,
units/adjustments/vintage/availability, five-year coverage/quality and Owner real
dataset acceptance remain unverified. B7 and B9–B12 remain open. Live requests,
real-data training/evaluation, accepted artifacts, production inference and
deployment are NOT_RUN; they are outside this authorization. Intraday, News,
master model, new API, dashboard and provider work were not implemented.

Governance remains: Phase 1 **PARTIAL**, Data Readiness **NOT_READY**,
`selected_provider_id = null`, `real_readiness_eligible = false`, real dataset
acceptance **NOT_VERIFIABLE**, production runtime **BLOCKED**. Existing
`phase_2 = NO` governance fields remain unchanged; Phase 2/3 offline software
milestones are reported separately from real-data progression.

Proposed next step: Owner reviews this offline implementation and its evidence,
then defines the next phase explicitly. Any real-data modeling phase first
requires provider/data acceptance and an approved execution/test plan compatible
with Test Firewall. No next phase is started by this report.

No data directory or Test Firewall content was accessed, no real provider API,
network/DNS, `.env` or actual credentials were used, no dependency was installed,
and no Git staging/history operation was performed in this Phase 3 work.
