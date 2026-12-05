# Phase 6 — Unified Inference, Registry & Monitoring

**Date:** 2026-12-05 (Asia/Bangkok).
**Status:** OFFLINE IMPLEMENTATION VERIFIED — Owner review pending.
**Scope:** Owner-authorized offline/synthetic software only; Owner review pending.

This is the sole official Phase 6 Markdown report. Audit, implementation plan,
actual verification and limitations are maintained here. No other Phase 6
progress, audit, gap, test or completion report will be created.

## 1. Owner sequencing decision

The Owner explicitly authorizes Phase 6 before formal closure of Phase 1 and
Phase 5. This is a sequencing override, not acceptance or waiver. Phase 1 remains
PARTIAL and its outstanding governance requirements are deferred. Phase 5 formal
Owner acceptance and the original acceptance-criterion mapping remain pending.
Independent offline implementation may continue. Requirements needing real data,
provider permission or production approval remain BLOCKED individually.

Data Readiness remains **NOT_READY**; Production remains **BLOCKED**. No model is
promoted and no API/MCP/dashboard service is opened by this work.

## 2. Repository audit and gaps

Read current AGENTS.md, relevant architecture/roadmap/governance sections and the
existing Phase 2–5 reports. The specifically requested `docs/PHASE_1_REPORT.md`
does not exist in this checkout; the docs inventory also contains no Phase 1
completion report. This missing input is disclosed, not recreated or treated as
accepted evidence. Architecture sections 22–29 retain historical Phase 1 decisions
and current NOT_READY/BLOCKED governance.

Actual source and reviewed synthetic tests establish the following reuse:

| Area | Existing implementation | Phase 6 addition |
|---|---|---|
| Registry/versioning | CandidateRegistry immutable exact model/version/run registrations and audit; production resolution rejects | Bind existing registration to a separately pinned persisted artifact |
| Artifact integrity | OfflineDailyArtifactStore JSON allowlist, SHA-256/size, exact schema/model/runtime, append-only writes | Reuse loader, do not add a serializer or supported model version |
| Daily inference | OfflineDailyInference causal FeatureSet validation, saved preprocessing, explicit artifact, deterministic snapshot/output | Delegate through a unified offline dispatcher |
| Intraday | Independent 1m/5m horizons, closed-candle snapshots, causal features and freshness | Capture/retrieve immutable typed snapshots and route explicitly to model unavailable |
| Temporal alignment | Daily lineage/context; Intraday dependency clocks; news revision/availability alignment | Reuse those contracts and preserve exact cutoff/scope in snapshot manager |
| Reproducibility | Canonical digests, artifact manifests and deterministic Daily output | Unified execution receipts and explicit replay |
| Monitoring | No data/model drift evaluator found in permitted source audit | Pure scoped synthetic drift evaluation with explicit thresholds |
| Prospective evaluation | No prediction/outcome ledger found | Append-only synthetic predictions and subsequently available exact-scope outcomes |

Existing ModelManifest/artifact contracts support version 1.0.0 only. General
model-version migration would change prior contracts and is not approved here.
No Intraday model exists; manufacturing a predictor or using a Daily model for
Intraday is outside scope. Missing model execution remains explicitly BLOCKED.

## 3. Plan recorded before implementation

Create additive modules only:

1. `registry/offline_index.py`: bounded append-only registry/artifact binding.
2. `serving/snapshots.py`: detached typed Daily/Intraday capture and retrieval.
3. `serving/unified.py`: exact routing, execution receipts, explicit replay.
4. `serving/monitoring.py`: deterministic scoped data/output drift checks.
5. `forecasting/prospective.py`: prediction-before-outcome ledger/evaluation.
6. Focused new unit/contract/offline integration tests and synthetic helpers as
   necessary; preserve all existing source/config/tests/reports/contracts.
7. Run explicit focused and justified regression selections under unchanged
   pre-collection isolation, then AST/whitespace/import/preservation checks.
8. Reconcile unique JUnit identities and update this same report with actual
   results, failures/retests, exact selections and known limitations; stop.

Use existing Python 3.12.10 environment; no installation, upgrades, network,
DNS/HTTP, providers, credentials/environment files, real/historical/Test data,
deployment, live prediction service, commit or push. No next phase is authorized.

## 4. Preservation and evidence

253 existing files were SHA-256 baselined from explicit permitted source/test/
config/script/skill/license/frontend roots and named root documents/Phase 2–5
reports before implementation. Data, results, credentials and environments were
excluded. Entry scoped Git status retains preexisting README.md and training.py
modifications plus earlier untracked deliverables. No existing file is authorized
to change. Baseline and subsequent machine-readable test/static evidence live at:

`C:\Users\Admin\AppData\Local\Temp\asm-phase6-offline-fed8ac8d9d6b4cbb8ead554b42f35472`

## 5. Implemented behavior and technical decisions

### Registered artifacts and versions

`OfflineArtifactIndex` binds the existing CandidateRegistry registration key
`(model_id, model_version, run_id)` to a separately retained ArtifactReference.
Every bind/resolve revalidates registration, nested manifest, exact Validation
evidence, artifact manifest/payload integrity, metadata, schema and supported
runtime through the existing loader. Registration needs an explicit Validation
evaluation cutoff and cannot precede it or recorded training. Prediction cutoff
must also follow registration and artifact creation. No clock is fabricated.

Bindings are bounded, thread-safe and append-only. Successful mutations append
ordered hash-chain audit events; failed binds do not. There is no latest alias,
artifact discovery, fallback, promotion or production resolver. Model version
1.0.0 and exact existing Python/NumPy/sklearn compatibility remain enforced.
The existing registry accepts the four mandatory ASM ModelKind IDs. Supplemental
Gradient Boosting remains supported by its unchanged standalone artifact/inference
path; Phase 6 does not silently widen that earlier registry contract.

### Snapshots, routing and temporal alignment

`OfflineSnapshotManager` captures detached typed Daily or Intraday feature input,
retains the selected stock/session or candle, exact cutoff, horizon, schema,
feature version and explicit freshness duration, and revalidates retained hashes
on retrieval. Daily capture reuses the existing causal-feature, lineage and clock
checks. Intraday capture reconstructs existing typed dependencies, requires exact
per-row decision cutoff, closed/available/retrieved sources and both event-end
and availability freshness. Missing numeric values remain None with their existing
reason/status evidence; capture does not make them usable for inference.

Daily snapshot_id intentionally matches the existing inference input digest.
The separate content_digest also pins wrapper schema and freshness policy.
An identical input ID cannot overwrite a different policy. The retained supplied
FeatureSet can contain other rows; inference selects only the explicitly named
row and validates its complete dependency closure against cutoff. No other row
is treated as a model input merely because it is retained in that supplied set.

`OfflineUnifiedPredictionService` resolves the explicit snapshot and route.
Daily delegates to the existing OfflineDailyInference with an exact registered
artifact; it adds no estimator execution implementation. Intraday retains its
existing `intraday:1m:Nbars` / `intraday:5m:Nbars` horizon and returns BLOCKED with
`INTRADAY_MODEL_UNAVAILABLE`, no probability and no Daily registry/model operation.
Cross-horizon routing rejects. No live service, API/MCP/dashboard hook or provider
factory was added. The old production serving boundary still rejects execution.

Existing NewsAlignment/revision/availability behavior and Daily market-context
alignment are reused and covered by regression. No news feature fusion, missing
news imputation or changed Daily/Intraday feature contract is introduced. A new
news-aware model/schema or Intraday model needs separately approved work.

### Reproducibility

Immutable execution receipts bind request, snapshot ID and policy digest,
symbol/horizon/cutoff, feature/schema version, registration binding, pinned artifact
manifest and actual output digest. Request identities cannot be overwritten;
explicit replay resolves the same input/model again and rejects any output
digest difference. Independently rebuilt registry/snapshot/service instances
reproduce the same receipt in the new tests.

Current-run separate-process artifact verification reuses the established guarded
writer/reader tests: writer PID **52896**, reader PID **69692**, separate_process
true; all five artifact kinds reproduced input/metadata/output identities with
maximum absolute probability difference **0.0** (tolerance 1e-12). Reader patches
fit/preprocessing/modeling/production-resolution entry points to fail and records
fit_called=false. This is fresh-process artifact evidence, not a claim that the
new in-memory registries, snapshots or ledgers persist across processes.

### Data and model-output drift

Pure monitoring compares supplied synthetic, ordered half-open baseline/current
windows. Scope includes stock, exact horizon, model ID/version/run, pinned artifact
manifest and feature version/schema/order. Different runs/artifacts/horizons cannot
be pooled merely because their semantic version is the same. Windows must be
chronological, nonoverlapping, available and complete by the assessment cutoff.

Policy ID/version, minimum samples, KS and missing-rate thresholds and strict `gt`
or inclusive `ge` boundary are explicit. No operational threshold is selected.
Per-feature empirical two-sample KS and signed current-minus-baseline missing-rate
changes are retained. Missing-rate flags require sufficient total observations;
KS requires sufficient nonmissing observations. All-missing windows can retain an
observable missingness flag while KS and overall status stay INSUFFICIENT_DATA.
No missing value is substituted with zero. Probability-output drift is reported
separately and is not described as predictive performance or parameter drift.

### Prospective evaluation

`ProspectiveLedger` accepts actual typed offline Daily receipts, a predeclared
fixed 0.5 EvaluationPolicy matching existing Daily output, explicit issuance/
recording clocks and an explicit future target event on a later Vietnam market
date. It does not invent the next exchange session or calculate an Intraday label.
Recording must precede the target event; append clocks cannot move backward within
the instance. Predictions, policy and outcomes cannot be replaced retrospectively.

An outcome requires an already recorded prediction and exact digest, snapshot,
stock/horizon/model/version/run and target event. Event, availability, retrieval
and recording clocks remain distinct. Reports include only predictions recorded
by as_of and outcomes recorded/known by that cutoff; later outcomes cannot make
an earlier report appear evaluated. Immature and mature-but-missing observations
remain separate. Metrics reuse evaluate_binary with the predeclared policy;
grouping isolates stock, horizon, run, feature schema and pinned model artifact.
No outcome-driven tuning, calibration, acceptance or model selection occurs.

## 6. Files created, modified and deleted

**13 new files; 0 preexisting files modified; 0 files deleted.**

| New file | Responsibility |
|---|---|
| `src/asm_ml/registry/offline_index.py` | Registered identity to pinned artifact binding and mutation evidence |
| `src/asm_ml/serving/snapshots.py` | Detached Daily/Intraday snapshot capture and consistency |
| `src/asm_ml/serving/unified.py` | Offline routing, exact execution receipts and replay |
| `src/asm_ml/serving/monitoring.py` | Scoped data and probability distribution drift |
| `src/asm_ml/forecasting/prospective.py` | Prediction-before-outcome ledger and fixed-policy metrics |
| `tests/unit/phase6_fixtures.py` | Composition of existing generated artifact fixtures |
| `tests/unit/test_offline_registry_index.py` | 31 registration/integrity/version/clock cases |
| `tests/unit/test_offline_snapshots.py` | 29 temporal/snapshot/immutability cases |
| `tests/unit/test_unified_offline_service.py` | 31 actual routing/replay/isolation cases |
| `tests/unit/test_offline_monitoring.py` | 119 hand-calculated drift/identity/clock/numeric cases |
| `tests/unit/test_prospective_evaluation.py` | 27 maturity/identity/backdating/metrics cases |
| `tests/contract/test_phase6_offline_workflow.py` | 5 actual whole-flow contracts |
| `docs/PHASE_6_REPORT.md` | This sole official Phase 6 report |

All 253 entry-baselined files remain byte-identical, including earlier untracked
Phase 2–5 work, source/contracts/tests/configuration, old reports, architecture,
skills and the preexisting README.md / forecasting/training.py modifications.
No README, architecture, governance, contract, environment or manifest change was
needed. Current scoped HEAD readback is ae4e3c7a3f6ebdbac6fdd93ad2ecfafa0b0e8775;
older report HEAD values are historical, not an assertion about this entry state.
No staging, commit or push was performed.

## 7. Actual test results and unique identities

Final reconciled evidence: **918 unique selected tests with latest PASS**;
**0 unresolved failures, 0 errors, 0 skipped**. This is not the whole repository
suite. Unique Phase 6 tests: **242**. Existing regression/reproducibility: **676**.

| Current-run selection | Pass | Fail | Error | Skip | Exit | Duration |
|---|---:|---:|---:|---:|---:|---:|
| Initial unified/prospective units |56|1|0|0|1|181.12s|
| Intermediate expanded index + workflow contracts |33|3|0|0|1|88.193s (JUnit)|
| Combined six-file Phase 6 selection |239|0|0|0|0|307.05s|
| Final monitoring after missingness hardening |119|0|0|0|0|0.42s console / 0.36s JUnit|
| Reviewed existing regression, 16 files |674|0|0|0|0|260.82s|
| Separate guarded writer process |1|0|0|0|0|35.04s|
| Separate guarded reader process |1|0|0|0|0|10.74s|

The monitoring delta was validated in its full targeted 119-case file after the
combined selection had loaded the preceding monitoring implementation. Its 116
shared identities replace earlier outcomes; three additional cases are new.
Thus 239 + 119 - 116 = **242** unique new cases, not 358. Adding the disjoint
674 regression and two fresh-process cases yields **918** unique latest PASS.
Successful exploratory subruns are not added to this total.

Disclosed intermediate failures, all resolved without weakening old assertions:

- New `test_missing_explicit_snapshot_and_receipt_have_safe_errors` expected an
  invented error name; corrected the new assertion to the implemented stable
  `SNAPSHOT_MISSING`. Behavior and source were retained.
- Three new workflow contract fixtures used same-session +1h outcome assertions.
  The prospective boundary correctly rejected them; fixtures were corrected to
  explicit synthetic future-session event assertions. Five contract cases then
  passed in a targeted run and all five also passed in the combined selection.
- Review also hardened new code before final validation: registration cannot
  predate its Validation evidence; nested manifest/outcome digest corruption is
  rejected; evaluation policy cannot change; monitoring scopes include training
  run/pinned artifact; all-missing data retains observable missingness evidence.

Each final JUnit `(classname, name)` identity and latest status/run is retained in
external `unique-test-identities.json`. It contains all 918 identities; the
242 new identities belong to the six explicit new test files in section 6.
`verification-summary.json` retains per-run counts/durations and deduplication.
No historical Phase 1–5 pass total substitutes for current-run evidence.

### Commands and explicit selections

Existing interpreter: `.venv-interfaces/Scripts/python.exe`, Python 3.12.10;
pytest 9.2.0; NumPy 2.5.4; scikit-learn 1.9.1. No package or virtualenv change.
Root-run invocations used this exact argument shape from E:\ASM_MachineLearning:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
& '.\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest `
  -c 'E:\ASM_MachineLearning\pyproject.toml' `
  --rootdir 'E:\ASM_MachineLearning\tests' `
  --confcutdir 'E:\ASM_MachineLearning\tests' `
  --capture=sys -p no:cacheprovider -p no:logging `
  --basetemp (Join-Path $asmRun 'fixtures') `
  --junitxml (Join-Path $asmRun 'junit.xml') @asmTargets -q -rs
```

Run directories were created once with New-Item -ErrorAction Stop; output was
retained with Tee-Object and the actual process exit/start/end in execution.json.
Use a fresh external parent for any reproduction, not the completed directories.
Exact final target arrays are retained in `focused-final/selection.txt` and
`regression-01/selection.txt` under section 4's evidence root.

The combined new selection comprised:

```text
tests/unit/test_offline_registry_index.py
tests/unit/test_offline_snapshots.py
tests/unit/test_offline_monitoring.py
tests/unit/test_unified_offline_service.py
tests/unit/test_prospective_evaluation.py
tests/contract/test_phase6_offline_workflow.py
```

Reviewed regression selection (justified by reused implementation/dependencies):

```text
tests/unit/test_candidate_registry.py
tests/unit/test_model_acceptance.py
tests/unit/test_inference_governance.py
tests/unit/test_daily_artifacts.py
tests/unit/test_daily_artifact_safety.py
tests/unit/test_offline_daily_inference.py
tests/unit/test_intraday_contracts.py
tests/unit/test_intraday_freshness.py
tests/unit/test_intraday_features.py
tests/unit/test_news_alignment.py
tests/unit/test_isolation.py
tests/unit/test_daily_pipeline.py
tests/contract/test_model_lineage.py
tests/contract/test_daily_artifact_contracts.py
tests/contract/test_intraday_pipeline_contracts.py
tests/integration/test_intraday_pipeline_offline.py
```

Writer then reader were launched as separate pytest processes by PowerShell,
with the same guarded root flags and common external `fresh-process` parent,
distinct `writer-fixtures` / `reader-fixtures` basetemp and JUnit/output files:

```text
tests/integration/test_daily_artifacts_offline.py::test_01_writer_saves_actual_phase3_candidates_and_predictions
tests/integration/test_daily_artifacts_offline.py::test_02_reader_loads_without_training_and_reproduces_predictions
```

No test creates a subprocess or disables the existing guard. The outer launcher
also explicitly verifies writer_pid != reader_pid and separate_process=true.

Final monitoring original evidence was generated at
`C:\Users\Admin\AppData\Local\Temp\asm-phase6-monitoring-missingness-4cfca8aa1988451fbef53cfc0c671f6d`;
its raw JUnit/output/static evidence is copied to the consolidated `monitoring-final`
directory. It used the same interpreter, environment flags, absolute config/
root/confcutdir, capture/plugin flags and `-q -rs` invocation above, with the
single target `tests/unit/test_offline_monitoring.py` and original external run
directory as basetemp/JUnit/output parent. The initial workflow failure XML remains at
`C:\Users\Admin\AppData\Local\Temp\asm-phase6-contract-a43f915d.xml` and its
successful targeted repair at `C:\Users\Admin\AppData\Local\Temp\asm-phase6-workflow-d06ac91b.xml`.

## 8. Static, preservation and isolation verification

- AST and whitespace: **212 explicitly allowlisted Python files parsed**, including
  all **12 new Python files**; 0 syntax/trailing-whitespace errors. New files also
  passed tab/final-newline checks. No compilation cache was created.
- All new source modules imported during guarded collection/execution. No import
  smoke outside the reviewed boundary was needed.
- Preservation: rehashed exactly the 253 baseline paths; **253 unchanged, 0 changed**.
  No data/credentials/results/environment directory was inventoried or hashed.
- Final new Python hashes match the static evidence after test reconciliation.
- All 58 entry scoped-status lines remain, with exactly 13 new Phase 6 additions
  and no removed entry. All four intermediate failed test identities were mapped
  to final PASS in `final-handoff-checks.json`.
- Scoped `git diff --check --no-ext-diff --no-textconv`: exit 0; existing README
  LF-to-CRLF warning only. This warning did not cause a README rewrite. New
  untracked files are covered by explicit AST/whitespace checks.
- Git commands used `-c core.fsmonitor=false -c core.untrackedCache=false
  --no-optional-locks` and named source/test/docs/config/script/license/skill/
  frontend/root-document pathspecs, never whole-repository/data discovery.
- Exactly one new official Markdown report exists: docs/PHASE_6_REPORT.md.

Unchanged tests/conftest.py installs its guard before collection. Explicit test
paths, plugin-autoload/cache/logging disabled, bytecode disabled, sys capture and
external fixtures/JUnit prevent accidental repository writes or broad discovery.
The guard rejects repository data/results/artifacts/logs, aliases, recursive
discovery, subprocesses and network/DNS. Negative tests use lexical/disposable
boundaries and do not inspect actual protected contents. No Test Firewall content,
real/historical dataset, .env or credential was read or used. No real provider,
network/DNS/HTTP, installation, deployment, live service, commit or push occurred.
The Python guard is not represented as an OS sandbox for hostile native code.

External machine-readable evidence includes entry-baseline.json, entry-status.txt,
static-selection.txt, static-preservation-summary.json, diff-check.txt,
final-status.txt, verification-summary.json, unique-test-identities.json and each
run's raw JUnit/output/execution metadata. These are test evidence, not additional
official Markdown reports.

## 9. Limitations, BLOCKED requirements and NOT_RUN

Bindings, snapshots, receipts and prospective ledgers are bounded in-memory,
single-instance/process objects. Locks do not provide durable/shared storage,
transactions, trusted timestamps, access-control administration or crash recovery.
The existing JSON artifact store is durable; the new execution-history objects
are not. No new database, broker, scheduler or monitoring stack is introduced.

Synthetic origin, sessions, target event, provenance and availability facts are
caller declarations. In particular existing IntradayFeatureSet lacks an origin
field, so capture requires an explicit SYNTHETIC declaration but cannot authenticate
its truth. Digests commit supplied bytes/values and separately trusted references;
they are not signatures, provider permission or independent provenance attestation.
Prospective targets are explicit synthetic binary outcome assertions, not verified
market closes. The caller supplies the intended next trading session; the ledger
only rejects same/earlier-session dates and does not infer an exchange calendar.

| Requirement depending on external approval/evidence | Status |
|---|---|
| Real provider permission, source mappings/calendar/units, availability and accepted historical coverage | BLOCKED; Phase 1 items remain deferred, not waived |
| Phase 5 original acceptance-criterion mapping/formal Owner acceptance | PENDING Owner review; no silent closure |
| Intraday model training/acceptance/execution | BLOCKED/model unavailable; independent offline routing is verified |
| Model-version/runtime migration beyond existing supported contracts | BLOCKED pending explicit approved contract/migration policy |
| News-aware inference schema/model fusion | Not introduced; existing alignment retained, separate approval needed |
| Real-data drift baseline, operational thresholds and prospective outcomes | BLOCKED; synthetic evaluator only |
| Production-approved models, online serving or deployment | BLOCKED; no promotion mechanism or gate opening |

NOT_RUN: full repository suite; unselected provider/live/API/UI/framework tests;
actual transport/network/DNS/HTTP; credentials; real/historical/Test data;
real training/evaluation; live/production inference; deployment; concurrency/load
or hostile-native-code security certification. Ruff/Black/mypy are not configured
and were not installed or run. No Test-driven model/feature/threshold/calibration
choice and no real-data predictive-performance claim is made.

## 10. Phase 6 acceptance and stop

| Authorized offline requirement | Verified result |
|---|---|
| Model registry/versioning | PASS: exact registered key/artifact/evidence binding; integrity/runtime/version rejection; append-only audit |
| Unified prediction service | PASS offline: actual registered Daily delegation and immutable receipts |
| Daily/Intraday horizon isolation | PASS: exact namespaces; Intraday model unavailable without Daily fallback |
| Snapshot manager and temporal alignment | PASS: selected dependency clocks, schema, freshness, immutable capture/retrieval; existing news/context regression |
| Reproducibility | PASS: explicit replay/rebuilt instances plus separate-process artifact reader without fitting |
| Data/model-output drift | PASS synthetic: hand-calculated KS/missingness, strict scope/windows/policy and insufficient-data behavior |
| Prospective evaluation | PASS synthetic: record-before-outcome, scope/maturity/as-of isolation, fixed existing metrics |
| Test/static/preservation evidence | PASS selected scope: 918 unique latest PASS, 212-file AST, 253 existing files unchanged |

**Phase 6 authorized independent offline software scope is complete and verified.**
This is not formal Owner acceptance, Phase 1/5 closure, real-data validation or
production readiness. Data Readiness **NOT_READY**, Phase 1 **PARTIAL**,
existing governance Phase 2 **NO**, provider
selection **null**, real_readiness_eligible **false**, real dataset acceptance
**NOT_VERIFIABLE**, and Production **BLOCKED** remain unchanged.

Stop here for Owner review of this implementation and evidence. No next phase,
new provider approval, Data Readiness opening or Production gate opening is
started or implied.
