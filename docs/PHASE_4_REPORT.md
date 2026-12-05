# Phase 4 — Daily Model Artifact & Inference

**Date:** 2026-12-05 (Asia/Bangkok). **Status: PASS — authorized offline/synthetic software scope.**
**Owner acceptance:** pending human review; real-data and production gates remain closed.

This is the sole Phase 4 Markdown report. Audit, GAP analysis, plan, implementation,
verification, limitations and acceptance are consolidated here.

## 1. Executive Summary

Implemented controlled durable artifacts and explicit unlabeled Daily inference
for all five Phase 3 candidate types: Logistic Regression, KNN, Decision Tree,
Random Forest and supplemental Gradient Boosting. Saved Train-fitted preprocessing
and model state survive JSON round-trip and loading in a different Python process.
Manifest, checksum, exact runtime/model/schema and provenance checks fail closed.

Final reconciled results: **132 unique Phase 4 cases PASS + 722 existing regression
cases PASS = 854 distinct verified cases**, with **0 unresolved failures/errors
and 0 skipped**. Initial test-wiring defects and successful reruns are disclosed
in section 6. Repeated executions are not added to the distinct count. A separate
reader process reproduced all five models with maximum absolute probability
difference **0.0**, without fitting or fallback.

Created 11 files: 4 source modules, 6 test/helper files and this report. No existing
file was modified or deleted by Phase 4. All 206 entry-baselined files, including
Phase 1–3 deliverables and preexisting local changes, remain byte-identical.
Production serving, candidate registry, labels/features and governance remain
unchanged. No winner, promotion, API/UI, aggregation, Intraday or News was added.

## 2. Initial Audit

Read AGENTS.md, PROJECT_ARCHITECTURE.md, README.md and the Phase 1–3 reports;
inspected actual modeling/training, registry/serving, datasets/features, lineage,
provenance, configuration and the pre-collection synthetic isolation guard.
Applied local ml-inference-serving, pytest-engineering, backend-security and
data-validation skills. Source and actual execution are the capability evidence.

Entry Git status contained preexisting README.md and forecasting/training.py
modifications and 27 untracked earlier-phase/evidence files. These are preserved.
206 existing allowlisted files were SHA-256 baselined outside the repository.
No data, results, credentials or environment file was included in that inventory.

The architecture's historical roadmap calls Phase 4 News Intelligence and puts
unified inference in Phase 6. Sections 22 and 28–29 distinguish historical
direction from Owner-authorized offline execution. The current explicit request
defines this Phase 4 as Daily Model Artifact & Inference. No roadmap, old report
or governance gate was rewritten to hide that numbering difference. The current
express implementation scope supersedes the initial read-only audit restriction
only for this offline work; it does not authorize real-data access.

Phase 3 supplies five fitted candidates, Train-fitted median imputer/scaler and
validated ModelManifest/DailyModelMetadata. Estimators and registry were in memory;
there was no durable artifact loader. Existing candidate.predict() requires a
labeled held-out DatasetPartition bound to its original panel. Future unlabeled
inference therefore needs an additive boundary, rather than an invented target.
Existing serving deliberately remains RUNTIME_GATE_BLOCKED.

Installed runtime confirmed: Python 3.12.10, NumPy 2.5.4, scikit-learn 1.9.1,
pytest 9.2.0. No package was installed or changed.

## 3. GAP Analysis

| GAP | Minimal action | Safety boundary |
|---|---|---|
| No persistence | Explicit append-only offline artifact store | Trusted local root; no discovery or overwrite |
| No safe serialization | Fixed-type JSON numeric pipeline codec | No pickle/joblib, dynamic imports or caller-selected classes |
| No durable metadata | Preserve Phase 3 metadata and full training lineage | Reconstruct through existing contracts and verify derived digests |
| No integrity/version checks | SHA-256, artifact/model/schema/runtime versions | Fail closed; checksum is not authentication |
| Only labeled held-out prediction | Separate FeatureSet + selected stock/session inference | No successor/label required; no training/fallback |
| Temporal/schema/source risks | Reuse schema/lineage validation and explicit cutoff/freshness | Reject missing, future, stale or incompatible input |
| No fresh-process evidence | Separate guarded writer/reader pytest processes | Do not weaken existing subprocess/network/data guard |

## 4. Architecture & Implementation

The following plan was recorded in this report before implementation:

1. Add artifact/metadata serialization and fixed estimator codec modules; preserve
   forecasting/training.py and existing registry/serving contracts.
2. Add serving/offline_daily.py for explicit artifact selection and unlabeled
   synthetic Daily inference, reusing saved fitted preprocessing.
3. Add bounded synthetic fixtures, unit/contract/integration tests for all five
   algorithms; verify fresh-process loading without selecting a winner.
4. Run focused/relevant explicit regression, static/import/whitespace, preservation
   and scoped Git checks under unchanged isolation.
5. Record actual evidence and acceptance here; do not start Phase 5.

Implemented modules:

- `registry/artifacts.py`: ArtifactReference and OfflineDailyArtifactStore. The
  trusted caller supplies an absolute private local root and explicit artifact ID.
  `save(candidate, metadata, artifact_id=..., created_at=...)` checks the fitted
  Phase 3 candidate, metadata and inspectable training source, then writes
  pipeline.json followed by manifest.json. Exclusive directories/files prevent
  identity overwrite. Interrupted saves remain incomplete; old artifacts are not
  deleted or silently repaired.
- `load(reference, expected_schema_digest=..., expected_feature_version=...)`
  requires a separately retained artifact/model/version reference with manifest
  SHA-256. It validates that digest, exact manifest fields/runtime, payload
  size/SHA-256, typed metadata, estimator/config and feature compatibility before
  returning an offline candidate. No latest alias, discovery, production resolver,
  caller-supplied artifact path or model fallback exists.
- `registry/_artifact_metadata.py`: closed JSON graph with a fixed vocabulary of
  existing metadata, feature/dataset, provenance and lineage classes. Constructors
  revalidate nested records, partitions and derived digests. Unknown classes,
  cycles, duplicate keys, malformed Decimal/time values, extra fields and
  unreachable nodes reject. Legacy facts retain None/UNKNOWN.
- `registry/_daily_artifact_codec.py`: explicit numeric prediction state for the
  original imputer/scaler and all five estimators. No pickle, joblib, eval, generic
  state restore or payload-driven imports/classes/dtypes. Shapes, values and tree
  topology are checked before fixed native construction. KNN rebuilds only its
  fixed Euclidean search index from saved training features, without estimator
  fitting. GB reconstructs its fixed binary loss/prior and trees. Training-only
  transient state is omitted.
- `serving/offline_daily.py`: DailyInferenceRequest, OfflineDailyInference and an
  immutable traceable DailyInferenceResult. Predict consumes a complete existing
  synthetic FeatureSet plus explicit stock/session, artifact, decision cutoff,
  freshness duration and request ID. It needs no label/successor close for the
  terminal observed session.

Inference reuses feature_schema_digest, FeatureSet/FeatureRow contracts and
checked_source_lineage. It enforces ordered schema/config/version, finite observed
values, trained stock/index source identities, complete selected stock/context
prefix lineage and dependency clocks no later than cutoff. Joined context numeric
columns must equal their exact declared dependencies. Freshness uses current
source availability; recent retrieval cannot disguise stale availability.
Decisions must follow training outcomes, recorded fit and artifact creation.
All missing numeric features reject, rather than silently invoking imputation.

Saved Train-fitted imputer/scaler state is restored unchanged and used; there is
no fit/refit in inference. Results include model/artifact/version/checksum,
stock/session, UTC decision time, probability, fixed 0.5 threshold prediction,
schema, request ID, input snapshot/dataset/panel/source IDs and selected lineage.
Status remains predicted_offline, horizon1d, real readiness false and production
BLOCKED. The label remains next-session close > current close =>1, otherwise0;
no calendar-day successor is invented.

Conservative limits: 64 MiB payload, 128 KiB manifest, 512 features, 2,000,000
numeric elements, 100,000 nodes per tree and depth64. Artifact format and model
version1.0.0 are explicit. Python patch/NumPy/sklearn versions must match exactly.
Paths are checked lexically before filesystem probes. Traversal, network/device/
alternate-stream, NUL, short-path aliases and symlink/reparse roots reject.
Historical data and protected runtime repository areas cannot be artifact roots.

Example boundary using caller-supplied synthetic objects and explicit clocks:

```python
from asm_ml.registry.artifacts import OfflineDailyArtifactStore
from asm_ml.serving.offline_daily import DailyInferenceRequest, OfflineDailyInference

store = OfflineDailyArtifactStore(private_absolute_root)
references = {
    model_id: store.save(
        candidate, phase3_result.metadata[model_id],
        artifact_id=explicit_artifact_ids[model_id], created_at=explicit_created_at,
    )
    for model_id, candidate in phase3_result.candidates.items()
}
request = DailyInferenceRequest(
    reference=references[explicit_model_id], symbol=explicit_stock,
    trading_date=explicit_session, prediction_as_of=explicit_cutoff,
    max_feature_age=explicit_freshness_duration, request_id=explicit_request_id,
)
result = OfflineDailyInference(store).predict(synthetic_feature_set, request)
```

The example exports every candidate and selects only the caller's requested
identity, without ranking. Preserve references outside the artifact directory's
write boundary. Saving/predicting does not promote a production model.

## 5. Files Created/Modified

Created (11):

| File | Responsibility |
|---|---|
| `src/asm_ml/registry/artifacts.py` | Offline artifact store, manifest, pinned reference and compatibility |
| `src/asm_ml/registry/_artifact_metadata.py` | Typed metadata/lineage JSON graph |
| `src/asm_ml/registry/_daily_artifact_codec.py` | Fixed fitted-pipeline numeric JSON codec |
| `src/asm_ml/serving/offline_daily.py` | Unlabeled synthetic Daily inference |
| `tests/unit/artifact_fixtures.py` | Actual deterministic Phase 2/3 fixtures and temporary helpers |
| `tests/unit/test_daily_artifacts.py` | 54 artifact cases |
| `tests/unit/test_offline_daily_inference.py` | 42 inference cases |
| `tests/unit/test_daily_artifact_safety.py` | 28 malformed-state/context/numeric cases |
| `tests/contract/test_daily_artifact_contracts.py` | 6 contract cases |
| `tests/integration/test_daily_artifacts_offline.py` | 2 writer/reader integration cases |
| `docs/PHASE_4_REPORT.md` | Sole Phase 4 report |

Modified existing files: **none**. Deleted: **none**. README and training.py retain
their entry Git modifications and unchanged entry hashes. Earlier untracked files
remain untouched. No Phase 1–3 report, architecture, config, skill, package manifest
or existing test was edited. Generated artifact/evidence files stay outside repo.

## 6. Test Results

Actual current-run invocations:

| Invocation | Passed | Failed | Errors | Skipped | Exit | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Artifact smoke |54|0|0|0|0|117.56|
| Initial full focused selection |120|1|8|0|1|321.59|
| Affected-case repair rerun |16|0|0|0|0|36.96|
| Supplemental integer/float GB-rate cases |3|0|0|0|0|34.87|
| Relevant existing regression, 17 files |722|0|0|0|0|886.44|
| Separate-process writer |1|0|0|0|0|85.39|
| Separate-process reader |1|0|0|0|0|12.58|

Initial focused defects were new test wiring: one helper supplied reference twice,
and eight setups lacked imported fixture dependencies. Corrected the helper call
and explicit imports; all affected cases then passed. The16-case rerun contains
nine formerly failing/error cases and seven repeated passing parameter cases.
No assertion or guard was weakened. The initial failed output remains preserved.

The codec also received a legitimate compatibility fix: existing GB config
permits integer learning_rate=1, which must not become1.0 before strict parameter
checks. Three actual generated Train-only fit/round-trip tests cover1,1.0,0.1;
these are contract cases, not tuning or Test-driven model selection.

JUnit identities were reconciled using latest outcomes:129 initial focused cases
plus3 new numeric cases = **132 unique Phase 4 cases, all final PASS**. The722
regression identities are disjoint: **854 unique verified PASS**, **0 unresolved
failures/errors,0 skipped**. Smoke, repair repetitions and fresh-process repeats
are not added again. Historical Phase 3 total2,880 is not current Phase 4 evidence.

Regression covers labels/features/context/datasets, training/preprocessing and
boundary hardening, GB/modeling/evaluation, candidate/acceptance metadata,
inference governance, isolation, model lineage and offline modeling integration.
No live provider test or unrestricted test discovery was run.

## 7. Verification Evidence

External evidence directory:
`C:\Users\Admin\AppData\Local\Temp\asm-phase4-artifacts-f8d8d8f1d6d64146a047b81b62e5c692`.

- final-test-summary.json: deduplicated identities/counts and fresh-process proof.
- regression-selection.txt, regression-output.txt, regression-junit.xml,
  regression-execution.json:17 targets, output and start/end/exit.
- focused-final/{selection.txt,output.txt,junit.xml,execution.json}: initial run,
  including the disclosed wiring failures.
- focused-repair-{selection.txt,output.txt,junit.xml,execution.json} and
  rate-contract-{output.txt,junit.xml,execution.json}: successful corrections.
- fresh-process/writer-*, reader-* and reader-fixtures/reader-evidence.json:
  distinct-process verification and externally retained references.
- entry-baseline.json, entry-status.txt, static-selection.txt,
  static-preservation-summary.json, diff-check.txt, final-scoped-status.txt:
  permitted inventory, static, preservation and Git evidence.

Regression ran **2026-12-05 12:24:02–12:38:49 +07:00**. Initial focused ran
12:33:39–12:39:02; repair ran12:40:20–12:40:58. These are execution clocks;
fixture/model/data timestamps are caller-supplied simulated clocks.

Fresh writer PID10656 and reader PID22604 differ. All five model IDs restored;
metadata/input/output digests matched and maximum probability difference was0.0
(asserted tolerance1e-12). Reader patches estimator/preprocessing fit, candidate
training, modeling execute and production resolution to fail if called;
fit_called=false. Normal isolation remained active. PowerShell launched the two
guarded pytest processes sequentially; no subprocess is created inside a test,
and the existing subprocess guard is never disabled.

All invocations use the existing interpreter with the following argument shape;
the actual explicit target lists are recorded in the selection evidence:

```powershell
$asmRoot = 'E:\ASM_MachineLearning'
$asmPython = Join-Path $asmRoot '.venv-interfaces\Scripts\python.exe'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
# $asmExternalRun is a fresh external directory; $asmSelection is explicit.
& $asmPython -B -W error -m pytest -c (Join-Path $asmRoot 'pyproject.toml') `
  --rootdir (Join-Path $asmRoot 'tests') --confcutdir (Join-Path $asmRoot 'tests') `
  --capture=sys -p no:cacheprovider -p no:logging `
  --basetemp (Join-Path $asmExternalRun 'fixtures') `
  --junitxml (Join-Path $asmExternalRun 'junit.xml') @asmSelection -q -rs
```

Focused targets were the five new test modules in section5; the later GB-rate
case ran by exact node. Repair selected the four previously errored contract
nodes plus loaded-revision and invalid-request parameter groups. Exact names are
retained in focused-repair-selection.txt.

Actual regression targets:

```text
tests/unit/test_daily_labels.py
tests/unit/test_daily_features.py
tests/unit/test_market_context.py
tests/unit/test_temporal_dataset.py
tests/unit/test_daily_training.py
tests/unit/test_training_boundary_hardening.py
tests/unit/test_gradient_boosting.py
tests/unit/test_daily_modeling.py
tests/unit/test_daily_evaluation.py
tests/unit/test_candidate_registry.py
tests/unit/test_model_acceptance.py
tests/unit/test_inference_governance.py
tests/unit/test_isolation.py
tests/contract/test_model_lineage.py
tests/contract/test_daily_modeling_contracts.py
tests/contract/test_inference_audit_workflow.py
tests/integration/test_daily_modeling_offline.py
```

Fresh-process exact nodes, run sequentially with different basetemp children
under a single fresh parent:

```text
tests/integration/test_daily_artifacts_offline.py::test_01_writer_saves_actual_phase3_candidates_and_predictions
tests/integration/test_daily_artifacts_offline.py::test_02_reader_loads_without_training_and_reproduces_predictions
```

Use a new external parent when reproducing writer/reader: artifacts and handoff
identities intentionally cannot be overwritten.

Static verification parsed **151 Python files** only under src/tests/scripts:
0 syntax errors,0 trailing spaces/tabs, exit0. All10 new Python files were included.
All new modules imported successfully during guarded pytest collection. All206
entry-baselined files match SHA-256, with0 changes. Scoped git diff --check
--no-ext-diff --no-textconv returned0. The only warning concerned preexisting
README LF-to-CRLF handling; README was not rewritten. Tracked diff does not cover
untracked files; independent AST/whitespace checks cover the new Python files.

Git pathspecs were AGENTS.md, PROJECT_ARCHITECTURE.md, README.md, README_SKILLS.md,
pyproject.toml, Dockerfile, compose.yaml, .dockerignore, .gitignore, src, tests,
configs, docs, scripts, licenses, .agents and .vscode. Commands used
--no-optional-locks and disabled fsmonitor/untracked cache. No whole-repository or
data scan occurred. Exactly one docs/*PHASE_4*.md file exists. Firewall negative
cases use disposable virtual roots and must reject before metadata I/O; the real
protected path was never probed to demonstrate isolation.

## 8. Known Limitations

Synthetic artifacts do not establish data permission, market performance,
independent provenance authenticity or production acceptance. Checksums bind bytes
to a separately trusted reference; they are not signatures. Replacement of both
artifacts and that trusted reference is outside this boundary. Private-root ACLs,
retention and defense against hostile concurrent path replacement remain operator
responsibilities; no authentication system is introduced.

This is an inference-state format, not a training-resume checkpoint or generic
Python serializer. Only current fixed factories and exact runtime versions are
supported; incompatible versions/states/resources fail explicitly. No migration,
older-model fallback or package installation occurs. Full inspectable synthetic
training evidence is retained for existing contract validation; this is not an
approved real-data storage/privacy policy.

Input facts, provenance, sessions and clocks remain supplied assertions. Unknown
facts stay unknown; no exchange calendar, permission or timestamp attestation is
invented. Freshness is an explicit caller duration, not a market-calendar policy.
Probabilities are not investment guarantees. No model is selected as best.

NOT_RUN: live providers/network/DNS/credentials, real-data training/evaluation,
production inference/deployment, unrelated provider/API/UI/news/intraday regression
and long-running concurrency/load tests. They are outside scope. Relevant17-file
regression was selected because all existing source/config/test files remain
byte-identical; no full-suite PASS is claimed. Ruff/Black/mypy are not configured
and were not installed/run. Existing Python-level isolation is not an OS sandbox
for hostile native code; no protected-content/network probe expands that claim.

## 9. Data & Production Readiness

Data Readiness **NOT_READY**; Phase1 **PARTIAL**; governance Phase2 **NO**;
selected_provider_id **null**; real_readiness_eligible **false**; real dataset
acceptance **NOT_VERIFIABLE**; production **BLOCKED**. Offline Phase2/3/4 software
milestones remain distinct from these real-data/acceptance gates.

No live provider connection, actual network/DNS resolution, credentials/.env,
real data, dependency/environment installation/change, commit or push occurred.
Historical/raw/Test data was not used; Test Firewall contents were never accessed.
No provider permission or approved label/feature contract was changed.

## 10. Acceptance Criteria

| Criterion | Outcome and evidence |
|---|---|
| Persist/load actual trained artifacts | PASS:all5 types; typed metadata and Train preprocessing retained |
| Manifest and integrity checks | PASS:pinned manifest, SHA-256/size, malformed/corrupt/missing cases |
| Exact model/version/runtime/schema/order | PASS:unsupported versions/configs/runtime/schema reject |
| Save/load/predict in a fresh process | PASS:distinct PIDs; same digests and probability difference0.0 |
| Valid unlabeled traceable Daily prediction | PASS:terminal input without successor/label; full input/model metadata |
| Invalid/missing/stale/future/conflicting inputs | PASS:explicit errors; context numeric/name/provider and lineage binding |
| Reproducibility/no retrain/fallback | PASS:repeated outputs and reader fit/resolve prohibitions |
| Unit/contract/integration/regression | PASS:132 new +722 existing unique final PASS; setup defects disclosed/fixed |
| Firewall and no real provider/data access | PASS for reviewed execution:unchanged guard, synthetic/temp fixtures |
| Single report and preservation | PASS:this sole Phase4 Markdown;206 existing files unchanged;11 new files |
| No scope expansion | PASS:no API/UI/news/intraday/master/aggregation/dependency/permission/Git history work |
| Data and production readiness | NOT_READY/BLOCKED intentionally unchanged; not an offline acceptance claim |

## 11. Final Conclusion

**Phase 4 Daily Model Artifact & Inference: PASS for authorized offline/synthetic
software scope.** All requested software criteria have verified final outcomes.
Initial new-test wiring failures were corrected and retested. No unresolved
regression, production-source failure or scope deviation remains.

There is no accepted production model, real-data performance claim, provider
approval or automatic governance/phase transition. Owner review remains a human
decision. All prior source/data boundaries and blocked production serving remain.

## 12. Recommended Next Step

Owner reviews this implementation/evidence and explicitly defines the next scope.
Before real-data/production work, decide provider/data acceptance, model-selection/
acceptance criteria, private artifact-root permissions/retention and a runtime
compatibility/migration policy. No winner is chosen here, and **Phase 5 is not
started automatically**.
