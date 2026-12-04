# ASM_MachineLearning — Final Offline Handoff

**Checkpoint:** 2026-12-04 (Asia/Bangkok)
**Workspace:** `E:\ASM_MachineLearning`
**Runtime target:** Windows, Python 3.12

This handoff describes the software that is implemented and verified with
synthetic/offline inputs. It deliberately leaves provider permission, real data,
model acceptance and production inference closed.

## A. Overall status

| Area | Status | Evidence boundary |
|---|---|---|
| Project/configuration and contracts | `IMPLEMENTED_AND_VERIFIED` | Explicit config loader, versioned contracts, provenance and validation |
| Daily offline research workflow | `IMPLEMENTED_AND_VERIFIED` | Panel/lineage, labels, causal features/context, EDA, temporal datasets, four Base Models, OOF/meta, evaluation |
| Candidate registry and acceptance metadata | `IMPLEMENTED_AND_VERIFIED` | Append-only in-memory candidate metadata and synthetic validation reports |
| REST API | `IMPLEMENTED_AND_VERIFIED` offline | FastAPI/Pydantic ASGI contract; Daily prediction remains blocked |
| Dashboard | `IMPLEMENTED_AND_VERIFIED` offline | Streamlit AppTest and bounded metadata projections |
| MCP | `IMPLEMENTED_AND_VERIFIED` offline | SDK 2.3 memory protocol and local stdio runner |
| Provider transport/raw fidelity | `PARTIAL` | Controlled deadline/raw evidence paths exist; real transport bounds remain blocked |
| News and Intraday | `PARTIAL` | Contracts/alignment foundations only; no transport, polling or model |
| Shared state/deployment | `PARTIAL` | Process-local injected state; no persistence or multi-worker authority |
| Provider permission, real coverage and acceptance | `BLOCKED_BY_EXTERNAL_DEPENDENCY` | Owner/provider evidence is still required |

Governance remains: **Phase 1 `PARTIAL`**, **Phase 2 `NO`**, Data Readiness
`NOT_READY`, `selected_provider_id = null`, `real_readiness_eligible = false`,
real dataset acceptance `NOT_VERIFIABLE`, and production runtime gate
`BLOCKED`.

## B. Completed software

- Configuration, data contracts, provenance, strict validation and readiness
  evidence are bounded and in-memory.
- Daily panel/lineage, labels, causal technical features and six-index context,
  EDA, temporal purge/split, Logistic Regression, KNN, Decision Tree and Random
  Forest, OOF-only stacking and evaluation are implemented for synthetic inputs.
- Candidate metadata, manifest/evaluation binding, blocked serving governance,
  request history and audit projections are implemented.
- REST exposes the versioned `/api/v1` metadata and controlled prediction surface.
- Streamlit presents governance, readiness, candidate/evaluation metadata and
  blocked Daily requests.
- MCP exposes 12 bounded tools through the same application service boundary.
  The `asm-ml-mcp` command runs the real SDK stdio transport for a trusted local
  host; it does not add authentication or unblock prediction.

## C. Changes in this handoff

- Added `asm_ml.api.runner` and the `asm-ml-api` console script. It starts a
  deliberate localhost listener only when invoked; importing the API remains
  side-effect free.
- Added the MCP stdio runner and `asm-ml-mcp` console script over the existing
  SDK server. No HTTP MCP transport, shell tool or arbitrary filesystem access
  was added.
- Corrected `README.md` so its status and component inventory match the current
  source, and linked this runbook.

## D. Provider/API integration checklist

The API integrator must supply evidence and configuration on a separate machine:

1. Obtain written permission for the exact provider route, academic ML use,
   retention, derived outputs and sharing terms.
2. Confirm all 10 stock targets and 6 index context symbols, exchange mapping,
   session calendar, daily `1d` resolution and five-year coverage.
3. Confirm OHLCV units, currency, volume semantics, corporate-action/adjustment
   policy, vintage and `available_at` evidence.
4. Configure credentials through the approved environment mechanism. Never put
   them in source, tests, logs or commits. Keep `selected_provider_id` null until
   the Owner accepts all gates.
5. Use the provider adapter contracts: bounded request, source/raw evidence,
   normalized record, provenance, timestamps, stable error mapping, absolute
   deadline, cancellation, byte/page/request caps and finite retry budget.
6. Run Data Readiness and acceptance only after the permission and technical
   evidence is reviewed. Do not bypass validation or modify ML Core.

Daily semantics remain separate from Intraday and News. No provider is selected
by fallback or priority order.

## E. Installation and configuration

Use a new isolated Python 3.12 environment. Do not read `.env`; set only the
approved variables on the integration machine. The exact resolved snapshot is
`docs/runtime_verification/resolved-requirements.txt`.

```powershell
Set-Location E:\ASM_MachineLearning
py -3.12 -m venv .venv-handoff
.\.venv-handoff\Scripts\python.exe -m pip install --isolated --require-hashes -r docs\runtime_verification\resolved-requirements.txt
.\.venv-handoff\Scripts\python.exe -m pip install --isolated --no-deps --editable .
.\.venv-handoff\Scripts\python.exe -m pip --isolated check
```

The verified clean install used Python 3.12.10 and `pip check` exit 0. The
snapshot includes the optional API, Dashboard, MCP and analysis/test runtimes;
the separate `market-data` VCS extra is intentionally not installed by this
offline handoff.

## F. Start commands and health checks

API (localhost only; no provider or model operation is performed at startup):

```powershell
.\.venv-handoff\Scripts\python.exe -m asm_ml.api.runner
```

Equivalent explicit command:

```powershell
.\.venv-handoff\Scripts\python.exe -c "import uvicorn; from asm_ml.api.app import create_app; uvicorn.run(create_app(), host='127.0.0.1', port=8000)"
```

The API app has no module-level `app` object so importing it cannot start a
listener. In this offline state, `GET /api/v1/health` reports service liveness;
project/readiness endpoints continue to report `NOT_READY` and `BLOCKED`.

Dashboard (safe local settings should be supplied by the host configuration):

```powershell
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = 'none'
.\.venv-handoff\Scripts\python.exe -m streamlit run src\asm_ml\dashboard\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

MCP stdio for a trusted local host:

```powershell
.\.venv-handoff\Scripts\python.exe -m asm_ml.mcp.server
```

The MCP process has 12 tools and uses the existing authorization hook when the
embedding host supplies one. No external authentication or role system is
created here. MCP is not a replacement for REST or the prediction service.

## G. Verification results

Earlier guarded regression (not rerun in the final verification below; after the provider hardening and interface
changes): 41 unit files, 13 contract files, 3 framework files and
`TestDNSELiveGateOffline` only — **2,738 passed, 0 failed, 0 skipped, exit 0**
in 475.49 seconds. The live DNSE smoke method was not selected. The run used
the pre-collection isolation guard, disabled pytest plugin autoload/cache/logging,
an external temporary fixture directory and `-W error`.

Additional checks:

- Clean editable install from the locked 64-distribution snapshot: `pip check`
  passed; `asm_ml` import and configuration-only startup passed.
- MCP framework file: **17 passed**.
- MCP stdio subprocess roundtrip: server initialization, 12-tool discovery,
  `project_status` and the `BLOCKED` prediction gate passed.
- AST/trailing-whitespace and bounded diff checks are required for any follow-up;
  no broad repository discovery is part of this handoff.

No provider API, credentials, `.env`, real dataset, production artifact or
protected data was accessed by this handoff. No live HTTP listener or browser
layout run is claimed as production verification.

## H. Known limitations

- Provider permission and real transport operational bounds remain unresolved.
- Instrument/exchange/calendar mapping, units, adjustment/vintage/availability,
  five-year coverage, quality and Owner data acceptance remain unverified.
- Registry contains candidate metadata, not accepted artifacts or promotion.
- Serving intentionally fails closed before provider/model/artifact work.
- News and Intraday have contracts/alignment foundations only.
- REST, Dashboard and MCP state is process-local; independent workers do not
  share history or registry metadata. Persistence requires a separate Owner
  decision and adapter design.
- MCP authorization is an embedding-host hook, not deployed authentication.
- Uvicorn deployment, browser layout and long-running operational monitoring
  still require a separately approved environment check.

## I. Production/Data Readiness status

`Data Readiness = NOT_READY`
`Phase 1 = PARTIAL`
`Phase 2 = NO`
`selected_provider_id = null`
`real_readiness_eligible = false`
`real_dataset_acceptance = NOT_VERIFIABLE`
`production_runtime_gate = BLOCKED`

Synthetic test success does not promote any of these states and does not imply
financial performance or investment certainty.

## J. Owner and API integrator actions

**Owner:** obtain/approve provider permission, confirm the exact use case and
retention/sharing terms, approve provider selection only after B7/B9–B12 evidence,
confirm deployment/auth/shared-state decisions, and approve any production gate
transition.

**API integrator:** install the locked offline environment, verify API/Dashboard/
MCP locally, provide provider evidence and configuration through the approved
secret mechanism, run the bounded integration/data-readiness checks, and report
all missing/stale/version-mismatch states without fabricating probabilities.

**Do not:** read or alter protected data, use synthetic data as real acceptance,
call a provider before permission, select a provider by fallback, or place
credentials in the repository.

## K. Final verification — 2026-12-04

**Offline Software Handoff: `PASS`**, limited to the three final verification
checks requested by the Owner. Recorded at **2026-12-04T18:38:34+07:00 (Asia/Bangkok)**.
This checkpoint does not repeat, sum or replace historical regression runs.

| Final check | Actual result from this run | Exit code |
|---|---|---|
| Existing API runner/framework file | **PASS — 76 passed, 0 failed, 0 errors, 0 skipped; 4.56s** | **0** |
| Existing static convention: AST parsing and trailing whitespace | **PASS — 130 Python files; 0 AST errors, 0 whitespace errors** | **0** |
| Bounded `git diff --check` | **PASS — no diff whitespace errors**; LF-to-CRLF conversion warnings only | **0** |
| Bounded Git status | **20 tracked modified, 129 untracked, 0 staged** at entry; existing changes retained | **0** |

API execution: `2026-12-04T18:36:41.3166751+07:00` to `2026-12-04T18:36:46.5202599+07:00`.
Static execution: `2026-12-04T18:36:41.398243+07:00` to `2026-12-04T18:36:41.654241+07:00`.
The single API file includes
`test_api_runner_wires_the_default_factory_to_loopback`, confirmed passed in the
new JUnit output. Uvicorn is replaced only by that existing test's fake; the
HTTP assertions use real framework response models through in-memory
ASGITransport, without a listener or provider request. The existing pre-collection
isolation guard remains enabled; plugin autoload, bytecode, pytest cache and
logging plugins were disabled. Temporary fixtures and evidence are outside the
repository.

`pyproject.toml` has no configured Ruff/Black/mypy/other linter or formatter;
those tools are **NOT_RUN (not configured)**. No dependency was added. The
existing documented static convention was executed using stdlib `ast.parse`
and `tokenize.open`, with trailing spaces/tabs checked on every line of the
explicit Python selection under `src`, `tests`, `scripts`. Files were parsed,
not imported or executed. No repository-root or dataset discovery was used.

### Commands actually executed

```powershell
$asmFinalRun = 'C:\Users\Admin\AppData\Local\Temp\asm-final-verification-20261204-d77894bc09b34335aed29e41de0483e3'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe' -B -W error -m pytest -c 'E:\ASM_MachineLearning\pyproject.toml' --rootdir='E:\ASM_MachineLearning\tests' --confcutdir='E:\ASM_MachineLearning\tests' --capture=sys -p no:cacheprovider -p no:logging --basetemp (Join-Path $asmFinalRun 'fixtures') --junitxml (Join-Path $asmFinalRun 'pytest-junit.xml') 'E:\ASM_MachineLearning\tests\framework\test_fastapi_runtime.py' -q -rs 2>&1 | Tee-Object -FilePath (Join-Path $asmFinalRun 'pytest-output.txt')
$asmTestExit = $LASTEXITCODE

$asmStaticFiles = @(& rg --files --hidden --no-ignore src tests scripts -g '*.py' -g '!**/__pycache__/**' -g '!**/.env*' -g '!**/*credential*' -g '!**/*secret*')
$asmStaticFiles | Set-Content -LiteralPath (Join-Path $asmFinalRun 'static-selection.txt') -Encoding utf8
# The inline stdlib AST/whitespace checker was piped to:
# & 'E:\ASM_MachineLearning\.venv-interfaces\Scripts\python.exe' -B -

$asmGitPaths = @('AGENTS.md','PROJECT_ARCHITECTURE.md','README.md','README_SKILLS.md','pyproject.toml','Dockerfile','compose.yaml','.dockerignore','.gitignore','src','tests','configs','docs','scripts','licenses','.agents','.vscode')
git --no-optional-locks -c core.fsmonitor=false -c core.untrackedCache=false status --short --untracked-files=all -- @asmGitPaths
git --no-optional-locks -c core.fsmonitor=false -c core.untrackedCache=false diff --check --no-ext-diff --no-textconv -- @asmGitPaths
```

The Git path allowlist intentionally excludes every `data/` subtree,
credentials, `.env`, local environments and protected runtime output areas.
No unbounded repository-wide Git scan was performed. `git diff --check` covers
tracked diffs in that allowlist; untracked paths are listed by status, and the
Python static selection includes untracked Python files in its three allowed
roots. Git's LF/CRLF warnings were recorded without normalizing Owner files.

Evidence for this checkpoint is retained in the external local run directory
`C:\Users\Admin\AppData\Local\Temp\asm-final-verification-20261204-d77894bc09b34335aed29e41de0483e3`: `pytest-output.txt`, `pytest-junit.xml`, `api-execution.json`,
`static-selection.txt`, `static-summary.json`, `git-paths.txt`,
`git-status-before.txt` and `git-diff-check-before-docs.txt`.
The only repository files edited by this final verification are
`docs/FINAL_HANDOFF.md` and `docs/PHASE_1_COMPLETION_REPORT.md`.

### Existing workspace changes (bounded status at entry)

All of the following changes predate this verification. The two handoff
reports already appear in this inventory; their existing contents were retained.

<details>
<summary>149 existing changed/untracked paths; no staging or history operation</summary>

```text
 M .agents/skills/data-validation/SKILL.md
 M .gitignore
 M PROJECT_ARCHITECTURE.md
 M README.md
 M docs/ASM_REQUIREMENTS.md
 M docs/DATA_CONTRACT.md
 M docs/DATA_SOURCE_POLICY.md
 M docs/PHASE_1_COMPLETION_REPORT.md
 M docs/PHASE_1_REPORT.md
 M pyproject.toml
 M src/asm_ml/data/contracts/__init__.py
 M src/asm_ml/data/providers/__init__.py
 M src/asm_ml/data/providers/dnse_adapter.py
 M src/asm_ml/data/providers/dnse_http.py
 M src/asm_ml/data/providers/vn_market_data_adapter.py
 M src/asm_ml/data/validation/__init__.py
 M src/asm_ml/data/validation/daily.py
 M tests/contract/test_contracts.py
 M tests/unit/test_dnse_provider.py
 M tests/unit/test_vn_market_data_adapter.py
?? docs/DATA_LINEAGE_MARKET_CONTEXT.md
?? docs/DATA_PROVIDER_PERMISSION_ASSESSMENT.md
?? docs/DATA_READINESS_SPECIFICATION.md
?? docs/FINAL_HANDOFF.md
?? docs/INTERFACE_DEPENDENCY_PLAN.md
?? docs/INTERFACE_IMPLEMENTATION.md
?? docs/OFFLINE_MODULE_IMPLEMENTATION.md
?? docs/RUNTIME_VERIFICATION.md
?? docs/SHARED_STATE_ARCHITECTURE.md
?? docs/provider_permission_requests/DNSE_ACADEMIC_PERMISSION_REQUEST.md
?? docs/provider_permission_requests/VIETCAP_ACADEMIC_PERMISSION_REQUEST.md
?? docs/runtime_verification/existing-environment-before.json
?? docs/runtime_verification/framework-resolver-report.json
?? docs/runtime_verification/install-report.json
?? docs/runtime_verification/installed-inventory.json
?? docs/runtime_verification/installed-versions.txt
?? docs/runtime_verification/lineage-context-20261203-6efc3c8e/pytest-junit.xml
?? docs/runtime_verification/lineage-context-20261203-6efc3c8e/pytest-output.txt
?? docs/runtime_verification/lineage-context-20261203-6efc3c8e/summary.json
?? docs/runtime_verification/requirements.in
?? docs/runtime_verification/resolved-requirements.txt
?? docs/runtime_verification/resolver-report.json
?? docs/runtime_verification/stabilization-20261203-67ccaf72/pytest-junit.xml
?? docs/runtime_verification/stabilization-20261203-67ccaf72/pytest-output.txt
?? docs/runtime_verification/stabilization-20261203-67ccaf72/summary.json
?? src/asm_ml/api/__init__.py
?? src/asm_ml/api/app.py
?? src/asm_ml/api/runner.py
?? src/asm_ml/api/schemas.py
?? src/asm_ml/application/__init__.py
?? src/asm_ml/application/audit.py
?? src/asm_ml/application/errors.py
?? src/asm_ml/application/services.py
?? src/asm_ml/dashboard/__init__.py
?? src/asm_ml/dashboard/presentation.py
?? src/asm_ml/dashboard/streamlit_app.py
?? src/asm_ml/data/lineage.py
?? src/asm_ml/data/panel.py
?? src/asm_ml/data/providers/contracts.py
?? src/asm_ml/data/providers/vn_market_data/__init__.py
?? src/asm_ml/data/providers/vn_market_data/base.py
?? src/asm_ml/data/providers/vn_market_data/dnse.py
?? src/asm_ml/data/providers/vn_market_data/http.py
?? src/asm_ml/data/providers/vn_market_data/market_hours.py
?? src/asm_ml/data/providers/vn_market_data/vietcap.py
?? src/asm_ml/data/readiness/__init__.py
?? src/asm_ml/data/readiness/assessment.py
?? src/asm_ml/data/readiness/coverage.py
?? src/asm_ml/data/readiness/evidence.py
?? src/asm_ml/data/readiness/quality.py
?? src/asm_ml/data/validation/strict_daily.py
?? src/asm_ml/features/__init__.py
?? src/asm_ml/features/context.py
?? src/asm_ml/features/daily.py
?? src/asm_ml/forecasting/__init__.py
?? src/asm_ml/forecasting/comparison.py
?? src/asm_ml/forecasting/datasets.py
?? src/asm_ml/forecasting/evaluation.py
?? src/asm_ml/forecasting/labels.py
?? src/asm_ml/forecasting/oof.py
?? src/asm_ml/forecasting/stacking.py
?? src/asm_ml/forecasting/training.py
?? src/asm_ml/intraday/__init__.py
?? src/asm_ml/intraday/contracts.py
?? src/asm_ml/mcp/__init__.py
?? src/asm_ml/mcp/server.py
?? src/asm_ml/mcp/tools.py
?? src/asm_ml/news/__init__.py
?? src/asm_ml/news/alignment.py
?? src/asm_ml/news/contracts.py
?? src/asm_ml/registry/__init__.py
?? src/asm_ml/registry/acceptance.py
?? src/asm_ml/registry/candidates.py
?? src/asm_ml/research/__init__.py
?? src/asm_ml/research/eda.py
?? src/asm_ml/serving/__init__.py
?? src/asm_ml/serving/daily.py
?? src/asm_ml/serving/governance.py
?? tests/contract/test_api_contracts.py
?? tests/contract/test_dashboard_contracts.py
?? tests/contract/test_end_to_end_offline.py
?? tests/contract/test_inference_audit_workflow.py
?? tests/contract/test_interface_workflow.py
?? tests/contract/test_mcp_contracts.py
?? tests/contract/test_model_lineage.py
?? tests/contract/test_offline_research_contracts.py
?? tests/contract/test_offline_security_workflow.py
?? tests/contract/test_provider_imports.py
?? tests/contract/test_record_lineage.py
?? tests/framework/test_fastapi_runtime.py
?? tests/framework/test_mcp_runtime.py
?? tests/framework/test_streamlit_runtime.py
?? tests/interface_test_helpers.py
?? tests/unit/research_fixtures.py
?? tests/unit/test_api_surface.py
?? tests/unit/test_application_services.py
?? tests/unit/test_candidate_registry.py
?? tests/unit/test_daily_eda.py
?? tests/unit/test_daily_evaluation.py
?? tests/unit/test_daily_features.py
?? tests/unit/test_daily_labels.py
?? tests/unit/test_daily_oof.py
?? tests/unit/test_daily_stacking.py
?? tests/unit/test_daily_training.py
?? tests/unit/test_dashboard.py
?? tests/unit/test_data_readiness_reports.py
?? tests/unit/test_exceptions.py
?? tests/unit/test_governance_hardening.py
?? tests/unit/test_http_streaming_deadline.py
?? tests/unit/test_inference_governance.py
?? tests/unit/test_interface_lifecycle.py
?? tests/unit/test_intraday_contracts.py
?? tests/unit/test_market_context.py
?? tests/unit/test_mcp_tools.py
?? tests/unit/test_model_acceptance.py
?? tests/unit/test_model_comparison.py
?? tests/unit/test_news_alignment.py
?? tests/unit/test_numeric_bounds.py
?? tests/unit/test_offline_gap_boundaries.py
?? tests/unit/test_offline_readiness_assessment.py
?? tests/unit/test_price_scale_conversion.py
?? tests/unit/test_provider_controls.py
?? tests/unit/test_provider_integrity_workflow.py
?? tests/unit/test_provider_raw_fidelity.py
?? tests/unit/test_readiness_evidence.py
?? tests/unit/test_strict_daily.py
?? tests/unit/test_temporal_dataset.py
?? tests/unit/test_training_boundary_hardening.py
?? tests/unit/test_vendored_vn_market_data.py
```

</details>

### Unverified boundaries and unchanged gates

The broader regression, MCP/Dashboard checks, live listeners/deployment,
provider permission and real operational transport, real dataset coverage and
acceptance, and production inference were **NOT_RUN in this final pass**. Prior
checkpoint results above remain historical evidence, not new test counts.
B7 and B9–B12 remain unresolved; production runtime remains **BLOCKED**.
These real-data/production limits do not change the bounded offline handoff result.

`Phase 1 = PARTIAL`; `Data Readiness = NOT_READY`; `Phase 2 = NO`;
`selected_provider_id = null`; `real_readiness_eligible = false`;
`Real dataset acceptance = NOT_VERIFIABLE`; `Production runtime = BLOCKED`.

No scope expansion, code/config/test/dependency change, provider API call,
real-data or credential use, `.env` read, `data/` access, training/inference run,
or Git staging/commit/push/reset/checkout/stash operation was performed.
