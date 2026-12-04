# Interface implementation checkpoint — 2026-12-03

**Current verified status — lineage/context completion:** real ASGI, native Streamlit
AppTest and MCP SDK execute successfully in the existing `.venv-interfaces`.
The final combined run is **2324 passed, 0 failed, 0 skipped, 0 warnings**, exit 0,
in **227.58s**. Public model/evaluation metadata includes bounded lineage
summaries. Optional dataset/snapshot/lineage request references remain
`UNVERIFIED`, with no executed lineage under the blocked runtime gate. See
[DATA_LINEAGE_MARKET_CONTEXT.md](DATA_LINEAGE_MARKET_CONTEXT.md) for contracts,
file inventory and shared-state limits.
The original implementation/install-pending sections below are historical;
the latest continuation in [RUNTIME_VERIFICATION.md](RUNTIME_VERIFICATION.md)
contain current runtime evidence, fixes, file inventory and remaining limits.

## Scope and initial evidence

This continuation implements software in the existing workspace. It does not
change Data Readiness (`NOT_READY`), Phase 1 (`PARTIAL`), Phase 2 (`NO`), provider
selection (`null`), real readiness eligibility (`false`) or the production
runtime gate (`BLOCKED`). No dependency was installed, resolved or upgraded.
No live API, market/news download, credentials, protected data, staging, commit,
push, reset, checkout, clean or stash was used.

The initial bounded Git check found 11 tracked modified files (930 insertions,
53 deletions), plus untracked interface source/tests and progress documents.
Therefore the previous session's six-file / +607 summary did not describe the
whole current working tree. Existing edits were retained. Searches were scoped
to source, tests, scripts and documents; none entered data or results.

On resume, code already contained 11 FastAPI routes, strict lazy Pydantic
schemas, a four-section Streamlit page, 10 MCP tools, a low-level SDK v2 adapter,
and shared application services. Those implementations were extended in place.
The historical progress document had not recorded those source additions.

## Implemented behavior

### Shared application services

- Stock metadata resolves only the configured Daily target universe, without
  retrieving prices, freshness or market data. Indices/unknown symbols return
  `STOCK_NOT_FOUND`; malformed identifiers are rejected.
- Candidate details resolve the opaque `registration_id` exposed by the catalog.
  Results contain the same safe synthetic metadata as the list projection, with
  no estimator, training keys, source details, artifact access or promotion.
- The async service facade allowlists both detail operations and exact argument
  names. Returned metadata is detached from retained state.
- REST, Dashboard and MCP share one RFC 3339 cutoff parser. It requires seconds
  and an explicit UTC marker or numeric offset, validates calendar/time/offset
  components, accepts lowercase `t`/`z`, and supports up to six fractional digits.
  Finer precision is rejected to avoid silent datetime truncation. UTC markers
  and `-00:00` identify a known UTC instant; no market-local zone is inferred.

### REST source

The app now exposes 14 versioned routes. Existing health, governance, universe,
provider, candidate list, evaluation, prediction, batch, history and request
detail behavior is retained. Added endpoints:

| Method | Endpoint | Shared operation |
|---|---|---|
| GET | `/api/v1/stocks/{ticker}` | `stock_metadata` |
| GET | `/api/v1/models/{registration_id}` | `model_metadata` |
| GET | `/api/v1/metrics` | `evaluation_reports` |

Routes use explicit Pydantic response contracts and bounded identifiers/pages.
Duplicate/unknown query fields are rejected before application dispatch. The
metrics alias has its own OpenAPI operation ID. POST HTTP 503 documentation uses
named union schemas for a blocked result or a safe error, while actual returned
prediction results retain the strict blocked response model. Framework route
404 and method 405 have distinct safe codes; only the standard `Allow` header
is preserved from method errors.

No market/latest or news endpoints were added: their governed services/data do
not exist in this offline interface scope. No fabricated empty market response
or successful forecast was substituted.

### Dashboard source

The native Streamlit page has Overview, Models & evaluation, Daily request,
Request history and System status sections. Candidate, evaluation and history
tables have validated page controls (10/25/50/100 rows), page counts, and state
clamping when counts or page size change. Retained request IDs can be selected
for detail lookup. Liveness is displayed separately from data/model readiness.
Projection failures use safe public errors. Empty catalogs remain empty, and
missing probabilities display as unavailable.

Prices, market charts, news freshness and collector health remain unavailable.
No data source, model endpoint, upload, artifact or training control is exposed.

### MCP source

There are 12 named tools: `project_status`, `data_readiness`, `universe`,
`provider_status`, `stock_metadata`, `model_registry`, `model_metadata`,
`evaluation_reports`, `predict_daily`, `predict_batch`, `prediction_history`
and `prediction_metadata`. They dispatch through the same application facade.

The trusted embedding host may inject `authorize(tool_name, permission)`.
Only literal `True` admits the operation; denial or predicate failure returns a
safe permission error before service invocation and records an audit event.
Permission labels are `READ_METADATA` and `REQUEST_BLOCKED_PREDICTION`. This hook
does not implement external authentication or a role system. Without a hook,
the existing fixed surface is intended for a trusted in-process caller.

Single/batch prediction output now fails closed if an injected/future service
returns a forecast, probability, promoted readiness, unknown prediction fields,
an invalid gate, or a batch count inconsistent with the request. Nested error
messages are sanitized on detached output. Existing size/depth/concurrency,
deadline/cancellation, argument validation and safe audit protections remain.

The actual low-level SDK v2 factory forwards the authorization hook. No
transport is started and no framework substitute was introduced.

## Files changed during this continuation

These files already existed locally and were edited in place, including files
that were untracked before this continuation:

| Group | Files edited |
|---|---|
| Application | `src/asm_ml/application/__init__.py`, `services.py`, `errors.py`; `tests/unit/test_application_services.py` |
| REST | `src/asm_ml/api/app.py`, `schemas.py`; `tests/unit/test_api_surface.py`; `tests/contract/test_api_contracts.py`; `tests/framework/test_fastapi_runtime.py` |
| Dashboard | `src/asm_ml/dashboard/__init__.py`, `presentation.py`, `streamlit_app.py`; `tests/unit/test_dashboard.py`; `tests/contract/test_dashboard_contracts.py`; `tests/framework/test_streamlit_runtime.py` |
| MCP | `src/asm_ml/mcp/__init__.py`, `tools.py`, `server.py`; `tests/unit/test_mcp_tools.py`; `tests/contract/test_mcp_contracts.py` |
| Progress | `docs/OFFLINE_MODULE_IMPLEMENTATION.md` |

New files: `tests/contract/test_interface_workflow.py` and this report. No file
was deleted, renamed or replaced. `pyproject.toml`, existing provider/data code,
configuration, architecture and previous dependency pins were not edited in
this continuation.

## Verification and runtime limits

Python metadata was rechecked with `py -3.12 -B`: Python 3.12.10 and pytest
9.2.0 are present. FastAPI, Pydantic, Starlette, Uvicorn, Streamlit and MCP are
all `NOT_INSTALLED`. Pins in `INTERFACE_DEPENDENCY_PLAN.md` and `pyproject.toml`
remain declarations; metadata compatibility is not resolver/runtime evidence.

Focused final group runs:

| Scope | Passed | Failed | Skipped | Exit |
|---|---:|---:|---:|---:|
| REST unit/contract/framework | 35 | 0 | 1 | 0 |
| Dashboard unit/contract/framework | 64 | 0 | 5 | 0 |
| MCP unit/contract/framework | 127 | 0 | 2 | 0 |
| Shared services + new cross-interface contracts | 72 | 0 | 0 | 0 |
| Combined 11-file interface selection | 298 | 0 | 8 | 0 |
| Final 42-file offline regression | 2034 | 0 | 8 | 0 |

Counts overlap and must not be added. The new cross-interface contracts verify
MCP-created blocked requests visible in Dashboard pagination/detail, shared
synthetic catalog/metric identity, and permission denial without history
mutation. They exercise the dispatcher/application/presentation, not HTTP,
Streamlit or the MCP protocol. An initial cross-interface test used the wrong
permission label (`read`); it was corrected to `READ_METADATA` before the
successful rerun. A new MCP test initially omitted `load_config`'s required
directory; it was corrected before the successful MCP run.

All pytest runs used the existing pre-collection isolation guards, disabled
plugin autoload/cache/logging, sys capture, no bytecode, explicit test files and
a unique temporary directory outside the repository. No guard was weakened.
Unit/contract sources and framework I/O/import sites were reviewed before the
final regression; `tests/integration` was excluded.

The final regression above completed in **22.95 seconds**, exit 0. It included
all flat `test_*.py` files in `tests/unit`, `tests/contract` and `tests/framework`,
with Contract sorted before Unit. The last source changes (HTTP 404/405 error
handling) were already present before that run. Subsequent changes were only
verification records in these progress documents.

Final static checks: all **21 changed Python files** passed AST parsing and
trailing-whitespace validation. Bounded `git diff --check` exited 0; untracked
Python files are covered by the explicit static check rather than Git diff.
The tracked modified-file list was unchanged from the initial audit.

The eight skip records comprise one FastAPI module-level skip (the HTTP,
Pydantic and OpenAPI tests were not collected), five Streamlit AppTest skips
and two MCP SDK skips. Existing MCP framework tests only check real server
construction/capabilities; list-tools/call-tool protocol roundtrips remain to
be implemented/verified against the actual SDK. Do not count dispatcher tests
as protocol integration evidence. No Uvicorn server or UI/browser was started.

The guarded regression command selects flat files only from the three reviewed
test directories:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
$asmRegressionTemp = Join-Path ([System.IO.Path]::GetTempPath()) ('asm-interface-regression-' + [guid]::NewGuid().ToString('N'))
$asmRegressionFiles = @(Get-ChildItem -LiteralPath tests/unit,tests/contract,tests/framework -File -Filter 'test_*.py' | Sort-Object FullName | Select-Object -ExpandProperty FullName)
py -3.12 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --capture=sys -p no:cacheprovider -p no:logging --basetemp $asmRegressionTemp @asmRegressionFiles -q -rs
```

## Next work

1. Obtain approval before installing/resolving the proposed pins in an isolated
   environment; follow `INTERFACE_DEPENDENCY_PLAN.md` without replacing the
   current environment or packaging/scanning the repository.
2. Run real ASGI/Pydantic/OpenAPI tests and native Streamlit AppTest, then inspect
   actual UI layout with secrets files, watchers and telemetry disabled before
   startup. Actual framework compatibility remains unverified until then.
3. Add and run actual SDK list-tools/call-tool protocol tests using the installed
   v2 API and in-memory transports, retaining isolation/no-network guards.
4. Keep deployment/external authentication, accepted data, production model
   acceptance/artifact registry, market/news features and live inference behind
   their existing Owner decisions. This source completion does not open gates.

## Final stabilization — 2026-12-03

The earlier dependency approval/install/runtime TODOs are superseded by the
recorded existing environment and actual execution. No dependency was installed
or venv recreated during this stabilization. The async test-loop helper now
drains ordinary tasks and generator close tasks correctly; it accepts same-thread
finalizer callbacks while rejecting foreign threads before queuing. Native
AppTest's import-created temporary directory is explicitly owned/removed with
empty-directory `rmdir`, including setup-error cleanup, without changing guards.

The final single regression includes **73 ASGI**, **16 SDK protocol** and **7
Streamlit framework cases** (5 native UI + 2 cleanup regressions), plus the full
unit/contract and safe integration-gate selections: **2201 passed in 40.08s**,
exit 0, no skips/warnings/shutdown traceback. These are component counts within
one run; prior focused results are not additive. SDK was rerun because its shared
loop helper changed. No listener, stdio process or browser layout test was run.

The new complete synthetic research-to-interface contract trains/evaluates real
sklearn candidates, builds valid OOF/meta results and injects one registry and
ApplicationServices into real HTTP ASGI, Dashboard projections and MCP dispatcher.
Catalog/evaluations/history agree; HTTP request correlation stays response-only;
blocked requests never produce probabilities or promote readiness. The SDK and
native UI are exercised separately by the same regression's framework files.

Audit confirms 14 REST routes and 12 MCP tools delegate to shared services.
The serving gate blocks before provider/model/artifact work. Literal-True MCP
authorization runs before service admission and denials audit safely. No concrete
current-path permission bypass or interface import cycle was reproduced.

Remaining constraints are material:

- Default FastAPI/MCP factories and individual Streamlit sessions create separate
  service instances. Tested shared-instance injection does not provide deployed
  cross-process state, persistence or a REST-backed Dashboard integration.
- MCP's absent authorization hook assumes a trusted embedding host; external
  authentication/role policy has not been implemented or validated.
- MCP offset max 10000 differs from REST/application/Dashboard max 1000000, and
  MCP's generic data schema is less specific than REST response models. Metadata
  projections rely on trusted application services; no public arbitrary service
  injection route exists.
- Registry exposes Base Model candidates, not accepted production artifacts or
  meta promotion. Full strict series lineage and stock/index context composition
  need the separate versioned contract/join work described in the runtime audit.
- Real provider evidence, market/news data, deployment, Uvicorn/Streamlit servers,
  browser layout and operational inference remain outside this verification.

The backend retains NOT_READY, PARTIAL, Phase 2 NO, provider null,
real_readiness_eligible false, BLOCKED and NEEDS_PROVIDER_CONFIRMATION.
AST/whitespace passed for 109 scoped Python files; package pip check passed.
The existing provider package/adapter source cycle remains a maintenance issue,
not an interface cycle. Current inventory, commands and append-only JUnit/output
artifacts are linked in the final stabilization section of the runtime report.
