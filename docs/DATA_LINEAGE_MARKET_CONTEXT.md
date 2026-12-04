# Data lineage and Daily market context integration

Date: 2026-12-03. Scope: continuation of the interrupted Owner-authorized
offline lineage/context work in the existing workspace. This report describes
the inherited implementation and its completion; it does not claim that all
listed files were first created during the resumed turn.

The implementation retains source lineage through normalized records,
features, temporal datasets, synthetic models, evaluation and public metadata.
Daily market context is an explicit opt-in join of the six configured indices
onto stock features. No provider selection, accepted dataset, persistence or
production inference is introduced.

## Audit boundary and findings

The audit read source, tests, configuration contracts and documentation outside
the protected data locations. No market/news payload, historical dataset,
credential or environment file was required. Digests described below operate
on objects already supplied in memory; a reference never triggers a file read.

The earlier strict validator already used a 17-part `series_identity`, together
with per-record metadata and evidence, to validate source consistency. The
normalized Daily v2 record retained OHLCV, symbol, instrument type, exchange,
currency, adjustment policy and provider provenance, but had no complete named
source-identity sidecar. Downstream `series_identities` retained only
`(source, exchange, currency, adjustment_policy)`. Source service/alias,
original units, scale, mapping/normalization/adjustment versions and vintage
could therefore cease to be inspectable as distinct facts after normalization.
An opaque panel/dataset digest alone did not restore that lost information.

Earlier technical feature generation calculated independent stock/index
series. The presence of index rows in a panel did not mean that a stock model
consumed index features. The continuation adds an explicit joined feature
schema and keeps the existing stock-only mode available.

## Versioned source lineage contract

`src/asm_ml/data/lineage.py` defines immutable `SourceSeriesIdentity`,
`RecordLineage` and `SourceLineageCatalog` contracts with lineage schema
`1.0.0`. `NormalizedDailySecurityRecord` adds an optional `lineage` field while
retaining its existing normalized schema `2.0.0`; the separate Daily v1
contract remains available. Missing legacy lineage is explicit `None`, with
`UNKNOWN` status, rather than invented metadata.

Every field below is copied by name from strict `SecurityRecordMetadata` into
`RecordLineage.identity`. The tuple order remains the strict 17-field order.

| Position | Source identity field | Meaning retained downstream |
|---|---|---|
| 1 | `provider_id` | Provider identity, also checked against provenance |
| 2 | `service_id` | Provider service/product identity |
| 3 | `symbol` | Canonical ASM instrument symbol |
| 4 | `source_symbol` | Provider-specific symbol or alias |
| 5 | `instrument_type` | Explicit `STOCK` or `INDEX` role |
| 6 | `exchange` | Declared exchange identity |
| 7 | `currency` | Sourced stock currency; index currency may remain unset |
| 8 | `price_unit` | Original source price unit |
| 9 | `price_scale` | Original positive finite Decimal scale |
| 10 | `volume_unit` | Declared source volume unit |
| 11 | `adjustment_policy` | Source adjustment basis |
| 12 | `adjustment_version` | Version of that adjustment basis |
| 13 | `mapping_version` | Version of the source-to-canonical mapping |
| 14 | `normalization_version` | Declared normalization version |
| 15 | `vintage_id` | Source data vintage/revision identity |
| 16 | `interval` | Declared Daily interval |
| 17 | `source_resolution` | Original provider resolution token |

`RecordLineage` additionally binds the raw record ID and a digest of the
supplied raw record fields/provenance/schema, its trading date, provider
provenance, validator version, supplied event time and finalization time.
Strict normalization retains the remaining metadata/evidence, including the
relevant session/calendar, finality, freshness and validation-policy facts.
It records the explicit price-conversion policy when used, together with
output units/scale/currency. A conversion does not overwrite the original
source units in the identity, or modify the raw object.

Known instants in lineage are normalized to UTC. A trading date remains a
date; absence of `event_time` stays unknown. Retrieval, availability,
finalization and the later prediction cutoff retain separate meanings.
Retrieval time does not supply missing availability evidence.

Caller mappings/sequences are snapshotted into immutable structures, and
serialization returns detached views. Typed digests bind all identity fields,
record evidence and explicit unknown entries. Changing a mapping version or
source vintage changes the binding even when OHLCV values are identical.
Digest equality is an integrity binding over supplied facts; it authenticates
neither the provider nor the evidence reference.

Canonical evidence hashing represents immutable record sidecars by their
checked schema/digest references and verifies each distinct sidecar once per
canonicalization. Full payloads remain inspectable in the in-memory catalogs
and detached evidence snapshots. This avoids expanding the same recursive
feature prefix repeatedly; it does not add a persistent cache. Catalog tuple
keys have an ordered typed representation; ordinary evidence maps still require
string keys. The legacy accepted `content_digest` remains a projection of
normalized output values/units. Source scale, conversion evidence and timing
remain bound by the separate full evidence binding and raw input digest.

`SourceLineageCatalog` retains canonical `(symbol, trading_date)` keys and the
record sidecar or explicit `None` for each dependency. It also exposes a
deduplicated source-identity catalog. `COMPLETE` means required declared
bindings are present; it does not mean provider permission, actual coverage,
data quality acceptance or production readiness. Missing/placeholder facts
remain `PARTIAL` or `UNKNOWN`. Source identity alone cannot promote a record
to an accepted dataset.

## Propagation through software boundaries

| Boundary | Current implementation and binding |
|---|---|
| Strict normalization | `data/validation/strict_daily.py` creates the named sidecar from the supplied raw record, strict metadata and explicit validation/conversion policy. `data/contracts/__init__.py` rejects a sidecar conflicting with the normalized provider, symbol, role, exchange, currency, adjustment, provenance or session. |
| Daily panel | `data/panel.py` exposes a record catalog and includes the sidecars in the panel digest. A symbol cannot mix full source identities or mix known and absent sidecars within its observed series. Sessions are caller-supplied; internal observation gaps are rejected. |
| Technical features | `features/daily.py` retains aligned source sidecars alongside record IDs/provenance for the complete preceding instrument prefix. This conservative dependency scope covers recursive EMA/RSI calculations. |
| Labels and temporal samples | `forecasting/labels.py` retains current/successor lineage. `forecasting/datasets.py` binds feature prefixes, target successor, explicit decision clock and consumed context dependencies. Each partition catalog is rebuilt from its actual dependency closure; conflicting records for the same source key are rejected. |
| Base Models | `forecasting/training.py` places the Train catalog in the manifest and the held-out catalog in `PredictionBatch`. The four-field legacy map remains for compatibility; full known source identities receive an additional compatibility check. A model cannot silently discard the declared catalog binding. |
| Evaluation | `forecasting/evaluation.py` keeps training and evaluation catalogs separate and retains dataset, panel, schema, partition and prediction bindings. Training lineage is not substituted for held-out lineage. |
| OOF and stacking | `forecasting/oof.py` checks each fold's training manifests and held-out catalog against the exact fold partitions. `forecasting/stacking.py` binds the outer Train catalog, requires final Base Models to match it and requires held-out Base Model batches to agree. Meta-model fitting remains limited to valid OOF predictions. |
| Candidate registry | `registry/candidates.py` retains the immutable manifest and matching Validation report, rejects a mismatched training-lineage binding, and requires explicit evaluation lineage for lineage-aware candidates. Entries remain synthetic `OFFLINE_CANDIDATE`; no estimator/artifact is stored or loaded. |
| Application/REST/MCP | `application/services.py` projects bounded training/evaluation lineage summaries, with additive Pydantic schemas in `api/schemas.py` and the existing central MCP dispatch boundary. Full record/source catalogs and raw record contents are not exported by those summary responses. |

Public lineage summaries contain schema/digest/completeness and record,
missing-record and source counts plus a source-catalog digest. Legacy inputs
remain usable with explicit unknown lineage. Neither a populated catalog nor
a successful synthetic model test establishes a real production model.

Base/Meta manifests and prediction batches require declared catalogs to contain
every relevant training/prediction key. Known stock source facts must match the
existing four-field map. Held-out symbols must preserve both the known source
identity set and the presence of missing sidecars; callers cannot discard known
lineage or upgrade an unknown training source into a newly claimed identity.
Base training catalog sessions cannot exceed the training outcome boundary.
The Meta catalog deliberately retains the full outer Train reference, including
OOF/Base Model source dependencies beyond the meta estimator's own OOF row dates.

`DailyPredictionRequest` accepts optional `dataset_ref`, `snapshot_ref` and
`lineage_ref` as bounded opaque identifiers. These are requested references,
not arbitrary paths, URLs, artifact locations or verified execution metadata.
When supplied, blocked history/API/MCP results mark them `UNVERIFIED` and keep
`executed_lineage_ref` and `input_snapshot_id` unset. The gate returns before
registry, model or provider access, so the response cannot claim that a
requested dataset/snapshot was resolved or executed.

## Daily stock and index context join

The configured prediction targets remain `VIC`, `VHM`, `VCB`, `BID`, `CTG`,
`TCB`, `VPB`, `MBB`, `HPG` and `GAS`. Context remains `VNINDEX`, `VN30`,
`VN100`, `HNXINDEX`, `HNX30` and `HNXUPCOMINDEX`, in that fixed order. Index
rows supply context and are not added as prediction targets.

`MarketContextConfig` in `features/context.py` opts into selected technical
features, defaulting to `return_1`, with explicit `retain` or `error` policy.
Selected names must exist in the declared technical configuration. The joined
feature version is `daily-technical-v1+market-context-v1`; appended columns use
`context_<INDEX>_<feature>` names. Configuration, ordered columns, decision
clocks and dependencies participate in the feature/dataset schema bindings.
Existing technical values and the stock-only feature version remain available.

For every observed stock/session, the caller supplies an aware
`prediction_as_of`. The mapping must cover exactly the observed stock keys.
The cutoff is normalized to UTC and its `Asia/Ho_Chi_Minh` date must equal the
stock's explicit trading date. A naive datetime, absent/extra cutoff, invalid
date or unavailable Vietnam timezone definition raises a stable contract
error. No calendar or local market timestamp is inferred from weekdays,
retrieval time or the execution host's timezone.

Each index joins only on the same canonical trading date. Its own explicit
session scope distinguishes an unknown calendar, an index holiday and a
scheduled observation that is missing. There is no forward fill, backward
fill, nearest-date fallback or cross-provider substitution. A later valid
index session can use its own preceding supplied index session when computing
a return; that does not fill a missing stock-date context value.

| Context status | Interpretation and numeric output |
|---|---|
| `READY` | A same-date prefix has known availability/retrieval no later than the stock cutoff, and selected features are finite/defined. Observed zero remains a valid zero. |
| `UNKNOWN_CALENDAR` | No supplied index session scope; values are `None`. |
| `NOT_SCHEDULED` | Stock date is absent from the supplied index session scope; values are `None`. |
| `MISSING` | Index session is scheduled but the same-date feature row is absent; values are `None`. |
| `UNKNOWN_AVAILABILITY` | Some retained source-prefix availability is unknown; values are `None`. |
| `LATE_AVAILABILITY` | Source-prefix availability follows the stock cutoff; values are `None`. |
| `LATE_RETRIEVAL` | Some retained prefix record was retrieved after the cutoff; values are `None`. |
| `UNDEFINED_FEATURE` | The same-date prefix exists but a selected feature is in warm-up or otherwise undefined; values are `None`. |

Eligibility checks the full index feature prefix, including historical rows,
because recursive features can depend on that prefix. Both
`available_at <= prediction_as_of` and `retrieved_at <= prediction_as_of`
must hold; equality is allowed. A late historical retrieval cannot be hidden
by an on-time latest candle. Different stocks can have different cutoffs on
the same date and therefore different context eligibility.

Under `retain`, unavailable context keeps its status and diagnostic source
references while contributing explicit `None`. Under `error`, any unavailable
index dependency raises `MARKET_CONTEXT_UNAVAILABLE`. The existing dataset
warm-up/drop policy still decides whether rows containing undefined features
are retained for downstream processing. No missing context becomes a numeric
zero or an apparently successful source observation.

A sample's consumed lineage closure includes only `READY` index prefixes;
late/unavailable diagnostic dependencies do not become consumed inputs or
move its decision clock. The decision must precede target availability, and
the existing temporal split/purge checks continue to apply. Index provenance,
record IDs, sessions and optional sidecars remain separate from stock lineage.
Appending future observations must leave earlier joined values/dependencies
unchanged. There is no Intraday join, polling, live market query or inference
activation in this implementation.

## Provider import direction correction

Provider contracts now live in the dependency leaf
`data/providers/contracts.py`; concrete adapters import that leaf directly.
The public `data.providers` facade re-exports the same contract objects and
factory functions. Existing public contract `__module__` identities are kept
so canonical evidence/type references do not change merely because definitions
moved internally. The leaf does not import adapters or the facade.

This removes the reverse facade dependency that could produce a circular
import when validation/contracts loaded provider types and the facade loaded
adapters. The dedicated tests check multiple first-import orders, shared type
identity and the absence of reverse imports. This correction does not call a
provider or verify any real transport capability.

## Shared state and remaining limits

See [SHARED_STATE_ARCHITECTURE.md](SHARED_STATE_ARCHITECTURE.md) for the separate
multi-process proposal. Current request history and candidate registry are
bounded, process-local objects guarded by separate locks. Default interface
factories/session state do not create one authoritative cross-process store.
Restart loses those records; there is no storage transaction joining history,
registry and durable audit. MCP audit callback delivery remains best effort.

The proposal describes narrow persistence ports, atomic mutation/audit,
uniqueness, canonical idempotency, commit ordering, retention and crash tests.
Storage, topology, identity/auth, retention, backup and audit-failure policy
still require Owner decisions. No database, Redis, persistence adapter or new
dependency is selected or installed by this lineage/context task.

Governance remains Data Readiness `NOT_READY`, Phase 1 `PARTIAL`, Phase 2 `NO`,
`selected_provider_id = null`, `real_readiness_eligible = false` and runtime
gate `BLOCKED`. Real provider permission, mapping/calendar evidence, source
semantics, five-year coverage/quality, dataset acceptance and production model
acceptance remain unresolved by synthetic software contracts. No protected
data, live API, secrets or existing run results are needed to exercise this
implementation. No Git stage, commit or push is part of this task.

## File inventory for the interrupted task and this continuation

The inventory below includes work already present when the interrupted task was
resumed. It does not attribute all prior workspace changes to this turn.

| Responsibility | Files created or extended |
|---|---|
| Record contracts and strict lineage | `src/asm_ml/data/lineage.py` (new); `src/asm_ml/data/contracts/__init__.py`; `src/asm_ml/data/validation/strict_daily.py`; `src/asm_ml/data/panel.py` |
| Canonical evidence compatibility/integrity | `src/asm_ml/data/readiness/evidence.py` |
| Daily context/features | `src/asm_ml/features/context.py` (new); `src/asm_ml/features/daily.py`; `src/asm_ml/features/__init__.py` |
| Research/model boundaries | `src/asm_ml/forecasting/labels.py`; `datasets.py`; `training.py`; `evaluation.py`; `oof.py`; `stacking.py` in the same directory |
| Candidate and requested prediction metadata | `src/asm_ml/registry/candidates.py`; `src/asm_ml/serving/daily.py`; `src/asm_ml/application/services.py`; `src/asm_ml/api/schemas.py`; `src/asm_ml/mcp/tools.py` |
| Provider dependency direction | `src/asm_ml/data/providers/contracts.py` (new); `__init__.py`; `dnse_adapter.py`; `vn_market_data_adapter.py` in the same directory |
| New focused tests | `tests/contract/test_record_lineage.py`; `test_model_lineage.py`; `test_provider_imports.py` in the same directory; `tests/unit/test_market_context.py` |
| Extended regressions | `tests/contract/test_end_to_end_offline.py`; `tests/unit/test_readiness_evidence.py`; `tests/unit/test_price_scale_conversion.py` |
| Architecture and reports | `PROJECT_ARCHITECTURE.md`; `.agents/skills/data-validation/SKILL.md`; this report; `docs/SHARED_STATE_ARCHITECTURE.md` (proposal inherited from the interrupted task); `docs/RUNTIME_VERIFICATION.md`; `docs/OFFLINE_MODULE_IMPLEMENTATION.md`; `docs/INTERFACE_IMPLEMENTATION.md` |

The resumed turn specifically fixed five source files (`lineage.py`,
`readiness/evidence.py`, `features/context.py`, `forecasting/training.py` and
`forecasting/stacking.py`) and six test files (record/model/context tests,
evidence/conversion tests and the end-to-end workflow), then synchronized the
architecture/skill/progress reports. No file was deleted or renamed, and earlier
uncommitted work was preserved. No dependency, venv, provider config, Git staging
or Git history operation was performed.

## Verification record

All counts below come from the final guarded run in the existing interface
venv. Focused rows are subsets of the total and must not be added again.

| Verification scope | Result |
|---|---|
| Record lineage, strict normalization and legacy compatibility | 52 focused contract cases passed; original strict/conversion tests also included, no failures |
| Market context sessions, availability/retrieval, UTC and causal boundaries | 26 focused cases passed, no failures |
| Model/OOF/meta/evaluation/registry lineage binding | 36 focused cases passed, no failures |
| Provider import-order and public contract compatibility | 5 focused cases passed, no failures; independent source graph found 0 SCCs |
| Real ASGI/Pydantic/OpenAPI, native Streamlit and in-memory MCP | 73 ASGI + 7 Streamlit + 16 MCP passed, no failures/skips |
| Final reviewed offline unit/contract/framework regression | 49 selected source files; **2324 passed, 0 failed, 0 skipped, 0 warnings**, exit 0, **227.58s**; 2324 unique JUnit test IDs |
| Static syntax/whitespace and dependencies | **116 Python files PASS** (63 source, 52 tests/helpers, 1 script); `pip --isolated check` PASS |

Relevant new coverage lives in `tests/contract/test_record_lineage.py`,
`tests/contract/test_model_lineage.py`, `tests/contract/test_provider_imports.py`
and `tests/unit/test_market_context.py`, alongside the existing boundary and
framework tests. Checks use independent synthetic fixtures and the existing
pre-collection filesystem/network isolation. Integration tests with unclear
data access, live providers, protected datasets, production model execution
and persistence/crash tests are outside the executed scope unless separately
reported and authorized. The actual final runtime evidence belongs in
[RUNTIME_VERIFICATION.md](RUNTIME_VERIFICATION.md).

The final selection includes both strict-record workflows, with and without
market context, through four Base Models, OOF/meta, held-out evaluation,
registry and the three interface projections. JUnit, stdout and summary are
saved under `docs/runtime_verification/lineage-context-20261203-6efc3c8e/`.
The runtime report contains the exact PowerShell invocation, guarded selection
and excluded live/persistence checks. No production or real-data performance
is inferred from these synthetic metrics.

This task changes offline backend contracts, implementation, synthetic tests
and documentation. It does not change market data or existing result artifacts.
