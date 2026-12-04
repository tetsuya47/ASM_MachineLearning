# Shared application state: current boundary and multi-process proposal

Date: 2026-12-03. Status: **design proposal, no persistence implementation or
database/Redis installation authorized by this task**. The current source remains
process-local and the serving gate remains BLOCKED.

## Current evidence

`ApplicationServices` owns a bounded `OrderedDict` request history protected by
`RLock`. `CandidateRegistry` owns append-only candidate registrations and events
under a separate `RLock`. These locks serialize threads using the same object;
they provide no exclusion, durability, ordering or visibility between processes.
Default FastAPI and MCP factories construct separate services, and Streamlit
retains one service object per session. Injecting one instance shares state only
within that process. Worker restart loses history/candidate metadata.

MCP dispatcher admission counters and its authorization/audit callback are local
to the dispatcher. The audit callback currently logs callback failures and is
not a durable delivery contract. HTTP request correlation is detached response
metadata, not the identity of a persisted request or the original execution.
The application/history and registry locks do not form one transaction.

## Recommended direction

Keep one application use-case boundary. Route Dashboard and AI clients to that
boundary instead of each client retaining its own independent authoritative
state. A single application process is sufficient while storage is deliberately
in-memory. Multiple API workers require an approved shared persistence adapter;
merely constructing the same Python classes in every worker cannot share state.

After Owner approval, introduce narrow storage ports beneath the application
and registry use cases, not storage access inside REST routes or MCP tools:

| Port responsibility | Stored information | Required consistency |
|---|---|---|
| Request history | Opaque request ID, validated bounded command, requested lineage references, fixed blocked outcome, timestamps and record version | Atomic batch insertion; readers see all or none of a batch |
| Candidate metadata registry | Immutable manifest/evaluation references, complete versioned lineage metadata or references, registration identity and candidate status | Unique registration ID and model/version/run key; reject conflicting duplicates |
| Audit append | Actor supplied by an approved host/auth layer, operation, outcome, stable error code, request/registration ID, sequence and UTC timestamp | Successful mutation and its audit record commit together |

Persist whitelisted metadata only. No arbitrary filesystem path, estimator,
pickle, raw provider/news content, credentials or client-supplied acceptance flag
belongs in these ports. Record references are not verified data merely because
they are stored. Gate/configuration/provider selection remain server-controlled;
no persistence field may promote Data Readiness, permission or model acceptance.

## Concurrency and history

- Enforce uniqueness and atomicity in the approved storage transaction, not only
  with `RLock`. The adapter owns connection/transaction lifetimes and bounded
  request deadlines; workers do not share a live connection object.
- Validate the complete command/batch and authorization before mutation. Commit
  a request outcome and its audit append together. On storage failure return a
  stable unavailable error; do not report success after partial insertion.
- Keep candidate registrations append-only. For future mutable administrative
  records use an explicit expected revision and reject stale updates. This does
  not authorize an administration endpoint or promotion workflow.
- Assign deterministic ordering at commit, using a monotonic store sequence plus
  opaque ID. UTC timestamps describe observed time and do not establish a total
  order between workers. A future stable cursor can bind a snapshot/sequence;
  current offset pagination is unchanged in this task.
- Cross-worker retries need an explicit approved idempotency contract. A retry
  key must bind the complete canonical command; reusing it for different content
  must fail. Do not silently deduplicate distinct current API requests.
- History retention/eviction, audit retention and candidate retention are
  separate policies. Owner must choose limits and deletion authority before a
  persistent implementation; the current in-memory capacity is not an audit
  retention policy.

For durable audit export, an audit row in the same transaction can be read by a
separate bounded exporter. This requires no broker. External export failures
must not erase the local audit row. Owner must define which denied/failed
requests also require durable audit and the desired fail-closed behavior if
that append is unavailable. Current best-effort MCP callback behavior must not
be described as satisfying that future contract.

## Storage choice requiring Owner decision

| Deployment requirement | Option for review | Practical limit |
|---|---|---|
| One host, low write volume, modest multi-worker metadata | SQLite transaction adapter, after approval | Single-writer contention; review file ownership, lock timeout, backups and network-filesystem prohibition |
| Multiple hosts or materially concurrent writes | Shared transactional database adapter, after approval | New operational/dependency/credential responsibility; choose from measured requirements |
| Shared temporary cache only | Optional cache after a demonstrated need | A cache must not become the authority for audit, registry or gate decisions |

No option is installed or selected here. Redis is unnecessary for the proposed
authoritative metadata boundary. Local JSON files or a shared `Manager.dict`
would not supply the required transactional audit/durability semantics.

## Required verification before multiple workers

Use synthetic metadata and an independently approved disposable store: concurrent
registration uniqueness, request retries/conflicts, batch rollback, audit atomicity,
snapshot ordering, worker crash/restart, stale revision rejection, bounded lock
contention, read-after-write across workers, graceful adapter shutdown and safe
storage-unavailable responses. Verify the production gate stays blocked before
any model/provider operation in every worker. These persistence/crash tests have
not run because this task implements no persistence adapter.

Owner decisions still needed: deployment topology/write volume, storage choice,
metadata/audit retention, host identity/auth policy, idempotency semantics,
backup/recovery and audit-failure policy. The current offline interfaces and
passing shared-instance tests confer none of these production guarantees.
