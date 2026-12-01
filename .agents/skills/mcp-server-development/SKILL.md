---
name: mcp-server-development
description: Design, audit, or implement MCP tools for ASM_MachineLearning using the Python MCP SDK. Use for Data, Research, Prediction, Registry, or Reporting tool schemas, permissions, validation, timeouts, and audit behavior. MCP must remain outside the core inference path.
---

# MCP Server Development Skill

## Purpose

Provide carefully scoped tools to AI clients while preserving the backend's service boundaries and security controls.

MCP is an access/tooling layer. It does not replace:
- Prediction API;
- Base Models;
- Meta-model;
- Decision Engine;
- Model Registry.

## Required constraints

- Read `AGENTS.md` and MCP architecture sections.
- Phase 0 is read-only; do not create server code or install MCP packages.
- Never access `data/processed/`.
- Do not add arbitrary shell, Python execution, unrestricted filesystem tools or arbitrary model loading.
- Do not bypass API/service authorization or provider access policies.
- Do not create multiple server processes unless deployment needs and approval justify them.

## Server/module strategy

The target capabilities are:
1. Data MCP;
2. Research MCP;
3. Prediction MCP;
4. Registry MCP;
5. Reporting MCP.

Start with a single MCP server process with internally separated modules/tools when appropriate. Initial priority is Data, Registry and Prediction in read-only/controlled-inference mode. Add Research and Reporting after their data access and output contracts are defined.

MCP should call application services/adapters, not duplicate business logic or import internal model code into tool handlers.

## Tool design contract

Every tool must define:
- stable tool name and purpose;
- input schema with types, bounds, enums and required fields;
- output schema and bounded result size;
- permission/authorization requirement;
- validation behavior;
- timeout and cancellation behavior;
- error codes and safe messages;
- audit metadata;
- read-only vs state-changing classification.

Prefer narrow tools such as:
- list supported tickers;
- retrieve approved market snapshot metadata;
- retrieve registered model metadata;
- request a controlled prediction for an allowlisted ticker/horizon;
- retrieve prediction status/history within authorized scope;
- retrieve evaluation/report summaries already approved for publication.

Exact tool names and schemas must be confirmed during implementation; examples here are conceptual.

## Permission model

- Default to read-only.
- Prediction is controlled inference, not a write/admin operation.
- Registry registration, approval, deletion or promotion are privileged operations and must not be exposed without explicit authorization and approval workflow.
- No tool may read or enumerate `data/processed/`.
- Data MCP must expose only approved datasets/metadata, not arbitrary paths.
- Reporting MCP must not reveal secrets, protected data or unauthorized user-level information.

## Validation and reliability

- Validate all arguments server-side.
- Reject unknown ticker/horizon and unbounded date ranges.
- Enforce maximum rows, output size and execution time.
- Handle unavailable provider, stale data, missing model and version mismatch distinctly.
- Do not fabricate empty-success responses when the upstream service failed.
- Use correlation IDs and structured safe audit events.
- Treat AI-client prompts/tool arguments as untrusted.

## Inference integration

Prediction MCP calls the same Prediction Service/use case as REST API. It must not:
- call each Base Model independently from a tool handler;
- bypass Meta-model or Decision Engine;
- accept arbitrary artifact paths;
- train/retrain models;
- alter calibration/threshold settings;
- return unsupported investment certainty.

## Testing

Use fake service implementations and synthetic data. Test:
- schema validation;
- permissions;
- bounded output;
- timeout/cancellation;
- provider/model failure mapping;
- audit event generation;
- forbidden shell/path/model-loading arguments;
- Test Firewall access is not possible through exposed tools.

Do not test using protected datasets.

## Completion checklist

- [ ] MCP is outside core inference path.
- [ ] Tool contracts and permissions are explicit.
- [ ] Data access is allowlisted.
- [ ] No shell/eval/arbitrary filesystem/model loading.
- [ ] Prediction calls central service.
- [ ] Timeouts, bounded output and audit exist.
- [ ] Tests use fakes/synthetic fixtures.
