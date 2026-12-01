---
name: pytest-engineering
description: Plan, write, or review safe pytest coverage for ASM_MachineLearning, including unit, integration, API contract, synthetic, security, and regression tests. Use when changing Python modules or validating behavior.
---

# Pytest Engineering Skill

## Purpose

Create reliable automated tests while preserving the project's data boundaries and temporal ML guarantees.

## Absolute restrictions

- Never access `data/processed/` (including through test discovery, fixtures, globbing, helper scripts, coverage plugins or recursive scans).
- During Phase 0, do not run tests or pipelines if they execute training, inference, crawler, evaluation or touch Test data. Phase 0 is read-only audit only.
- Do not use the protected historical test set for tuning, model selection, threshold selection or fixture creation.
- Do not install/update pytest plugins or other dependencies without approval.

## Test layers

### Unit tests
Test isolated functions and classes:
- Pydantic validation;
- market/news schema validators;
- feature calculations using synthetic arrays/dataframes;
- model output normalization;
- registry manifest parsing;
- decision policy;
- error mapping.

### Contract tests
Test public and internal interfaces:
- API request/response schema;
- Base Model output contract;
- Meta-model input contract;
- registry manifest contract;
- MCP tool input/output schema.

### Integration tests
Use injected fakes or temporary directories to test:
- router → service → adapter interactions;
- provider timeout/error handling;
- inference orchestration;
- model unavailable/version mismatch;
- result persistence adapter if present.

Do not connect to real external sources or protected datasets unless separately approved.

### Synthetic tests
Generate small deterministic fixtures in test code or temporary test directories. They must not be derived from `data/processed/` or any protected test artifact.

### Security tests
Check:
- invalid/oversized payloads;
- path traversal attempts;
- arbitrary model path/class injection;
- shell/eval injection boundaries;
- secret leakage in error responses/logging;
- unauthorized operations;
- malformed MCP arguments.

## Temporal and ML tests

For time-series/stacking logic:
- verify chronological split boundaries;
- verify training fold does not contain future observations;
- verify OOF predictions are generated only for held-out fold rows;
- verify Meta-model does not receive in-sample Base Model predictions;
- verify no Test-driven tuning or threshold selection;
- verify news inclusion only when `available_at <= prediction_as_of`;
- verify daily and intraday targets/features remain isolated.

Use synthetic timestamps and labels to make leakage tests deterministic.

## Test execution safety

Before running a command:
1. Inspect pytest configuration and test collection paths outside Test Firewall.
2. Determine whether fixtures or conftest files can reference protected data.
3. Ensure the selected test path and all imports cannot scan/read `data/processed/`.
4. Prefer a narrowly scoped test file or directory with synthetic fixtures.
5. If scope cannot be guaranteed, do not run it; explain the risk and propose a safe isolated test.

Do not run a broad `pytest` command blindly. Do not use recursive commands that traverse the protected folder.

## Quality rules

- Test observable behavior, not private implementation details unless necessary.
- Keep fixtures minimal and deterministic.
- Avoid network calls and wall-clock dependence.
- Use explicit tolerances for floating-point comparisons.
- Test both success and failure paths.
- Do not mark a test as passing without actual output.
- Do not weaken assertions merely to make a test pass.
- Keep test data separate from production data.

## Reporting

Report:
- exact command(s);
- test files selected;
- pass/fail/skip counts;
- tests not run and why;
- whether any external service was contacted;
- confirmation that `data/processed/` was not accessed.

## Completion checklist

- [ ] No protected data used.
- [ ] Test scope is bounded.
- [ ] Synthetic fixtures are independent.
- [ ] Temporal leakage cases are covered.
- [ ] Success and failure paths are covered.
- [ ] Actual test output is reported accurately.
