---
name: ml-inference-serving
description: Design, audit, or implement production inference for ASM_MachineLearning Base Models, OOF-trained Meta-model, calibration, registry selection, and Decision Engine. Use for model loading, prediction orchestration, model contracts, and inference reliability.
---

# ML Inference Serving Skill

## Purpose

Serve predictions from approved, versioned model artifacts. Keep training, evaluation, acceptance and production inference separate.

## Mandatory project constraints

- Read `AGENTS.md` and the model/ensemble sections of `PROJECT_ARCHITECTURE.md`.
- Do not access `data/processed/`.
- Phase 0 allows read-only audit only; no training, inference, pipeline execution or file creation.
- Do not install dependencies or load artifacts until scope and safety are approved.
- Daily ASM and Intraday are independent horizons with separate targets, feature schemas, model versions and metrics.

## Model lifecycle

Use this lifecycle as the target boundary:

1. Training creates a candidate artifact.
2. Evaluation assesses it using approved temporal validation.
3. Acceptance gate checks metrics, data quality, reproducibility and policy.
4. Registry records artifact identity, metadata and approval state.
5. Inference loads only a registered/approved artifact.
6. Monitoring tracks operational and predictive outcomes.
7. Retraining is a separate, explicitly approved workflow.

Never train or silently retrain in the HTTP request path.

## Base Model output contract

Each Base Model should produce a consistent result envelope, with fields appropriate to the task:
- `model_id`;
- `ticker`;
- `horizon`;
- `prediction`;
- probability fields only when supported;
- `model_version`;
- `feature_version`;
- `run_id`;
- `as_of` / prediction timestamp;
- `trained_until`;
- `data_quality`;
- `status`;
- safe error code/message on failure.

A missing or failed model must not be represented as a successful neutral probability. Preserve unavailable/error status and let the Decision Engine apply the approved degraded/no-trade policy.

## Artifact loading

- Load artifacts only through the approved registry/loader boundary.
- Do not accept an artifact path or pickle/joblib filename from an API/MCP caller.
- Treat serialized model artifacts as executable/untrusted content unless provenance and integrity are verified.
- Check manifest, model version, feature version, expected estimator type, training cutoff, dependency compatibility and checksum where the approved workflow provides them.
- Do not use arbitrary `pickle`, dynamic imports or user-controlled class resolution.
- Fail closed when manifest/version/feature schema is incompatible.
- Do not load artifacts from untrusted URLs or writable public directories.

## Feature and prediction consistency

- Validate feature schema and ordering against the artifact manifest.
- Use the same approved preprocessing fitted during training; do not refit preprocessing during inference.
- Validate required features, dtypes, finite values and freshness.
- Preserve ticker and horizon identity throughout the pipeline.
- Do not mix Daily and Intraday features or model bundles.
- Record the input snapshot identity and prediction `as_of` time when available.
- Do not mutate shared feature frames across model calls.

## Stacking and Meta-model safeguards

- Meta-model training must use OOF or valid walk-forward Base Model predictions only.
- Never serve or approve a Meta-model trained on in-sample Base Model predictions.
- Inference must use the exact expected Base Model set/versions or an explicitly approved compatibility policy.
- Check missing model outputs, duplicate model outputs, unexpected model versions and feature ordering before feature fusion.
- Never fabricate a missing Base Model probability.
- Preserve model disagreement/consensus information for the Decision Engine.
- Calibration and threshold policy must be versioned and trained on permitted development/validation data, never tuned on Test.

## Decision Engine

The final decision stage should apply, in approved order:
1. data quality gate;
2. model/feature compatibility checks;
3. probability calibration when available;
4. threshold policy;
5. model consensus/disagreement assessment;
6. risk/no-trade policy;
7. result status and metadata.

Candidate states include `predicted`, `no-trade`, `insufficient-data` and `degraded`. Exact enums must match the project contract.

Do not describe a model probability as certainty or guaranteed return.

## Operational behavior

- Keep inference bounded by timeouts and resource limits.
- Do not block event loops with long synchronous inference without an explicit execution strategy.
- Avoid loading every model repeatedly per request; use controlled lifecycle/cache only if approved and safe.
- Make concurrent access safe; do not mutate estimator state during prediction.
- Distinguish model unavailable, input invalid, data stale and inference timeout.
- Do not silently fallback to an older model unless registry policy explicitly permits it and the response exposes the fallback.

## Testing

Use synthetic fixtures independent of protected data. Test:
- manifest/model compatibility;
- feature order and missing feature rejection;
- Base Model success and failure envelopes;
- missing/duplicate/invalid model outputs;
- Meta-model input assembly;
- stale data and no-trade behavior;
- version mismatch;
- deterministic reproducibility within defined tolerances.

Never run tests that could access `data/processed/`.

## Completion checklist

- [ ] Only approved registered artifacts are loaded.
- [ ] No training in inference path.
- [ ] OOF lineage/acceptance is verified for Meta-model.
- [ ] Daily and Intraday remain isolated.
- [ ] Feature and model versions are checked.
- [ ] Missing/failed models are explicit.
- [ ] Decision Engine preserves degraded/no-trade states.
- [ ] Tests use independent synthetic data.
