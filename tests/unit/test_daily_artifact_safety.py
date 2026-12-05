"""Malformed synthetic artifacts cannot cross the closed decoder boundaries."""

from dataclasses import fields, replace
from datetime import timedelta

import pytest

from asm_ml.data.lineage import SourceSeriesIdentity
from asm_ml.registry import artifacts
from asm_ml.registry._artifact_metadata import decode_metadata
from asm_ml.registry._daily_artifact_codec import decode_pipeline, encode_pipeline
from unit.artifact_fixtures import (
    artifact_copy, artifact_models, assert_code, request_for, saved_artifacts,
)


@pytest.mark.parametrize("value", ["not-a-decimal", "NaN", "Infinity", "--1"])
def test_malformed_decimal_metadata_is_a_stable_contract_error(value):
    args = {item.name: None for item in fields(SourceSeriesIdentity) if item.init}
    args.update(schema_version="1.0.0", price_scale={"decimal": value})
    payload = {"version": "1.0.0", "root": {"ref": 0}, "nodes": [
        {"type": "SourceSeriesIdentity", "args": args,
         "checks": {"content_digest": "0" * 64}},
    ]}
    assert_code("ARTIFACT_METADATA_INVALID", lambda: decode_metadata(payload))


@pytest.mark.parametrize("suffix", ["nul\x00value", "..\\escape", "alias~1"])
def test_invalid_path_is_rejected_before_any_filesystem_probe(tmp_path, monkeypatch, suffix):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid lexical artifact root reached metadata I/O")

    target = str(tmp_path) + "\\" + suffix
    monkeypatch.setattr(type(tmp_path), "lstat", forbidden)
    assert_code("ARTIFACT_PATH_INVALID", lambda: artifacts.OfflineDailyArtifactStore(target))


@pytest.mark.parametrize("dtype,data", [
    ("float32", 1e300), ("float64", True), ("object", 1.0),
    ("float64", "1.0"), ("float64", float("inf")),
])
def test_unsafe_numeric_array_is_rejected_under_warnings_as_errors(artifact_models, dtype, data):
    pipeline = artifact_models[3].candidates["asm_daily_logistic_regression"]._pipeline
    payload = encode_pipeline(pipeline)
    count = payload["feature_count"]
    payload["preprocessing"]["mean"] = {"dtype": dtype, "shape": [count], "data": [data] * count}
    assert_code("ARTIFACT_STATE_INVALID", lambda: decode_pipeline(payload))


@pytest.mark.parametrize("mutation", ["cycle", "out_of_range", "unreachable", "wrong_depth", "wrong_dtype"])
def test_tree_topology_is_checked_before_native_reconstruction(artifact_models, monkeypatch, mutation):
    from sklearn.tree import _tree

    pipeline = artifact_models[3].candidates["asm_daily_decision_tree"]._pipeline
    payload = encode_pipeline(pipeline)
    tree = payload["model"]["tree"]
    assert tree["node_count"] > 1
    left = tree["nodes"]["left_child"]["data"]
    right = tree["nodes"]["right_child"]["data"]
    if mutation == "cycle":
        left[0] = 0
    elif mutation == "out_of_range":
        left[0] = tree["node_count"]
    elif mutation == "unreachable":
        left[0] = right[0]
    elif mutation == "wrong_depth":
        tree["max_depth"] = 64
    else:
        tree["nodes"]["left_child"]["dtype"] = "float64"

    class ForbiddenTree:
        def __init__(self, *args, **kwargs):
            pytest.fail("Malformed topology reached native Tree construction")

    monkeypatch.setattr(_tree, "Tree", ForbiddenTree)
    assert_code("ARTIFACT_STATE_INVALID", lambda: decode_pipeline(payload))


@pytest.mark.parametrize("revision", [{"execute": "nothing"}, ["abc1234"], True, "../path"])
def test_loaded_revision_is_validated_after_repinning(artifact_copy, revision):
    from unit.artifact_fixtures import alter_manifest

    reference = alter_manifest(artifact_copy, lambda value: value.update(code_revision=revision))
    assert_code("ARTIFACT_MANIFEST_INVALID", lambda: artifact_copy.store.load(reference))


@pytest.fixture(scope="module")
def joined_context_artifact(artifact_models, tmp_path_factory):
    from asm_ml.features.context import MarketContextConfig
    from asm_ml.forecasting.modeling import DailyModelingWorkflow, ModelingStatus

    source, request, _, _ = artifact_models
    cutoffs = tuple((row.symbol, row.trading_date, row.retrieved_at)
                    for row in source.panel.records if row.symbol in source.panel.universe.stock_tickers)
    request = replace(request, run_id="synthetic-phase4-context",
                      feature_config=replace(request.feature_config, market_context=MarketContextConfig()),
                      context_cutoffs=cutoffs)
    result = DailyModelingWorkflow().execute(source, request)
    assert result.status is ModelingStatus.SUCCEEDED, result.error_codes
    model_id = "asm_daily_logistic_regression"
    store = artifacts.OfflineDailyArtifactStore(tmp_path_factory.mktemp("joined-context-artifacts"))
    reference = store.save(result.candidates[model_id], result.metadata[model_id],
                           artifact_id="explicit-context-lr",
                           created_at=request.training_recorded_at + timedelta(minutes=1))
    features = result.features
    row = max((item for item in features.rows if item.symbol == "VIC"), key=lambda item: item.trading_date)
    prediction_request = request_for(reference, features, prediction_as_of=row.prediction_as_of)
    return store, features, prediction_request


def test_joined_context_artifact_retains_all_seven_source_prefixes(joined_context_artifact):
    from asm_ml.serving.offline_daily import OfflineDailyInference

    store, features, request = joined_context_artifact
    result = OfflineDailyInference(store).predict(features, request)
    row = features.by_key[request.symbol, request.trading_date]
    assert {symbol for symbol, _ in result.input_provenance.entries} == {"VIC", *(
        dependency.symbol for dependency in row.context_dependencies)}
    assert len(result.source_record_ids) == len(row.source_record_ids) + sum(
        len(dependency.source_record_ids) for dependency in row.context_dependencies)
    assert result.real_readiness_eligible is False


@pytest.mark.parametrize("change", ["numeric_tail", "context_names", "index_provider"])
def test_rehashed_joined_features_cannot_change_dependency_bindings(joined_context_artifact, change):
    from asm_ml.serving.offline_daily import OfflineDailyInference

    store, features, request = joined_context_artifact
    row = features.by_key[request.symbol, request.trading_date]
    dependencies = row.context_dependencies
    values = row.values
    if change == "numeric_tail":
        values = values[:-1] + (values[-1] + 0.125,)
    elif change == "context_names":
        dependencies = (replace(dependencies[0], feature_names=("different_feature",)),) + dependencies[1:]
    else:
        first = dependencies[0]
        sources = tuple(replace(source, provider_id="synthetic-other-provider") for source in first.source_provenance)
        dependencies = (replace(first, source_provenance=sources,
                                source_lineages=(None,) * len(sources)),) + dependencies[1:]
    changed_row = replace(row, values=values, context_dependencies=dependencies)
    changed = replace(features, rows=tuple(changed_row if item.key == row.key else item for item in features.rows))
    expected = "MODEL_SERIES_MISMATCH" if change == "index_provider" else "INFERENCE_CONTEXT_BINDING_MISMATCH"
    assert_code(expected, lambda: OfflineDailyInference(store).predict(changed, request))


@pytest.mark.parametrize("learning_rate", [1, 1.0, 0.1])
def test_gradient_boosting_retains_supported_integer_and_float_rate_contract(artifact_models, learning_rate):
    import json
    import numpy as np

    from asm_ml.forecasting.training import (
        GradientBoostingConfig, SupplementalModelKind, fit_gradient_boosting_candidate,
    )
    from asm_ml.registry._daily_artifact_codec import validate_pipeline

    dataset = artifact_models[3].dataset
    config = GradientBoostingConfig(n_estimators=4, learning_rate=learning_rate)
    candidate = fit_gradient_boosting_candidate(dataset.train, run_id="synthetic-rate-contract", config=config)
    encoded = json.loads(json.dumps(encode_pipeline(candidate._pipeline), allow_nan=False))
    assert type(encoded["model"]["parameters"]["learning_rate"]) is type(learning_rate)
    restored = decode_pipeline(encoded)
    validate_pipeline(restored, SupplementalModelKind.GRADIENT_BOOSTING, len(dataset.train.feature_names), config)
    values = np.asarray([sample.values for sample in dataset.validation.samples[:3]], dtype=float)
    assert np.allclose(restored.predict_proba(values), candidate._pipeline.predict_proba(values), rtol=0, atol=1e-12)
