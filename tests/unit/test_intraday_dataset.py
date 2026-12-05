"""Separate configurable provisional Intraday horizons without label training."""

from dataclasses import FrozenInstanceError, replace

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.intraday.datasets import (
    IntradayDatasetRow, IntradayTargetSpec, build_intraday_dataset,
)
from unit.intraday_fixtures import CandleInterval, IntradayHorizon, feature_fixture


@pytest.fixture(scope="module")
def features():
    return feature_fixture()[0]


@pytest.mark.parametrize("bars", [1, 5, 30])
def test_target_horizon_is_explicit_provisional_and_not_production_approved(bars):
    target = IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, bars))
    assert target.horizon.forward_bars == bars
    assert target.horizon.horizon == f"intraday:1m:{bars}bars"
    assert target.status == "PROVISIONAL"
    assert target.production_approved is False
    assert target.rule == "intraday_future_close_gt_current_close"
    assert target.boundary_policy == "same_contiguous_session_segment"
    assert target.label_definition[1].endswith("> current close")
    assert target.label_definition[0].endswith("<= current close")


@pytest.mark.parametrize("horizon", [None, "1d", "intraday:1m:5bars", {}, 5])
def test_target_cannot_replace_typed_intraday_horizon_with_daily_or_strings(horizon):
    with pytest.raises(ContractError) as caught:
        IntradayTargetSpec(horizon)
    assert caught.value.code == "INVALID_INTRADAY_TARGET"


def test_target_contract_does_not_accept_daily_schema_version():
    with pytest.raises(ContractError):
        IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 1), schema_version="1.0.0")


def test_dataset_preserves_every_feature_row_and_leaves_all_outcomes_uncomputed(features):
    target = IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 5))
    dataset = build_intraday_dataset(features, target, dataset_id="synthetic-intraday", dataset_version="1")
    assert dataset.features.content_digest == features.content_digest
    assert dataset.target_spec.content_digest == target.content_digest
    assert dataset.status == "UNLABELED_PROVISIONAL"
    assert dataset.horizon == "intraday:1m:5bars"
    assert tuple(row.key for row in dataset.rows) == tuple(row.key for row in features.rows)
    assert len(dataset.rows) == len(features.rows)
    assert all(row.target is None for row in dataset.rows)
    assert all(row.target_status == "NOT_COMPUTED_PROVISIONAL" for row in dataset.rows)
    assert all(row.features.content_digest == feature.content_digest
               for row, feature in zip(dataset.rows, features.rows))
    assert dataset.real_readiness_eligible is False
    assert dataset.production_readiness == "BLOCKED"


@pytest.mark.parametrize("outcome", [0, 1, False, "up", 0.5])
def test_this_phase_cannot_insert_fabricated_intraday_outcomes(features, outcome):
    with pytest.raises(ContractError) as caught:
        IntradayDatasetRow(features.rows[0], target=outcome)
    assert caught.value.code == "INTRADAY_LABELS_NOT_COMPUTED"


def test_dataset_rejects_feature_horizon_resolution_mismatch(features):
    target = IntradayTargetSpec(IntradayHorizon(CandleInterval.FIVE_MINUTES, 1))
    with pytest.raises(ContractError) as caught:
        build_intraday_dataset(features, target, dataset_id="wrong-resolution", dataset_version="1")
    assert caught.value.code == "INTRADAY_DATASET_SCHEMA_MISMATCH"


@pytest.mark.parametrize("name,value", [
    ("dataset_id", ""), ("dataset_id", "../path"), ("dataset_version", ""),
    ("dataset_version", True), ("dataset_version", "x" * 129),
])
def test_dataset_identity_is_explicit_bounded_and_not_a_path(features, name, value):
    target = IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 5))
    arguments = {"dataset_id": "synthetic-intraday", "dataset_version": "1", name: value}
    with pytest.raises(ContractError):
        build_intraday_dataset(features, target, **arguments)


def test_dataset_digest_binds_actual_source_features_identity_and_provisional_horizon(features):
    target = IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 5))
    first = build_intraday_dataset(features, target, dataset_id="synthetic-intraday", dataset_version="1")
    same = build_intraday_dataset(features, target, dataset_id="synthetic-intraday", dataset_version="1")
    changed_version = replace(first, dataset_version="2")
    changed_horizon = build_intraday_dataset(
        features, IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 1)),
        dataset_id="synthetic-intraday", dataset_version="1")
    assert first.content_digest == same.content_digest
    assert first.content_digest != changed_version.content_digest
    assert first.content_digest != changed_horizon.content_digest
    assert all(row.target is None for row in changed_horizon.rows)


def test_dataset_cannot_reorder_drop_or_duplicate_feature_bindings(features):
    dataset = build_intraday_dataset(
        features, IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 5)),
        dataset_id="synthetic-intraday", dataset_version="1")
    for rows in (dataset.rows[:-1], tuple(reversed(dataset.rows)), dataset.rows + dataset.rows[:1]):
        with pytest.raises(ContractError) as caught:
            replace(dataset, rows=rows)
        assert caught.value.code == "INTRADAY_DATASET_BINDING_CHANGED"


def test_dataset_and_target_are_immutable_and_do_not_offer_training_or_prediction(features):
    target = IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 5))
    dataset = build_intraday_dataset(features, target, dataset_id="synthetic-intraday", dataset_version="1")
    with pytest.raises(FrozenInstanceError):
        target.production_approved = True
    with pytest.raises(FrozenInstanceError):
        dataset.status = "APPROVED"
    assert not hasattr(dataset, "fit")
    assert not hasattr(dataset, "predict")
    assert not hasattr(dataset, "train")
