"""Phase 6 snapshot evidence from generated inputs; no artifact/model I/O."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.intraday.contracts import CandleInterval, IntradayHorizon
from asm_ml.registry.artifacts import ArtifactReference
from asm_ml.serving.offline_daily import _row_catalog
from asm_ml.serving.snapshots import OfflineSnapshotManager
from unit.artifact_fixtures import generated_inputs, request_for
from unit.intraday_fixtures import feature_fixture


def assert_code(code, call):
    with pytest.raises(ContractError) as caught:
        call()
    assert caught.value.code == code


def daily_inputs():
    features = generated_inputs()[2]
    reference = ArtifactReference("synthetic-phase6-artifact", "asm_daily_logistic_regression", "1.0.0", "a" * 64)
    return features, request_for(reference, features)


def intraday_inputs():
    features = feature_fixture()[0]
    row = features.rows[5]
    return features, IntradayHorizon(features.interval, 3), row


def capture_intraday(manager, features, horizon, row, **changes):
    values = {"features": features, "horizon": horizon, "symbol": row.symbol,
              "event_time": row.event_time, "prediction_as_of": row.decision_at,
              "max_feature_age": timedelta(minutes=1), "evidence_class": EvidenceClass.SYNTHETIC}
    values.update(changes)
    return manager.capture_intraday(**values)


def test_daily_snapshot_matches_existing_inference_identity_and_gates_without_model_loading(monkeypatch):
    from asm_ml.registry.artifacts import OfflineDailyArtifactStore

    def forbidden(*args, **kwargs):
        pytest.fail("Snapshot capture must not load a model")

    monkeypatch.setattr(OfflineDailyArtifactStore, "load", forbidden)
    features, request = daily_inputs()
    manager = OfflineSnapshotManager()
    snapshot = manager.capture_daily(features, request)
    row = features.by_key[request.symbol, request.trading_date]
    assert snapshot.snapshot_id == canonical_digest({
        "feature_set": features.content_digest, "row": row,
        "lineage": _row_catalog(row).content_digest, "as_of": request.prediction_as_of})
    assert snapshot.horizon == "1d" and snapshot.event_time is None
    assert snapshot.trading_date == request.trading_date
    assert snapshot.data_readiness == "NOT_READY" and snapshot.production_readiness == "BLOCKED"
    assert snapshot.real_readiness_eligible is False
    assert manager.get(snapshot.snapshot_id).content_digest == snapshot.content_digest


def test_daily_same_input_is_idempotent_and_timezone_offsets_replay_identically():
    features, request = daily_inputs()
    manager = OfflineSnapshotManager(max_snapshots=1)
    first = manager.capture_daily(features, request)
    second = manager.capture_daily(features, replace(request, prediction_as_of=request.prediction_as_of.astimezone(
        timezone(timedelta(hours=7)))))
    assert first.snapshot_id == second.snapshot_id
    assert first.content_digest == second.content_digest


def test_daily_legacy_unknown_lineage_and_none_warmup_values_are_preserved():
    features, request = daily_inputs()
    row = next(row for row in features.rows if row.symbol == request.symbol)
    request = replace(request, trading_date=row.trading_date,
                      prediction_as_of=max(row.available_at, row.latest_retrieved_at) + timedelta(minutes=1))
    snapshot = OfflineSnapshotManager().capture_daily(features, request)
    copied = snapshot.features.by_key[row.key]
    assert copied.values == row.values and None in copied.values
    assert copied.source_lineages == row.source_lineages


@pytest.mark.parametrize("evidence", [EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT])
def test_daily_non_synthetic_features_are_rejected(evidence):
    features, request = daily_inputs()
    assert_code("REAL_DATA_EXECUTION_BLOCKED", lambda: OfflineSnapshotManager().capture_daily(
        replace(features, evidence_class=evidence), request))


def test_daily_future_and_stale_cutoffs_fail_closed():
    features, request = daily_inputs()
    row = features.by_key[request.symbol, request.trading_date]
    assert_code("INFERENCE_FUTURE_INPUT", lambda: OfflineSnapshotManager().capture_daily(
        features, replace(request, prediction_as_of=row.available_at - timedelta(microseconds=1))))
    assert_code("INFERENCE_STALE_INPUT", lambda: OfflineSnapshotManager().capture_daily(
        features, replace(request, max_feature_age=timedelta(microseconds=1))))


def test_daily_missing_row_and_changed_feature_digest_are_rejected():
    features, request = daily_inputs()
    assert_code("SNAPSHOT_INPUT_MISSING", lambda: OfflineSnapshotManager().capture_daily(
        features, replace(request, trading_date=request.trading_date + timedelta(days=1),
                          prediction_as_of=request.prediction_as_of + timedelta(days=1))))
    changed = replace(features)
    object.__setattr__(changed, "content_digest", "0" * 64)
    assert_code("INFERENCE_INPUT_BINDING_MISMATCH", lambda: OfflineSnapshotManager().capture_daily(changed, request))


def test_snapshot_returns_detached_copies_and_rejects_internal_tampering():
    features, request = daily_inputs()
    manager = OfflineSnapshotManager()
    first = manager.capture_daily(features, request)
    with pytest.raises(FrozenInstanceError):
        first.symbol = "VHM"
    object.__setattr__(first.features.rows[0].source_provenance[0], "provider_id", "synthetic:tampered")
    assert manager.get(first.snapshot_id).features.content_digest == features.content_digest
    stored = manager._snapshots[first.snapshot_id]
    object.__setattr__(stored, "content_digest", "0" * 64)
    assert_code("SNAPSHOT_BINDING_CHANGED", lambda: manager.get(first.snapshot_id))


def test_append_only_policy_collision_never_overwrites_existing_snapshot():
    features, request = daily_inputs()
    manager = OfflineSnapshotManager()
    first = manager.capture_daily(features, request)
    assert_code("SNAPSHOT_IDENTITY_COLLISION", lambda: manager.capture_daily(
        features, replace(request, max_feature_age=timedelta(hours=2))))
    assert manager.get(first.snapshot_id).max_feature_age == request.max_feature_age


def test_capacity_never_evicts_existing_snapshot():
    features, request = daily_inputs()
    manager = OfflineSnapshotManager(max_snapshots=1)
    first = manager.capture_daily(features, request)
    assert_code("SNAPSHOT_CAPACITY_EXCEEDED", lambda: manager.capture_daily(
        features, replace(request, prediction_as_of=request.prediction_as_of + timedelta(seconds=1))))
    assert manager.get(first.snapshot_id).snapshot_id == first.snapshot_id


@pytest.mark.parametrize("capacity", [True, 0, -1, 10_001, "1"])
def test_snapshot_capacity_is_explicit_bounded_plain_integer(capacity):
    assert_code("INVALID_SNAPSHOT_CAPACITY", lambda: OfflineSnapshotManager(max_snapshots=capacity))


@pytest.mark.parametrize("identity", ["../snapshot", "g" * 64, "", None, 1])
def test_snapshot_lookup_is_opaque_and_never_resolves_paths(identity):
    assert_code("INVALID_SNAPSHOT_ID", lambda: OfflineSnapshotManager().get(identity))


def test_missing_snapshot_is_distinct_from_invalid_identity():
    assert_code("SNAPSHOT_MISSING", lambda: OfflineSnapshotManager().get("f" * 64))


def test_concurrent_identical_captures_share_one_immutable_record():
    features, request = daily_inputs()
    manager = OfflineSnapshotManager(max_snapshots=1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        snapshots = list(pool.map(lambda _: manager.capture_daily(features, request), range(3)))
    assert len({snapshot.snapshot_id for snapshot in snapshots}) == 1
    assert len({id(snapshot.features) for snapshot in snapshots}) == 3


def test_intraday_snapshot_preserves_separate_horizon_schema_missing_status_and_reproducibility():
    features, horizon, row = intraday_inputs()
    manager = OfflineSnapshotManager()
    snapshot = capture_intraday(manager, features, horizon, row)
    assert snapshot.horizon == "intraday:1m:3bars"
    assert snapshot.trading_date is None and snapshot.event_time == row.event_time
    assert snapshot.feature_version == "intraday-features-v1"
    retained = snapshot.features.by_key[row.key]
    assert retained.values == row.values and retained.status == row.status
    assert dict(retained.missing_reasons) == dict(row.missing_reasons)
    assert manager.get(snapshot.snapshot_id).content_digest == snapshot.content_digest
    assert capture_intraday(manager, features, horizon, row).snapshot_id == snapshot.snapshot_id


def test_intraday_synthetic_declaration_is_required_and_checked_before_feature_traversal():
    manager = OfflineSnapshotManager()
    with pytest.raises(TypeError):
        manager.capture_intraday(None, None, None, None, None, None)
    for evidence in (None, "SYNTHETIC", EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT):
        assert_code("REAL_DATA_EXECUTION_BLOCKED", lambda: manager.capture_intraday(
            None, None, None, None, None, None, evidence_class=evidence))


def test_intraday_interval_cutoff_and_missing_row_are_distinct():
    features, horizon, row = intraday_inputs()
    manager = OfflineSnapshotManager()
    assert_code("SNAPSHOT_HORIZON_MISMATCH", lambda: capture_intraday(
        manager, features, IntradayHorizon(CandleInterval.FIVE_MINUTES, 3), row))
    assert_code("SNAPSHOT_CUTOFF_MISMATCH", lambda: capture_intraday(
        manager, features, horizon, row, prediction_as_of=row.decision_at + timedelta(seconds=1)))
    assert_code("SNAPSHOT_INPUT_MISSING", lambda: capture_intraday(
        manager, features, horizon, row, symbol="VHM"))


def test_intraday_stale_event_uses_explicit_inclusive_limit():
    features, horizon, row = intraday_inputs()
    age = row.decision_at - row.current.candle.end
    capture_intraday(OfflineSnapshotManager(), features, horizon, row, max_feature_age=age)
    assert_code("SNAPSHOT_STALE_INPUT", lambda: capture_intraday(
        OfflineSnapshotManager(), features, horizon, row, max_feature_age=age - timedelta(microseconds=1)))


def test_intraday_future_current_candle_cannot_hide_behind_none_features():
    features = feature_fixture()[0]
    row = features.rows[0]
    unavailable = replace(row, decision_at=row.current.candle.end - timedelta(seconds=1),
                          values=(None,) * len(features.names), dependencies=(),
                          missing_reasons={name: "CURRENT_UNAVAILABLE" for name in features.names})
    changed = replace(features, rows=(unavailable,) + features.rows[1:],
                      cutoffs=((unavailable.symbol, unavailable.event_time, unavailable.decision_at),) + features.cutoffs[1:])
    assert_code("SNAPSHOT_FUTURE_INPUT", lambda: capture_intraday(
        OfflineSnapshotManager(), changed, IntradayHorizon(features.interval, 1), unavailable))


def test_intraday_nested_mutation_is_rejected_and_returned_raw_objects_are_detached():
    features, horizon, row = intraday_inputs()
    manager = OfflineSnapshotManager()
    snapshot = capture_intraday(manager, features, horizon, row)
    selected = snapshot.features.by_key[row.key]
    object.__setattr__(selected.current.raw_record.provenance.lineage.identity, "content_digest", "0" * 64)
    assert manager.get(snapshot.snapshot_id).content_digest == snapshot.content_digest
    assert_code("INVALID_INTRADAY_PROVENANCE", lambda: capture_intraday(
        OfflineSnapshotManager(), snapshot.features, horizon, selected))


def test_daily_and_intraday_feature_types_cannot_cross_routes():
    daily, request = daily_inputs()
    intraday, horizon, row = intraday_inputs()
    assert_code("REAL_DATA_EXECUTION_BLOCKED", lambda: OfflineSnapshotManager().capture_daily(intraday, request))
    assert_code("INVALID_OFFLINE_SNAPSHOT", lambda: capture_intraday(OfflineSnapshotManager(), daily, horizon, row))
