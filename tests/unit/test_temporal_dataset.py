"""Purging and temporal dataset contracts using generated observations only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.features import FeatureConfig, build_daily_features
from asm_ml.forecasting import (
    DatasetPartition, Partition, Sample, TemporalDataset, TemporalSplitConfig,
    build_temporal_dataset, feature_schema_digest,
)
from unit.research_fixtures import UNIVERSE, normalized_row


def _panel(count=20, symbols=("VIC",)):
    sessions = tuple(date(2026, 1, 1) + timedelta(days=index) for index in range(count))
    records = tuple(normalized_row(symbol, session, 10 + index % 5)
                    for symbol in symbols for index, session in enumerate(sessions))
    return DailyPanel(records, UNIVERSE, {symbol: sessions for symbol in symbols},
                      EvidenceClass.SYNTHETIC, "synthetic-temporal-dataset")


def _features(panel, **changes):
    values = dict(return_windows=(1,), sma_windows=(1,), ema_windows=(1,), rsi_window=1,
                  macd_fast=1, macd_slow=2, macd_signal=1, bollinger_window=1,
                  volatility_window=1, volume_change_windows=(1,), close_lags=(1,), return_lags=(1,))
    values.update(changes)
    return build_daily_features(panel, FeatureConfig(**values))


def _instant(session):
    return datetime(session.year, session.month, session.day, 9, 5, tzinfo=timezone.utc)


def _config(panel, *, dates=False, **changes):
    sessions = tuple(sorted({row.trading_date for row in panel.records if row.symbol in panel.universe.stock_tickers}))
    first, second = sessions[len(sessions) // 2], sessions[3 * len(sessions) // 4]
    values = dict(boundary_instants=(_instant(first), _instant(second)),
                  ratios=None if dates else (0.5, 0.25, 0.25),
                  cutoff_dates=(first, second) if dates else None)
    values.update(changes)
    return TemporalSplitConfig(**values)


def _dataset(panel=None, **config_changes):
    panel = panel or _panel()
    return build_temporal_dataset(panel, _features(panel), _config(panel, **config_changes))


def _code(code, factory):
    with pytest.raises(ContractError) as error:
        factory()
    assert error.value.code == code


def test_global_ratio_splits_purge_boundary_targets_and_report_every_dropped_row():
    panel = _panel()
    result = _dataset(panel)
    sessions = panel.sessions["VIC"]
    assert isinstance(result, TemporalDataset)
    assert result.split_dates == (sessions[10], sessions[15])
    assert [len(item.samples) for item in result.partitions.values()] == [7, 4, 4]
    dropped = {row.trading_date: row for row in result.dropped}
    assert "TARGET_OVERLAPS_NEXT_PARTITION" in dropped[sessions[9]].reasons
    assert "TARGET_OVERLAPS_NEXT_PARTITION" in dropped[sessions[14]].reasons
    assert "WARMUP_OR_UNDEFINED_FEATURE" in dropped[sessions[0]].reasons
    assert any(reason.startswith("UNLABELED_OUTCOME") for reason in dropped[sessions[-1]].reasons)
    assert sum(len(item.samples) for item in result.partitions.values()) + len(result.dropped) == 20
    for part, boundary, cutoff in zip((result.train, result.validation), result.split_dates, result.split_config.boundary_instants):
        assert all(sample.target_end_session < boundary and sample.known_through < cutoff for sample in part.samples)


def test_date_splits_match_ratio_membership_without_shuffling_or_outcome_based_boundaries():
    panel = _panel()
    left = _dataset(panel)
    right = build_temporal_dataset(panel, _features(panel), _config(panel, dates=True))
    assert left.split_dates == right.split_dates
    assert [item.samples for item in left.partitions.values()] == [item.samples for item in right.partitions.values()]
    assert left.content_digest != right.content_digest  # Reproducibility binds the declared rule too.


def test_pooled_symbols_share_date_partitions_and_indices_are_context_only():
    panel = _panel(symbols=("VIC", "VHM", "VNINDEX"))
    result = _dataset(panel)
    assert len(result.global_dates) == 20
    assignments = {}
    for role, part in result.partitions.items():
        assert {sample.symbol for sample in part.samples} == {"VIC", "VHM"}
        for sample in part.samples:
            assert assignments.setdefault(sample.trading_date, role) is role
            assert sample.origin_partition is role
    assert sum(len(part.samples) for part in result.partitions.values()) + len(result.dropped) == 40


def test_feature_and_label_source_lineage_and_knowledge_time_are_preserved():
    panel = _panel()
    result = _dataset(panel)
    sample = result.train.samples[0]
    sources = panel.records_for(sample.symbol)
    index = next(index for index, row in enumerate(sources) if row.trading_date == sample.trading_date)
    assert isinstance(sample, Sample)
    assert sample.current_provenance is sources[index].provenance
    assert sample.successor_provenance is sources[index + 1].provenance
    assert sample.feature_provenance == tuple(row.provenance for row in sources[:index + 1])
    assert sample.source_record_ids[-1] == sources[index + 1].provenance.source_record_id
    assert sample.target_available_at == sources[index + 1].available_at
    assert sample.latest_retrieved_at == sources[index + 1].retrieved_at
    assert sample.feature_decision_at == sources[index].retrieved_at
    assert sample.known_through == sample.latest_retrieved_at


def test_warmup_retain_keeps_explicit_none_for_later_train_fitted_imputer_only():
    panel = _panel()
    result = _dataset(panel, warmup_policy="retain")
    sample = result.train.samples[0]
    assert sample.trading_date == panel.sessions["VIC"][0]
    assert any(value is None for value in sample.values)
    assert not any("WARMUP_OR_UNDEFINED_FEATURE" in row.reasons for row in result.dropped)
    assert _features(panel).rows[0].values == sample.values


@pytest.mark.parametrize("timestamp", ["retrieved_at", "available_at"])
def test_late_backfilled_or_available_training_information_is_purged_by_next_cutoff(timestamp):
    panel = _panel()
    records = list(panel.records)
    cutoff = _config(panel).boundary_instants[0]
    records[5] = replace(records[5], provenance=replace(records[5].provenance, **{timestamp: cutoff}))
    panel = replace(panel, records=records)
    result = _dataset(panel)
    row = next(row for row in result.dropped if row.trading_date == panel.sessions["VIC"][4])
    assert row.target_end_session < result.split_dates[0]
    assert "KNOWLEDGE_OVERLAPS_NEXT_PARTITION" in row.reasons
    assert all(sample.known_through < cutoff for sample in result.train.samples)


@pytest.mark.parametrize("index,role", ((5, Partition.TRAIN), (12, Partition.VALIDATION), (17, Partition.TEST)))
@pytest.mark.parametrize("lateness", (timedelta(0), timedelta(microseconds=1)))
def test_decision_at_or_after_outcome_availability_is_dropped_in_every_partition(index, role, lateness):
    panel = _panel()
    records = list(panel.records)
    instant = records[index + 1].available_at + lateness
    records[index] = replace(records[index], provenance=replace(records[index].provenance, retrieved_at=instant))
    panel = replace(panel, records=records)
    result = _dataset(panel)
    session = panel.sessions["VIC"][index]
    dropped = next(row for row in result.dropped if row.trading_date == session)
    assert dropped.origin_partition is role
    assert "FEATURE_DECISION_NOT_BEFORE_OUTCOME" in dropped.reasons
    assert all(sample.trading_date != session for part in result.partitions.values() for sample in part.samples)
    assert all(sample.feature_decision_at < sample.target_available_at
               for part in result.partitions.values() for sample in part.samples)
    assert sum(len(part.samples) for part in result.partitions.values()) + len(result.dropped) == len(panel.records)


def test_hindsight_drop_preserves_existing_target_and_knowledge_purge_reasons():
    panel = _panel()
    records = list(panel.records)
    # This row also has a next-session target on the first Validation date.
    records[9] = replace(records[9], provenance=replace(records[9].provenance, retrieved_at=records[10].available_at))
    result = _dataset(replace(panel, records=records))
    dropped = next(row for row in result.dropped if row.trading_date == panel.sessions["VIC"][9])
    assert set(dropped.reasons) == {"FEATURE_DECISION_NOT_BEFORE_OUTCOME",
                                    "TARGET_OVERLAPS_NEXT_PARTITION", "KNOWLEDGE_OVERLAPS_NEXT_PARTITION"}


@pytest.mark.parametrize("delta", (timedelta(microseconds=-1), timedelta(0), timedelta(microseconds=1)))
def test_public_sample_contract_requires_decision_strictly_before_known_outcome(delta):
    sample = _dataset().train.samples[0]
    decision = sample.target_available_at + delta
    current = replace(sample.current_provenance, retrieved_at=decision)
    changes = dict(current_provenance=current, feature_provenance=sample.feature_provenance[:-1] + (current,),
                   feature_latest_retrieved_at=decision,
                   latest_retrieved_at=max(decision, sample.successor_provenance.retrieved_at))
    if delta < timedelta(0):
        assert replace(sample, **changes).feature_decision_at == decision
    else:
        _code("FEATURE_DECISION_NOT_BEFORE_OUTCOME", lambda: replace(sample, **changes))


def test_cutoff_cannot_be_moved_later_than_first_heldout_decision_even_by_one_microsecond():
    panel = _panel()
    config = _config(panel)
    config = replace(config, boundary_instants=(config.boundary_instants[0] + timedelta(microseconds=1), config.boundary_instants[1]))
    _code("SPLIT_CUTOFF_AFTER_DECISION", lambda: build_temporal_dataset(panel, _features(panel), config))


def test_cutoff_is_bounded_by_earliest_symbol_on_first_heldout_global_date():
    panel = _panel(symbols=("VIC", "VHM"))
    boundary = _config(panel).boundary_instants[0]
    records = tuple(replace(row, provenance=replace(row.provenance, retrieved_at=boundary + timedelta(hours=1)))
                    if row.symbol == "VIC" and row.trading_date == boundary.date() else row for row in panel.records)
    panel = replace(panel, records=records)
    config = _config(panel, boundary_instants=(boundary + timedelta(minutes=30), _config(panel).boundary_instants[1]))
    _code("SPLIT_CUTOFF_AFTER_DECISION", lambda: build_temporal_dataset(panel, _features(panel), config))


def test_earlier_explicit_cutoff_is_allowed_and_conservatively_purges_more_rows():
    panel = _panel()
    config = _config(panel)
    earlier = replace(config, boundary_instants=(config.boundary_instants[0] - timedelta(days=1), config.boundary_instants[1]))
    result = build_temporal_dataset(panel, _features(panel), earlier)
    assert len(result.train.samples) < len(_dataset(panel).train.samples)


def _unknown_panel():
    panel = _panel(symbols=("VIC", "VHM"))
    row = next(row for row in panel.records if row.symbol == "VIC")
    provenance = replace(row.provenance, available_at=None, availability_basis=None, availability_evidence=None)
    return replace(panel, records=tuple(replace(value, provenance=provenance) if value is row else value for value in panel.records))


def test_unknown_availability_default_errors_instead_of_copying_retrieval_time():
    _code("UNKNOWN_SAMPLE_KNOWLEDGE", lambda: _dataset(_unknown_panel()))


def test_unknown_availability_drop_policy_reports_rows_and_preserves_other_symbols():
    result = _dataset(_unknown_panel(), unknown_time_policy="drop")
    assert all(sample.symbol == "VHM" for part in result.partitions.values() for sample in part.samples)
    assert any("UNKNOWN_FEATURE_AVAILABILITY" in row.reasons for row in result.dropped)
    assert result.real_readiness_eligible is False


@pytest.mark.parametrize("policy", ["drop", "error"])
def test_all_unknown_first_heldout_clocks_fail_boundary_validation_explicitly(policy):
    panel = _unknown_panel()
    panel = replace(panel, records=tuple(row for row in panel.records if row.symbol == "VIC"), sessions={"VIC": panel.sessions["VIC"]})
    _code("UNKNOWN_BOUNDARY_KNOWLEDGE", lambda: _dataset(panel, unknown_time_policy=policy))


@pytest.mark.parametrize("change", [
    {"dataset_id": "synthetic-other-dataset"}, {"panel_digest": "0" * 64},
    {"evidence_class": EvidenceClass.REAL_MARKET},
])
def test_feature_identity_changes_are_rejected_even_with_valid_recomputed_feature_digest(change):
    panel = _panel()
    features = replace(_features(panel), **change)
    _code("DATASET_FEATURE_BINDING_MISMATCH", lambda: build_temporal_dataset(panel, features, _config(panel)))


def test_tampered_values_and_missing_rows_are_detected_by_full_feature_recomputation():
    panel = _panel()
    features = _features(panel)
    changed = replace(features.rows[5], values=(999.0,) + features.rows[5].values[1:])
    for forged in (replace(features, rows=features.rows[:5] + (changed,) + features.rows[6:]),
                   replace(features, rows=features.rows[:-1])):
        assert forged.panel_digest == panel.content_digest and forged.content_digest != features.content_digest
        _code("DATASET_FEATURE_BINDING_MISMATCH", lambda: build_temporal_dataset(panel, forged, _config(panel)))


def test_future_feature_lineage_cannot_enter_the_dataset_contract():
    row = _features(_panel()).rows[5]
    _code("INVALID_FEATURE_ROW", lambda: replace(row, input_end_session=row.trading_date + timedelta(days=1)))


def test_schema_digest_binds_feature_semantics_absent_from_feature_names():
    panel = _panel()
    left_features, right_features = _features(panel), _features(panel, bollinger_std=3.0)
    left = build_temporal_dataset(panel, left_features, _config(panel))
    right = build_temporal_dataset(panel, right_features, _config(panel))
    assert left.train.feature_names == right.train.feature_names
    assert left.train.feature_config.bollinger_std == 2.0
    assert left.schema_digest != right.schema_digest
    assert left.schema_digest == feature_schema_digest(left_features.names, left_features.config, left_features.feature_version)


def test_partition_subsets_support_oof_without_promoting_outer_validation_or_test_to_training():
    result = _dataset()
    keys = tuple(sample.key for sample in result.train.samples[:2])
    subset = result.train.subset(list(reversed(keys)))
    heldout = result.train.subset(keys, role=Partition.VALIDATION)
    assert isinstance(subset, DatasetPartition) and subset.samples == result.train.samples[:2]
    assert all(sample.origin_partition is Partition.TRAIN for sample in heldout.samples)
    assert subset.schema_digest == result.train.schema_digest
    _code("OUTER_HOLDOUT_TRAINING_FORBIDDEN", lambda: replace(result.validation, role=Partition.TRAIN))
    _code("OUTER_TEST_VALIDATION_FORBIDDEN", lambda: result.test.subset([result.test.samples[0].key], role=Partition.VALIDATION))
    _code("INVALID_DATASET_SUBSET", lambda: result.train.subset([]))
    _code("INVALID_DATASET_SUBSET", lambda: result.train.subset([keys[0], keys[0]]))
    _code("INVALID_DATASET_SUBSET", lambda: result.train.subset([("VIC", date(2020, 1, 1))]))


def test_sample_partition_and_dataset_metadata_are_immutable():
    result = _dataset()
    with pytest.raises(FrozenInstanceError):
        result.train.samples[0].target = 0
    with pytest.raises(TypeError):
        result.train.series_identities["VIC"] = ("synthetic",) * 4
    with pytest.raises(TypeError):
        result.partitions[Partition.TRAIN] = result.test
    with pytest.raises(FrozenInstanceError):
        result.split_config.warmup_policy = "retain"
    assert result.train.real_readiness_eligible is False


def test_determinism_and_complete_digest_binding_after_explicit_input_canonicalization():
    panel = _panel()
    left = _dataset(panel)
    right = _dataset(replace(panel, records=tuple(reversed(panel.records))))
    assert left == right and left.content_digest == right.content_digest
    changed = _dataset(panel, warmup_policy="retain")
    assert changed.content_digest != left.content_digest


@pytest.mark.parametrize("change,code", [
    ({"ratios": None}, "INVALID_SPLIT_CONFIG"),
    ({"cutoff_dates": (date(2026, 1, 11), date(2026, 1, 16))}, "INVALID_SPLIT_CONFIG"),
    ({"ratios": (0.5, 0.5)}, "INVALID_SPLIT_RATIOS"),
    ({"ratios": (0.5, 0.5, 0)}, "INVALID_SPLIT_RATIOS"),
    ({"ratios": (0.5, 0.2, 0.2)}, "INVALID_SPLIT_RATIOS"),
    ({"ratios": (True, 0.2, 0.3)}, "INVALID_SPLIT_RATIOS"),
    ({"ratios": (float("nan"), 0.2, 0.3)}, "INVALID_SPLIT_RATIOS"),
    ({"ratios": (float("inf"), 0.2, 0.3)}, "INVALID_SPLIT_RATIOS"),
    ({"ratios": (10 ** 1000, 0.2, 0.3)}, "INVALID_SPLIT_RATIOS"),
    ({"warmup_policy": []}, "INVALID_SPLIT_CONFIG"),
    ({"warmup_policy": "fill"}, "INVALID_SPLIT_CONFIG"),
    ({"unknown_time_policy": "infer_retrieval"}, "INVALID_SPLIT_CONFIG"),
    ({"boundary_instants": ()}, "INVALID_SPLIT_CLOCKS"),
    ({"boundary_instants": (datetime(2026, 1, 11), datetime(2026, 1, 16))}, "INVALID_SPLIT_CLOCKS"),
    ({"boundary_instants": (datetime(2026, 1, 16, tzinfo=timezone.utc), datetime(2026, 1, 11, tzinfo=timezone.utc))}, "INVALID_SPLIT_CLOCKS"),
    ({"ratios": None, "cutoff_dates": (date(2026, 1, 16), date(2026, 1, 11))}, "INVALID_SPLIT_DATES"),
    ({"schema_version": "9"}, "INVALID_SPLIT_CONFIG"),
])
def test_bad_split_configuration_has_stable_errors(change, code):
    _code(code, lambda: replace(_config(_panel()), **change))


def test_bad_date_scope_or_too_few_dates_never_fabricates_partitions():
    panel = _panel()
    config = _config(panel, dates=True, cutoff_dates=(date(2025, 1, 1), date(2026, 1, 16)))
    _code("INVALID_SPLIT_DATES", lambda: build_temporal_dataset(panel, _features(panel), config))
    tiny = _panel(2)
    config = TemporalSplitConfig((datetime(2026, 1, 2, tzinfo=timezone.utc), datetime(2026, 1, 3, tzinfo=timezone.utc)), ratios=(0.5, 0.25, 0.25))
    _code("INSUFFICIENT_SPLIT_DATES", lambda: build_temporal_dataset(tiny, _features(tiny), config))
    _code("EMPTY_DATASET_PARTITION", lambda: build_temporal_dataset(panel, build_daily_features(panel), _config(panel)))


def test_tampered_samples_order_membership_or_purge_metadata_are_rejected():
    result = _dataset()
    sample = result.train.samples[0]
    _code("INVALID_DATASET_TIMESTAMPS", lambda: replace(sample, target_available_at=sample.feature_available_at))
    _code("INVALID_DATASET_NUMBER", lambda: replace(sample, values=(True,) + sample.values[1:]))
    _code("INVALID_DATASET_ORDER", lambda: replace(result.train, samples=tuple(reversed(result.train.samples))))
    _code("INVALID_DATASET_SCHEMA", lambda: replace(result.train, feature_names=tuple(reversed(result.train.feature_names))))
    _code("INVALID_TEMPORAL_DATASET", lambda: replace(result, train=result.validation))
    _code("INVALID_DATASET_INPUT", lambda: build_temporal_dataset(None, None, None))


@pytest.mark.parametrize("ratios", [(0.4, 0.35, 0.25), (0.5, 0.3, 0.2)])
def test_dataset_cannot_claim_a_different_ratio_split_after_rows_are_assigned(ratios):
    result = _dataset()
    config = replace(result.split_config, ratios=ratios)
    _code("INVALID_TEMPORAL_SPLIT_BINDING", lambda: replace(result, split_config=config))


def test_dataset_cannot_claim_different_explicit_cutoff_dates_after_rows_are_assigned():
    result = _dataset()
    config = replace(result.split_config, ratios=None,
                     cutoff_dates=(result.global_dates[9], result.global_dates[15]))
    _code("INVALID_TEMPORAL_SPLIT_BINDING", lambda: replace(result, split_config=config))


def test_dropped_rows_require_canonical_unique_keys_and_original_partition_membership():
    result = _dataset()
    first = result.dropped[0]
    for dropped in (tuple(reversed(result.dropped)), (first,) + result.dropped,
                    (replace(first, origin_partition=Partition.TEST),) + result.dropped[1:],
                    (replace(first, symbol="HPG"),) + result.dropped[1:]):
        _code("INVALID_DROPPED_MEMBERSHIP", lambda: replace(result, dropped=dropped))


def test_a_retained_row_cannot_also_be_declared_dropped():
    result = _dataset()
    retained = result.train.samples[0]
    forged = replace(result.dropped[0], trading_date=retained.trading_date,
                     target_end_session=retained.target_end_session)
    dropped = tuple(sorted(result.dropped + (forged,), key=lambda row: (row.symbol, row.trading_date)))
    _code("INVALID_DROPPED_MEMBERSHIP", lambda: replace(result, dropped=dropped))


@pytest.mark.parametrize("dropped_index", [0, -1])
def test_source_prefix_and_terminal_outcome_rows_cannot_disappear_from_accounting(dropped_index):
    result = _dataset(_panel(symbols=("VIC", "VHM")))
    removed = result.dropped[dropped_index]
    # The second stock still represents the same global date. The lineage
    # check must therefore reconcile keys per symbol, not merely date totals.
    dropped = tuple(row for row in result.dropped if row is not removed)
    _code("INCOMPLETE_DATASET_ACCOUNTING", lambda: replace(result, dropped=dropped))


def test_sample_cannot_mix_provider_identity_in_an_earlier_feature_prefix():
    sample = _dataset().train.samples[0]
    first = replace(sample.feature_provenance[0], provider_id="synthetic-other-provider")
    _code("INVALID_DATASET_LINEAGE", lambda: replace(sample, feature_provenance=(first,) + sample.feature_provenance[1:]))


def test_default_feature_warmup_does_not_move_global_split_boundaries():
    panel = _panel(count=120, symbols=("VIC", "VHM"))
    config = _config(panel)
    features = build_daily_features(panel)
    result = build_temporal_dataset(panel, features, config)
    assert result.split_dates == (panel.sessions["VIC"][60], panel.sessions["VIC"][90])
    assert result.train.samples[0].trading_date == panel.sessions["VIC"][33]
    assert all(all(value is not None for value in sample.values)
               for part in result.partitions.values() for sample in part.samples)
    assert sum(len(part.samples) for part in result.partitions.values()) + len(result.dropped) == 240
    retained = build_temporal_dataset(panel, features, replace(config, warmup_policy="retain"))
    assert retained.split_dates == result.split_dates
    assert retained.train.samples[0].trading_date == panel.sessions["VIC"][0]
    assert any(value is None for value in retained.train.samples[0].values)
