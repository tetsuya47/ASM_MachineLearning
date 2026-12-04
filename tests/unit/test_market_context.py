"""Synthetic exact-date/as-of context joins; never a provider calendar claim."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.features import ContextStatus, MarketContextConfig, build_daily_features
from asm_ml.forecasting import TemporalSplitConfig, build_temporal_dataset
from unit.research_fixtures import UNIVERSE, normalized_row
from unit.test_daily_features import _config


def context_panel(count=12, *, symbols=None):
    sessions = tuple(date(2026, 1, 1) + timedelta(days=index) for index in range(count))
    symbols = ("VIC", "VHM", *UNIVERSE.market_indices) if symbols is None else symbols
    records = tuple(normalized_row(symbol, day, 100 + offset * 10 + index % 5 + index / 10)
                    for offset, symbol in enumerate(symbols) for index, day in enumerate(sessions))
    return DailyPanel(records, UNIVERSE, {symbol: sessions for symbol in symbols},
                      EvidenceClass.SYNTHETIC, "synthetic-context"), sessions


def cutoffs(panel, *, hour=9, minute=10):
    return {(row.symbol, row.trading_date): datetime.combine(
        row.trading_date, datetime.min.time(), tzinfo=timezone.utc).replace(hour=hour, minute=minute)
            for row in panel.records if row.symbol in UNIVERSE.stock_tickers}


def joined(panel, **changes):
    return build_daily_features(panel, _config(market_context=MarketContextConfig(**changes)),
                                prediction_as_of=cutoffs(panel))


def code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


def test_opt_in_joins_six_indices_on_exact_date_and_keeps_legacy_columns_unchanged():
    panel, sessions = context_panel()
    legacy, context = build_daily_features(panel, _config()), joined(panel)
    assert context.names[:len(legacy.names)] == legacy.names
    assert context.names[len(legacy.names):] == tuple(f"context_{symbol}_return_1" for symbol in UNIVERSE.market_indices)
    assert context.feature_version != legacy.feature_version
    for day in sessions[1:]:
        stock = context.by_key["VIC", day]
        assert stock.values[:len(legacy.names)] == legacy.by_key[stock.key].values
        assert stock.values[-6:] == tuple(legacy.by_key[symbol, day].values[legacy.names.index("return_1")]
                                         for symbol in UNIVERSE.market_indices)
        assert all(dependency.status is ContextStatus.READY for dependency in stock.context_dependencies)
        assert all(dependency.source_sessions[-1] == day for dependency in stock.context_dependencies)
    first = context.by_key["VIC", sessions[0]]
    assert all(item.status is ContextStatus.UNDEFINED_FEATURE for item in first.context_dependencies)
    assert first.values[-6:] == (None,) * 6


@pytest.mark.parametrize("state", [ContextStatus.UNKNOWN_CALENDAR, ContextStatus.NOT_SCHEDULED,
                                    ContextStatus.MISSING, ContextStatus.UNKNOWN_AVAILABILITY,
                                    ContextStatus.LATE_AVAILABILITY, ContextStatus.LATE_RETRIEVAL])
def test_missing_holiday_unknown_and_late_context_remain_explicit_none_without_fallback(state):
    panel, sessions = context_panel()
    day, symbol = sessions[-1], "VNINDEX"
    scopes, records = dict(panel.sessions), list(panel.records)
    if state is ContextStatus.UNKNOWN_CALENDAR:
        scopes.pop(symbol)
        records = [row for row in records if row.symbol != symbol]
    elif state in (ContextStatus.NOT_SCHEDULED, ContextStatus.MISSING):
        records = [row for row in records if (row.symbol, row.trading_date) != (symbol, day)]
        if state is ContextStatus.NOT_SCHEDULED:
            scopes[symbol] = sessions[:-1]
    else:
        modified = []
        for row in records:
            if (row.symbol, row.trading_date) == (symbol, day):
                if state is ContextStatus.UNKNOWN_AVAILABILITY:
                    provenance = replace(row.provenance, available_at=None, availability_basis=None, availability_evidence=None)
                elif state is ContextStatus.LATE_AVAILABILITY:
                    provenance = replace(row.provenance, available_at=cutoffs(panel)["VIC", day] + timedelta(minutes=1),
                                         retrieved_at=cutoffs(panel)["VIC", day] + timedelta(minutes=2))
                else:
                    provenance = replace(row.provenance, retrieved_at=cutoffs(panel)["VIC", day] + timedelta(minutes=1))
                row = replace(row, provenance=provenance)
            modified.append(row)
        records = modified
    panel = replace(panel, records=tuple(records), sessions=scopes)
    stock = joined(panel).by_key["VIC", day]
    dependency = next(item for item in stock.context_dependencies if item.symbol == symbol)
    assert dependency.status is state and dependency.values == (None,)
    assert stock.values[-6] is None
    assert stock.prediction_as_of == cutoffs(panel)["VIC", day]
    assert len(stock.context_dependencies) == 6
    if state in (ContextStatus.NOT_SCHEDULED, ContextStatus.MISSING):
        assert dependency.source_provenance == ()  # No prior-date fill.


def test_late_prefix_retrieval_prevents_context_even_if_current_record_arrived_on_time():
    panel, sessions = context_panel()
    day = sessions[-1]
    records = tuple(replace(row, provenance=replace(row.provenance,
                    retrieved_at=cutoffs(panel)["VIC", day] + timedelta(minutes=1)))
                    if row.symbol == "VNINDEX" and row.trading_date == sessions[0] else row
                    for row in panel.records)
    dependency = joined(replace(panel, records=records)).by_key["VIC", day].context_dependencies[0]
    assert dependency.status is ContextStatus.LATE_RETRIEVAL and dependency.values == (None,)


def test_utc_normalization_and_vietnam_date_boundary_are_explicit():
    panel, _ = context_panel()
    local = {key: value.astimezone(timezone(timedelta(hours=7))) for key, value in cutoffs(panel).items()}
    context = build_daily_features(panel, _config(market_context=MarketContextConfig()), prediction_as_of=local)
    assert all(value.tzinfo is timezone.utc for value in context.prediction_as_of.values())
    assert joined(panel).content_digest == context.content_digest
    for hour, expected in ((16, True), (17, False)):
        mapping = cutoffs(panel, hour=hour, minute=59 if expected else 0)
        if expected:
            build_daily_features(panel, _config(market_context=MarketContextConfig()), prediction_as_of=mapping)
        else:
            code("INVALID_CONTEXT_CUTOFF", lambda: build_daily_features(
                panel, _config(market_context=MarketContextConfig()), prediction_as_of=mapping))


@pytest.mark.parametrize("change", ["missing", "extra", "naive", "before_stock"])
def test_cutoffs_are_required_exact_bounded_decisions_and_cannot_precede_stock_knowledge(change):
    panel, sessions = context_panel()
    mapping = cutoffs(panel)
    key = "VIC", sessions[0]
    if change == "missing":
        mapping.pop(key)
    elif change == "extra":
        mapping["VNINDEX", sessions[0]] = mapping[key]
    elif change == "naive":
        mapping[key] = mapping[key].replace(tzinfo=None)
    else:
        mapping[key] -= timedelta(minutes=6)
    code("INVALID_CONTEXT_CUTOFF", lambda: build_daily_features(
        panel, _config(market_context=MarketContextConfig()), prediction_as_of=mapping))


def test_strict_policy_rejects_unavailable_context_and_unknown_feature_names():
    panel, _ = context_panel()
    code("MARKET_CONTEXT_UNAVAILABLE", lambda: joined(panel, missing_policy="error"))
    code("INVALID_CONTEXT_CONFIG", lambda: joined(panel, feature_names=("future_target",)))


def test_future_market_records_cannot_change_earlier_context_values_or_dependencies():
    panel, sessions = context_panel()
    early = joined(panel).by_key["VIC", sessions[4]]
    records = tuple(replace(row, close=row.close * 2, high=row.high * 2, low=row.low * 2, open=row.open * 2)
                    if row.symbol in UNIVERSE.market_indices and row.trading_date > sessions[4] else row
                    for row in panel.records)
    changed = joined(replace(panel, records=records)).by_key["VIC", sessions[4]]
    assert changed == early


def test_dataset_contains_context_columns_decision_clock_and_only_ready_context_dependency_closure():
    panel, sessions = context_panel(32)
    features = joined(panel)
    boundaries = sessions[16], sessions[24]
    dataset = build_temporal_dataset(panel, features, TemporalSplitConfig(
        tuple(cutoffs(panel)["VIC", day] for day in boundaries), cutoff_dates=boundaries))
    assert dataset.train.feature_names[-6:] == features.names[-6:]
    for partition in dataset.partitions.values():
        for sample in partition.samples:
            assert sample.prediction_as_of == sample.feature_decision_at == cutoffs(panel)[sample.key]
            assert sample.values[-6:] == tuple(value for item in sample.context_dependencies for value in item.values)
            assert all(item.status is ContextStatus.READY for item in sample.context_dependencies)
        assert {symbol for symbol, _ in partition.lineage.entries} == {"VIC", "VHM", *UNIVERSE.market_indices}
    assert max(day for _, day in dataset.train.lineage.entries) < boundaries[0]
    subset = dataset.train.subset(tuple(sample.key for sample in dataset.train.samples[:2]))
    assert set(subset.lineage.entries) < set(dataset.train.lineage.entries)
    assert subset.lineage_status == "UNKNOWN"  # Legacy synthetic refs remain unknown.


def test_late_retained_context_does_not_advance_sample_decision_or_known_through():
    panel, sessions = context_panel(32)
    key = "VNINDEX", sessions[5]
    late = cutoffs(panel)["VIC", sessions[15]]
    records = tuple(replace(row, provenance=replace(row.provenance, retrieved_at=late))
                    if (row.symbol, row.trading_date) == key else row for row in panel.records)
    panel = replace(panel, records=records)
    features = joined(panel)
    boundaries = sessions[16], sessions[24]
    dataset = build_temporal_dataset(panel, features, TemporalSplitConfig(
        tuple(cutoffs(panel)["VIC", day] for day in boundaries), cutoff_dates=boundaries, warmup_policy="retain"))
    sample = next(item for item in dataset.train.samples if item.key == ("VIC", sessions[5]))
    assert sample.context_dependencies[0].status is ContextStatus.LATE_RETRIEVAL
    assert sample.feature_decision_at == cutoffs(panel)[sample.key]
    assert sample.known_through < late
    assert key not in sample.lineage_entries


def test_all_ten_stocks_join_all_six_indices_with_individual_source_evidence():
    panel, sessions = context_panel(symbols=UNIVERSE.all_tickers)
    features = joined(panel)
    assert {row.symbol for row in features.rows if row.context_dependencies} == set(UNIVERSE.stock_tickers)
    for symbol in UNIVERSE.stock_tickers:
        row = features.by_key[symbol, sessions[-1]]
        assert tuple(item.symbol for item in row.context_dependencies) == UNIVERSE.market_indices
        for dependency in row.context_dependencies:
            assert dependency.status is ContextStatus.READY
            sources = panel.records_for(dependency.symbol)
            assert dependency.source_record_ids == tuple(source.provenance.source_record_id for source in sources)
            assert dependency.source_provenance == tuple(source.provenance for source in sources)
            assert dependency.source_sessions == sessions
            assert dependency.available_at <= row.prediction_as_of
            assert dependency.latest_retrieved_at <= row.prediction_as_of
            assert dependency.source_lineages == (None,) * len(sessions)


def test_context_respects_individual_stock_decisions_instead_of_a_global_cutoff():
    panel, sessions = context_panel()
    day = sessions[-1]
    early = cutoffs(panel, minute=5)
    records = tuple(replace(row, provenance=replace(row.provenance,
                    retrieved_at=early["VIC", day] + timedelta(minutes=1)))
                    if (row.symbol, row.trading_date) == ("VNINDEX", day) else row
                    for row in panel.records)
    panel = replace(panel, records=records)
    mapping = cutoffs(panel)
    mapping["VIC", day] = early["VIC", day]
    features = build_daily_features(panel, _config(market_context=MarketContextConfig()), prediction_as_of=mapping)
    assert features.by_key["VIC", day].context_dependencies[0].status is ContextStatus.LATE_RETRIEVAL
    assert features.by_key["VIC", day].values[-6] is None
    assert features.by_key["VHM", day].context_dependencies[0].status is ContextStatus.READY
    assert features.by_key["VHM", day].values[-6] is not None


def test_observed_zero_context_is_distinct_from_a_missing_same_date_index():
    panel, sessions = context_panel()
    day = sessions[-1]
    records = tuple(normalized_row(row.symbol, row.trading_date, 100) if row.symbol == "VNINDEX" else row
                    for row in panel.records if (row.symbol, row.trading_date) != ("VN30", day))
    features = joined(replace(panel, records=records))
    row = features.by_key["VIC", day]
    assert row.context_dependencies[0].status is ContextStatus.READY
    assert row.context_dependencies[0].values == (0.0,)
    assert row.context_dependencies[1].status is ContextStatus.MISSING
    assert row.context_dependencies[1].values == (None,)
    assert row.values[-6:-4] == (0.0, None)


def test_explicit_index_holiday_does_not_fill_and_resumes_only_on_next_index_session():
    panel, sessions = context_panel()
    holiday, next_session = sessions[5:7]
    records = tuple(row for row in panel.records if (row.symbol, row.trading_date) != ("VNINDEX", holiday))
    calendars = dict(panel.sessions)
    calendars["VNINDEX"] = tuple(day for day in sessions if day != holiday)
    panel = replace(panel, records=records, sessions=calendars)
    features = joined(panel)
    absent = features.by_key["VIC", holiday].context_dependencies[0]
    resumed = features.by_key["VIC", next_session].context_dependencies[0]
    assert absent.status is ContextStatus.NOT_SCHEDULED
    assert absent.values == (None,) and absent.source_sessions == ()
    assert resumed.status is ContextStatus.READY
    assert resumed.source_sessions[-2:] == (sessions[4], next_session)
    assert holiday not in resumed.source_sessions
    source = {row.trading_date: row for row in panel.records_for("VNINDEX")}
    assert resumed.values[0] == pytest.approx(float(source[next_session].close / source[sessions[4]].close) - 1)


@pytest.mark.parametrize("unknown", [False, True])
def test_unavailable_historical_prefix_blocks_current_context_even_if_latest_row_is_known(unknown):
    panel, sessions = context_panel()
    day = sessions[-1]
    modified = []
    for row in panel.records:
        if (row.symbol, row.trading_date) == ("VNINDEX", sessions[0]):
            provenance = replace(row.provenance, available_at=None, availability_basis=None, availability_evidence=None) if unknown else replace(
                row.provenance, available_at=cutoffs(panel)["VIC", day] + timedelta(minutes=1))
            row = replace(row, provenance=provenance)
        modified.append(row)
    dependency = joined(replace(panel, records=tuple(modified))).by_key["VIC", day].context_dependencies[0]
    assert dependency.status is (ContextStatus.UNKNOWN_AVAILABILITY if unknown else ContextStatus.LATE_AVAILABILITY)
    assert dependency.values == (None,)


def test_cutoff_equality_is_eligible_and_derived_context_clocks_are_stored_in_utc():
    panel, sessions = context_panel()
    local = timezone(timedelta(hours=7))
    records = tuple(replace(row, provenance=replace(row.provenance,
                    available_at=row.provenance.available_at.astimezone(local),
                    retrieved_at=row.provenance.retrieved_at.astimezone(local)))
                    for row in panel.records)
    panel = replace(panel, records=records)
    features = build_daily_features(panel, _config(market_context=MarketContextConfig()),
                                    prediction_as_of=cutoffs(panel, minute=5))
    for dependency in features.by_key["VIC", sessions[-1]].context_dependencies:
        assert dependency.status is ContextStatus.READY
        assert dependency.available_at.tzinfo is timezone.utc
        assert dependency.latest_retrieved_at.tzinfo is timezone.utc
        assert dependency.latest_retrieved_at == features.prediction_as_of["VIC", sessions[-1]]
        assert dependency.source_provenance[-1].retrieved_at.utcoffset() == timedelta(hours=7)


def test_context_clock_fails_with_a_stable_contract_error_if_vietnam_zone_is_unavailable(monkeypatch):
    import asm_ml.features.context as context
    from zoneinfo import ZoneInfoNotFoundError

    def unavailable(name):
        assert name == "Asia/Ho_Chi_Minh"
        raise ZoneInfoNotFoundError(name)

    monkeypatch.setattr(context, "ZoneInfo", unavailable)
    code("INVALID_CONTEXT_CUTOFF", lambda: context.utc_cutoff(datetime(2026, 1, 1, tzinfo=timezone.utc), date(2026, 1, 1)))


def test_context_dependency_rejects_ambiguous_feature_names_and_mixed_providers():
    panel, sessions = context_panel()
    dependency = joined(panel).by_key["VIC", sessions[-1]].context_dependencies[0]
    code("INVALID_CONTEXT_DEPENDENCY", lambda: replace(dependency, feature_names=("return_1", "return_1"),
                                                        values=(dependency.values[0], dependency.values[0])))
    sources = (*dependency.source_provenance[:-1], replace(dependency.source_provenance[-1], provider_id="other-synthetic-provider"))
    code("INVALID_CONTEXT_LINEAGE", lambda: replace(dependency, source_provenance=sources))
