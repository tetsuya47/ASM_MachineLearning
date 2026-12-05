"""Causal generated Daily inputs shared by offline modeling software tests."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from asm_ml.data.pipeline import DailyDataPipeline, PipelineStatus
from asm_ml.features import FeatureConfig
from asm_ml.forecasting.datasets import TemporalSplitConfig
from asm_ml.forecasting.evaluation import EvaluationPolicy
from asm_ml.forecasting.modeling import DailyModelingRequest
from asm_ml.forecasting.training import GradientBoostingConfig, TrainingConfig
from unit.pipeline_fixtures import (
    SyntheticProvider, pipeline_request, synthetic_bundle, synthetic_sessions,
)


def small_feature_config():
    return FeatureConfig(
        return_windows=(1,), sma_windows=(2,), ema_windows=(2,), rsi_window=2,
        macd_fast=1, macd_slow=2, macd_signal=1, bollinger_window=2,
        volatility_window=2, volume_change_windows=(1,), close_lags=(1,), return_lags=(1,),
    )


def make_source(count=32, *, case="mixed", dataset_id="synthetic-modeling-source"):
    """Execute actual Phase 2 validation/assembly with supplied synthetic clocks.

    Calendar dates and prices are generated fixture assertions, never exchange
    facts. Each record retains its original session's explicit availability and
    retrieval clocks; the final acquisition cutoff never replaces those clocks.
    """
    if case not in {"mixed", "one_class", "flat"}:
        raise ValueError("Unknown synthetic modeling fixture case")
    sessions = synthetic_sessions(count)
    rows, metadata, policy = synthetic_bundle(sessions=sessions)
    symbols = policy.universe.all_tickers
    positions = {session: index for index, session in enumerate(sessions)}
    symbol_positions = {symbol: index for index, symbol in enumerate(symbols)}
    cycle = (0, 3, 1, 1, 4, 2)
    changed = []
    for raw, facts in zip(rows, metadata):
        index = positions[raw.fields["trading_date"]]
        offset = index if case == "one_class" else 0 if case == "flat" else cycle[index % len(cycle)]
        close = 100 + symbol_positions[facts.symbol] * 7 + offset
        changed.append(replace(raw, fields={
            **raw.fields, "open": close - 1, "high": close + 5,
            "low": close - 5, "close": close,
        }))
    source = DailyDataPipeline(provider=SyntheticProvider(tuple(changed)), policy=policy).execute(
        pipeline_request(sessions=sessions, dataset_id=dataset_id,
                         max_records=max(1000, len(changed))),
        metadata=metadata, exceptions=(),
    )
    assert source.status is PipelineStatus.SUCCEEDED, source.error_codes
    return source


def modeling_request(source, **changes):
    """Fixed small-window/fixed-model software policy with explicit aware clocks."""
    sessions = tuple(sorted({row.trading_date for row in source.panel.records}))
    first = sessions[len(sessions) // 2]
    second = sessions[3 * len(sessions) // 4]

    def clock(day, minutes):
        return datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(hours=8, minutes=minutes)

    split = changes.pop("split_config", None)
    if split is None:
        split = TemporalSplitConfig(
            (clock(first, 10), clock(second, 10)), cutoff_dates=(first, second),
        )
    values = {
        "run_id": "synthetic-modeling-run",
        "training_recorded_at": clock(first, 0),
        "evaluation_as_of": clock(sessions[-1], 60),
        "feature_config": small_feature_config(),
        "split_config": split,
        "training_config": TrainingConfig(forest_estimators=4, tree_max_depth=2),
        "gradient_boosting_config": GradientBoostingConfig(n_estimators=4),
        "evaluation_policy": EvaluationPolicy(),
        "context_cutoffs": (),
        "imbalance_policy": "report_only",
    }
    values.update(changes)
    return DailyModelingRequest(**values)
