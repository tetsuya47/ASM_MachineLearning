"""Unit tests for V1 & E1 non-overlapping out-of-sample backtest engine."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.forecasting.v1_backtest import compute_equity_metrics, simulate_non_overlapping_backtest  # noqa: E402


def test_non_overlapping_stepping_and_transaction_costs() -> None:
    # 11 closes -> step=5 executes at i=0 (->5) and i=5 (->10) only (2 periods, no overlap)
    closes = np.asarray([100, 90, 80, 70, 60, 110, 120, 130, 140, 150, 121], dtype=np.float64)
    probs = np.asarray([0.80, 0.9, 0.9, 0.9, 0.9, 0.80, 0.1, 0.1, 0.1, 0.1, 0.5], dtype=np.float64)

    bt_zero = simulate_non_overlapping_backtest(
        closes, probs, horizon_sessions=5, threshold=0.5, selective_lower=0.4, selective_upper=0.6, roundtrip_cost_bps=0.0
    )
    bt_cost = simulate_non_overlapping_backtest(
        closes, probs, horizon_sessions=5, threshold=0.5, selective_lower=0.4, selective_upper=0.6, roundtrip_cost_bps=40.0
    )

    assert bt_zero["ai_strategy"]["periods"] == 2
    assert bt_zero["ai_strategy"]["trades"] == 2
    assert bt_zero["ai_strategy"]["coverage"] == 1.0
    assert bt_zero["ai_strategy"]["total_return"] == 0.21  # 1.1 * 1.1 - 1
    assert bt_zero["ai_strategy"]["profit_factor"] is None  # no fake 99.99 when zero losses
    assert bt_cost["ai_strategy"]["total_return"] < bt_zero["ai_strategy"]["total_return"]
    assert bt_zero["ai_strategy"]["win_rate"] == 1.0


def test_long_cash_avoids_losing_periods_when_below_threshold() -> None:
    closes = np.asarray([100.0, 90.0, 81.0, 90.0], dtype=np.float64)
    probs = np.asarray([0.30, 0.20, 0.75, 0.50], dtype=np.float64)

    bt = simulate_non_overlapping_backtest(
        closes, probs, horizon_sessions=1, threshold=0.5, selective_lower=0.4, selective_upper=0.6, roundtrip_cost_bps=0.0
    )
    # Trades only on i=2 (81 -> 90 = +11.11%), stays in cash on i=0,1
    assert bt["ai_strategy"]["trades"] == 1
    assert bt["ai_strategy"]["max_drawdown"] == 0.0
    assert bt["buy_and_hold"]["max_drawdown"] < 0.0


def test_empty_or_zero_trade_metrics_safe() -> None:
    m = compute_equity_metrics([], horizon_sessions=1, trades_executed=0, wins=0, gross_profits=0.0, gross_losses=0.0)
    assert m["total_return"] == 0.0
    assert m["win_rate"] is None
    assert m["profit_factor"] is None
