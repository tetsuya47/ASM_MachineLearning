"""CLI runner for StockInsight AI V1 & E1 Candidate out-of-sample backtest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.forecasting.v1_backtest import run_backtest_suite  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run non-overlapping out-of-sample backtest for AI V1 and E1.")
    parser.add_argument("--data-dir", default=str(_REPO_ROOT / "data" / "dnse"))
    parser.add_argument("--config-dir", default=str(_REPO_ROOT / "configs"))
    parser.add_argument("--out-dir", default=str(_REPO_ROOT / "artifacts" / "v1_backtest"))
    parser.add_argument("--cost-bps", type=float, default=40.0, help="Round-trip fee + tax + slippage in bps.")
    args = parser.parse_args()

    artifacts_map = {
        "v1_production": {
            "1d": _REPO_ROOT / "artifacts" / "dnse_models",
            "5d": _REPO_ROOT / "artifacts" / "dnse_models_5d",
            "20d": _REPO_ROOT / "artifacts" / "dnse_models_20d",
        },
        "e1_candidate": {
            "1d": _REPO_ROOT / "artifacts" / "dnse_models_e1_candidate",
            "5d": _REPO_ROOT / "artifacts" / "dnse_models_e1_candidate_5d",
            "20d": _REPO_ROOT / "artifacts" / "dnse_models_e1_candidate_20d",
        },
    }

    report = run_backtest_suite(
        data_dir=args.data_dir,
        config_dir=args.config_dir,
        artifacts_by_label_and_horizon=artifacts_map,
        roundtrip_cost_bps=args.cost_bps,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backtest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# StockInsight AI V1 & E1 Backtest Report",
        "",
        f"- **Generated at (ICT):** `{report['generated_at_ict']}`",
        f"- **Execution policy:** {report['execution_policy']}",
        f"- **Round-trip cost:** `{report['roundtrip_cost_bps']}` bps",
        "",
        "| Track | Horizon | Strategy | Mean Return | Mean MaxDD | Mean Sharpe | Mean WinRate | Total Trades |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for track_name, hz_dict in report["tracks"].items():
        for hz, h_data in hz_dict.items():
            for skey in ("buy_and_hold", "ai_strategy", "ai_selective"):
                s = h_data["portfolio_summary"][skey]
                wr = f"{s['mean_win_rate']:.4f}" if s["mean_win_rate"] is not None else "N/A"
                md.append(
                    f"| {track_name} | {hz} | {skey} | {s['mean_total_return']:.4f} | "
                    f"{s['mean_max_drawdown']:.4f} | {s['mean_sharpe']:.4f} | {wr} | {s['total_trades']} |"
                )
    (out_dir / "backtest_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({t: {h: v["portfolio_summary"] for h, v in hd.items()} for t, hd in report["tracks"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
