"""CLI runner for Research Phase 5 — Revenue Trend & Financial Acceleration."""
from __future__ import annotations

from pathlib import Path

from asm_ml.research_fundamental.phase5_revenue_trend import run_phase5_revenue_trend
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB


def main() -> None:
    out_dir = Path("artifacts/research_fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_phase5_revenue_trend(db_path=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    lines = [
        "# Research Phase 5 — Revenue Trend & Financial Acceleration Report",
        "",
        f"- **PIT Violations:** `{res['pit_violations']}`",
        f"- **Production Baseline:** `1D = 55.59%`, `5D = 57.10%`, `20D = 61.69%` (Untouched)",
        f"- **Decision:** **`{res['decision']}`** (GO horizons: `{res['go_horizons']}`)",
        "",
        "## Purged Walk-Forward Results (10 Tickers, 4 Folds, Coverage 100%)",
        "",
        "| Horizon | Track | Accuracy | Delta vs Mkt | Balanced Acc | F1 | Folds > Mkt | Tickers > Mkt | Fold Accs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for hz in ("1d", "5d", "20d"):
        for tname, m in res["horizons"][hz]["tracks"].items():
            fstr = ", ".join(f"{x*100:.1f}%" for x in m["fold_accuracies"])
            lines.append(
                f"| {hz} | {tname} | {m['accuracy']*100:.2f}% | {m['delta_pp_vs_market']:+.2f} pp | "
                f"{m['balanced_accuracy']*100:.2f}% | {m['f1']:.4f} | {m['folds_beating_market']}/4 | "
                f"{m['tickers_beating_market']}/10 | {fstr} |"
            )

    (out_dir / "phase5_revenue_trend_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Phase 5 decision:", res["decision"])


if __name__ == "__main__":
    main()
