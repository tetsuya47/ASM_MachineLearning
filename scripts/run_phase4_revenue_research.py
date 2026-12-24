"""CLI runner for Research Phase 4 — Monthly & Annual Revenue Features."""
from __future__ import annotations

from pathlib import Path

from asm_ml.research_fundamental.phase4_revenue import run_phase4_revenue_ablation
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB


def main() -> None:
    out_dir = Path("artifacts/research_fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_phase4_revenue_ablation(db_path=DEFAULT_RESEARCH_DB, output_dir=out_dir, collect=True)

    ann = res["data_audit"]["annual_revenue"]
    lines = [
        "# Research Phase 4 — Monthly & Annual Revenue Features Report",
        "",
        "## 1. Data Availability & PIT Audit",
        f"- **Monthly Revenue:** **UNAVAILABLE** (`missing_rate = 100%` across all 10 tickers: `BID, CTG, GAS, HPG, MBB, TCB, VCB, VHM, VIC, VPB`). {res['data_audit']['monthly_revenue']['reason']}",
        f"- **Annual Revenue:** `{ann['backtest_eligible']}/{ann['total_rows']}` eligible filings (`pit_violations = {ann['pit_violations']}`, currency `VND`).",
        "- **Tracks B & D (Monthly Revenue):** Omitted from numeric gain claims because 0/10 tickers have official monthly revenue (synthetic division prohibited).",
        "",
        "## 2. Purged Walk-Forward Ablation (10 Tickers, 4 Folds, Coverage 100%)",
        "",
        "| Horizon | Track | Accuracy | Delta (pp) | Balanced Acc | F1 | Folds |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for hz in ("1d", "5d", "20d"):
        for tname, m in res["horizons"][hz]["tracks"].items():
            fstr = ", ".join(f"{x*100:.1f}%" for x in m["fold_accuracies"])
            lines.append(
                f"| {hz} | {tname} | {m['accuracy']*100:.2f}% | {m['delta_pp_vs_baseline']:+.2f} pp | "
                f"{m['balanced_accuracy']*100:.2f}% | {m['f1']:.4f} | {fstr} |"
            )

    (out_dir / "phase4_revenue_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Phase 4 revenue reports written to", out_dir)


if __name__ == "__main__":
    main()
