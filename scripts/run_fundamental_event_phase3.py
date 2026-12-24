"""CLI runner for Phase 3 Targeted Feature Optimization."""
from __future__ import annotations

from pathlib import Path

from asm_ml.research_fundamental.phase3 import run_phase3_targeted_optimization
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB
from asm_ml.research_fundamental.validator import DataQualityValidator


def main() -> None:
    out_dir = Path("artifacts/research_fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)
    val = DataQualityValidator(DEFAULT_RESEARCH_DB).validate()
    if not val["pit_clean"]:
        raise RuntimeError("Research Store failed PIT validation.")

    res = run_phase3_targeted_optimization(research_db=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    lines = [
        "# StockInsight — Phase 3: Targeted Feature Optimization Report",
        "",
        f"- **Research Store:** `{DEFAULT_RESEARCH_DB}` (`pit_clean={val['pit_clean']}`, `timestamp_violations={val['fundamentals']['timestamp_violations']}`)",
        "- **Production Baseline:** `1D E1 = 55.59%`, `5D Opt60 = 57.10%`, `20D E1 = 61.69%` (Untouched)",
        "",
        "## 1. Purged Walk-Forward Subgroup Ablation (10 Tickers, Coverage 100%)",
        "",
        "| Horizon | Track | Accuracy | Balanced Acc | F1 | Pos Pred | Folds |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for hz in ("1d", "5d", "20d"):
        wf = res["horizons"][hz]["walk_forward"]
        for tname, m in wf.items():
            fstr = ", ".join(f"{x*100:.1f}%" for x in m["fold_accuracies"])
            lines.append(
                f"| {hz} | {tname} | {m['accuracy']*100:.2f}% | {m['balanced_accuracy']*100:.2f}% | "
                f"{m['f1']:.4f} | {m['positive_pred_rate']*100:.1f}% | {fstr} |"
            )

    lines.extend([
        "",
        "## 2. Same-Scope Per-Ticker Comparison vs Production Baseline",
        "",
        "| Horizon | Production (Exact) | Cand Market-Only | Cand + Targeted Fund/Event | Delta vs Prod |",
        "|---|---:|---:|---:|---:|",
    ])
    for hz in ("1d", "5d", "20d"):
        ps = res["horizons"][hz]["production_scope_comparison"]
        p_acc = ps["production_mean_accuracy"] * 100
        m_acc = ps["cand_market_only_mean_accuracy"] * 100
        a_acc = ps["cand_augmented_mean_accuracy"] * 100
        lines.append(f"| {hz} | {p_acc:.2f}% | {m_acc:.2f}% | {a_acc:.2f}% | {a_acc - p_acc:+.2f}% |")

    (out_dir / "phase3_optimization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Phase 3 reports written to", out_dir)


if __name__ == "__main__":
    main()
