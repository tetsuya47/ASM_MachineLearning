"""CLI runner for Research Phase 6 — Robustness & Generalization Audit (20D)."""
from __future__ import annotations

from pathlib import Path

from asm_ml.research_fundamental.phase6_robustness import run_phase6_robustness_audit
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB


def main() -> None:
    out_dir = Path("artifacts/research_fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_phase6_robustness_audit(db_path=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    ma = res["methodology_audit"]
    rb = res["robustness"]
    pc = res["production_scope_comparison"]
    lines = [
        "# Research Phase 6 — 20D Robustness & Generalization Audit",
        "",
        f"- **Verdict:** **`{res['verdict']}`**",
        f"- **Methodology Audit:** `pit_violations={ma['pit_violations']}`, `min_purge_gap={ma['min_purge_gap_sessions']}` sessions (`>=20`: `{ma['purge_gap_valid']}`), `identical_eval_samples={ma['identical_eval_samples']}`, `preprocessing_train_only={ma['preprocessing_train_only']}`",
        "",
        "## 1. 20D Track Comparison (Purged Walk-Forward, Coverage 100%)",
        "",
        "| Track | Samples | Accuracy | Balanced Acc | Precision | Recall | F1 | Confusion (TN/FP/FN/TP) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tname, m in res["tracks"].items():
        cm = m["confusion_matrix"]
        lines.append(
            f"| {tname} | {m['samples']} | {m['accuracy']*100:.2f}% | {m['balanced_accuracy']*100:.2f}% | "
            f"{m['precision']*100:.2f}% | {m['recall']*100:.2f}% | {m['f1']:.4f} | "
            f"{cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']} |"
        )

    no3 = rb["retrained_without_MBB_TCB_GAS"]
    lines.extend([
        "",
        "## 2. Robustness & Dependency Checks",
        f"- **Retrained without `MBB, TCB, GAS` (7 remaining tickers):** `market_only = {no3['market_only_acc']*100:.2f}%` vs `phase5 = {no3['phase5_acc']*100:.2f}%` (**{no3['delta_pp']:+.2f} pp**).",
        f"- **Folds beating `market_only`:** `{rb['folds_beating_market']}/4`.",
        "",
        "### Feature-Group Drop Ablation",
        "| Variant | Accuracy | Balanced Acc | F1 |",
        "|---|---:|---:|---:|",
    ])
    for k, v in rb["feature_drop_ablation"].items():
        lines.append(f"| {k} | {v['accuracy']*100:.2f}% | {v['balanced_accuracy']*100:.2f}% | {v['f1']:.4f} |")

    lines.extend([
        "",
        "## 3. Same-Scope Comparison vs Production 20D E1",
        f"- **Production 20D E1 (Exact):** `{pc['production_mean_accuracy']*100:.2f}%`",
        f"- **Candidate Market-Only (Same test window):** `{pc['cand_market_only_mean_accuracy']*100:.2f}%`",
        f"- **Candidate Phase 5 (`annual_revenue_trend`):** `{pc['cand_augmented_mean_accuracy']*100:.2f}%`",
    ])
    (out_dir / "phase6_robustness_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Phase 6 verdict:", res["verdict"])


if __name__ == "__main__":
    main()
