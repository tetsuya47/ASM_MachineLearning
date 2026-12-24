"""CLI runner for Phase 8 — E1 Model Optimization Research (20D)."""
from __future__ import annotations

from pathlib import Path

from asm_ml.research_fundamental.phase8_opt import run_phase8_optimization
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB


def main() -> None:
    out_dir = Path("artifacts/dnse_models_20d_phase8_candidate")
    res = run_phase8_optimization(research_db=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    man = res["manifest"]
    inv = res["investigation"]
    lines = [
        "# Phase 8 — 20D E1 Model Optimization Research Report",
        "",
        f"- **Decision:** **`{res['decision']}`** (GO tracks: `{res['go_tracks']}`)",
        f"- **Production 20D E1 Exact:** `Acc = {inv['production_20d_e1_exact_acc']*100:.2f}%`, `Bal.Acc = {inv['production_20d_e1_exact_bal_acc']*100:.2f}%`",
        f"- **Production SHA-256:** `{man['production_sha256_count']}` files checked, mismatches = `{man['production_sha256_mismatches']}`",
        f"- **PIT Violations:** `{man['pit_violations']}` | **Purge Gap:** `{man['purge_gap_sessions']}` sessions",
        "",
        "## 1. Purged Walk-Forward Results (A–G, Coverage 100%)",
        "",
        "| Track | Accuracy | Balanced Acc | F1 | Brier | LogLoss | No-MBB/TCB/GAS | Fold Accs |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tname, m in res["walk_forward_ablation"].items():
        fstr = ", ".join(f"{x*100:.1f}%" for x in m["fold_accuracies"])
        lines.append(
            f"| {tname} | {m['accuracy']*100:.2f}% | {m['balanced_accuracy']*100:.2f}% | "
            f"{m['f1']:.4f} | {m['brier']:.4f} | {m['logloss']:.4f} | "
            f"{m['no_mbb_tcb_gas_acc']*100:.2f}% | {fstr} |"
        )

    lines.extend([
        "",
        "## 2. Same-Scope Tail Test Comparison vs Production 20D E1 (`61.69%`)",
        "",
        "| Track | Mean Accuracy | No-MBB/TCB/GAS |",
        "|---|---:|---:|",
    ])
    for tname, ps in res["production_tail_comparison"].items():
        lines.append(f"| {tname} | {ps['mean_accuracy']*100:.2f}% | {ps['no_mbb_tcb_gas_acc']*100:.2f}% |")

    (out_dir / "phase8_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Phase 8 decision:", res["decision"], "| SHA mismatches:", man["production_sha256_mismatches"])


if __name__ == "__main__":
    main()
