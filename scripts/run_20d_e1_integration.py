"""CLI runner for 20D E1 Integration Upgrade (Research Candidate Only)."""
from __future__ import annotations

from pathlib import Path

from asm_ml.research_fundamental.e1_integration import run_20d_e1_integration
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB


def main() -> None:
    out_dir = Path("artifacts/dnse_models_20d_e1_integration_candidate")
    res = run_20d_e1_integration(research_db=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    man = res["manifest"]
    lines = [
        "# 20D E1 Integration Upgrade — Research Candidate Report",
        "",
        f"- **Decision:** **`{res['decision']}`** (GO tracks: `{res['go_tracks']}`)",
        f"- **Production 20D E1 Exact Baseline:** `{res['production_20d_e1_exact_acc']*100:.2f}%`",
        f"- **Production SHA-256:** `{man['production_sha256_count']}` files checked, mismatches = `{man['production_sha256_mismatches']}`",
        f"- **PIT Violations:** `{man['pit_violations']}` | **Purge Gap:** `{man['purge_gap_sessions']}` sessions",
        "",
        "## 1. Purged Walk-Forward Ablation (Per-Ticker E1 Pipeline, Coverage 100%)",
        "",
        "| Track | Accuracy | Balanced Acc | F1 | Brier | LogLoss | No-MBB/TCB/GAS Acc | Fold Accs |",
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
        "## 2. Same-Scope Test Window Comparison vs Production 20D E1 (`61.69%`)",
        "",
        "| Track | Mean Accuracy | No-MBB/TCB/GAS Mean Acc |",
        "|---|---:|---:|",
    ])
    for tname, ps in res["production_scope_comparison"].items():
        lines.append(f"| {tname} | {ps['mean_accuracy']*100:.2f}% | {ps['no_mbb_tcb_gas_mean_acc']*100:.2f}% |")

    (out_dir / "integration_ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. E1 Integration decision:", res["decision"], "| SHA mismatches:", man["production_sha256_mismatches"])


if __name__ == "__main__":
    main()
