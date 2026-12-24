"""CLI runner for Phase 2 Fundamental & Event Feature Optimization."""
from __future__ import annotations

import json
from pathlib import Path

from asm_ml.research_fundamental.experiments import run_phase2_optimization
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB
from asm_ml.research_fundamental.validator import DataQualityValidator


def main() -> None:
    out_dir = Path("artifacts/research_fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)

    val_report = DataQualityValidator(DEFAULT_RESEARCH_DB).validate()
    print("[1/2] Existing Research Store validation:", val_report["status"], "| pit_clean:", val_report["pit_clean"])
    if not val_report["pit_clean"]:
        raise RuntimeError("Research Store failed PIT validation.")

    print("[2/2] Running Phase 2 Feature Importance & Horizon-Specific Walk-Forward Ablation...")
    res = run_phase2_optimization(research_db=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    lines = [
        "# StockInsight — Phase 2: Fundamental & Event Feature Optimization Report",
        "",
        f"- **Research Store:** `{DEFAULT_RESEARCH_DB}` (`status={val_report['status']}`, `pit_clean={val_report['pit_clean']}`, `timestamp_violations={val_report['fundamentals']['timestamp_violations']}`)",
        "- **Production Status:** Untouched (`1D E1 55.59%`, `5D Opt60 57.10%`, `20D E1 61.69%`)",
        "",
        "## 1. Walk-Forward Ablation (10 Tickers, Purged Splits, Coverage 100%)",
        "",
        "| Horizon | Track | Samples | Accuracy | Balanced Acc | Precision | Recall | F1 | Pos Pred | Pos True |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for hz in ("1d", "5d", "20d"):
        hz_data = res["horizons"].get(hz, {})
        for tname, m in (hz_data.get("tracks") or {}).items():
            lines.append(
                f"| {hz} | {tname} | {m['samples']} | {m['accuracy']*100:.2f}% | "
                f"{m['balanced_accuracy']*100:.2f}% | {m['precision']*100:.2f}% | "
                f"{m['recall']*100:.2f}% | {m['f1']:.4f} | "
                f"{m['positive_pred_rate']*100:.1f}% | {m['positive_true_rate']*100:.1f}% |"
            )

    lines.extend(["", "## 2. Train-Only Feature Group Importance Share", ""])
    for hz in ("1d", "5d", "20d"):
        imp = (res["horizons"].get(hz, {}) or {}).get("train_feature_importance", {})
        gs = imp.get("group_share", {})
        top_fe = ", ".join(f"`{x['feature']}` ({x['importance']:.4f})" for x in (imp.get("top_fundamental_event") or [])[:6])
        lines.append(f"- **{hz.upper()}:** Market `{gs.get('market', 0)*100:.1f}%` · Fundamental `{gs.get('fundamental', 0)*100:.1f}%` · Event `{gs.get('event', 0)*100:.1f}%` | Top Fund/Event: {top_fe}")

    (out_dir / "phase2_optimization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Phase 2 reports written to", out_dir)


if __name__ == "__main__":
    main()
