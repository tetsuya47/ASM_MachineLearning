"""CLI runner for StockInsight Fundamental & Event Research Upgrade.

Strictly isolated in Research Store (data/dnse/research_fundamental_events.sqlite)
and Candidate report directory (artifacts/research_fundamental/).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from asm_ml.research_fundamental.collectors import EventDataCollector, FundamentalDataCollector
from asm_ml.research_fundamental.experiments import run_ablation_suite
from asm_ml.research_fundamental.normalizer import DataNormalizer
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB
from asm_ml.research_fundamental.validator import DataQualityValidator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args()

    if not args.skip_collect:
        print("[1/4] Collecting real Fundamental data (VNDirect Finfo v4)...")
        fund_stats = FundamentalDataCollector(DEFAULT_RESEARCH_DB).collect()
        print(" ->", fund_stats)

        print("[2/4] Collecting real Event & Macro News data (VNDirect Finfo v4)...")
        ev_stats = EventDataCollector(DEFAULT_RESEARCH_DB).collect()
        print(" ->", ev_stats)
    else:
        print("[1-2/4] Skipping collection (using existing Research Store)...")

    print("[3/4] Normalizing & validating Point-in-Time integrity...")
    norm_stats = DataNormalizer(DEFAULT_RESEARCH_DB).normalize_fundamentals()
    print(" ->", norm_stats)

    val_report = DataQualityValidator(DEFAULT_RESEARCH_DB).validate()
    out_dir = Path("artifacts/research_fundamental")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_quality_report.json").write_text(
        json.dumps(val_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(" -> Validation status:", val_report["status"], "| pit_clean:", val_report["pit_clean"])

    if not val_report["pit_clean"]:
        print("ABORTING experiments: PIT validation failed.")
        return

    print("[4/4] Running Walk-Forward ablation (1D, 5D, 20D) across 4 tracks...")
    ablation = run_ablation_suite(research_db=DEFAULT_RESEARCH_DB, output_dir=out_dir)

    lines = [
        "# StockInsight — Fundamental & Event Data Research Report",
        "",
        f"- **Data Quality Status:** `{val_report['status']}` (`pit_clean={val_report['pit_clean']}`)",
        f"- **Fundamentals (eligible/total):** {val_report['fundamentals']['backtest_eligible']}/{val_report['fundamentals']['total']} (timestamp violations: {val_report['fundamentals']['timestamp_violations']})",
        f"- **Daily Valuation (PE/PB eligible):** {val_report['daily_valuation']['backtest_eligible']}",
        f"- **Events & News (eligible/total):** {val_report['events']['backtest_eligible']}/{val_report['events']['total']}",
        "",
        "## Walk-Forward Ablation Results (10 Tickers, Purged Splits)",
        "",
        "| Horizon | Track | Samples | Accuracy | Balanced Acc | Precision | Recall | F1 | Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for hz in ("1d", "5d", "20d"):
        hz_data = ablation["horizons"].get(hz, {})
        for track_name, m in (hz_data.get("tracks") or {}).items():
            lines.append(
                f"| {hz} | {track_name} | {m['samples']} | {m['accuracy']*100:.2f}% | "
                f"{m['balanced_accuracy']*100:.2f}% | {m['precision']*100:.2f}% | "
                f"{m['recall']*100:.2f}% | {m['f1']:.4f} | {m['coverage']*100:.0f}% |"
            )
    (out_dir / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE. Reports written to", out_dir)


if __name__ == "__main__":
    main()
