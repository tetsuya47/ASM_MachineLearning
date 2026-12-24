"""CLI to train and evaluate the documented ASM ML models on real 5-year DNSE data.

Reads ONLY from ``data/dnse/`` (stocks + 6 market context indices) and saves safe
JSON model artifacts + evaluation reports into ``artifacts/dnse_models/``.
Never reads or writes ``data/processed/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.forecasting.dnse_real_training import train_and_save_dnse_models  # noqa: E402
from asm_ml.forecasting.training import TrainingConfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train documented ASM models on real 5-year DNSE OHLCV data."
    )
    parser.add_argument(
        "--data-dir",
        default=str(_REPO_ROOT / "data" / "dnse"),
        help="Path to DNSE SQLite data directory (default: data/dnse).",
    )
    parser.add_argument(
        "--config-dir",
        default=str(_REPO_ROOT / "configs"),
        help="Path to repository configs directory (default: configs).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(_REPO_ROOT / "artifacts" / "dnse_models"),
        help="Output directory for JSON model artifacts & evaluation reports.",
    )
    parser.add_argument(
        "--horizon-sessions",
        type=int,
        choices=(1, 5, 20),
        default=1,
        help="Prediction horizon in trading sessions: 1 (1d ASM core), 5 (1 week), or 20 (1 month).",
    )
    parser.add_argument(
        "--knn-neighbors",
        type=int,
        default=21,
        help="Number of neighbors for KNN (TrainingConfig valid range: 1..1000; default: 21, selected on Validation).",
    )
    args = parser.parse_args()

    artifacts_dir = args.artifacts_dir
    if artifacts_dir == str(_REPO_ROOT / "artifacts" / "dnse_models") and args.horizon_sessions != 1:
        artifacts_dir = str(_REPO_ROOT / "artifacts" / f"dnse_models_{args.horizon_sessions}d")

    summary = train_and_save_dnse_models(
        data_dir=args.data_dir,
        config_dir=args.config_dir,
        artifacts_dir=artifacts_dir,
        training_config=TrainingConfig(knn_neighbors=args.knn_neighbors),
        horizon_sessions=args.horizon_sessions,
    )
    print(
        json.dumps(
            {
                "trained_at": summary.trained_at,
                "artifacts_dir": summary.artifacts_dir,
                "tickers_trained": list(summary.tickers_trained),
                "model_count": summary.model_count,
                "total_artifacts": summary.total_artifacts,
                "per_ticker_best": summary.per_ticker_best,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
