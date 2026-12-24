"""CLI for AI V1 Independent Prospective Evaluation.

Maintains standalone ``artifacts/v1_prospective/v1_prospective_ledger.sqlite``
separating ``v1_production`` and ``v1_d2_candidate`` tracks without touching
Production artifacts, APIs, or existing SQLite schemas.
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

from asm_ml.forecasting.v1_prospective_ledger import (  # noqa: E402
    ProspectiveLedgerV1,
    detect_missed_sessions,
    evaluate_track_prospective,
    issue_track_forecasts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AI V1 independent prospective ledger update and evaluation.")
    parser.add_argument(
        "--ledger-db",
        default=str(_REPO_ROOT / "artifacts" / "v1_prospective" / "v1_prospective_ledger.sqlite"),
        help="Path to independent prospective SQLite ledger.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(_REPO_ROOT / "data" / "dnse"),
        help="Path to DNSE SQLite data directory.",
    )
    parser.add_argument(
        "--config-dir",
        default=str(_REPO_ROOT / "configs"),
        help="Path to configs directory.",
    )
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="Only resolve pending outcomes without issuing new predictions.",
    )
    parser.add_argument(
        "--include-candidate",
        action="store_true",
        help="Also track v1_d2_candidate separately alongside v1_production.",
    )
    args = parser.parse_args()

    ledger = ProspectiveLedgerV1(args.ledger_db)
    stocks_db = Path(args.data_dir) / "market_data.sqlite"
    resolve_res = ledger.resolve_pending_outcomes(stocks_db)

    issue_results = {}
    if not args.resolve_only:
        issue_results["v1_production"] = issue_track_forecasts(
            ledger=ledger,
            track="v1_production",
            artifacts_by_horizon={
                "1d": _REPO_ROOT / "artifacts" / "dnse_models",
                "5d": _REPO_ROOT / "artifacts" / "dnse_models_5d",
                "20d": _REPO_ROOT / "artifacts" / "dnse_models_20d",
            },
            data_dir=args.data_dir,
            config_dir=args.config_dir,
        )
        if args.include_candidate:
            issue_results["v1_d2_candidate"] = issue_track_forecasts(
                ledger=ledger,
                track="v1_d2_candidate",
                artifacts_by_horizon={
                    "1d": _REPO_ROOT / "artifacts" / "dnse_models_candidate",
                    "5d": _REPO_ROOT / "artifacts" / "dnse_models_candidate_5d",
                    "20d": _REPO_ROOT / "artifacts" / "dnse_models_candidate_20d",
                },
                data_dir=args.data_dir,
                config_dir=args.config_dir,
            )

    reports = {
        "v1_production": evaluate_track_prospective(ledger, track="v1_production"),
    }
    missed_warnings = {
        "v1_production": detect_missed_sessions(ledger, track="v1_production", stocks_db=stocks_db),
    }
    if args.include_candidate:
        reports["v1_d2_candidate"] = evaluate_track_prospective(ledger, track="v1_d2_candidate")
        missed_warnings["v1_d2_candidate"] = detect_missed_sessions(ledger, track="v1_d2_candidate", stocks_db=stocks_db)

    print(
        json.dumps(
            {
                "ledger_db": str(Path(args.ledger_db)),
                "resolve": resolve_res,
                "issued": issue_results,
                "missed_sessions_warning": missed_warnings,
                "backup_guidance": (
                    "Sao lưu định kỳ bằng Python sqlite3.Connection.backup() hoặc copy file "
                    "v1_prospective_ledger.sqlite khi không có tiến trình ghi, kèm kiểm tra SHA-256."
                ),
                "reports": reports,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
