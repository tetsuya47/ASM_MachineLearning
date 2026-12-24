"""Data Quality & Point-in-Time Validator for Research Fundamental & Event Data."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS


class DataQualityValidator:
    """Audits completeness, timestamp integrity, and anti-leakage eligibility."""

    def __init__(self, db_path: Path = DEFAULT_RESEARCH_DB) -> None:
        self.db_path = db_path

    def validate(self, tickers: tuple[str, ...] = RESEARCH_TICKERS) -> dict[str, Any]:
        with sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            fund_total = conn.execute("SELECT COUNT(*) FROM normalized_fundamentals").fetchone()[0]
            fund_elig = conn.execute("SELECT COUNT(*) FROM normalized_fundamentals WHERE backtest_eligible = 1").fetchone()[0]
            fund_bad_ts = conn.execute(
                """
                SELECT COUNT(*) FROM normalized_fundamentals
                WHERE backtest_eligible = 1
                  AND (published_at IS NULL OR available_at IS NULL OR substr(published_at, 1, 10) < fiscal_date)
                """
            ).fetchone()[0]

            val_total = conn.execute("SELECT COUNT(*) FROM normalized_daily_valuation").fetchone()[0]
            val_elig = conn.execute("SELECT COUNT(*) FROM normalized_daily_valuation WHERE backtest_eligible = 1").fetchone()[0]

            ev_total = conn.execute("SELECT COUNT(*) FROM normalized_events").fetchone()[0]
            ev_elig = conn.execute("SELECT COUNT(*) FROM normalized_events WHERE backtest_eligible = 1").fetchone()[0]
            ev_cats = {
                r["event_category"]: r["cnt"]
                for r in conn.execute(
                    "SELECT event_category, COUNT(*) AS cnt FROM normalized_events WHERE backtest_eligible = 1 GROUP BY event_category"
                ).fetchall()
            }

            per_ticker: dict[str, dict[str, Any]] = {}
            for tk in tickers:
                f_cnt = conn.execute(
                    "SELECT COUNT(*) FROM normalized_fundamentals WHERE ticker = ? AND backtest_eligible = 1", (tk,)
                ).fetchone()[0]
                v_cnt = conn.execute(
                    "SELECT COUNT(*) FROM normalized_daily_valuation WHERE ticker = ? AND backtest_eligible = 1", (tk,)
                ).fetchone()[0]
                e_cnt = conn.execute(
                    "SELECT COUNT(*) FROM normalized_events WHERE ticker = ? AND backtest_eligible = 1", (tk,)
                ).fetchone()[0]
                per_ticker[tk] = {"fundamentals_eligible": f_cnt, "valuation_days": v_cnt, "events_eligible": e_cnt}

        all_tickers_covered = all(
            per_ticker[tk]["fundamentals_eligible"] >= 8 and per_ticker[tk]["events_eligible"] >= 10
            for tk in tickers
        )
        pit_clean = fund_bad_ts == 0 and fund_elig > 0 and ev_elig > 0
        return {
            "status": "READY" if (all_tickers_covered and pit_clean) else "PARTIAL_OR_NOT_READY",
            "pit_clean": pit_clean,
            "all_tickers_covered": all_tickers_covered,
            "fundamentals": {"total": fund_total, "backtest_eligible": fund_elig, "timestamp_violations": fund_bad_ts},
            "daily_valuation": {"total": val_total, "backtest_eligible": val_elig},
            "events": {"total": ev_total, "backtest_eligible": ev_elig, "by_category": ev_cats},
            "per_ticker": per_ticker,
        }
