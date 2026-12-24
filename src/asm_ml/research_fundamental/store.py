"""Isolated Research Store & Point-in-Time Fundamental/Event schemas.

Strictly separated from Production SQLite (data/dnse/market_data.sqlite) and
Production AI V1 artifacts (artifacts/dnse_models*).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

RESEARCH_TICKERS: tuple[str, ...] = (
    "BID",
    "CTG",
    "GAS",
    "HPG",
    "MBB",
    "TCB",
    "VCB",
    "VHM",
    "VIC",
    "VPB",
)

DEFAULT_RESEARCH_DB = Path("data/dnse/research_fundamental_events.sqlite")

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS raw_financial_filing_dates (
    ticker TEXT NOT NULL,
    fiscal_date TEXT NOT NULL,
    report_type TEXT NOT NULL,
    published_at TEXT NOT NULL,
    source_name TEXT NOT NULL,
    provenance_url TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (ticker, fiscal_date, report_type)
);

CREATE TABLE IF NOT EXISTS raw_fundamental_ratios (
    ticker TEXT NOT NULL,
    report_date TEXT NOT NULL,
    item_code TEXT NOT NULL,
    ratio_code TEXT,
    item_name TEXT,
    value REAL,
    source_name TEXT NOT NULL,
    provenance_url TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (ticker, report_date, item_code)
);

CREATE TABLE IF NOT EXISTS normalized_fundamentals (
    ticker TEXT NOT NULL,
    fiscal_date TEXT NOT NULL,
    net_revenue REAL,
    revenue_growth_yoy REAL,
    revenue_growth_qoq REAL,
    net_profit REAL,
    profit_growth_yoy REAL,
    profit_growth_qoq REAL,
    eps_ttm REAL,
    net_margin REAL,
    gross_margin REAL,
    roe REAL,
    roa REAL,
    debt_to_equity REAL,
    financial_leverage REAL,
    total_assets_growth_ytd REAL,
    published_at TEXT,
    available_at TEXT,
    backtest_eligible INTEGER NOT NULL DEFAULT 0,
    eligibility_reason TEXT NOT NULL,
    source_name TEXT NOT NULL,
    provenance TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (ticker, fiscal_date)
);

CREATE TABLE IF NOT EXISTS normalized_daily_valuation (
    ticker TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    pe REAL,
    pb REAL,
    published_at TEXT,
    available_at TEXT,
    backtest_eligible INTEGER NOT NULL DEFAULT 0,
    eligibility_reason TEXT NOT NULL,
    source_name TEXT NOT NULL,
    provenance TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    PRIMARY KEY (ticker, trading_date)
);

CREATE TABLE IF NOT EXISTS normalized_events (
    event_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    event_category TEXT NOT NULL,
    event_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT,
    source_name TEXT NOT NULL,
    source_url TEXT,
    event_occurred_at TEXT,
    published_at TEXT,
    available_at TEXT,
    backtest_eligible INTEGER NOT NULL DEFAULT 0,
    eligibility_reason TEXT NOT NULL,
    provenance TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_norm_fund_ticker_avail
    ON normalized_fundamentals (ticker, available_at);

CREATE INDEX IF NOT EXISTS idx_norm_val_ticker_date
    ON normalized_daily_valuation (ticker, trading_date);

CREATE INDEX IF NOT EXISTS idx_norm_events_ticker_avail
    ON normalized_events (ticker, available_at);

CREATE TABLE IF NOT EXISTS collector_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    records_collected INTEGER NOT NULL DEFAULT 0,
    notes TEXT
);
"""


def init_research_store(db_path: Path = DEFAULT_RESEARCH_DB) -> Path:
    """Initialize isolated research SQLite database without touching Production."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
    return db_path


def count_annual_pit_violations(db_path: Path = DEFAULT_RESEARCH_DB) -> int:
    """Count backtest-eligible annual revenue rows with missing or future-leaking timestamps."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        return int(
            conn.execute(
                """
                SELECT COUNT(*) FROM normalized_annual_revenue
                WHERE backtest_eligible = 1
                  AND (published_at IS NULL OR available_at IS NULL OR substr(published_at, 1, 10) < fiscal_date)
                """
            ).fetchone()[0]
        )
