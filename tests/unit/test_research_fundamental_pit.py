"""Point-in-Time & Anti-Leakage unit tests for Fundamental & Event Research Store."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from asm_ml.research_fundamental.features import PointInTimeFeatureBuilder
from asm_ml.research_fundamental.normalizer import DataNormalizer, normalize_event_record
from asm_ml.research_fundamental.store import init_research_store
from asm_ml.research_fundamental.validator import DataQualityValidator


def test_fundamental_quarter_end_never_leaks_before_published_at(tmp_path: Path) -> None:
    db = init_research_store(tmp_path / "research_test.sqlite")
    with sqlite3.connect(db) as conn:
        # Quarter ends 2026-09-30, but report is published 2026-10-29 17:00 ICT
        conn.execute(
            """
            INSERT INTO raw_financial_filing_dates
            (ticker, fiscal_date, report_type, published_at, source_name, provenance_url, ingested_at)
            VALUES ('HPG', '2026-09-30', 'QUARTER', '2026-10-29T17:00:00+07:00', 'VNDIRECT', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """
        )
        conn.execute(
            """
            INSERT INTO raw_fundamental_ratios
            (ticker, report_date, item_code, ratio_code, item_name, value, source_name, provenance_url, ingested_at)
            VALUES ('HPG', '2026-09-30', '52002', 'ROAE_TR_AVG5Q', 'ROAE', 0.199, 'VNDIRECT', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """
        )
        # Another quarter 2026-06-30 WITHOUT filing date -> must be marked backtest_eligible=0
        conn.execute(
            """
            INSERT INTO raw_fundamental_ratios
            (ticker, report_date, item_code, ratio_code, item_name, value, source_name, provenance_url, ingested_at)
            VALUES ('HPG', '2026-06-30', '52002', 'ROAE_TR_AVG5Q', 'ROAE', 0.175, 'VNDIRECT', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """
        )
        conn.commit()

    DataNormalizer(db).normalize_fundamentals()
    builder = PointInTimeFeatureBuilder(db)
    # 2026-10-15: after quarter-end (09-30) but BEFORE filing date (10-29) -> must be NaN
    # 2026-10-29 15:00 cutoff: BEFORE 17:00 filing -> must still be NaN
    # 2026-10-30 15:00 cutoff: AFTER 10-29 17:00 filing -> must see 0.199
    df = builder.build_for_dates("HPG", ["2026-10-15", "2026-10-29", "2026-10-30"])
    assert np.isnan(df.loc[0, "fund_roe"])
    assert np.isnan(df.loc[1, "fund_roe"])
    assert np.isclose(df.loc[2, "fund_roe"], 0.199)


def test_event_without_published_at_is_excluded_from_backtest(tmp_path: Path) -> None:
    db = init_research_store(tmp_path / "research_ev.sqlite")
    row_no_pub = normalize_event_record(
        {"kind": "event", "ticker": "HPG", "url": "https://example.com", "payload": {"id": "e1", "typeDesc": "Test", "effectiveDate": "2026-10-01"}},
        "2026-12-15T10:00:00+07:00",
    )
    row_with_pub = normalize_event_record(
        {"kind": "news", "ticker": "HPG", "url": "https://example.com", "payload": {"newsId": "n1", "newsTitle": "Cổ tức", "newsDate": "2026-10-10", "newsTime": "09:00:00"}},
        "2026-12-15T10:00:00+07:00",
    )
    assert row_no_pub[11] == 0  # backtest_eligible == 0
    assert row_no_pub[12] == "UNVERIFIED_PUBLICATION_TIME"
    assert row_with_pub[11] == 1

    with sqlite3.connect(db) as conn:
        conn.executemany(
            """
            INSERT INTO normalized_events
            (event_id, ticker, event_category, event_type, title, content, source_name, source_url,
             event_occurred_at, published_at, available_at, backtest_eligible, eligibility_reason, provenance, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [row_no_pub, row_with_pub],
        )
        conn.commit()

    df = PointInTimeFeatureBuilder(db).build_for_dates("HPG", ["2026-10-09", "2026-10-10"])
    assert df.loc[0, "ev_count_30d"] == 0.0
    assert df.loc[1, "ev_count_30d"] == 1.0
    assert df.loc[1, "ev_dividend_30d"] == 1.0


def test_validator_catches_timestamp_leakage(tmp_path: Path) -> None:
    db = init_research_store(tmp_path / "research_val.sqlite")
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            INSERT INTO normalized_fundamentals
            (ticker, fiscal_date, published_at, available_at, backtest_eligible, eligibility_reason, source_name, provenance, ingested_at)
            VALUES ('HPG', '2026-09-30', '2026-09-15T17:00:00+07:00', '2026-09-15T17:00:00+07:00', 1, 'TEST', 'TEST', 'TEST', '2026-12-15T10:00:00+07:00')
            """
        )
        conn.commit()
    res = DataQualityValidator(db).validate(("HPG",))
    assert res["fundamentals"]["timestamp_violations"] == 1
    assert res["pit_clean"] is False


def test_phase2_deltas_and_event_polarity_strictly_causal(tmp_path: Path) -> None:
    from asm_ml.research_fundamental.features import classify_event_polarity

    assert classify_event_polarity("HPG lãi kỷ lục và tăng trưởng mạnh", None) == 1
    assert classify_event_polarity("Cảnh báo vi phạm công bố thông tin", None) == -1
    assert classify_event_polarity("Thông báo ngày đăng ký cuối cùng", None) == 0

    db = init_research_store(tmp_path / "research_p2.sqlite")
    with sqlite3.connect(db) as conn:
        conn.executemany(
            """
            INSERT INTO raw_financial_filing_dates
            (ticker, fiscal_date, report_type, published_at, source_name, provenance_url, ingested_at)
            VALUES (?, ?, 'QUARTER', ?, 'VNDIRECT', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """,
            [
                ("HPG", "2026-06-30", "2026-07-29T17:00:00+07:00"),
                ("HPG", "2026-09-30", "2026-10-29T17:00:00+07:00"),
            ],
        )
        conn.executemany(
            """
            INSERT INTO raw_fundamental_ratios
            (ticker, report_date, item_code, ratio_code, item_name, value, source_name, provenance_url, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, 'VNDIRECT', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """,
            [
                ("HPG", "2026-06-30", "52002", "ROAE_TR_AVG5Q", "ROAE", 0.15, ),
                ("HPG", "2026-06-30", "53007", "EPS_TR", "EPS", 2000.0, ),
                ("HPG", "2026-09-30", "52002", "ROAE_TR_AVG5Q", "ROAE", 0.20, ),
                ("HPG", "2026-09-30", "53007", "EPS_TR", "EPS", 2500.0, ),
            ],
        )
        conn.commit()
    DataNormalizer(db).normalize_fundamentals()
    df = PointInTimeFeatureBuilder(db).build_for_dates("HPG", ["2026-10-28", "2026-10-30"])
    # Before Q3 filing: only Q2 is visible, so delta is NaN
    assert np.isnan(df.loc[0, "fund_roe_delta"])
    # After Q3 filing: ROE delta = 0.20 - 0.15 = 0.05, EPS growth = +25%
    assert np.isclose(df.loc[1, "fund_roe_delta"], 0.05)
    assert np.isclose(df.loc[1, "fund_eps_growth_qoq"], 0.25)


def test_annual_revenue_pit_no_leakage(tmp_path: Path) -> None:
    from asm_ml.research_fundamental.phase4_revenue import _ANNUAL_TABLE_SQL, build_annual_revenue_features

    db = init_research_store(tmp_path / "research_ann.sqlite")
    with sqlite3.connect(db) as conn:
        conn.executescript(_ANNUAL_TABLE_SQL)
        conn.executemany(
            """
            INSERT INTO normalized_annual_revenue
            (ticker, fiscal_date, annual_revenue, annual_revenue_yoy, currency, published_at, available_at,
             backtest_eligible, eligibility_reason, source_name, provenance_url, ingested_at)
            VALUES ('HPG', ?, ?, ?, 'VND', ?, ?, 1, 'TEST', 'TEST', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """,
            [
                ("2023-12-31", 100.0, 0.05, "2024-01-30T17:00:00+07:00", "2024-01-30T17:00:00+07:00"),
                ("2024-12-31", 120.0, 0.20, "2025-01-26T17:00:00+07:00", "2025-01-26T17:00:00+07:00"),
                ("2025-12-31", 156.0, 0.30, "2026-01-30T17:00:00+07:00", "2026-01-30T17:00:00+07:00"),
            ],
        )
        conn.commit()
    # 2026-01-15: after 2025-12-31 year-end, BEFORE 2026-01-30 filing -> must still see 2024 revenue (120.0)
    # 2026-01-31: AFTER 2026-01-30 filing -> sees 156.0, growth=+30%, acceleration=+10% (0.30 - 0.20)
    df = build_annual_revenue_features(db, "HPG", ["2026-01-15", "2026-01-31"])
    assert np.isclose(df.loc[0, "annual_revenue"], 120.0)
    assert np.isnan(df.loc[0, "revenue_acceleration"])
    assert np.isclose(df.loc[1, "annual_revenue"], 156.0)
    assert np.isclose(df.loc[1, "annual_revenue_growth"], 0.30)
    assert np.isclose(df.loc[1, "revenue_acceleration"], 0.10)


def test_phase5_revenue_trend_pit_no_leakage(tmp_path: Path) -> None:
    import pandas as pd
    from asm_ml.research_fundamental.phase4_revenue import _ANNUAL_TABLE_SQL
    from asm_ml.research_fundamental.phase5_revenue_trend import build_revenue_trend_features

    db = init_research_store(tmp_path / "research_p5.sqlite")
    with sqlite3.connect(db) as conn:
        conn.executescript(_ANNUAL_TABLE_SQL)
        conn.executemany(
            """
            INSERT INTO normalized_annual_revenue
            (ticker, fiscal_date, annual_revenue, annual_revenue_yoy, currency, published_at, available_at,
             backtest_eligible, eligibility_reason, source_name, provenance_url, ingested_at)
            VALUES ('HPG', ?, ?, ?, 'VND', ?, ?, 1, 'TEST', 'TEST', 'https://example.com', '2026-12-15T10:00:00+07:00')
            """,
            [
                ("2023-12-31", 100.0, 0.05, "2024-01-30T17:00:00+07:00", "2024-01-30T17:00:00+07:00"),
                ("2024-12-31", 120.0, 0.20, "2025-01-26T17:00:00+07:00", "2025-01-26T17:00:00+07:00"),
                ("2025-12-31", 156.0, 0.30, "2026-01-30T17:00:00+07:00", "2026-01-30T17:00:00+07:00"),
            ],
        )
        conn.commit()
    pb_rel = pd.Series([0.10, -0.20])
    pe = pd.Series([10.0, 12.0])
    df = build_revenue_trend_features(db, "HPG", ["2026-01-15", "2026-01-31"], pb_rel, pe)
    # Before 2025 filing: expanding median of [100, 120] = 110 -> vs_base = 120/110 - 1
    assert np.isclose(df.loc[0, "rev_vs_hist_baseline"], 120.0 / 110.0 - 1.0)
    assert np.isnan(df.loc[0, "rev_cagr_2y"])
    # After 2025 filing: expanding median of [100, 120, 156] = 120 -> vs_base = 156/120 - 1 = 0.30
    assert np.isclose(df.loc[1, "rev_vs_hist_baseline"], 0.30)
    assert np.isclose(df.loc[1, "rev_cagr_2y"], (156.0 / 100.0) ** 0.5 - 1.0)
