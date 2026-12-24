"""Point-in-Time Feature Builder & Research Dataset Builder (Phase 1 + Phase 2 Optimized).

Strictly enforces anti-leakage:
- Only records with backtest_eligible == 1 and available_at <= decision_cutoff
  (f"{trading_date}T15:00:00+07:00") are visible at prediction time t.
- Period-over-period deltas (EPS growth, ROE/ROA/Margin delta) are computed
  strictly between consecutive published filings visible at or before cutoff.
- Event polarity (positive / negative / neutral) uses explicit evidence keywords;
  ambiguous headlines remain neutral (never inferred without evidence).
"""
from __future__ import annotations

import math
import sqlite3
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS

_ICT = timezone(timedelta(hours=7))

_POS_KEYWORDS: tuple[str, ...] = (
    "tăng trưởng",
    "vượt kế hoạch",
    "lãi kỷ lục",
    "bứt phá",
    "khởi sắc",
    "trúng thầu",
    "ký hợp đồng",
    "mở rộng",
    "cổ tức tiền mặt",
    "chia cổ tức",
    "nâng hạng",
    "lãi ròng tăng",
    "lợi nhuận tăng",
    "doanh thu tăng",
    "mua ròng",
    "tích cực",
    "xuất sắc",
    "top ",
)

_NEG_KEYWORDS: tuple[str, ...] = (
    "thua lỗ",
    "báo lỗ",
    "sụt giảm",
    "giảm mạnh",
    "lao dốc",
    "vi phạm",
    "xử phạt",
    "cảnh báo",
    "kiểm soát",
    "thoái vốn",
    "nợ xấu",
    "bán ròng",
    "hủy niêm yết",
    "tạm ngừng",
    "chậm nộp",
    "rủi ro",
    "tiêu cực",
)

FUNDAMENTAL_FEATURE_NAMES: tuple[str, ...] = (
    "fund_revenue_growth_yoy",
    "fund_revenue_growth_qoq",
    "fund_profit_growth_yoy",
    "fund_profit_growth_qoq",
    "fund_eps_ttm",
    "fund_eps_growth_qoq",
    "fund_net_margin",
    "fund_gross_margin",
    "fund_roe",
    "fund_roa",
    "fund_roe_delta",
    "fund_roa_delta",
    "fund_net_margin_delta",
    "fund_rev_growth_accel",
    "fund_prof_growth_accel",
    "fund_debt_to_equity",
    "fund_financial_leverage",
    "fund_assets_growth_ytd",
    "fund_pe",
    "fund_pb",
    "fund_pe_rel_20d",
    "fund_pb_rel_20d",
    "fund_days_since_filing",
)

SELECTIVE_FUNDAMENTAL_5D: tuple[str, ...] = (
    "fund_revenue_growth_yoy",
    "fund_profit_growth_yoy",
    "fund_eps_growth_qoq",
    "fund_roe_delta",
    "fund_pe",
    "fund_pb",
    "fund_pe_rel_20d",
    "fund_pb_rel_20d",
    "fund_days_since_filing",
)

EVENT_FEATURE_NAMES: tuple[str, ...] = (
    "ev_count_7d",
    "ev_count_30d",
    "ev_count_90d",
    "ev_earnings_30d",
    "ev_dividend_30d",
    "ev_agm_30d",
    "ev_capital_30d",
    "ev_leadership_30d",
    "ev_contract_30d",
    "ev_macro_7d",
    "ev_macro_30d",
    "ev_days_since_last",
    "ev_pos_7d",
    "ev_neg_7d",
    "ev_net_tone_7d",
    "ev_pos_30d",
    "ev_neg_30d",
    "ev_net_tone_30d",
    "ev_recency_decay_7d",
    "ev_macro_pos_7d",
    "ev_macro_neg_7d",
)


def classify_event_polarity(title: str | None, content: str | None) -> int:
    """Return +1 (positive), -1 (negative), or 0 (neutral/unknown) strictly from explicit keywords."""
    text = f"{title or ''} {content or ''}".lower()
    if not text.strip():
        return 0
    pos_hits = sum(1 for kw in _POS_KEYWORDS if kw in text)
    neg_hits = sum(1 for kw in _NEG_KEYWORDS if kw in text)
    if pos_hits > neg_hits and pos_hits > 0:
        return 1
    if neg_hits > pos_hits and neg_hits > 0:
        return -1
    return 0


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=_ICT)
    except ValueError:
        return None


def _safe_delta(curr: float | None, prev: float | None) -> float:
    if curr is None or prev is None:
        return np.nan
    return float(curr) - float(prev)


def _safe_pct_change(curr: float | None, prev: float | None) -> float:
    if curr is None or prev is None or abs(float(prev)) < 1e-9:
        return np.nan
    return (float(curr) - float(prev)) / abs(float(prev))


class PointInTimeFeatureBuilder:
    """Builds causal Fundamental & Event feature vectors strictly at trading_date <= 15:00 ICT."""

    def __init__(self, research_db: Path = DEFAULT_RESEARCH_DB) -> None:
        self.research_db = research_db

    def _load_pit_tables(
        self,
    ) -> tuple[
        dict[str, list[tuple[datetime, dict[str, Any]]]],
        dict[str, list[tuple[datetime, dict[str, Any]]]],
        dict[str, list[tuple[datetime, str, int]]],
    ]:
        fund_by_tk: dict[str, list[tuple[datetime, dict[str, Any]]]] = {}
        val_by_tk: dict[str, list[tuple[datetime, dict[str, Any]]]] = {}
        ev_by_tk: dict[str, list[tuple[datetime, str, int]]] = {}

        with sqlite3.connect(f"file:{self.research_db}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            for r in conn.execute(
                """
                SELECT ticker, available_at, revenue_growth_yoy, revenue_growth_qoq,
                       profit_growth_yoy, profit_growth_qoq, eps_ttm, net_margin, gross_margin,
                       roe, roa, debt_to_equity, financial_leverage, total_assets_growth_ytd
                FROM normalized_fundamentals
                WHERE backtest_eligible = 1 AND available_at IS NOT NULL
                ORDER BY available_at ASC
                """
            ).fetchall():
                dt = _parse_ts(r["available_at"])
                if dt is not None:
                    fund_by_tk.setdefault(r["ticker"], []).append((dt, dict(r)))

            for r in conn.execute(
                """
                SELECT ticker, available_at, pe, pb
                FROM normalized_daily_valuation
                WHERE backtest_eligible = 1 AND available_at IS NOT NULL
                ORDER BY available_at ASC
                """
            ).fetchall():
                dt = _parse_ts(r["available_at"])
                if dt is not None:
                    val_by_tk.setdefault(r["ticker"], []).append((dt, dict(r)))

            for r in conn.execute(
                """
                SELECT ticker, available_at, event_category, title, content
                FROM normalized_events
                WHERE backtest_eligible = 1 AND available_at IS NOT NULL
                ORDER BY available_at ASC
                """
            ).fetchall():
                dt = _parse_ts(r["available_at"])
                if dt is not None:
                    pol = classify_event_polarity(r["title"], r["content"])
                    ev_by_tk.setdefault(r["ticker"], []).append((dt, str(r["event_category"]), pol))

        return fund_by_tk, val_by_tk, ev_by_tk

    def build_for_dates(self, ticker: str, trading_dates: list[str]) -> pd.DataFrame:
        fund_by_tk, val_by_tk, ev_by_tk = self._load_pit_tables()
        f_list = fund_by_tk.get(ticker, [])
        f_ts = [x[0] for x in f_list]
        v_list = val_by_tk.get(ticker, [])
        v_ts = [x[0] for x in v_list]
        e_list = ev_by_tk.get(ticker, [])
        e_ts = [x[0] for x in e_list]
        m_list = ev_by_tk.get("MARKET", [])
        m_ts = [x[0] for x in m_list]

        rows: list[dict[str, float]] = []
        for td in trading_dates:
            cutoff = datetime.fromisoformat(f"{td[:10]}T15:00:00").replace(tzinfo=_ICT)
            rec: dict[str, float] = {}

            # 1. Latest eligible quarterly fundamental + delta vs prior published filing
            fi = bisect_right(f_ts, cutoff) - 1
            if fi >= 0:
                f_dt, f_row = f_list[fi]
                prev_row = f_list[fi - 1][1] if fi >= 1 else {}
                rec["fund_revenue_growth_yoy"] = f_row["revenue_growth_yoy"] if f_row["revenue_growth_yoy"] is not None else np.nan
                rec["fund_revenue_growth_qoq"] = f_row["revenue_growth_qoq"] if f_row["revenue_growth_qoq"] is not None else np.nan
                rec["fund_profit_growth_yoy"] = f_row["profit_growth_yoy"] if f_row["profit_growth_yoy"] is not None else np.nan
                rec["fund_profit_growth_qoq"] = f_row["profit_growth_qoq"] if f_row["profit_growth_qoq"] is not None else np.nan
                rec["fund_eps_ttm"] = f_row["eps_ttm"] if f_row["eps_ttm"] is not None else np.nan
                rec["fund_eps_growth_qoq"] = _safe_pct_change(f_row["eps_ttm"], prev_row.get("eps_ttm"))
                rec["fund_net_margin"] = f_row["net_margin"] if f_row["net_margin"] is not None else np.nan
                rec["fund_gross_margin"] = f_row["gross_margin"] if f_row["gross_margin"] is not None else np.nan
                rec["fund_roe"] = f_row["roe"] if f_row["roe"] is not None else np.nan
                rec["fund_roa"] = f_row["roa"] if f_row["roa"] is not None else np.nan
                rec["fund_roe_delta"] = _safe_delta(f_row["roe"], prev_row.get("roe"))
                rec["fund_roa_delta"] = _safe_delta(f_row["roa"], prev_row.get("roa"))
                rec["fund_net_margin_delta"] = _safe_delta(f_row["net_margin"], prev_row.get("net_margin"))
                rec["fund_rev_growth_accel"] = _safe_delta(f_row["revenue_growth_yoy"], prev_row.get("revenue_growth_yoy"))
                rec["fund_prof_growth_accel"] = _safe_delta(f_row["profit_growth_yoy"], prev_row.get("profit_growth_yoy"))
                rec["fund_debt_to_equity"] = f_row["debt_to_equity"] if f_row["debt_to_equity"] is not None else np.nan
                rec["fund_financial_leverage"] = f_row["financial_leverage"] if f_row["financial_leverage"] is not None else np.nan
                rec["fund_assets_growth_ytd"] = f_row["total_assets_growth_ytd"] if f_row["total_assets_growth_ytd"] is not None else np.nan
                rec["fund_days_since_filing"] = float((cutoff - f_dt).total_seconds() / 86400.0)
            else:
                for col in FUNDAMENTAL_FEATURE_NAMES:
                    rec[col] = np.nan

            # 2. Latest eligible daily valuation (PE/PB) + relative to trailing 20 obs <= cutoff
            vi = bisect_right(v_ts, cutoff) - 1
            if vi >= 0:
                _, v_row = v_list[vi]
                pe_cur = v_row["pe"]
                pb_cur = v_row["pb"]
                rec["fund_pe"] = float(pe_cur) if pe_cur is not None else np.nan
                rec["fund_pb"] = float(pb_cur) if pb_cur is not None else np.nan
                win_start = max(0, vi - 19)
                pe_win = [float(v_list[k][1]["pe"]) for k in range(win_start, vi + 1) if v_list[k][1]["pe"] is not None]
                pb_win = [float(v_list[k][1]["pb"]) for k in range(win_start, vi + 1) if v_list[k][1]["pb"] is not None]
                pe_med = float(np.median(pe_win)) if pe_win else np.nan
                pb_med = float(np.median(pb_win)) if pb_win else np.nan
                rec["fund_pe_rel_20d"] = ((float(pe_cur) / pe_med) - 1.0) if (pe_cur is not None and not np.isnan(pe_med) and abs(pe_med) > 1e-9) else np.nan
                rec["fund_pb_rel_20d"] = ((float(pb_cur) / pb_med) - 1.0) if (pb_cur is not None and not np.isnan(pb_med) and abs(pb_med) > 1e-9) else np.nan
            else:
                rec["fund_pe"] = np.nan
                rec["fund_pb"] = np.nan
                rec["fund_pe_rel_20d"] = np.nan
                rec["fund_pb_rel_20d"] = np.nan

            # 3. Causal trailing event counts, recency decay, and evidence-based polarity
            ei_end = bisect_right(e_ts, cutoff)
            ei_7 = bisect_right(e_ts, cutoff - timedelta(days=7))
            ei_30 = bisect_right(e_ts, cutoff - timedelta(days=30))
            ei_90 = bisect_right(e_ts, cutoff - timedelta(days=90))

            cats_30 = [e_list[k][1] for k in range(ei_30, ei_end)]
            pol_7 = [e_list[k][2] for k in range(ei_7, ei_end)]
            pol_30 = [e_list[k][2] for k in range(ei_30, ei_end)]
            decay_7 = sum(
                math.exp(-max(0.0, (cutoff - e_ts[k]).total_seconds() / 86400.0) / 3.0)
                for k in range(ei_7, ei_end)
            )
            rec["ev_count_7d"] = float(ei_end - ei_7)
            rec["ev_count_30d"] = float(ei_end - ei_30)
            rec["ev_count_90d"] = float(ei_end - ei_90)
            rec["ev_earnings_30d"] = float(sum(1 for c in cats_30 if c == "EARNINGS_FILING"))
            rec["ev_dividend_30d"] = float(sum(1 for c in cats_30 if c == "DIVIDEND_RIGHTS"))
            rec["ev_agm_30d"] = float(sum(1 for c in cats_30 if c == "SHAREHOLDER_MEETING"))
            rec["ev_capital_30d"] = float(sum(1 for c in cats_30 if c == "CAPITAL_ISSUANCE"))
            rec["ev_leadership_30d"] = float(sum(1 for c in cats_30 if c == "LEADERSHIP_CHANGE"))
            rec["ev_contract_30d"] = float(sum(1 for c in cats_30 if c == "CONTRACT_PROJECT"))
            rec["ev_days_since_last"] = float((cutoff - e_ts[ei_end - 1]).total_seconds() / 86400.0) if ei_end > 0 else np.nan
            rec["ev_pos_7d"] = float(sum(1 for p in pol_7 if p > 0))
            rec["ev_neg_7d"] = float(sum(1 for p in pol_7 if p < 0))
            rec["ev_net_tone_7d"] = float(sum(pol_7))
            rec["ev_pos_30d"] = float(sum(1 for p in pol_30 if p > 0))
            rec["ev_neg_30d"] = float(sum(1 for p in pol_30 if p < 0))
            rec["ev_net_tone_30d"] = float(sum(pol_30))
            rec["ev_recency_decay_7d"] = float(decay_7)

            mi_end = bisect_right(m_ts, cutoff)
            mi_7 = bisect_right(m_ts, cutoff - timedelta(days=7))
            mi_30 = bisect_right(m_ts, cutoff - timedelta(days=30))
            m_pol_7 = [m_list[k][2] for k in range(mi_7, mi_end)]
            rec["ev_macro_7d"] = float(mi_end - mi_7)
            rec["ev_macro_30d"] = float(mi_end - mi_30)
            rec["ev_macro_pos_7d"] = float(sum(1 for p in m_pol_7 if p > 0))
            rec["ev_macro_neg_7d"] = float(sum(1 for p in m_pol_7 if p < 0))
            rows.append(rec)

        return pd.DataFrame(rows, columns=list(FUNDAMENTAL_FEATURE_NAMES) + list(EVENT_FEATURE_NAMES))


class ResearchDatasetBuilder:
    """Combines Market OHLCV causal features with PIT Fundamental & Event features."""

    def __init__(
        self,
        market_db: Path = Path("data/dnse/market_data.sqlite"),
        indices_db: Path = Path("data/dnse/indices/market_data.sqlite"),
        research_db: Path = DEFAULT_RESEARCH_DB,
    ) -> None:
        self.market_db = market_db
        self.indices_db = indices_db
        self.pit_builder = PointInTimeFeatureBuilder(research_db)

    def build_panel(self, tickers: tuple[str, ...] = RESEARCH_TICKERS, horizon_sessions: int = 1) -> pd.DataFrame:
        from asm_ml.forecasting.dnse_real_training import (
            _read_ohlcv_series,
            build_causal_feature_matrix,
            build_index_context_lookup,
            build_universe_peer_lookup,
        )

        index_symbols = ("VNINDEX", "VN30", "HNXINDEX", "HNX30")
        index_lookup = build_index_context_lookup(self.indices_db, index_symbols)
        peer_lookup = build_universe_peer_lookup(self.market_db, tickers)

        frames: list[pd.DataFrame] = []
        for tk in tickers:
            raw = _read_ohlcv_series(self.market_db, tk)
            if len(raw) < 100:
                continue
            f_names, dates, x_mkt = build_causal_feature_matrix(raw, index_symbols, index_lookup, peer_lookup=peer_lookup)
            closes = np.array([float(r["close"]) for r in raw], dtype=float)
            date_to_idx = {str(r["trading_date"])[:10]: i for i, r in enumerate(raw)}
            valid_rows: list[int] = []
            targets: list[int] = []
            valid_dates: list[str] = []
            for row_i, d in enumerate(dates):
                src_i = date_to_idx.get(d[:10])
                if src_i is None or src_i + horizon_sessions >= len(closes):
                    continue
                valid_rows.append(row_i)
                valid_dates.append(d[:10])
                targets.append(1 if closes[src_i + horizon_sessions] > closes[src_i] else 0)

            df_mkt = pd.DataFrame(x_mkt[valid_rows], columns=list(f_names))
            df_pit = self.pit_builder.build_for_dates(tk, valid_dates)
            df_tk = pd.concat([df_mkt, df_pit], axis=1)
            df_tk.insert(0, "ticker", tk)
            df_tk.insert(1, "trading_date", valid_dates)
            df_tk["target"] = targets
            frames.append(df_tk)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)
