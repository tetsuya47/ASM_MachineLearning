"""Data Normalizer for Fundamental, Daily Valuation, and Event records.

Enforces strict Point-in-Time timestamps:
- Quarterly fundamentals MUST have a verified filing/publication timestamp from
  raw_financial_filing_dates; quarter-end (fiscal_date) is NEVER used as published_at.
- Events without a verified publication/disclosure date are marked backtest_eligible=0.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB

_ICT = timezone(timedelta(hours=7))


def _to_ict_iso(date_str: str | None, time_str: str | None = None, default_time: str = "17:00:00") -> str | None:
    if not date_str or len(str(date_str).strip()) < 10:
        return None
    d = str(date_str).strip()[:10]
    t = str(time_str or default_time).strip()[:8]
    if len(t) != 8 or ":" not in t:
        t = default_time
    try:
        dt = datetime.fromisoformat(f"{d}T{t}").replace(tzinfo=_ICT)
        return dt.isoformat(timespec="seconds")
    except ValueError:
        return None


def _classify_event(kind: str, payload: dict[str, Any]) -> str:
    text = " ".join([
        str(payload.get("group") or ""),
        str(payload.get("type") or ""),
        str(payload.get("typeDesc") or ""),
        str(payload.get("newsGroup") or ""),
        str(payload.get("newsType") or ""),
        str(payload.get("newsTitle") or ""),
    ]).lower()

    if any(k in text for k in ("bctc", "báo cáo tài chính", "kết quả kinh doanh", "earnings", "financial statement")):
        return "EARNINGS_FILING"
    if any(k in text for k in ("cổ tức", "dividend", "quyền mua", "chốt quyền", "ngày gdkhq")):
        return "DIVIDEND_RIGHTS"
    if any(k in text for k in ("đại hội", "đhcđ", "agm", "egm", "shareholder")):
        return "SHAREHOLDER_MEETING"
    if any(k in text for k in ("phát hành", "tăng vốn", "esop", "niêm yết bổ sung", "listed", "issue")):
        return "CAPITAL_ISSUANCE"
    if any(k in text for k in ("bổ nhiệm", "miễn nhiệm", "từ nhiệm", "chủ tịch", "tổng giám đốc", "kế toán trưởng", "hđqt")):
        return "LEADERSHIP_CHANGE"
    if any(k in text for k in ("hợp đồng", "dự án", "trúng thầu", "khởi công", "đầu tư", "m&a")):
        return "CONTRACT_PROJECT"
    if kind == "news" and str(payload.get("newsGroup") or "").lower() == "macro_news":
        return "MACRO_POLICY"
    if any(k in text for k in ("lãi suất", "tỷ giá", "nhnn", "vĩ mô", "chính sách", "gdp", "cpi", "fed")):
        return "MACRO_POLICY"
    return "DISCLOSURE_OTHER"


def normalize_event_record(rec: dict[str, Any], ingested_at: str) -> tuple[Any, ...]:
    from asm_ml.research_fundamental.collectors import make_event_id

    kind = rec["kind"]
    ticker = rec["ticker"]
    p = rec["payload"]
    category = _classify_event(kind, p)

    if kind == "event":
        raw_id = str(p.get("id") or p.get("newsId") or f"{p.get('type')}:{p.get('disclosureDate')}:{p.get('effectiveDate')}")
        event_id = make_event_id("vnd_event", ticker, raw_id)
        event_type = str(p.get("type") or p.get("group") or "CORPORATE_EVENT")
        title = str(p.get("typeDesc") or p.get("type") or "Corporate Event").strip()
        content = str(p.get("note") or "").strip() or None
        occurred_at = _to_ict_iso(p.get("effectiveDate") or p.get("actualDate"), default_time="09:00:00")
        published_at = _to_ict_iso(p.get("disclosureDate"), default_time="17:00:00")
        source_url = rec["url"]
        source_name = "VNDIRECT_FINFO_EVENTS"
    else:
        raw_id = str(p.get("newsId") or p.get("newsTitle") or "")
        event_id = make_event_id("vnd_news", ticker, raw_id)
        event_type = str(p.get("newsType") or p.get("newsGroup") or "NEWS")
        title = str(p.get("newsTitle") or "").strip() or "News"
        content = str(p.get("newsAbstract") or "").strip() or None
        published_at = _to_ict_iso(p.get("newsDate"), p.get("newsTime"), default_time="08:00:00")
        occurred_at = published_at
        source_url = str(p.get("newsUrl") or p.get("dstockUrl") or rec["url"])
        source_name = str(p.get("newsSource") or "VNDIRECT_FINFO_NEWS")

    if published_at is not None:
        available_at = published_at
        eligible = 1
        reason = "VERIFIED_PUBLICATION_TIMESTAMP"
    else:
        available_at = None
        eligible = 0
        reason = "UNVERIFIED_PUBLICATION_TIME"

    return (
        event_id,
        ticker,
        category,
        event_type,
        title,
        content,
        source_name,
        source_url,
        occurred_at,
        published_at,
        available_at,
        eligible,
        reason,
        f"vndirect_v4:{kind}",
        ingested_at,
    )


class DataNormalizer:
    """Normalizes raw fundamental ratios & filing dates into PIT-safe tables."""

    def __init__(self, db_path: Path = DEFAULT_RESEARCH_DB) -> None:
        self.db_path = db_path

    def normalize_fundamentals(self) -> dict[str, int]:
        ingested_at = datetime.now(_ICT).isoformat(timespec="seconds")
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            filings = {
                (r["ticker"], r["fiscal_date"]): r["published_at"]
                for r in conn.execute("SELECT ticker, fiscal_date, published_at FROM raw_financial_filing_dates").fetchall()
            }
            ratios = conn.execute(
                "SELECT ticker, report_date, item_code, value, source_name, provenance_url FROM raw_fundamental_ratios"
            ).fetchall()

        q_pivot: dict[tuple[str, str], dict[str, float]] = {}
        d_pivot: dict[tuple[str, str], dict[str, float]] = {}

        for r in ratios:
            tk, rd, ic, val = r["ticker"], r["report_date"], r["item_code"], r["value"]
            if val is None:
                continue
            if ic in ("51006", "51012"):
                d_pivot.setdefault((tk, rd), {})[ic] = float(val)
            else:
                q_pivot.setdefault((tk, rd), {})[ic] = float(val)

        # Group quarterly keys by ticker sorted ascending to compute QoQ strictly from prior quarter
        by_ticker: dict[str, list[str]] = {}
        for tk, rd in q_pivot:
            by_ticker.setdefault(tk, []).append(rd)
        for tk in by_ticker:
            by_ticker[tk].sort()

        fund_rows: list[tuple[Any, ...]] = []
        for tk, fdates in by_ticker.items():
            prev_rev: float | None = None
            prev_prof: float | None = None
            for rd in fdates:
                m = q_pivot[(tk, rd)]
                rev = m.get("52017")
                prof = m.get("52018")
                rev_qoq = ((rev - prev_rev) / abs(prev_rev)) if (rev is not None and prev_rev and abs(prev_rev) > 0) else None
                prof_qoq = ((prof - prev_prof) / abs(prev_prof)) if (prof is not None and prev_prof and abs(prev_prof) > 0) else None
                if rev is not None:
                    prev_rev = rev
                if prof is not None:
                    prev_prof = prof

                pub_at = filings.get((tk, rd))
                if pub_at is not None:
                    avail_at = pub_at
                    eligible = 1
                    reason = "VERIFIED_FILING_TIMESTAMP"
                else:
                    avail_at = None
                    eligible = 0
                    reason = "UNVERIFIED_PUBLICATION_TIME"

                fund_rows.append((
                    tk,
                    rd,
                    rev,
                    m.get("53032") if m.get("53032") is not None else m.get("53030"),
                    rev_qoq,
                    prof,
                    m.get("53035") if m.get("53035") is not None else m.get("52005"),
                    prof_qoq,
                    m.get("53007"),
                    m.get("56020") if m.get("56020") is not None else m.get("52021"),
                    m.get("56240"),
                    m.get("52002"),
                    m.get("52001"),
                    m.get("54018"),
                    m.get("56001"),
                    m.get("51040"),
                    pub_at,
                    avail_at,
                    eligible,
                    reason,
                    "VNDIRECT_FINFO",
                    "ratios+financial_statements",
                    ingested_at,
                ))

        val_rows: list[tuple[Any, ...]] = []
        for (tk, td), m in sorted(d_pivot.items()):
            pub_iso = _to_ict_iso(td, default_time="15:30:00")
            eligible = 1 if pub_iso is not None else 0
            reason = "DAILY_CLOSE_VALUATION" if eligible else "UNVERIFIED_PUBLICATION_TIME"
            val_rows.append((
                tk,
                td,
                m.get("51006"),
                m.get("51012"),
                pub_iso,
                pub_iso,
                eligible,
                reason,
                "VNDIRECT_FINFO",
                "ratios_daily_pe_pb",
                ingested_at,
            ))

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO normalized_fundamentals
                (ticker, fiscal_date, net_revenue, revenue_growth_yoy, revenue_growth_qoq,
                 net_profit, profit_growth_yoy, profit_growth_qoq, eps_ttm, net_margin, gross_margin,
                 roe, roa, debt_to_equity, financial_leverage, total_assets_growth_ytd,
                 published_at, available_at, backtest_eligible, eligibility_reason,
                 source_name, provenance, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                fund_rows,
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO normalized_daily_valuation
                (ticker, trading_date, pe, pb, published_at, available_at, backtest_eligible,
                 eligibility_reason, source_name, provenance, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                val_rows,
            )
            conn.commit()
        return {"normalized_fundamentals": len(fund_rows), "normalized_daily_valuation": len(val_rows)}
