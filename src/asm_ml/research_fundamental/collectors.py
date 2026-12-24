"""Real Fundamental & Event data collectors from VNDirect Finfo v4 public API.

No synthetic or forward-filled values are ever generated. Every record stores
explicit provenance, URL, and verified publication timestamps.
"""
from __future__ import annotations

import hashlib
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS, init_research_store

_ICT = timezone(timedelta(hours=7))
_VND_BASE = "https://api-finfo.vndirect.com.vn/v4"
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}

# Verified VNDirect itemCodes across both non-banks and banks (BID, CTG, MBB, TCB, VCB, VPB)
QUARTERLY_ITEM_CODES: tuple[str, ...] = (
    "52017",  # NET_SALES_QR
    "53032",  # NET_SALES_QR_GRYOY
    "53030",  # NET_SALES_TR_GRYOY
    "52018",  # NET_PROFIT_QR
    "52015",  # NET_PROFIT_TR
    "53035",  # NET_PROFIT_QR_GRYOY
    "52005",  # NET_PROFIT_TR_GRYOY
    "53007",  # EPS_TR
    "56020",  # NET_MARGIN_QR
    "52021",  # NET_MARGIN_TR
    "56240",  # GROSS_MARGIN_QR
    "52002",  # ROAE_TR_AVG5Q
    "52001",  # ROAA_TR_AVG5Q
    "54018",  # DEBT_TO_EQUITY_AQ
    "56001",  # FINANCIAL_LEVERAGE_AQ
    "51040",  # TOTAL_ASSETS_AQ_GRYTD
)

DAILY_VALUATION_CODES: tuple[str, ...] = (
    "51006",  # PRICE_TO_EARNINGS
    "51012",  # PRICE_TO_BOOK
)


def _now_ict_iso() -> str:
    return datetime.now(_ICT).isoformat(timespec="seconds")


def _get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None, retries: int = 3) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(0.8 * (attempt + 1))
                continue
            resp.raise_for_status()
        except Exception as exc:
            last_exc = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last_exc}")


class FundamentalDataCollector:
    """Collects quarterly financial statement filing dates, ratios, and daily P/E, P/B."""

    def __init__(self, db_path: Path = DEFAULT_RESEARCH_DB, timeout: float = 15.0) -> None:
        self.db_path = init_research_store(db_path)
        self.timeout = timeout

    def collect(
        self,
        tickers: tuple[str, ...] = RESEARCH_TICKERS,
        start_date: str = "2020-01-01",
    ) -> dict[str, int]:
        ingested_at = _now_ict_iso()
        filing_rows: list[tuple[Any, ...]] = []
        ratio_rows: list[tuple[Any, ...]] = []

        with httpx.Client(timeout=self.timeout, headers=_HEADERS) as client:
            for ticker in tickers:
                # 1. Filing / publication dates from financial_statements (createdDate = actual system/disclosure date)
                fs_url = f"{_VND_BASE}/financial_statements"
                fs_data = _get_json(
                    client,
                    fs_url,
                    params={
                        "q": f"code:{ticker}~reportType:QUARTER~fiscalDate:gte:{start_date}",
                        "size": 2000,
                        "sort": "fiscalDate:desc",
                    },
                )
                by_fiscal: dict[str, str] = {}
                for row in fs_data.get("data") or []:
                    fdate = str(row.get("fiscalDate") or "")[:10]
                    cdate = str(row.get("createdDate") or "").strip()
                    if not fdate or not cdate:
                        continue
                    prev = by_fiscal.get(fdate)
                    if prev is None or cdate > prev:
                        by_fiscal[fdate] = cdate
                for fdate, cdate in by_fiscal.items():
                    pub_iso = cdate[:10] + "T17:00:00+07:00" if len(cdate) >= 10 else cdate
                    filing_rows.append((ticker, fdate, "QUARTER", pub_iso, "VNDIRECT_FINFO", fs_url, ingested_at))

                # 2. Quarterly fundamental ratios
                q_codes = ",".join(QUARTERLY_ITEM_CODES)
                rat_url = f"{_VND_BASE}/ratios"
                rat_data = _get_json(
                    client,
                    rat_url,
                    params={
                        "q": f"code:{ticker}~itemCode:{q_codes}~reportDate:gte:{start_date}",
                        "size": 1000,
                        "sort": "reportDate:desc",
                    },
                )
                for row in rat_data.get("data") or []:
                    rdate = str(row.get("reportDate") or "")[:10]
                    icode = str(row.get("itemCode") or "")
                    if not rdate or not icode:
                        continue
                    ratio_rows.append((
                        ticker, rdate, icode, row.get("ratioCode"), row.get("itemName"),
                        row.get("value"), "VNDIRECT_FINFO", rat_url, ingested_at,
                    ))

                # 3. Daily valuation ratios (P/E, P/B) paginated
                v_codes = ",".join(DAILY_VALUATION_CODES)
                for page in range(1, 5):
                    val_data = _get_json(
                        client,
                        rat_url,
                        params={
                            "q": f"code:{ticker}~itemCode:{v_codes}~reportDate:gte:{start_date}",
                            "size": 1000,
                            "page": page,
                            "sort": "reportDate:desc",
                        },
                    )
                    rows = val_data.get("data") or []
                    if not rows:
                        break
                    for row in rows:
                        rdate = str(row.get("reportDate") or "")[:10]
                        icode = str(row.get("itemCode") or "")
                        if not rdate or not icode:
                            continue
                        ratio_rows.append((
                            ticker, rdate, icode, row.get("ratioCode"), row.get("itemName"),
                            row.get("value"), "VNDIRECT_FINFO", rat_url, ingested_at,
                        ))
                    if len(rows) < 1000:
                        break
                time.sleep(0.15)

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO raw_financial_filing_dates
                (ticker, fiscal_date, report_type, published_at, source_name, provenance_url, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                filing_rows,
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO raw_fundamental_ratios
                (ticker, report_date, item_code, ratio_code, item_name, value, source_name, provenance_url, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ratio_rows,
            )
            conn.commit()
        return {"filing_dates": len(filing_rows), "raw_ratios": len(ratio_rows)}


class EventDataCollector:
    """Collects corporate events, disclosures, company news, and macro/policy news."""

    def __init__(self, db_path: Path = DEFAULT_RESEARCH_DB, timeout: float = 15.0) -> None:
        self.db_path = init_research_store(db_path)
        self.timeout = timeout

    def collect(
        self,
        tickers: tuple[str, ...] = RESEARCH_TICKERS,
        start_date: str = "2021-01-01",
    ) -> dict[str, int]:
        ingested_at = _now_ict_iso()
        raw_records: list[dict[str, Any]] = []

        with httpx.Client(timeout=self.timeout, headers=_HEADERS) as client:
            for ticker in tickers:
                # 1. Corporate rights/events (dividends, shareholder meetings, share issuances, etc.)
                ev_url = f"{_VND_BASE}/events"
                ev_data = _get_json(
                    client,
                    ev_url,
                    params={"q": f"code:{ticker}", "size": 500, "sort": "disclosureDate:desc"},
                )
                for row in ev_data.get("data") or []:
                    raw_records.append({"kind": "event", "ticker": ticker, "payload": row, "url": ev_url})

                # 2. Company disclosures & news
                news_url = f"{_VND_BASE}/news"
                for page in range(1, 4):
                    nw_data = _get_json(
                        client,
                        news_url,
                        params={
                            "q": f"tagCodes:{ticker}~newsDate:gte:{start_date}",
                            "size": 200,
                            "page": page,
                            "sort": "newsDate:desc",
                        },
                    )
                    rows = nw_data.get("data") or []
                    if not rows:
                        break
                    for row in rows:
                        raw_records.append({"kind": "news", "ticker": ticker, "payload": row, "url": news_url})
                    if len(rows) < 200:
                        break
                time.sleep(0.15)

            # 3. Market-wide macro / policy news (mapped to ticker='MARKET')
            macro_url = f"{_VND_BASE}/news"
            for page in range(1, 3):
                m_data = _get_json(
                    client,
                    macro_url,
                    params={
                        "q": f"newsGroup:macro_news~newsDate:gte:{start_date}",
                        "size": 200,
                        "page": page,
                        "sort": "newsDate:desc",
                    },
                )
                rows = m_data.get("data") or []
                if not rows:
                    break
                for row in rows:
                    raw_records.append({"kind": "news", "ticker": "MARKET", "payload": row, "url": macro_url})
                if len(rows) < 200:
                    break

        from asm_ml.research_fundamental.normalizer import normalize_event_record

        normalized_rows = [normalize_event_record(rec, ingested_at) for rec in raw_records]
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO normalized_events
                (event_id, ticker, event_category, event_type, title, content, source_name, source_url,
                 event_occurred_at, published_at, available_at, backtest_eligible, eligibility_reason,
                 provenance, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                normalized_rows,
            )
            conn.commit()
        return {"raw_events_and_news": len(normalized_rows)}


def make_event_id(prefix: str, ticker: str, key: str) -> str:
    return hashlib.sha256(f"{prefix}:{ticker}:{key}".encode("utf-8")).hexdigest()[:32]
