"""Independent DNSE Microstructure Research Collector & Point-in-Time SQLite Store.

Strictly isolated from Production SQLite, Production models, and live DNSE realtime
serving. Collects foreign, tick_extra, tick, top_price, and stock_info streams
into `data/dnse/research_microstructure.sqlite` with Asia/Ho_Chi_Minh timestamps,
idempotent deduplication, and causal point-in-time daily feature aggregation.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any
from uuid import uuid4

from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.realtime.dnse_stream import DNSEStreamConfig, DNSEWebSocketClient

logger = logging.getLogger(__name__)

ICT_TZ = timezone(timedelta(hours=7))
DEFAULT_RESEARCH_DB_PATH = Path("data/dnse/research_microstructure.sqlite")
DEFAULT_MICRO_CHANNELS: tuple[str, ...] = (
    "foreign.G1.json",
    "tick_extra.G1.json",
    "tick",
    "top_price",
    "stock_info",
)

MICRO_FEATURE_NAMES: tuple[str, ...] = (
    "foreign_net_volume",
    "foreign_net_value",
    "active_buy_volume",
    "active_sell_volume",
    "active_buy_ratio",
    "tick_imbalance",
    "bid_ask_imbalance",
    "spread",
    "intraday_volume_pressure",
)


def _now_ict() -> datetime:
    return datetime.now(ICT_TZ)


def _to_ict_iso(ts_val: Any) -> tuple[str, str]:
    """Convert epoch/ISO/KRX-Seconds-Nanos timestamp to (ts_ict_iso, trading_date_YYYY-MM-DD)."""
    dt: datetime | None = None
    if isinstance(ts_val, Mapping) and "Seconds" in ts_val:
        sec = _safe_float(ts_val.get("Seconds"))
        nanos = _safe_float(ts_val.get("Nanos")) or 0.0
        if sec is not None and sec > 0:
            dt = datetime.fromtimestamp(sec + nanos / 1e9, tz=timezone.utc).astimezone(ICT_TZ)
    elif isinstance(ts_val, datetime):
        dt = ts_val.astimezone(ICT_TZ) if ts_val.tzinfo else ts_val.replace(tzinfo=ICT_TZ)
    elif isinstance(ts_val, (int, float)) and not isinstance(ts_val, bool):
        num = float(ts_val)
        if num >= 1e17:
            num /= 1e9
        elif num >= 1e14:
            num /= 1e6
        elif num >= 1e11:
            num /= 1e3
        if num > 0:
            dt = datetime.fromtimestamp(num, tz=timezone.utc).astimezone(ICT_TZ)
    elif isinstance(ts_val, str) and ts_val.strip():
        s = ts_val.strip()
        if s.isdigit():
            return _to_ict_iso(int(s))
        try:
            parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
            dt = parsed.astimezone(ICT_TZ) if parsed.tzinfo else parsed.replace(tzinfo=ICT_TZ)
        except ValueError:
            dt = None
    if dt is None:
        dt = _now_ict()
    return dt.isoformat(timespec="milliseconds"), dt.date().isoformat()


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (f == f and abs(f) != float("inf")) else None


def _pick_float(payload: Mapping[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in payload:
            v = _safe_float(payload[k])
            if v is not None:
                return v
    return None


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_event_id(symbol: str, channel: str, event_ts_ict: str, payload: Mapping[str, Any]) -> str:
    raw = f"{symbol}|{channel}|{event_ts_ict}|{_canonical_json(payload)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def parse_ws_micro_frame(raw_message: Mapping[str, Any] | str | bytes, *, source: str = "dnse_ws") -> dict[str, Any] | None:
    """Parse a raw DNSE WebSocket JSON frame into a normalized microstructure event dict."""
    if isinstance(raw_message, Mapping):
        parsed = raw_message
    else:
        text = raw_message.decode("utf-8", errors="replace") if isinstance(raw_message, bytes) else str(raw_message)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, Mapping):
        return None
    action = str(parsed.get("action") or "").lower()
    if action in {"welcome", "auth_success", "auth_failed", "subscribed", "unsubscribed", "ping", "pong"}:
        return None

    payload = parsed.get("data") if isinstance(parsed.get("data"), Mapping) else parsed
    symbol = str(
        payload.get("symbol")
        or payload.get("code")
        or parsed.get("symbol")
        or ""
    ).strip().upper()
    if not symbol:
        return None

    _T_CHANNEL_MAP = {
        "f": "foreign",
        "q": "top_price",
        "t": "tick",
        "te": "tick_extra",
        "si": "stock_info",
    }
    t_code = str(payload.get("T") or parsed.get("T") or "").strip().lower()
    channel = str(
        parsed.get("channel")
        or parsed.get("topic")
        or payload.get("channel")
        or _T_CHANNEL_MAP.get(t_code, "unknown")
    ).strip()
    ts_raw = (
        payload.get("sendingTime")
        or payload.get("tradingTime")
        or payload.get("matchTime")
        or payload.get("time")
        or payload.get("multicastReceiveTime")
        or payload.get("timestamp")
        or parsed.get("timestamp")
    )
    event_ts_ict, trading_date = _to_ict_iso(ts_raw)
    received_at_ict = _now_ict().isoformat(timespec="milliseconds")
    payload_dict = dict(payload)
    event_id = _compute_event_id(symbol, channel, event_ts_ict, payload_dict)
    return {
        "event_id": event_id,
        "symbol": symbol,
        "channel": channel,
        "source": source,
        "event_ts_ict": event_ts_ict,
        "trading_date": trading_date,
        "received_at_ict": received_at_ict,
        "payload": payload_dict,
    }


def _extract_top_price_snapshot(event: Mapping[str, Any]) -> dict[str, Any] | None:
    ch = str(event.get("channel") or "").lower()
    payload = event.get("payload") or {}
    if "top_price" not in ch and "bidPrice" not in payload and "bestBidPrice" not in payload and "bids" not in payload and "bid" not in payload:
        return None

    best_bid = _pick_float(payload, "bestBidPrice", "bidPrice", "bidPrice1", "bid_price")
    best_bid_vol = _pick_float(payload, "bestBidVol", "bidVol", "bidVolume", "bidVol1", "bid_volume")
    best_ask = _pick_float(payload, "bestAskPrice", "askPrice", "askPrice1", "ask_price")
    best_ask_vol = _pick_float(payload, "bestAskVol", "askVol", "askVolume", "askVol1", "ask_volume")
    total_bid_vol = _pick_float(payload, "totalBidVol", "total_bid_vol") or best_bid_vol
    total_ask_vol = _pick_float(payload, "totalAskVol", "total_ask_vol") or best_ask_vol

    bid_list = payload.get("bids") if isinstance(payload.get("bids"), list) else payload.get("bid")
    if best_bid is None and isinstance(bid_list, list) and bid_list:
        b0 = bid_list[0]
        if isinstance(b0, Mapping):
            best_bid = _pick_float(b0, "price", "bidPrice")
            best_bid_vol = _pick_float(b0, "volume", "vol", "qtty")
            total_bid_vol = sum(_pick_float(x, "volume", "vol", "qtty") or 0.0 for x in bid_list if isinstance(x, Mapping))
    ask_list = payload.get("asks") if isinstance(payload.get("asks"), list) else payload.get("offer")
    if best_ask is None and isinstance(ask_list, list) and ask_list:
        a0 = ask_list[0]
        if isinstance(a0, Mapping):
            best_ask = _pick_float(a0, "price", "askPrice")
            best_ask_vol = _pick_float(a0, "volume", "vol", "qtty")
            total_ask_vol = sum(_pick_float(x, "volume", "vol", "qtty") or 0.0 for x in ask_list if isinstance(x, Mapping))

    if best_bid is None and best_ask is None:
        return None

    spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
    imbalance = None
    if total_bid_vol is not None and total_ask_vol is not None and (total_bid_vol + total_ask_vol) > 0:
        imbalance = (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol)

    return {
        "snapshot_id": str(event["event_id"]),
        "symbol": str(event["symbol"]),
        "trading_date": str(event["trading_date"]),
        "event_ts_ict": str(event["event_ts_ict"]),
        "best_bid_price": best_bid,
        "best_bid_vol": best_bid_vol,
        "best_ask_price": best_ask,
        "best_ask_vol": best_ask_vol,
        "spread": spread,
        "bid_ask_imbalance": imbalance,
        "total_bid_vol": total_bid_vol,
        "total_ask_vol": total_ask_vol,
    }


def aggregate_daily_microstructure(
    events: Iterable[Mapping[str, Any]],
    *,
    symbol: str,
    trading_date: str,
    cutoff_ts_ict: str | None = None,
) -> dict[str, Any]:
    """Strictly causal point-in-time daily aggregation. Never fabricates missing values."""
    sym = symbol.strip().upper()
    filtered: list[Mapping[str, Any]] = []
    for ev in events:
        if str(ev.get("symbol") or "").strip().upper() != sym:
            continue
        if str(ev.get("trading_date") or "") != trading_date:
            continue
        ev_ts = str(ev.get("event_ts_ict") or "")
        if cutoff_ts_ict is not None and ev_ts > cutoff_ts_ict:
            continue
        filtered.append(ev)

    filtered.sort(key=lambda e: str(e.get("event_ts_ict") or ""))

    latest_foreign_net_vol: float | None = None
    latest_foreign_net_val: float | None = None
    has_foreign = False

    active_buy_vol = 0.0
    active_sell_vol = 0.0
    buy_ticks = 0
    sell_ticks = 0
    has_tick_side = False
    total_tick_vol = 0.0
    signed_tick_vol = 0.0

    imbalances: list[float] = []
    latest_spread: float | None = None
    has_top_price = False
    latest_ts = cutoff_ts_ict or (str(filtered[-1]["event_ts_ict"]) if filtered else f"{trading_date}T15:00:00+07:00")

    for ev in filtered:
        ch = str(ev.get("channel") or "").lower()
        payload = ev.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                payload = {}
        if not isinstance(payload, Mapping):
            continue

        # 1. Foreign flow (cumulative or net fields from foreign / stock_info)
        if "foreign" in ch or "stock_info" in ch or "foreignBuyVol" in payload or "foreign_buy_volume" in payload or str(payload.get("T") or "").lower() == "f":
            fb_vol = _pick_float(payload, "foreignBuyVol", "buyForeignQtty", "foreign_buy_volume", "totalBuyVolume", "buyVolume")
            fs_vol = _pick_float(payload, "foreignSellVol", "sellForeignQtty", "foreign_sell_volume", "totalSellVolume", "sellVolume")
            fn_vol = _pick_float(payload, "foreignNetVol", "foreign_net_volume")
            if fn_vol is not None:
                latest_foreign_net_vol = fn_vol
                has_foreign = True
            elif fb_vol is not None and fs_vol is not None:
                latest_foreign_net_vol = fb_vol - fs_vol
                has_foreign = True

            fb_val = _pick_float(payload, "foreignBuyVal", "buyForeignValue", "foreign_buy_value", "totalBuyTradedAmount", "buyTradedAmount")
            fs_val = _pick_float(payload, "foreignSellVal", "sellForeignValue", "foreign_sell_value", "totalSellTradedAmount", "sellTradedAmount")
            fn_val = _pick_float(payload, "foreignNetVal", "foreign_net_value")
            if fn_val is not None:
                latest_foreign_net_val = fn_val
                has_foreign = True
            elif fb_val is not None and fs_val is not None:
                latest_foreign_net_val = fb_val - fs_val
                has_foreign = True

        # 2. Tick / Tick Extra (active buy vs sell)
        if "tick" in ch or "side" in payload or "activeBuyVol" in payload:
            ab_cum = _pick_float(payload, "activeBuyVol", "buyUpVol", "active_buy_volume")
            as_cum = _pick_float(payload, "activeSellVol", "sellDownVol", "active_sell_volume")
            if ab_cum is not None and as_cum is not None:
                active_buy_vol = ab_cum
                active_sell_vol = as_cum
                total_tick_vol = ab_cum + as_cum
                signed_tick_vol = ab_cum - as_cum
                has_tick_side = True
            else:
                side = str(payload.get("side") or payload.get("matchType") or payload.get("action") or "").strip().upper()
                vol = _pick_float(payload, "matchedVolume", "matchVol", "matchQtty", "volume", "vol", "qtty")
                if vol is not None and vol > 0 and side in {"B", "BUY", "MUA", "BU", "UP"}:
                    active_buy_vol += vol
                    buy_ticks += 1
                    total_tick_vol += vol
                    signed_tick_vol += vol
                    has_tick_side = True
                elif vol is not None and vol > 0 and side in {"S", "SELL", "BAN", "SD", "DOWN"}:
                    active_sell_vol += vol
                    sell_ticks += 1
                    total_tick_vol += vol
                    signed_tick_vol -= vol
                    has_tick_side = True

        # 3. Top price snapshots
        snap = _extract_top_price_snapshot(
            {
                "event_id": ev.get("event_id", ""),
                "symbol": sym,
                "trading_date": trading_date,
                "event_ts_ict": ev.get("event_ts_ict", ""),
                "channel": ch,
                "payload": payload,
            }
        )
        if snap is not None:
            has_top_price = True
            if snap["spread"] is not None:
                latest_spread = float(snap["spread"])
            if snap["bid_ask_imbalance"] is not None:
                imbalances.append(float(snap["bid_ask_imbalance"]))

    active_buy_ratio = (active_buy_vol / (active_buy_vol + active_sell_vol)) if (has_tick_side and (active_buy_vol + active_sell_vol) > 0) else None
    if has_tick_side and (buy_ticks + sell_ticks) > 0:
        tick_imbalance = (buy_ticks - sell_ticks) / (buy_ticks + sell_ticks)
    elif has_tick_side and (active_buy_vol + active_sell_vol) > 0:
        tick_imbalance = (active_buy_vol - active_sell_vol) / (active_buy_vol + active_sell_vol)
    else:
        tick_imbalance = None
    intraday_vol_pressure = (signed_tick_vol / total_tick_vol) if (has_tick_side and total_tick_vol > 0) else None
    bid_ask_imbalance = (sum(imbalances) / len(imbalances)) if imbalances else None

    missing_parts: list[str] = []
    if not has_foreign:
        missing_parts.append("foreign:missing")
    if not has_tick_side:
        missing_parts.append("tick:missing")
    if not has_top_price:
        missing_parts.append("top_price:missing")
    missing_status = "ok" if not missing_parts else ",".join(missing_parts)

    return {
        "symbol": sym,
        "trading_date": trading_date,
        "available_at_ict": latest_ts,
        "foreign_net_volume": latest_foreign_net_vol if has_foreign else None,
        "foreign_net_value": latest_foreign_net_val if has_foreign else None,
        "active_buy_volume": active_buy_vol if has_tick_side else None,
        "active_sell_volume": active_sell_vol if has_tick_side else None,
        "active_buy_ratio": active_buy_ratio,
        "tick_imbalance": tick_imbalance,
        "bid_ask_imbalance": bid_ask_imbalance,
        "spread": latest_spread if has_top_price else None,
        "intraday_volume_pressure": intraday_vol_pressure,
        "event_count": len(filtered),
        "missing_status": missing_status,
    }


class ResearchMicrostructureStore:
    """SQLite research storage for raw DNSE microstructure events and causal daily features."""

    def __init__(self, db_path: str | Path = DEFAULT_RESEARCH_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS micro_raw_events (
                    event_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    source TEXT NOT NULL,
                    event_ts_ict TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    received_at_ict TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_micro_raw_sym_date_ts
                    ON micro_raw_events(symbol, trading_date, event_ts_ict);

                CREATE TABLE IF NOT EXISTS micro_top_price_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    event_ts_ict TEXT NOT NULL,
                    best_bid_price REAL,
                    best_bid_vol REAL,
                    best_ask_price REAL,
                    best_ask_vol REAL,
                    spread REAL,
                    bid_ask_imbalance REAL,
                    total_bid_vol REAL,
                    total_ask_vol REAL
                );
                CREATE INDEX IF NOT EXISTS idx_micro_snap_sym_date_ts
                    ON micro_top_price_snapshots(symbol, trading_date, event_ts_ict);

                CREATE TABLE IF NOT EXISTS micro_daily_features (
                    symbol TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    available_at_ict TEXT NOT NULL,
                    foreign_net_volume REAL,
                    foreign_net_value REAL,
                    active_buy_volume REAL,
                    active_sell_volume REAL,
                    active_buy_ratio REAL,
                    tick_imbalance REAL,
                    bid_ask_imbalance REAL,
                    spread REAL,
                    intraday_volume_pressure REAL,
                    event_count INTEGER NOT NULL,
                    missing_status TEXT NOT NULL,
                    PRIMARY KEY (symbol, trading_date)
                );

                CREATE TABLE IF NOT EXISTS micro_collector_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at_ict TEXT NOT NULL,
                    finished_at_ict TEXT,
                    status TEXT NOT NULL,
                    events_received INTEGER NOT NULL DEFAULT 0,
                    events_inserted INTEGER NOT NULL DEFAULT 0,
                    events_duplicate INTEGER NOT NULL DEFAULT 0,
                    reconnect_count INTEGER NOT NULL DEFAULT 0,
                    error_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT
                );
                """
            )

    def insert_events(self, events: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
        """Idempotently insert raw events and top_price snapshots; returns (inserted, duplicates)."""
        inserted = 0
        duplicates = 0
        with self._connect() as con:
            for ev in events:
                payload = ev.get("payload") or {}
                payload_json = _canonical_json(payload) if not isinstance(payload, str) else payload
                cur = con.execute(
                    """
                    INSERT OR IGNORE INTO micro_raw_events
                    (event_id, symbol, channel, source, event_ts_ict, trading_date, received_at_ict, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(ev["event_id"]),
                        str(ev["symbol"]).upper(),
                        str(ev["channel"]),
                        str(ev.get("source") or "dnse_ws"),
                        str(ev["event_ts_ict"]),
                        str(ev["trading_date"]),
                        str(ev.get("received_at_ict") or _now_ict().isoformat(timespec="milliseconds")),
                        payload_json,
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                    snap = _extract_top_price_snapshot(ev)
                    if snap is not None:
                        con.execute(
                            """
                            INSERT OR IGNORE INTO micro_top_price_snapshots
                            (snapshot_id, symbol, trading_date, event_ts_ict, best_bid_price, best_bid_vol,
                             best_ask_price, best_ask_vol, spread, bid_ask_imbalance, total_bid_vol, total_ask_vol)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                snap["snapshot_id"], snap["symbol"], snap["trading_date"], snap["event_ts_ict"],
                                snap["best_bid_price"], snap["best_bid_vol"], snap["best_ask_price"], snap["best_ask_vol"],
                                snap["spread"], snap["bid_ask_imbalance"], snap["total_bid_vol"], snap["total_ask_vol"],
                            ),
                        )
                else:
                    duplicates += 1
            con.commit()
        return inserted, duplicates

    def compute_and_store_daily_features(
        self,
        *,
        symbol: str,
        trading_date: str,
        cutoff_ts_ict: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate causal daily features from stored raw events and upsert into micro_daily_features."""
        sym = symbol.strip().upper()
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT event_id, symbol, channel, source, event_ts_ict, trading_date, received_at_ict, payload_json
                FROM micro_raw_events
                WHERE symbol = ? AND trading_date = ?
                ORDER BY event_ts_ict ASC
                """,
                (sym, trading_date),
            ).fetchall()
            events = [
                {
                    "event_id": r[0], "symbol": r[1], "channel": r[2], "source": r[3],
                    "event_ts_ict": r[4], "trading_date": r[5], "received_at_ict": r[6],
                    "payload": json.loads(r[7]),
                }
                for r in rows
            ]
            agg = aggregate_daily_microstructure(events, symbol=sym, trading_date=trading_date, cutoff_ts_ict=cutoff_ts_ict)
            con.execute(
                """
                INSERT INTO micro_daily_features
                (symbol, trading_date, available_at_ict, foreign_net_volume, foreign_net_value,
                 active_buy_volume, active_sell_volume, active_buy_ratio, tick_imbalance,
                 bid_ask_imbalance, spread, intraday_volume_pressure, event_count, missing_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, trading_date) DO UPDATE SET
                    available_at_ict=excluded.available_at_ict,
                    foreign_net_volume=excluded.foreign_net_volume,
                    foreign_net_value=excluded.foreign_net_value,
                    active_buy_volume=excluded.active_buy_volume,
                    active_sell_volume=excluded.active_sell_volume,
                    active_buy_ratio=excluded.active_buy_ratio,
                    tick_imbalance=excluded.tick_imbalance,
                    bid_ask_imbalance=excluded.bid_ask_imbalance,
                    spread=excluded.spread,
                    intraday_volume_pressure=excluded.intraday_volume_pressure,
                    event_count=excluded.event_count,
                    missing_status=excluded.missing_status
                """,
                (
                    agg["symbol"], agg["trading_date"], agg["available_at_ict"],
                    agg["foreign_net_volume"], agg["foreign_net_value"],
                    agg["active_buy_volume"], agg["active_sell_volume"],
                    agg["active_buy_ratio"], agg["tick_imbalance"],
                    agg["bid_ask_imbalance"], agg["spread"],
                    agg["intraday_volume_pressure"], agg["event_count"], agg["missing_status"],
                ),
            )
            con.commit()
        return agg

    def record_run(
        self,
        *,
        run_id: str,
        started_at_ict: str,
        finished_at_ict: str | None,
        status: str,
        events_received: int,
        events_inserted: int,
        events_duplicate: int,
        reconnect_count: int,
        error_count: int,
        last_error: str | None,
    ) -> None:
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO micro_collector_runs
                (run_id, started_at_ict, finished_at_ict, status, events_received, events_inserted,
                 events_duplicate, reconnect_count, error_count, last_error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at_ict=excluded.finished_at_ict,
                    status=excluded.status,
                    events_received=excluded.events_received,
                    events_inserted=excluded.events_inserted,
                    events_duplicate=excluded.events_duplicate,
                    reconnect_count=excluded.reconnect_count,
                    error_count=excluded.error_count,
                    last_error=excluded.last_error
                """,
                (
                    run_id, started_at_ict, finished_at_ict, status,
                    events_received, events_inserted, events_duplicate,
                    reconnect_count, error_count, last_error,
                ),
            )
            con.commit()

    def status_report(self) -> dict[str, Any]:
        with self._connect() as con:
            raw_cnt, n_syms, n_dates, min_d, max_d = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT symbol), COUNT(DISTINCT trading_date), MIN(trading_date), MAX(trading_date) FROM micro_raw_events"
            ).fetchone()
            snap_cnt = con.execute("SELECT COUNT(*) FROM micro_top_price_snapshots").fetchone()[0]
            daily_cnt = con.execute("SELECT COUNT(*) FROM micro_daily_features").fetchone()[0]
            missing_rates: dict[str, float | None] = {}
            for col in MICRO_FEATURE_NAMES:
                if daily_cnt > 0:
                    null_cnt = con.execute(f"SELECT SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) FROM micro_daily_features").fetchone()[0] or 0
                    missing_rates[col] = round(float(null_cnt) / float(daily_cnt), 4)
                else:
                    missing_rates[col] = None
            runs = con.execute(
                "SELECT run_id, started_at_ict, finished_at_ict, status, events_received, events_inserted, events_duplicate, reconnect_count, error_count, last_error FROM micro_collector_runs ORDER BY started_at_ict DESC LIMIT 5"
            ).fetchall()
        return {
            "db_path": str(self.db_path),
            "raw_events": int(raw_cnt or 0),
            "top_price_snapshots": int(snap_cnt or 0),
            "daily_feature_rows": int(daily_cnt or 0),
            "distinct_symbols": int(n_syms or 0),
            "distinct_sessions": int(n_dates or 0),
            "min_date": min_d,
            "max_date": max_d,
            "missing_rates": missing_rates,
            "recent_runs": [
                {
                    "run_id": r[0], "started_at_ict": r[1], "finished_at_ict": r[2], "status": r[3],
                    "events_received": r[4], "events_inserted": r[5], "events_duplicate": r[6],
                    "reconnect_count": r[7], "error_count": r[8], "last_error": r[9],
                }
                for r in runs
            ],
        }


class DNSEMicrostructureCollector:
    """Independent WebSocket collector for DNSE microstructure channels."""

    def __init__(
        self,
        credentials: DNSECredentials,
        symbols: Sequence[str],
        *,
        db_path: str | Path = DEFAULT_RESEARCH_DB_PATH,
        channels: Sequence[str] = DEFAULT_MICRO_CHANNELS,
        connector: Callable[[str, float], Any] | None = None,
        max_reconnects: int = 5,
    ) -> None:
        self.store = ResearchMicrostructureStore(db_path)
        self.stream_config = DNSEStreamConfig(
            symbols=tuple(symbols),
            channels=tuple(channels),
            max_reconnects=max_reconnects,
        )
        self.client = DNSEWebSocketClient(credentials, self.stream_config, connector=connector)

    def run(
        self,
        *,
        duration_seconds: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        run_id = uuid4().hex[:12]
        started_at = _now_ict().isoformat(timespec="seconds")
        received = 0
        inserted = 0
        duplicates = 0
        errors = 0
        last_error: str | None = None
        seen_pairs: set[tuple[str, str]] = set()

        def _on_message(raw: Mapping[str, Any] | str | bytes, _recv_at: datetime | None = None) -> None:
            nonlocal received, inserted, duplicates, errors, last_error
            try:
                ev = parse_ws_micro_frame(raw, source="dnse_ws")
                if ev is None:
                    return
                received += 1
                ins, dup = self.store.insert_events([ev])
                inserted += ins
                duplicates += dup
                seen_pairs.add((ev["symbol"], ev["trading_date"]))
            except Exception as exc:
                errors += 1
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Microstructure collector frame error: %s", last_error)

        status = "COMPLETED"
        try:
            if duration_seconds is not None:
                self.client.config = replace(self.stream_config, duration_seconds=duration_seconds)
            self.client.run(
                on_message=_on_message,
                stop_event=stop_event,
            )
            for sym, tdate in sorted(seen_pairs):
                self.store.compute_and_store_daily_features(symbol=sym, trading_date=tdate)
        except Exception as exc:
            status = "ERROR"
            errors += 1
            last_error = f"{type(exc).__name__}: {exc}"
            logger.error("Microstructure collector run failed: %s", last_error)
        finally:
            finished_at = _now_ict().isoformat(timespec="seconds")
            self.store.record_run(
                run_id=run_id,
                started_at_ict=started_at,
                finished_at_ict=finished_at,
                status=status,
                events_received=received,
                events_inserted=inserted,
                events_duplicate=duplicates,
                reconnect_count=self.client.metrics.reconnect_count,
                error_count=errors,
                last_error=last_error,
            )
        return {
            "run_id": run_id,
            "status": status,
            "events_received": received,
            "events_inserted": inserted,
            "events_duplicate": duplicates,
            "reconnect_count": self.client.metrics.reconnect_count,
            "pings_received": self.client.metrics.pings_received,
            "pongs_sent": self.client.metrics.pongs_sent,
            "error_count": errors,
            "last_error": last_error,
        }


def assess_microstructure_readiness(
    db_path: str | Path = DEFAULT_RESEARCH_DB_PATH,
    *,
    target_symbols: Sequence[str] | None = None,
    min_sessions: int = 60,
    max_missing_rate: float = 0.25,
    reference_dates: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only Phase 3 Data Readiness Monitor for `research_microstructure.sqlite`."""
    store = ResearchMicrostructureStore(db_path)
    targets = tuple(s.strip().upper() for s in target_symbols) if target_symbols else ()

    with store._connect() as con:
        run_agg = con.execute(
            """
            SELECT COALESCE(SUM(events_received), 0),
                   COALESCE(SUM(events_inserted), 0),
                   COALESCE(SUM(events_duplicate), 0),
                   COALESCE(SUM(reconnect_count), 0),
                   COALESCE(SUM(error_count), 0)
            FROM micro_collector_runs
            """
        ).fetchone()
        raw_total = int(con.execute("SELECT COUNT(*) FROM micro_raw_events").fetchone()[0] or 0)
        ts_issues = int(
            con.execute(
                """
                SELECT COUNT(*) FROM micro_raw_events
                WHERE substr(event_ts_ict, 1, 10) != trading_date
                   OR event_ts_ict NOT LIKE '%+07:00'
                """
            ).fetchone()[0]
            or 0
        )

        daily_rows = con.execute(
            """
            SELECT symbol, trading_date, available_at_ict,
                   foreign_net_volume, foreign_net_value,
                   active_buy_volume, active_sell_volume, active_buy_ratio,
                   tick_imbalance, bid_ask_imbalance, spread, intraday_volume_pressure,
                   event_count, missing_status
            FROM micro_daily_features
            ORDER BY trading_date ASC, symbol ASC
            """
        ).fetchall()

    sessions_by_sym: dict[str, set[str]] = {}
    all_sessions: set[str] = set()
    pit_issues = 0
    anomaly_issues = 0
    null_counts = {name: 0 for name in MICRO_FEATURE_NAMES}
    total_daily = len(daily_rows)

    for row in daily_rows:
        sym, tdate, avail = str(row[0]), str(row[1]), str(row[2])
        sessions_by_sym.setdefault(sym, set()).add(tdate)
        all_sessions.add(tdate)
        if avail > f"{tdate}T15:05:00+07:00" or avail[:10] > tdate or not avail.endswith("+07:00"):
            pit_issues += 1

        vals = dict(zip(MICRO_FEATURE_NAMES, row[3:12]))
        for fname, val in vals.items():
            if val is None:
                null_counts[fname] += 1

        if vals["spread"] is not None and vals["spread"] < 0:
            anomaly_issues += 1
        if vals["active_buy_volume"] is not None and vals["active_buy_volume"] < 0:
            anomaly_issues += 1
        if vals["active_sell_volume"] is not None and vals["active_sell_volume"] < 0:
            anomaly_issues += 1
        if vals["active_buy_ratio"] is not None and not (0.0 <= vals["active_buy_ratio"] <= 1.0):
            anomaly_issues += 1
        if vals["tick_imbalance"] is not None and not (-1.0 <= vals["tick_imbalance"] <= 1.0):
            anomaly_issues += 1
        if vals["bid_ask_imbalance"] is not None and not (-1.0 <= vals["bid_ask_imbalance"] <= 1.0):
            anomaly_issues += 1

    sorted_sessions = sorted(all_sessions)
    if targets:
        covered_targets = [s for s in targets if s in sessions_by_sym]
        common_sessions = (
            sorted(set.intersection(*(sessions_by_sym[s] for s in targets)))
            if len(covered_targets) == len(targets) and targets
            else []
        )
    else:
        covered_targets = sorted(sessions_by_sym.keys())
        common_sessions = (
            sorted(set.intersection(*(sessions_by_sym[s] for s in covered_targets)))
            if covered_targets
            else []
        )

    # Continuity check: missing reference dates or weekday gaps inside [min_date, max_date]
    missing_sessions: list[str] = []
    if len(sorted_sessions) >= 2:
        min_d, max_d = sorted_sessions[0], sorted_sessions[-1]
        if reference_dates:
            ref_in_range = [d for d in sorted(set(reference_dates)) if min_d <= d <= max_d]
            missing_sessions = [d for d in ref_in_range if d not in all_sessions]
        else:
            cur = datetime.strptime(min_d, "%Y-%m-%d").date()
            end = datetime.strptime(max_d, "%Y-%m-%d").date()
            while cur <= end:
                if cur.weekday() < 5 and cur.isoformat() not in all_sessions:
                    missing_sessions.append(cur.isoformat())
                cur += timedelta(days=1)

    missing_rates: dict[str, float | None] = {
        fname: (round(null_counts[fname] / total_daily, 4) if total_daily > 0 else None)
        for fname in MICRO_FEATURE_NAMES
    }

    blockers: list[str] = []
    if len(common_sessions) < min_sessions:
        blockers.append(f"INSUFFICIENT_SESSIONS: {len(common_sessions)}/{min_sessions} common sessions")
    if targets and len(covered_targets) < len(targets):
        missing_syms = [s for s in targets if s not in sessions_by_sym]
        blockers.append(f"MISSING_SYMBOLS: {','.join(missing_syms)}")
    if ts_issues > 0:
        blockers.append(f"TIMESTAMP_ISSUES: {ts_issues}")
    if pit_issues > 0:
        blockers.append(f"POINT_IN_TIME_ISSUES: {pit_issues}")
    if anomaly_issues > 0:
        blockers.append(f"ANOMALY_ISSUES: {anomaly_issues}")
    usable_features = [
        fname for fname, mr in missing_rates.items() if mr is not None and mr <= max_missing_rate
    ]
    if total_daily > 0 and not usable_features:
        blockers.append(f"ALL_FEATURES_EXCEED_MISSING_THRESHOLD: > {max_missing_rate}")

    is_ready = len(blockers) == 0 and total_daily > 0
    return {
        "status": "DATA_READY" if is_ready else "NOT_READY",
        "db_path": str(store.db_path),
        "min_sessions_required": min_sessions,
        "valid_sessions_total": len(sorted_sessions),
        "common_sessions_count": len(common_sessions),
        "sessions_remaining": max(0, min_sessions - len(common_sessions)),
        "target_symbols_expected": len(targets) if targets else len(covered_targets),
        "target_symbols_covered": len(covered_targets),
        "sessions_by_symbol": {k: len(v) for k, v in sorted(sessions_by_sym.items())},
        "continuity": {
            "min_date": sorted_sessions[0] if sorted_sessions else None,
            "max_date": sorted_sessions[-1] if sorted_sessions else None,
            "missing_sessions_count": len(missing_sessions),
            "missing_sessions_sample": missing_sessions[:10],
        },
        "raw_events_stored": raw_total,
        "daily_feature_rows": total_daily,
        "collector_stats": {
            "events_received": int(run_agg[0]),
            "events_inserted": int(run_agg[1]),
            "events_duplicate": int(run_agg[2]),
            "reconnect_count": int(run_agg[3]),
            "error_count": int(run_agg[4]),
        },
        "quality_checks": {
            "timestamp_issues": ts_issues,
            "point_in_time_issues": pit_issues,
            "anomaly_issues": anomaly_issues,
            "point_in_time_valid": (ts_issues == 0 and pit_issues == 0),
        },
        "missing_rates": missing_rates,
        "usable_features": usable_features,
        "blockers": blockers,
        "recommendation": (
            "DATA_READY: Đủ >= 60 phiên hợp lệ và đạt kiểm tra chất lượng; đề xuất chuyển sang huấn luyện Candidate nghiên cứu."
            if is_ready
            else "Tiếp tục thu thập dữ liệu trong phiên giao dịch; chưa đủ điều kiện huấn luyện Candidate."
        ),
    }


DEFAULT_REPORTS_DIR = Path("data/dnse/reports")


def generate_daily_quality_report(
    db_path: str | Path = DEFAULT_RESEARCH_DB_PATH,
    *,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    target_symbols: Sequence[str] | None = None,
    min_sessions: int = 60,
    report_date: str | None = None,
) -> dict[str, Any]:
    """Run readiness check, compare with prior session report, and write JSON + Markdown reports."""
    readiness = assess_microstructure_readiness(
        db_path,
        target_symbols=target_symbols,
        min_sessions=min_sessions,
    )
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    r_date = report_date or _now_ict().date().isoformat()

    # Find latest prior report (excluding today's report_date)
    prior_files = sorted(
        p for p in rep_dir.glob("microstructure_quality_*.json")
        if p.stem != f"microstructure_quality_{r_date}"
    )
    prior_report: dict[str, Any] | None = None
    if prior_files:
        try:
            prior_report = json.loads(prior_files[-1].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prior_report = None

    alerts: list[str] = []
    comparison: dict[str, Any] | None = None
    if prior_report is not None:
        prev_events = int(prior_report.get("raw_events_stored") or 0)
        curr_events = int(readiness.get("raw_events_stored") or 0)
        events_delta = curr_events - prev_events
        prev_sessions = int(prior_report.get("common_sessions_count") or 0)
        curr_sessions = int(readiness.get("common_sessions_count") or 0)
        sessions_delta = curr_sessions - prev_sessions

        lost_features: list[str] = []
        prev_mr = prior_report.get("missing_rates") or {}
        curr_mr = readiness.get("missing_rates") or {}
        for fname in MICRO_FEATURE_NAMES:
            pm = prev_mr.get(fname)
            cm = curr_mr.get(fname)
            if pm is not None and cm is not None and (cm - pm) >= 0.20:
                lost_features.append(f"{fname} ({pm:.2%} -> {cm:.2%})")

        if curr_events < prev_events:
            alerts.append(f"EVENT_COUNT_DECREASED: {prev_events} -> {curr_events}")
        elif events_delta == 0 and curr_sessions == prev_sessions and curr_events > 0:
            alerts.append("NO_NEW_EVENTS_ADDED_SINCE_PRIOR_REPORT")
        if lost_features:
            alerts.append(f"CHANNEL_OR_FEATURE_DEGRADATION: {', '.join(lost_features)}")

        comparison = {
            "prior_report_date": prior_report.get("report_date"),
            "events_delta": events_delta,
            "sessions_delta": sessions_delta,
            "degraded_features": lost_features,
        }

    payload: dict[str, Any] = {
        **readiness,
        "report_date": r_date,
        "generated_at_ict": _now_ict().isoformat(timespec="seconds"),
        "comparison_with_prior": comparison,
        "alerts": alerts,
    }

    json_path = rep_dir / f"microstructure_quality_{r_date}.json"
    latest_path = rep_dir / "latest_microstructure_quality.json"
    md_path = rep_dir / f"microstructure_quality_{r_date}.md"

    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    json_path.write_bytes(json_bytes)
    latest_path.write_bytes(json_bytes)

    md_lines = [
        f"# DNSE Microstructure Daily Data Quality Report ({r_date})",
        "",
        f"- **Status**: `{payload['status']}`",
        f"- **Common Sessions**: `{payload['common_sessions_count']} / {payload['min_sessions_required']}` (còn `{payload['sessions_remaining']}` phiên)",
        f"- **Tickers Covered**: `{payload['target_symbols_covered']} / {payload['target_symbols_expected']}`",
        f"- **Raw Events Stored**: `{payload['raw_events_stored']}`",
        f"- **Point-in-Time Valid**: `{payload['quality_checks']['point_in_time_valid']}`",
        f"- **Recommendation**: {payload['recommendation']}",
        "",
        "## Feature Missing Rates",
    ]
    for fname, mr in payload["missing_rates"].items():
        mr_txt = "N/A (no rows)" if mr is None else f"{mr:.2%}"
        md_lines.append(f"- `{fname}`: {mr_txt}")
    if alerts:
        md_lines.extend(["", "## Alerts", *[f"- {a}" for a in alerts]])
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    payload["report_paths"] = {
        "json": str(json_path),
        "latest_json": str(latest_path),
        "markdown": str(md_path),
    }
    return payload
