"""Isolated persistence layer for DNSE real-time market data.

Stores data exclusively under its own directory (default: data/dnse/realtime/),
never modifies the 5-year historical store (data/dnse/market_data.sqlite) and
never writes into the locked data/processed/ Test Firewall.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from typing import Any

from asm_ml.core.errors import ContractError
from asm_ml.data.realtime.market_state import MarketSessionState
from asm_ml.data.realtime.models import (
    REALTIME_CSV_COLUMNS,
    RealtimeDataType,
    RealtimeMarketEvent,
    RealtimeSessionReport,
)


def _guard_realtime_path(target: Path) -> Path:
    resolved = target.resolve()
    parts = [p.lower() for p in resolved.parts]
    for idx in range(len(parts) - 1):
        if parts[idx] == "data" and parts[idx + 1] == "processed":
            raise ContractError(
                "TEST_FIREWALL_VIOLATION",
                "Real-time storage must never target the locked data/processed/ directory.",
                field="base_dir",
            )
    if (resolved / "market_data.sqlite").exists():
        raise ContractError(
            "HISTORICAL_STORE_ISOLATION_VIOLATION",
            "Real-time storage must be isolated from the historical 5-year database directory.",
            field="base_dir",
        )
    return resolved


def _opt_dec(value: str | None) -> Decimal | None:
    return Decimal(value) if value is not None and value != "" else None


@dataclass(frozen=True, slots=True)
class RealtimeWriteResult:
    inserted_count: int
    duplicate_count: int


@dataclass(frozen=True, slots=True)
class RealtimeSymbolStats:
    symbol: str
    record_count: int
    data_types: tuple[str, ...]
    latest_timestamp: datetime | None


class DNSERealtimeStore:
    """SQLite + CSV + immutable raw JSONL store dedicated to real-time DNSE data."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = _guard_realtime_path(Path(base_dir))
        self.raw_dir = self.base_dir / "raw"
        self.normalized_dir = self.base_dir / "normalized"
        self.manifests_dir = self.base_dir / "manifests"
        self.db_path = self.base_dir / "realtime_market.sqlite"
        self._ensure_layout()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_layout(self) -> None:
        for directory in (self.base_dir, self.raw_dir, self.normalized_dir, self.manifests_dir):
            directory.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS realtime_events (
                    event_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    data_type TEXT NOT NULL,
                    resolution TEXT NOT NULL DEFAULT '',
                    event_timestamp TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    channel_or_endpoint TEXT NOT NULL,
                    market_state TEXT NOT NULL,
                    last_price TEXT,
                    open TEXT,
                    high TEXT,
                    low TEXT,
                    close TEXT,
                    volume TEXT,
                    matched_volume TEXT,
                    bid_price TEXT,
                    ask_price TEXT,
                    bid_volume TEXT,
                    ask_volume TEXT,
                    change TEXT,
                    change_percent TEXT,
                    security_status TEXT,
                    latency_ms REAL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_realtime_events_symbol_ts
                ON realtime_events (symbol, event_timestamp DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS latest_market_state (
                    symbol TEXT NOT NULL,
                    data_type TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    resolution TEXT NOT NULL DEFAULT '',
                    event_timestamp TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    channel_or_endpoint TEXT NOT NULL,
                    market_state TEXT NOT NULL,
                    last_price TEXT,
                    open TEXT,
                    high TEXT,
                    low TEXT,
                    close TEXT,
                    volume TEXT,
                    matched_volume TEXT,
                    bid_price TEXT,
                    ask_price TEXT,
                    bid_volume TEXT,
                    ask_volume TEXT,
                    change TEXT,
                    change_percent TEXT,
                    security_status TEXT,
                    latency_ms REAL,
                    PRIMARY KEY (symbol, data_type)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS realtime_sessions (
                    session_id TEXT PRIMARY KEY,
                    connection_method TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    source TEXT NOT NULL,
                    market_state TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    requests_succeeded INTEGER NOT NULL,
                    requests_failed INTEGER NOT NULL,
                    total_records_received INTEGER NOT NULL,
                    total_records_inserted INTEGER NOT NULL,
                    total_records_duplicate INTEGER NOT NULL,
                    total_records_invalid INTEGER NOT NULL,
                    reconnect_count INTEGER NOT NULL,
                    rate_limit_errors INTEGER NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _row_to_event(row: tuple[Any, ...]) -> RealtimeMarketEvent:
        return RealtimeMarketEvent(
            event_id=row[0],
            symbol=row[1],
            data_type=RealtimeDataType(row[2]),
            resolution=row[3] or None,
            event_timestamp=datetime.fromisoformat(row[4]),
            trading_date=date.fromisoformat(row[5]),
            received_at=datetime.fromisoformat(row[6]),
            source=row[7],
            channel_or_endpoint=row[8],
            market_state=MarketSessionState(row[9]),
            last_price=_opt_dec(row[10]),
            open=_opt_dec(row[11]),
            high=_opt_dec(row[12]),
            low=_opt_dec(row[13]),
            close=_opt_dec(row[14]),
            volume=_opt_dec(row[15]),
            matched_volume=_opt_dec(row[16]),
            bid_price=_opt_dec(row[17]),
            ask_price=_opt_dec(row[18]),
            bid_volume=_opt_dec(row[19]),
            ask_volume=_opt_dec(row[20]),
            change=_opt_dec(row[21]),
            change_percent=_opt_dec(row[22]),
            security_status=row[23],
            latency_ms=row[24],
        )

    def insert_events(self, events: Sequence[RealtimeMarketEvent]) -> RealtimeWriteResult:
        """Persist events idempotently and update latest_market_state when newer."""
        inserted = 0
        duplicates = 0
        with self._connect() as conn:
            for item in events:
                if not isinstance(item, RealtimeMarketEvent):
                    raise TypeError("insert_events expects RealtimeMarketEvent instances")
                params = (
                    item.event_id,
                    item.symbol,
                    item.data_type.value,
                    item.resolution or "",
                    item.event_timestamp.astimezone(timezone.utc).isoformat(),
                    item.trading_date.isoformat(),
                    item.received_at.astimezone(timezone.utc).isoformat(),
                    item.source,
                    item.channel_or_endpoint,
                    item.market_state.value,
                    str(item.last_price) if item.last_price is not None else None,
                    str(item.open) if item.open is not None else None,
                    str(item.high) if item.high is not None else None,
                    str(item.low) if item.low is not None else None,
                    str(item.close) if item.close is not None else None,
                    str(item.volume) if item.volume is not None else None,
                    str(item.matched_volume) if item.matched_volume is not None else None,
                    str(item.bid_price) if item.bid_price is not None else None,
                    str(item.ask_price) if item.ask_price is not None else None,
                    str(item.bid_volume) if item.bid_volume is not None else None,
                    str(item.ask_volume) if item.ask_volume is not None else None,
                    str(item.change) if item.change is not None else None,
                    str(item.change_percent) if item.change_percent is not None else None,
                    item.security_status,
                    item.latency_ms,
                )
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO realtime_events (
                        event_id, symbol, data_type, resolution, event_timestamp, trading_date,
                        received_at, source, channel_or_endpoint, market_state,
                        last_price, open, high, low, close, volume, matched_volume,
                        bid_price, ask_price, bid_volume, ask_volume,
                        change, change_percent, security_status, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
                if cur.rowcount == 1:
                    inserted += 1
                    existing_ts_row = conn.execute(
                        "SELECT event_timestamp FROM latest_market_state WHERE symbol = ? AND data_type = ?",
                        (item.symbol, item.data_type.value),
                    ).fetchone()
                    new_ts = item.event_timestamp.astimezone(timezone.utc).isoformat()
                    if existing_ts_row is None or new_ts >= existing_ts_row[0]:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO latest_market_state (
                                symbol, data_type, event_id, resolution, event_timestamp, trading_date,
                                received_at, source, channel_or_endpoint, market_state,
                                last_price, open, high, low, close, volume, matched_volume,
                                bid_price, ask_price, bid_volume, ask_volume,
                                change, change_percent, security_status, latency_ms
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                item.symbol,
                                item.data_type.value,
                                item.event_id,
                                item.resolution or "",
                                new_ts,
                                item.trading_date.isoformat(),
                                item.received_at.astimezone(timezone.utc).isoformat(),
                                item.source,
                                item.channel_or_endpoint,
                                item.market_state.value,
                                str(item.last_price) if item.last_price is not None else None,
                                str(item.open) if item.open is not None else None,
                                str(item.high) if item.high is not None else None,
                                str(item.low) if item.low is not None else None,
                                str(item.close) if item.close is not None else None,
                                str(item.volume) if item.volume is not None else None,
                                str(item.matched_volume) if item.matched_volume is not None else None,
                                str(item.bid_price) if item.bid_price is not None else None,
                                str(item.ask_price) if item.ask_price is not None else None,
                                str(item.bid_volume) if item.bid_volume is not None else None,
                                str(item.ask_volume) if item.ask_volume is not None else None,
                                str(item.change) if item.change is not None else None,
                                str(item.change_percent) if item.change_percent is not None else None,
                                item.security_status,
                                item.latency_ms,
                            ),
                        )
                else:
                    duplicates += 1
        return RealtimeWriteResult(inserted_count=inserted, duplicate_count=duplicates)

    def append_raw_snapshot(
        self,
        session_id: str,
        category: str,
        payload: Mapping[str, Any],
        *,
        received_at: datetime,
    ) -> Path:
        """Append an immutable raw payload observation for the session."""
        session_dir = self.raw_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        path = session_dir / f"{category}.jsonl"
        envelope = {
            "received_at": received_at.astimezone(timezone.utc).isoformat(),
            "payload": payload,
        }
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(envelope, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        return path

    def get_latest_state(
        self,
        symbol: str,
        *,
        data_type: RealtimeDataType | None = None,
    ) -> tuple[RealtimeMarketEvent, ...]:
        """Retrieve latest stored real-time observation(s) for a symbol."""
        canonical = symbol.strip().upper()
        query = (
            "SELECT event_id, symbol, data_type, resolution, event_timestamp, trading_date, "
            "received_at, source, channel_or_endpoint, market_state, "
            "last_price, open, high, low, close, volume, matched_volume, "
            "bid_price, ask_price, bid_volume, ask_volume, "
            "change, change_percent, security_status, latency_ms "
            "FROM latest_market_state WHERE symbol = ? "
        )
        params: list[str] = [canonical]
        if data_type is not None:
            query += "AND data_type = ? "
            params.append(data_type.value)
        query += "ORDER BY data_type ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return tuple(self._row_to_event(row) for row in rows)

    def get_all_latest_states(self) -> tuple[RealtimeMarketEvent, ...]:
        query = (
            "SELECT event_id, symbol, data_type, resolution, event_timestamp, trading_date, "
            "received_at, source, channel_or_endpoint, market_state, "
            "last_price, open, high, low, close, volume, matched_volume, "
            "bid_price, ask_price, bid_volume, ask_volume, "
            "change, change_percent, security_status, latency_ms "
            "FROM latest_market_state ORDER BY symbol ASC, data_type ASC"
        )
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return tuple(self._row_to_event(row) for row in rows)

    def load_events(
        self,
        symbol: str | None = None,
        *,
        data_type: RealtimeDataType | None = None,
    ) -> tuple[RealtimeMarketEvent, ...]:
        query = (
            "SELECT event_id, symbol, data_type, resolution, event_timestamp, trading_date, "
            "received_at, source, channel_or_endpoint, market_state, "
            "last_price, open, high, low, close, volume, matched_volume, "
            "bid_price, ask_price, bid_volume, ask_volume, "
            "change, change_percent, security_status, latency_ms "
            "FROM realtime_events WHERE 1=1 "
        )
        params: list[str] = []
        if symbol is not None:
            query += "AND symbol = ? "
            params.append(symbol.strip().upper())
        if data_type is not None:
            query += "AND data_type = ? "
            params.append(data_type.value)
        query += "ORDER BY symbol ASC, event_timestamp ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return tuple(self._row_to_event(row) for row in rows)

    def get_symbol_stats(self, symbol: str) -> RealtimeSymbolStats:
        canonical = symbol.strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), MAX(event_timestamp) FROM realtime_events WHERE symbol = ?",
                (canonical,),
            ).fetchone()
            types = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT data_type FROM realtime_events WHERE symbol = ? ORDER BY data_type ASC",
                    (canonical,),
                ).fetchall()
            ]
        return RealtimeSymbolStats(
            symbol=canonical,
            record_count=int(row[0]),
            data_types=tuple(types),
            latest_timestamp=datetime.fromisoformat(row[1]) if row[1] else None,
        )

    def export_csv_files(self) -> tuple[Path, Path]:
        latest_path = self.normalized_dir / "latest_state.csv"
        events_path = self.normalized_dir / "realtime_events.csv"
        self._write_csv(latest_path, self.get_all_latest_states())
        self._write_csv(events_path, self.load_events())
        return latest_path, events_path

    @staticmethod
    def _write_csv(path: Path, records: Sequence[RealtimeMarketEvent]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REALTIME_CSV_COLUMNS)
            writer.writeheader()
            for item in records:
                writer.writerow(item.to_csv_row())
        tmp.replace(path)

    def record_session_report(self, report: RealtimeSessionReport) -> tuple[Path, Path]:
        json_text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
        md_text = report.to_markdown()
        json_path = self.manifests_dir / f"{report.session_id}_report.json"
        md_path = self.manifests_dir / f"{report.session_id}_report.md"
        (self.manifests_dir / "latest_report.json").write_text(json_text, encoding="utf-8")
        (self.manifests_dir / "latest_report.md").write_text(md_text, encoding="utf-8")
        json_path.write_text(json_text, encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO realtime_sessions (
                    session_id, connection_method, endpoint, source, market_state,
                    started_at, finished_at, requests_succeeded, requests_failed,
                    total_records_received, total_records_inserted,
                    total_records_duplicate, total_records_invalid,
                    reconnect_count, rate_limit_errors, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.session_id,
                    report.connection_method,
                    report.endpoint,
                    report.source,
                    report.market_state.value,
                    report.started_at.astimezone(timezone.utc).isoformat(),
                    report.finished_at.astimezone(timezone.utc).isoformat(),
                    report.requests_succeeded,
                    report.requests_failed,
                    report.total_records_received,
                    report.total_records_inserted,
                    report.total_records_duplicate,
                    report.total_records_invalid,
                    report.reconnect_count,
                    report.rate_limit_errors,
                    json_text,
                ),
            )
        return json_path, md_path


__all__ = ["RealtimeWriteResult", "RealtimeSymbolStats", "DNSERealtimeStore"]
