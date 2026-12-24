"""Safe, idempotent storage for DNSE daily OHLCV ingestion.

Uses Python 3.12 stdlib SQLite + CSV + immutable JSONL raw snapshots/manifests.
Guarantees uniqueness on (symbol, trading_date), supports incremental updates,
and enforces the Test Firewall guard so data/processed/ is never touched.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from typing import Any

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.ingestion.models import (
    CANONICAL_CSV_COLUMNS,
    IngestedOHLCVRecord,
    IngestionReport,
    QuarantinedIngestionRecord,
)


def _guard_against_test_firewall(target: Path) -> Path:
    resolved = target.resolve()
    lowered_parts = [part.lower() for part in resolved.parts]
    for index in range(len(lowered_parts) - 1):
        if lowered_parts[index] == "data" and lowered_parts[index + 1] == "processed":
            raise ContractError(
                "TEST_FIREWALL_VIOLATION",
                "Storage path must never point into the locked data/processed/ Test Firewall.",
                field="base_dir",
            )
    return resolved


def _json_safe(value: object) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "items"):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if type(value) is date:
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@dataclass(frozen=True, slots=True)
class StoredSymbolStats:
    symbol: str
    record_count: int
    first_date: date | None
    last_date: date | None


@dataclass(frozen=True, slots=True)
class WriteBatchResult:
    inserted_count: int
    duplicate_count: int


class DNSEMarketStore:
    """Idempotent SQLite + CSV + immutable raw/manifest store for DNSE daily data."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = _guard_against_test_firewall(Path(base_dir))
        self.raw_dir = self.base_dir / "raw"
        self.normalized_dir = self.base_dir / "normalized"
        self.by_symbol_dir = self.normalized_dir / "by_symbol"
        self.quarantine_dir = self.base_dir / "quarantine"
        self.manifests_dir = self.base_dir / "manifests"
        self.db_path = self.base_dir / "market_data.sqlite"
        self._ensure_layout()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_layout(self) -> None:
        for directory in (
            self.base_dir,
            self.raw_dir,
            self.normalized_dir,
            self.by_symbol_dir,
            self.quarantine_dir,
            self.manifests_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_ohlcv (
                    symbol TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    open TEXT NOT NULL,
                    high TEXT NOT NULL,
                    low TEXT NOT NULL,
                    close TEXT NOT NULL,
                    volume TEXT NOT NULL,
                    source TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    source_record_id TEXT NOT NULL,
                    PRIMARY KEY (symbol, trading_date)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_daily_ohlcv_date
                ON daily_ohlcv (trading_date)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_runs (
                    run_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    source TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    total_stored_records INTEGER NOT NULL,
                    total_fetched_records INTEGER NOT NULL,
                    total_inserted_records INTEGER NOT NULL,
                    total_duplicate_records INTEGER NOT NULL,
                    total_invalid_records INTEGER NOT NULL,
                    requests_succeeded INTEGER NOT NULL,
                    requests_failed INTEGER NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )

    def get_existing_keys(self, symbol: str | None = None) -> frozenset[tuple[str, date]]:
        with self._connect() as conn:
            if symbol is None:
                rows = conn.execute("SELECT symbol, trading_date FROM daily_ohlcv").fetchall()
            else:
                rows = conn.execute(
                    "SELECT symbol, trading_date FROM daily_ohlcv WHERE symbol = ?",
                    (symbol.strip().upper(),),
                ).fetchall()
        return frozenset((sym, date.fromisoformat(day)) for sym, day in rows)

    def get_last_trading_date(self, symbol: str) -> date | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(trading_date) FROM daily_ohlcv WHERE symbol = ?",
                (symbol.strip().upper(),),
            ).fetchone()
        if not row or row[0] is None:
            return None
        return date.fromisoformat(row[0])

    def get_symbol_stats(self, symbol: str) -> StoredSymbolStats:
        canonical = symbol.strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*), MIN(trading_date), MAX(trading_date)
                FROM daily_ohlcv
                WHERE symbol = ?
                """,
                (canonical,),
            ).fetchone()
        count, first_day, last_day = row
        return StoredSymbolStats(
            symbol=canonical,
            record_count=int(count),
            first_date=date.fromisoformat(first_day) if first_day else None,
            last_date=date.fromisoformat(last_day) if last_day else None,
        )

    def load_records(self, symbol: str | None = None) -> tuple[IngestedOHLCVRecord, ...]:
        query = (
            "SELECT symbol, trading_date, open, high, low, close, volume, source, fetched_at, source_record_id "
            "FROM daily_ohlcv "
        )
        params: tuple[str, ...] = ()
        if symbol is not None:
            query += "WHERE symbol = ? "
            params = (symbol.strip().upper(),)
        query += "ORDER BY symbol ASC, trading_date ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return tuple(
            IngestedOHLCVRecord(
                symbol=row[0],
                trading_date=date.fromisoformat(row[1]),
                open=Decimal(row[2]),
                high=Decimal(row[3]),
                low=Decimal(row[4]),
                close=Decimal(row[5]),
                volume=Decimal(row[6]),
                source=row[7],
                fetched_at=datetime.fromisoformat(row[8]),
                source_record_id=row[9],
            )
            for row in rows
        )

    def insert_records(self, records: Sequence[IngestedOHLCVRecord]) -> WriteBatchResult:
        """Insert unique (symbol, trading_date) rows without overwriting or duplicating."""
        inserted = 0
        duplicates = 0
        with self._connect() as conn:
            for item in records:
                if not isinstance(item, IngestedOHLCVRecord):
                    raise TypeError("insert_records expects IngestedOHLCVRecord instances")
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO daily_ohlcv (
                        symbol, trading_date, open, high, low, close, volume,
                        source, fetched_at, source_record_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.symbol,
                        item.trading_date.isoformat(),
                        str(item.open),
                        str(item.high),
                        str(item.low),
                        str(item.close),
                        str(item.volume),
                        item.source,
                        item.fetched_at.astimezone(timezone.utc).isoformat(),
                        item.source_record_id,
                    ),
                )
                if cursor.rowcount == 1:
                    inserted += 1
                else:
                    duplicates += 1
        return WriteBatchResult(inserted_count=inserted, duplicate_count=duplicates)

    def write_raw_snapshot(
        self,
        run_id: str,
        symbol: str,
        raw_records: Sequence[RawMarketRecord],
    ) -> Path:
        """Write an immutable JSONL snapshot of raw records for a run and symbol."""
        run_dir = self.raw_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"{symbol.strip().upper()}.jsonl"
        if path.exists():
            raise ContractError(
                "RAW_SNAPSHOT_IMMUTABLE",
                f"Raw snapshot already exists for run {run_id} symbol {symbol}.",
            )
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for rec in raw_records:
                payload = {
                    "record_id": rec.record_id,
                    "schema_version": rec.schema_version,
                    "provenance": {
                        "provider_id": rec.provenance.provider_id,
                        "provider_name": rec.provenance.provider_name,
                        "source_record_id": rec.provenance.source_record_id,
                        "retrieved_at": rec.provenance.retrieved_at.astimezone(timezone.utc).isoformat(),
                        "available_at": (
                            rec.provenance.available_at.astimezone(timezone.utc).isoformat()
                            if rec.provenance.available_at is not None
                            else None
                        ),
                    },
                    "fields": _json_safe(rec.fields),
                }
                handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        return path

    def write_quarantine(
        self,
        run_id: str,
        quarantined_records: Sequence[QuarantinedIngestionRecord],
    ) -> Path | None:
        if not quarantined_records:
            return None
        path = self.quarantine_dir / f"{run_id}_quarantine.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in quarantined_records:
                handle.write(json.dumps(item.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        return path

    def export_csv_files(self, symbols: Sequence[str] | None = None) -> tuple[Path, dict[str, Path]]:
        """Export deterministic, deduplicated normalized CSV files for ML consumption."""
        all_records = self.load_records()
        combined_path = self.normalized_dir / "ohlcv_daily.csv"
        self._write_csv(combined_path, all_records)

        by_symbol: dict[str, list[IngestedOHLCVRecord]] = {}
        for rec in all_records:
            by_symbol.setdefault(rec.symbol, []).append(rec)

        target_symbols = sorted(
            set(by_symbol.keys()) | ({s.strip().upper() for s in symbols} if symbols else set())
        )
        per_symbol_paths: dict[str, Path] = {}
        for sym in target_symbols:
            rows = by_symbol.get(sym, [])
            if not rows:
                continue
            sym_path = self.by_symbol_dir / f"{sym}.csv"
            self._write_csv(sym_path, rows)
            per_symbol_paths[sym] = sym_path

        return combined_path, per_symbol_paths

    @staticmethod
    def _write_csv(path: Path, records: Sequence[IngestedOHLCVRecord]) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CANONICAL_CSV_COLUMNS)
            writer.writeheader()
            for item in records:
                writer.writerow(item.to_csv_row())
        tmp_path.replace(path)

    def record_run_report(self, report: IngestionReport) -> tuple[Path, Path]:
        report_json_text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
        report_md_text = report.to_markdown()

        json_path = self.manifests_dir / f"{report.run_id}_report.json"
        md_path = self.manifests_dir / f"{report.run_id}_report.md"
        latest_json = self.manifests_dir / "latest_report.json"
        latest_md = self.manifests_dir / "latest_report.md"

        json_path.write_text(report_json_text, encoding="utf-8")
        md_path.write_text(report_md_text, encoding="utf-8")
        latest_json.write_text(report_json_text, encoding="utf-8")
        latest_md.write_text(report_md_text, encoding="utf-8")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ingestion_runs (
                    run_id, mode, source, started_at, finished_at,
                    total_stored_records, total_fetched_records,
                    total_inserted_records, total_duplicate_records,
                    total_invalid_records, requests_succeeded, requests_failed,
                    report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_id,
                    report.mode,
                    report.source,
                    report.started_at.astimezone(timezone.utc).isoformat(),
                    report.finished_at.astimezone(timezone.utc).isoformat(),
                    report.total_stored_records,
                    report.total_fetched_records,
                    report.total_inserted_records,
                    report.total_duplicate_records,
                    report.total_invalid_records,
                    report.requests_succeeded,
                    report.requests_failed,
                    report_json_text,
                ),
            )
        return json_path, md_path


__all__ = ["StoredSymbolStats", "WriteBatchResult", "DNSEMarketStore"]
