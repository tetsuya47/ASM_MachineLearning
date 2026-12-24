"""DNSE real daily OHLCV ingestion pipeline.

Reuses the existing DNSE authentication, bounded HTTP client, and provider
adapter without modifying ML modules, frontend, or locked data/processed paths.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import logging
from pathlib import Path
import uuid

from asm_ml.config import load_config
from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.ingestion.models import (
    IngestionReport,
    QuarantinedIngestionRecord,
    SymbolIngestionSummary,
)
from asm_ml.data.ingestion.normalizer import normalize_records
from asm_ml.data.ingestion.storage import DNSEMarketStore
from asm_ml.data.providers.contracts import DailyMarketRequest
from asm_ml.data.providers.dnse_adapter import DNSEDailyMarketProvider
from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.providers.dnse_http import (
    DEFAULT_LOCAL_MINIMUM_INTERVAL_SECONDS,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    DNSEHttpClient,
    Transport,
    _stdlib_transport,
)


logger = logging.getLogger(__name__)
_MARKET_TZ = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")
DEFAULT_STOCK_SYMBOLS = (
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
DEFAULT_INDEX_SYMBOLS = (
    "VNINDEX",
    "VN30",
    "VN100",
    "HNXINDEX",
    "HNX30",
    "HNXUPCOMINDEX",
)
# Documented DNSE OpenAPI index aliases from configs/data_sources.yaml
DNSE_INDEX_ALIASES: dict[str, str] = {
    "HNXINDEX": "HNX",
    "HNXUPCOMINDEX": "UPCOM",
}


def load_market_index_symbols(config_dir: str | Path) -> tuple[str, ...]:
    """Read the 6 market context indices from configs/universe.yaml."""
    config = load_config(config_dir)
    return tuple(config.universe.market_indices)


def compute_history_start_date(end_date: date, years: int = 5) -> date:
    """Compute inclusive calendar anniversary date `years` before `end_date`."""
    if type(end_date) is not date:
        raise ValueError("end_date must be a date")
    if type(years) is not int or years < 1 or years > 30:
        raise ValueError("years must be an integer between 1 and 30")
    target_year = end_date.year - years
    try:
        return end_date.replace(year=target_year)
    except ValueError:
        return date(target_year, 2, 28)


def load_target_stock_symbols(config_dir: str | Path) -> tuple[str, ...]:
    """Read the approved 10 prediction target stocks from configs/universe.yaml."""
    config = load_config(config_dir)
    return tuple(sorted(config.universe.stock_tickers))


def _iter_date_chunks(
    start_date: date,
    end_date: date,
    chunk_days: int | None,
) -> list[tuple[date, date]]:
    if chunk_days is None:
        return [(start_date, end_date)]
    if type(chunk_days) is not int or chunk_days < 1:
        raise ValueError("chunk_days must be a positive integer or None")
    chunks: list[tuple[date, date]] = []
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(end_date, cursor + timedelta(days=chunk_days - 1))
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


@dataclass
class HttpRequestCounters:
    succeeded: int = 0
    failed: int = 0

    def snapshot(self) -> tuple[int, int]:
        return self.succeeded, self.failed


class TrackedDNSEHttpClient(DNSEHttpClient):
    """DNSEHttpClient subclass that counts HTTP transport successes and failures."""

    def __init__(
        self,
        credentials: DNSECredentials | None = None,
        *,
        transport: Transport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_retries: int = DEFAULT_MAX_RETRIES,
        local_minimum_interval_seconds: float = DEFAULT_LOCAL_MINIMUM_INTERVAL_SECONDS,
        max_retry_delay_seconds: float = 8.0,
        api_version: str = "2026-07-23",
        now_fn: Callable[[], datetime] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.counters = HttpRequestCounters()
        base_transport = transport or _stdlib_transport

        def counting_transport(url, headers, timeout, max_bytes):
            try:
                status, response_headers, body = base_transport(url, headers, timeout, max_bytes)
            except Exception:
                self.counters.failed += 1
                raise
            if isinstance(status, int) and 200 <= status < 300:
                self.counters.succeeded += 1
            else:
                self.counters.failed += 1
            return status, response_headers, body

        super().__init__(
            credentials=credentials,
            transport=counting_transport,
            timeout_seconds=timeout_seconds,
            max_response_bytes=max_response_bytes,
            max_retries=max_retries,
            local_minimum_interval_seconds=local_minimum_interval_seconds,
            max_retry_delay_seconds=max_retry_delay_seconds,
            api_version=api_version,
            now_fn=now_fn,
            monotonic_fn=monotonic_fn,
            sleep_fn=sleep_fn,
        )


@dataclass(frozen=True, slots=True)
class DNSEIngestionConfig:
    """Explicit runtime configuration for DNSE daily OHLCV ingestion."""

    symbols: tuple[str, ...] = DEFAULT_STOCK_SYMBOLS
    symbol_types: tuple[tuple[str, str], ...] | None = None
    symbol_aliases: tuple[tuple[str, str], ...] | None = None
    mode: str = "full"
    history_years: int = 5
    start_date: date | None = None
    end_date: date | None = None
    max_records_per_symbol: int = 20_000
    max_pages_per_request: int = 100
    chunk_days: int | None = None
    incremental_overlap_days: int = 0
    abort_on_auth_failure: bool = True

    def __post_init__(self) -> None:
        if not self.symbols:
            raise ContractError("INVALID_CONFIG", "At least one stock symbol is required.", field="symbols")
        cleaned = tuple(s.strip().upper() for s in self.symbols)
        if any(not s for s in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ContractError("INVALID_CONFIG", "Symbols must be unique non-empty uppercase strings.", field="symbols")
        object.__setattr__(self, "symbols", cleaned)
        if self.mode not in {"full", "incremental"}:
            raise ContractError("INVALID_CONFIG", "mode must be 'full' or 'incremental'.", field="mode")
        if type(self.history_years) is not int or not 1 <= self.history_years <= 30:
            raise ContractError("INVALID_CONFIG", "history_years must be between 1 and 30.", field="history_years")
        if type(self.max_records_per_symbol) is not int or not 1 <= self.max_records_per_symbol <= 100_000:
            raise ContractError(
                "INVALID_CONFIG",
                "max_records_per_symbol must be between 1 and 100000.",
                field="max_records_per_symbol",
            )
        if type(self.max_pages_per_request) is not int or not 1 <= self.max_pages_per_request <= 1000:
            raise ContractError(
                "INVALID_CONFIG",
                "max_pages_per_request must be between 1 and 1000.",
                field="max_pages_per_request",
            )
        if type(self.incremental_overlap_days) is not int or self.incremental_overlap_days < 0:
            raise ContractError(
                "INVALID_CONFIG",
                "incremental_overlap_days must be a non-negative integer.",
                field="incremental_overlap_days",
            )
        if self.start_date is not None and self.end_date is not None and self.start_date > self.end_date:
            raise ContractError("INVALID_CONFIG", "start_date must not follow end_date.")


class DNSEIngestionPipeline:
    """Orchestrates real DNSE OHLCV fetching, normalization, dedup, and storage."""

    def __init__(
        self,
        store: DNSEMarketStore,
        *,
        client: TrackedDNSEHttpClient | DNSEHttpClient | None = None,
        credentials: DNSECredentials | None = None,
        provider_factory: Callable[[dict[str, str], DNSEHttpClient, int], DNSEDailyMarketProvider] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if client is not None and credentials is not None:
            raise ValueError("Provide either client or credentials, not both.")
        self.store = store
        self._client = client
        self._credentials = credentials
        self._provider_factory = provider_factory
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def _get_client(self) -> DNSEHttpClient:
        if self._client is None:
            self._client = TrackedDNSEHttpClient(credentials=self._credentials)
        return self._client

    def _request_counts(self, client: DNSEHttpClient) -> tuple[int, int]:
        counters = getattr(client, "counters", None)
        if isinstance(counters, HttpRequestCounters):
            return counters.snapshot()
        return 0, 0

    def _build_provider(
        self,
        api_symbol: str,
        instrument_type: str,
        client: DNSEHttpClient,
        max_pages: int,
    ) -> DNSEDailyMarketProvider:
        symbol_types = {api_symbol: instrument_type}
        if self._provider_factory is not None:
            return self._provider_factory(symbol_types, client, max_pages)
        return DNSEDailyMarketProvider(
            symbol_types,
            client=client,
            max_pages=max_pages,
            now_fn=self._now_fn,
        )

    def run(self, config: DNSEIngestionConfig | None = None) -> IngestionReport:
        cfg = config or DNSEIngestionConfig()
        started_at = self._now_fn().astimezone(timezone.utc)
        market_today = started_at.astimezone(_MARKET_TZ).date()
        end_date = cfg.end_date or market_today
        start_date = cfg.start_date or compute_history_start_date(end_date, cfg.history_years)
        if start_date > end_date:
            raise ContractError("INVALID_CONFIG", "Computed start_date follows end_date.")

        run_id = f"dnse_{started_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        logger.info(
            "Starting DNSE ingestion run_id=%s mode=%s symbols=%d window=%s..%s",
            run_id,
            cfg.mode,
            len(cfg.symbols),
            start_date.isoformat(),
            end_date.isoformat(),
        )

        client = self._get_client()
        summaries: list[SymbolIngestionSummary] = []
        all_quarantined: list[QuarantinedIngestionRecord] = []
        notes: list[str] = []
        auth_aborted = False
        type_map = dict(cfg.symbol_types or ())
        alias_map = dict(DNSE_INDEX_ALIASES)
        if cfg.symbol_aliases:
            alias_map.update(dict(cfg.symbol_aliases))

        for symbol in cfg.symbols:
            if auth_aborted:
                stats = self.store.get_symbol_stats(symbol)
                summaries.append(
                    SymbolIngestionSummary(
                        symbol=symbol,
                        status="ABORTED_AUTH_ERROR",
                        fetched_records=0,
                        valid_records=0,
                        inserted_records=0,
                        duplicate_records=0,
                        invalid_records=0,
                        stored_records=stats.record_count,
                        first_date=stats.first_date,
                        last_date=stats.last_date,
                        requested_start=None,
                        requested_end=None,
                        requests_succeeded=0,
                        requests_failed=0,
                        error_code="DNSE_AUTHENTICATION_FAILED",
                        error_message="Skipped after authentication failure on an earlier symbol.",
                    )
                )
                continue

            before_ok, before_fail = self._request_counts(client)
            existing_last = self.store.get_last_trading_date(symbol) if cfg.mode == "incremental" else None

            if cfg.mode == "incremental" and existing_last is not None:
                if cfg.incremental_overlap_days > 0:
                    fetch_start = max(start_date, existing_last - timedelta(days=cfg.incremental_overlap_days))
                else:
                    fetch_start = existing_last + timedelta(days=1)
            else:
                fetch_start = start_date

            if fetch_start > end_date:
                stats = self.store.get_symbol_stats(symbol)
                logger.info(
                    "Symbol=%s status=UP_TO_DATE stored=%d last_date=%s",
                    symbol,
                    stats.record_count,
                    stats.last_date.isoformat() if stats.last_date else "N/A",
                )
                summaries.append(
                    SymbolIngestionSummary(
                        symbol=symbol,
                        status="UP_TO_DATE",
                        fetched_records=0,
                        valid_records=0,
                        inserted_records=0,
                        duplicate_records=0,
                        invalid_records=0,
                        stored_records=stats.record_count,
                        first_date=stats.first_date,
                        last_date=stats.last_date,
                        requested_start=fetch_start,
                        requested_end=end_date,
                        requests_succeeded=0,
                        requests_failed=0,
                    )
                )
                continue

            instrument_type = type_map.get(
                symbol, "INDEX" if symbol in DEFAULT_INDEX_SYMBOLS else "STOCK"
            )
            api_symbol = alias_map.get(symbol, symbol) if instrument_type == "INDEX" else symbol
            provider = self._build_provider(api_symbol, instrument_type, client, cfg.max_pages_per_request)
            chunks = _iter_date_chunks(fetch_start, end_date, cfg.chunk_days)
            fetched_raw: list[RawMarketRecord] = []
            error_code: str | None = None
            error_message: str | None = None

            logger.info(
                "Fetching symbol=%s api_symbol=%s type=%s window=%s..%s chunks=%d",
                symbol,
                api_symbol,
                instrument_type,
                fetch_start.isoformat(),
                end_date.isoformat(),
                len(chunks),
            )
            try:
                for chunk_start, chunk_end in chunks:
                    remaining = cfg.max_records_per_symbol - len(fetched_raw)
                    if remaining <= 0:
                        raise ProviderError(
                            "DNSE_RECORD_LIMIT_EXCEEDED",
                            "Symbol record budget exceeded.",
                            provider_id="dnse",
                        )
                    batch = provider.fetch_daily(
                        DailyMarketRequest(
                            tickers=(api_symbol,),
                            start_date=chunk_start,
                            end_date=chunk_end,
                            max_records=remaining,
                        )
                    )
                    if api_symbol != symbol:
                        for rec in batch.records:
                            remapped_fields = dict(rec.fields)
                            remapped_fields["symbol"] = symbol
                            remapped_fields["ticker"] = symbol
                            remapped_fields["source_symbol"] = api_symbol
                            fetched_raw.append(
                                RawMarketRecord(
                                    record_id=rec.record_id,
                                    fields=remapped_fields,
                                    provenance=rec.provenance,
                                    schema_version=rec.schema_version,
                                )
                            )
                    else:
                        fetched_raw.extend(batch.records)
            except ProviderError as exc:
                error_code = exc.code
                error_message = exc.message
                logger.error("Symbol=%s failed code=%s message=%s", symbol, error_code, error_message)
                if cfg.abort_on_auth_failure and error_code == "DNSE_AUTHENTICATION_FAILED":
                    auth_aborted = True
            except Exception:
                error_code = "UNEXPECTED_INGESTION_ERROR"
                error_message = "Unexpected error during DNSE ingestion."
                logger.exception("Symbol=%s encountered unexpected error", symbol)

            after_ok, after_fail = self._request_counts(client)
            sym_ok = after_ok - before_ok
            sym_fail = after_fail - before_fail

            if error_code is not None:
                stats = self.store.get_symbol_stats(symbol)
                summaries.append(
                    SymbolIngestionSummary(
                        symbol=symbol,
                        status="FAILED",
                        fetched_records=len(fetched_raw),
                        valid_records=0,
                        inserted_records=0,
                        duplicate_records=0,
                        invalid_records=0,
                        stored_records=stats.record_count,
                        first_date=stats.first_date,
                        last_date=stats.last_date,
                        requested_start=fetch_start,
                        requested_end=end_date,
                        requests_succeeded=sym_ok,
                        requests_failed=sym_fail,
                        error_code=error_code,
                        error_message=error_message,
                    )
                )
                continue

            if fetched_raw:
                self.store.write_raw_snapshot(run_id, symbol, fetched_raw)

            existing_keys = self.store.get_existing_keys(symbol)
            norm = normalize_records(
                fetched_raw,
                allowed_symbols=frozenset({symbol}),
                existing_keys=existing_keys,
                as_of_market_date=max(market_today, end_date),
            )
            all_quarantined.extend(norm.quarantined_records)

            write_result = self.store.insert_records(norm.valid_records)
            total_dups = norm.duplicate_count + write_result.duplicate_count
            stats = self.store.get_symbol_stats(symbol)

            if stats.record_count == 0 and len(fetched_raw) == 0:
                status = "NO_DATA"
            elif cfg.mode == "incremental" and len(fetched_raw) == 0:
                status = "UP_TO_DATE"
            else:
                status = "SUCCESS"

            logger.info(
                "Symbol=%s status=%s fetched=%d valid=%d inserted=%d duplicates=%d invalid=%d stored=%d span=%s..%s",
                symbol,
                status,
                len(fetched_raw),
                len(norm.valid_records),
                write_result.inserted_count,
                total_dups,
                norm.invalid_count,
                stats.record_count,
                stats.first_date.isoformat() if stats.first_date else "N/A",
                stats.last_date.isoformat() if stats.last_date else "N/A",
            )
            summaries.append(
                SymbolIngestionSummary(
                    symbol=symbol,
                    status=status,
                    fetched_records=len(fetched_raw),
                    valid_records=len(norm.valid_records),
                    inserted_records=write_result.inserted_count,
                    duplicate_records=total_dups,
                    invalid_records=norm.invalid_count,
                    stored_records=stats.record_count,
                    first_date=stats.first_date,
                    last_date=stats.last_date,
                    requested_start=fetch_start,
                    requested_end=end_date,
                    requests_succeeded=sym_ok,
                    requests_failed=sym_fail,
                )
            )

        self.store.write_quarantine(run_id, all_quarantined)
        self.store.export_csv_files(cfg.symbols)

        finished_at = self._now_fn().astimezone(timezone.utc)
        first_dates = [item.first_date for item in summaries if item.first_date is not None]
        last_dates = [item.last_date for item in summaries if item.last_date is not None]
        failed_symbols = tuple(
            item.symbol for item in summaries if item.status in {"FAILED", "ABORTED_AUTH_ERROR"}
        )
        missing_symbols = tuple(item.symbol for item in summaries if item.stored_records == 0)

        if any(item.first_date and (item.first_date - start_date).days > 14 for item in summaries):
            notes.append(
                "One or more symbols start more than 14 calendar days after the requested 5-year start date; "
                "this reflects actual DNSE API historical availability."
            )

        report = IngestionReport(
            run_id=run_id,
            mode=cfg.mode,
            source="dnse",
            started_at=started_at,
            finished_at=finished_at,
            target_start_date=start_date,
            target_end_date=end_date,
            symbols=tuple(summaries),
            total_stored_records=sum(item.stored_records for item in summaries),
            total_fetched_records=sum(item.fetched_records for item in summaries),
            total_inserted_records=sum(item.inserted_records for item in summaries),
            total_duplicate_records=sum(item.duplicate_records for item in summaries),
            total_invalid_records=sum(item.invalid_records for item in summaries),
            requests_succeeded=sum(item.requests_succeeded for item in summaries),
            requests_failed=sum(item.requests_failed for item in summaries),
            failed_symbols=failed_symbols,
            missing_symbols=missing_symbols,
            overall_first_date=min(first_dates) if first_dates else None,
            overall_last_date=max(last_dates) if last_dates else None,
            storage_dir=str(self.store.base_dir),
            notes=tuple(notes),
        )
        self.store.record_run_report(report)
        return report


__all__ = [
    "DEFAULT_STOCK_SYMBOLS",
    "DEFAULT_INDEX_SYMBOLS",
    "DNSE_INDEX_ALIASES",
    "compute_history_start_date",
    "load_target_stock_symbols",
    "load_market_index_symbols",
    "HttpRequestCounters",
    "TrackedDNSEHttpClient",
    "DNSEIngestionConfig",
    "DNSEIngestionPipeline",
]
