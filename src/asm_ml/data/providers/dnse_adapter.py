"""DNSE daily OHLC provider adapter (raw v1 only until metadata is verified).

This adapter never infers exchange, currency, adjustment policy, or instrument
type. The caller supplies STOCK/INDEX mappings from configuration/evidence.
Endpoint: https://developers.dnse.com.vn/docs/dnse/get-ohlc-history/ .
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Callable, Mapping
from urllib.parse import urlencode

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.providers.contracts import (
    DailyMarketRequest,
    MarketDataProvider,
    ProviderBatch,
    ProviderStatus,
)
from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.providers.dnse_http import DNSE_API_ORIGIN, DNSEHttpClient
from asm_ml.data.provenance import ProviderProvenance


DNSE_OHLC_PATH = "/price/ohlc"
DNSE_DAILY_RESOLUTION = "1D"
DNSE_SUPPORTED_INSTRUMENT_TYPES = frozenset({"STOCK", "INDEX"})
_MARKET_TIMEZONE = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")


def daily_date_bounds(start_date: date, end_date: date) -> tuple[int, int]:
    """Convert inclusive Vietnam market calendar dates to Unix-second bounds."""
    for name, value in (("start_date", start_date), ("end_date", end_date)):
        if not isinstance(value, date) or isinstance(value, datetime):
            raise ValueError(f"{name} must be a date")
    if start_date > end_date:
        raise ValueError("start_date must not follow end_date")
    start = datetime.combine(start_date, time.min, tzinfo=_MARKET_TIMEZONE)
    end = datetime.combine(end_date, time.max, tzinfo=_MARKET_TIMEZONE).replace(microsecond=0)
    return int(start.timestamp()), int(end.timestamp())


def _number(value: object, field: str, *, allow_zero: bool) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is not numeric.",
            provider_id="dnse",
        )
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is not numeric.",
            provider_id="dnse",
        ) from None
    if not number.is_finite() or (number < 0 if allow_zero else number <= 0):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is outside its valid range.",
            provider_id="dnse",
        )
    return number


def _timestamp_seconds(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is not a Unix timestamp.",
            provider_id="dnse",
        )
    if isinstance(value, float) and (not isfinite(value) or not value.is_integer()):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is not an integer Unix timestamp.",
            provider_id="dnse",
        )
    try:
        timestamp = int(value)
    except (ValueError, OverflowError):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is invalid.",
            provider_id="dnse",
        ) from None
    if timestamp <= 0 or (isinstance(value, Decimal) and value != timestamp):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", f"DNSE OHLC field {field} is invalid.",
            provider_id="dnse",
        )
    return timestamp


def _next_time(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", "DNSE pagination cursor is invalid.", provider_id="dnse"
        )
    if isinstance(value, float) and (not isfinite(value) or not value.is_integer()):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", "DNSE pagination cursor is invalid.", provider_id="dnse"
        )
    try:
        cursor = int(value)
    except (ValueError, OverflowError):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", "DNSE pagination cursor is invalid.", provider_id="dnse"
        ) from None
    if cursor < 0 or (isinstance(value, Decimal) and value != cursor):
        raise ProviderError(
            "DNSE_INVALID_RESPONSE", "DNSE pagination cursor is invalid.", provider_id="dnse"
        )
    return cursor


class DNSEDailyMarketProvider(MarketDataProvider):
    """Permission-aware boundary for daily DNSE OHLC requests.

    `symbol_types` must be supplied explicitly from the selected provider
    configuration/evidence, with values `STOCK` or `INDEX`. This class does
    not own or duplicate the project universe. Raw records retain unresolved
    currency/exchange/adjustment metadata and are not acceptance-normalized.
    """

    def __init__(
        self,
        symbol_types: Mapping[str, str],
        *,
        client: DNSEHttpClient | None = None,
        credentials: DNSECredentials | None = None,
        max_pages: int = 100,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(symbol_types, Mapping) or not symbol_types:
            raise ValueError("symbol_types must be a non-empty explicit mapping")
        cleaned: dict[str, str] = {}
        for symbol, instrument_type in symbol_types.items():
            if (not isinstance(symbol, str) or not symbol
                    or symbol != symbol.strip() or symbol != symbol.upper()):
                raise ValueError("symbols must be non-empty canonical uppercase strings")
            if instrument_type not in DNSE_SUPPORTED_INSTRUMENT_TYPES:
                raise ValueError("instrument type must be explicitly STOCK or INDEX")
            cleaned[symbol] = instrument_type
        if type(max_pages) is not int or not 1 <= max_pages <= 1000:
            raise ValueError("max_pages must be between 1 and 1000")
        if client is not None and credentials is not None:
            raise ValueError("provide either an authenticated client or credentials, not both")
        self._symbol_types = cleaned
        self._client = client
        self._credentials = credentials
        self.max_pages = max_pages
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._status = ProviderStatus.UNVERIFIED

    @property
    def provider_id(self) -> str:
        return "dnse"

    @property
    def status(self) -> ProviderStatus:
        """Reachability state; it never means permission/coverage is verified."""
        return self._status

    @property
    def verification_status(self) -> str:
        """API code presence does not verify DNSE permissions or coverage."""
        return "unverified"

    def _http_client(self) -> DNSEHttpClient:
        if self._client is None:
            self._client = DNSEHttpClient(credentials=self._credentials)
        return self._client

    @staticmethod
    def _request_url(symbol: str, instrument_type: str, start: int, end: int) -> tuple[str, str]:
        query = urlencode((
            ("symbol", symbol),
            ("type", instrument_type),
            ("resolution", DNSE_DAILY_RESOLUTION),
            ("from", str(start)),
            ("to", str(end)),
        ))
        target = DNSE_OHLC_PATH + "?" + query
        return DNSE_API_ORIGIN + target, target

    @staticmethod
    def _parse_page(payload: object) -> tuple[list[tuple[int, Decimal, Decimal, Decimal, Decimal, Decimal]], int]:
        if not isinstance(payload, Mapping):
            raise ProviderError(
                "DNSE_INVALID_RESPONSE", "DNSE OHLC response must be a JSON object.",
                provider_id="dnse",
            )
        required = ("t", "o", "h", "l", "c", "v")
        columns = {field: payload.get(field) for field in required}
        if any(not isinstance(column, list) for column in columns.values()):
            raise ProviderError(
                "DNSE_INVALID_RESPONSE", "DNSE OHLC response is missing a required array.",
                provider_id="dnse",
            )
        lengths = {len(column) for column in columns.values()}
        if len(lengths) != 1:
            raise ProviderError(
                "DNSE_INVALID_RESPONSE", "DNSE OHLC arrays have inconsistent lengths.",
                provider_id="dnse",
            )
        rows = []
        for index in range(len(columns["t"])):
            timestamp = _timestamp_seconds(columns["t"][index], "t")
            opening = _number(columns["o"][index], "o", allow_zero=False)
            high = _number(columns["h"][index], "h", allow_zero=False)
            low = _number(columns["l"][index], "l", allow_zero=False)
            close = _number(columns["c"][index], "c", allow_zero=False)
            volume = _number(columns["v"][index], "v", allow_zero=True)
            if not (low <= opening <= high and low <= close <= high):
                raise ProviderError(
                    "DNSE_INVALID_OHLC", "DNSE OHLC values violate price relationships.",
                    provider_id="dnse",
                )
            rows.append((timestamp, opening, high, low, close, volume))
        if "nextTime" not in payload:
            raise ProviderError(
                "DNSE_INVALID_RESPONSE",
                "DNSE OHLC response is missing its required nextTime cursor.",
                provider_id="dnse",
            )
        cursor = _next_time(payload["nextTime"])
        return rows, cursor

    def _fetch_symbol(
        self,
        symbol: str,
        instrument_type: str,
        request: DailyMarketRequest,
        retrieved_at: datetime,
        record_limit: int,
    ) -> list[RawMarketRecord]:
        start, end = daily_date_bounds(request.start_date, request.end_date)
        cursor = start
        seen_timestamps: set[int] = set()
        output: list[RawMarketRecord] = []
        client = self._http_client()

        for page_number in range(self.max_pages):
            url, target = self._request_url(symbol, instrument_type, cursor, end)
            rows, next_cursor = self._parse_page(client.get_json(url, target))
            for row in rows:
                timestamp, opening, high, low, close, volume = row
                if not start <= timestamp <= end:
                    raise ProviderError(
                        "DNSE_TIMESTAMP_OUT_OF_RANGE",
                        "DNSE returned a candle outside the requested date range.",
                        provider_id="dnse",
                    )
                if timestamp in seen_timestamps:
                    raise ProviderError(
                        "DNSE_PAGINATION_OVERLAP",
                        "DNSE pagination returned a duplicate candle timestamp.",
                        provider_id="dnse",
                    )
                seen_timestamps.add(timestamp)
                if len(output) + 1 > record_limit:
                    raise ProviderError(
                        "DNSE_RECORD_LIMIT_EXCEEDED",
                        "DNSE response exceeds the explicit record limit.",
                        provider_id="dnse",
                    )
                try:
                    trading_date = datetime.fromtimestamp(
                        timestamp, tz=timezone.utc
                    ).astimezone(_MARKET_TIMEZONE).date()
                except (OverflowError, OSError, ValueError):
                    raise ProviderError(
                        "DNSE_INVALID_RESPONSE", "DNSE candle timestamp is invalid.",
                        provider_id="dnse",
                    ) from None
                source_record_id = f"{instrument_type}:{symbol}:{timestamp}"
                provenance = ProviderProvenance(
                    provider_id=self.provider_id,
                    provider_name="DNSE",
                    source_record_id=source_record_id,
                    retrieved_at=retrieved_at,
                )
                output.append(RawMarketRecord(
                    record_id=f"dnse:{source_record_id}",
                    fields={
                        "trading_date": trading_date,
                        "ticker": symbol,
                        "symbol": symbol,
                        "instrument_type": instrument_type,
                        "exchange": None,
                        "open": opening,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": volume,
                        "currency": None,
                        "adjustment_policy": "unknown",
                        "data_status": "unvalidated",
                    },
                    provenance=provenance,
                ))

            if next_cursor == 0 or (not rows and next_cursor == cursor):
                return output
            last_timestamp = rows[-1][0] if rows else cursor - 1
            if next_cursor <= cursor or next_cursor <= last_timestamp or next_cursor > end:
                raise ProviderError(
                    "DNSE_PAGINATION_INVALID",
                    "DNSE pagination cursor did not advance within the requested range.",
                    provider_id="dnse",
                )
            if page_number + 1 >= self.max_pages:
                break
            cursor = next_cursor

        raise ProviderError(
            "DNSE_PAGINATION_LIMIT_EXCEEDED",
            "DNSE response requires more pages than the configured limit.",
            provider_id="dnse",
        )

    def fetch_daily(self, request: DailyMarketRequest) -> ProviderBatch:
        if not isinstance(request, DailyMarketRequest):
            raise ContractError("INVALID_REQUEST", "An explicit DailyMarketRequest is required.")
        unknown = [symbol for symbol in request.tickers if symbol not in self._symbol_types]
        if unknown:
            raise ContractError(
                "INVALID_INSTRUMENT_TYPE",
                "Every requested symbol needs an explicit STOCK/INDEX mapping.",
                field="tickers",
            )
        retrieved_at = self._now_fn()
        if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
            raise ContractError("INVALID_TIMESTAMP", "retrieved_at must be timezone-aware.")

        records: list[RawMarketRecord] = []
        for symbol in request.tickers:
            remaining = request.max_records - len(records)
            if remaining <= 0:
                raise ProviderError(
                    "DNSE_RECORD_LIMIT_EXCEEDED",
                    "DNSE request exceeded the total explicit record limit.",
                    provider_id="dnse",
                )
            symbol_records = self._fetch_symbol(
                symbol, self._symbol_types[symbol], request, retrieved_at, remaining
            )
            records.extend(symbol_records)
        self._status = ProviderStatus.AVAILABLE
        return ProviderBatch(self.provider_id, ProviderStatus.AVAILABLE, tuple(records))


__all__ = [
    "DNSE_OHLC_PATH", "DNSE_DAILY_RESOLUTION", "DNSE_SUPPORTED_INSTRUMENT_TYPES",
    "daily_date_bounds", "DNSEDailyMarketProvider",
]
