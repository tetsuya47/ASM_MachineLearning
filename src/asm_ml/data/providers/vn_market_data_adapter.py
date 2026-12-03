"""Daily OHLCV adapter for the pinned ``vn-market-data`` package.

The adapter constructs exactly one package source (DNSE or Vietcap) and invokes
its explicit-date ``get_ohlcv`` method directly. It never calls the package's
cache-first facade or source fallback chain, so this boundary creates no SQLite
cache and cannot mix provider observations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from importlib import import_module
from math import isfinite
from typing import Callable, Protocol

from asm_ml.core.errors import (
    ContractError,
    ProviderError,
    ProviderUnavailableError,
)
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.providers import (
    DailyMarketRequest,
    MarketDataProvider,
    ProviderBatch,
    ProviderStatus,
)
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.config.loader import (
    IMPLEMENTED_VN_MARKET_DATA_PROVIDER_IDS,
    FoundationConfig,
    ProviderConfig,
)


VN_MARKET_DATA_VERSION = "0.4.1"
_SOURCE_TYPES = {
    "dnse": ("vn_market_data.sources.dnse", "DNSESource"),
    "vietcap": ("vn_market_data.sources.vietcap", "VietcapSource"),
}
_SOURCE_DISPLAY_NAMES = {"dnse": "DNSE", "vietcap": "Vietcap"}
_PROVIDER_SOURCES = {
    "dnse_vn_market_data": "dnse",
    "vietcap_vn_market_data": "vietcap",
}
_INSTRUMENT_TYPES = frozenset({"STOCK", "INDEX"})
_ML_RESEARCH_USE_CASE = "ml_research"
_FACTORY_TOKEN = object()


class _DailyOHLCVSource(Protocol):
    def get_ohlcv(
        self, symbol: str, start: str, end: str, *, is_index: bool = False
    ) -> Sequence[Mapping[str, object]]: ...


def _load_source(source_name: str) -> tuple[_DailyOHLCVSource, tuple[type[Exception], ...]]:
    """Load only the selected v0.4.1 source; never initialize its cache layer."""
    try:
        package = import_module("vn_market_data")
        version = getattr(package, "__version__", None)
        if version != VN_MARKET_DATA_VERSION:
            raise ProviderError(
                "VN_MARKET_DATA_VERSION_MISMATCH",
                "The configured vn-market-data version is not supported.",
                provider_id=f"{source_name}_vn_market_data",
            )
        module_name, class_name = _SOURCE_TYPES[source_name]
        source_type = getattr(import_module(module_name), class_name)
        unavailable_type = getattr(
            import_module("vn_market_data.sources.base"), "SourceUnavailable"
        )
        return source_type(), (unavailable_type,)
    except ProviderError:
        raise
    except (ImportError, AttributeError, TypeError):
        raise ProviderError(
            "VN_MARKET_DATA_DEPENDENCY_UNAVAILABLE",
            "The pinned vn-market-data source could not be loaded.",
            provider_id=f"{source_name}_vn_market_data",
        ) from None


def _decimal_or_none(value: object, field: str, *, provider_id: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ProviderError(
            "VN_MARKET_DATA_INVALID_RESPONSE",
            f"vn-market-data returned a non-numeric {field} value.",
            provider_id=provider_id,
        )
    if isinstance(value, float) and not isfinite(value):
        raise ProviderError(
            "VN_MARKET_DATA_INVALID_RESPONSE",
            f"vn-market-data returned a non-finite {field} value.",
            provider_id=provider_id,
        )
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ProviderError(
            "VN_MARKET_DATA_INVALID_RESPONSE",
            f"vn-market-data returned an invalid {field} value.",
            provider_id=provider_id,
        ) from None
    if not result.is_finite():
        raise ProviderError(
            "VN_MARKET_DATA_INVALID_RESPONSE",
            f"vn-market-data returned a non-finite {field} value.",
            provider_id=provider_id,
        )
    return result


class _VnMarketDataDailyProvider(MarketDataProvider):
    """Internal adapter. Obtain instances through the permission-gated factory."""

    def __init__(
        self,
        source_name: str,
        symbol_types: Mapping[str, str],
        *,
        source: _DailyOHLCVSource,
        source_unavailable_errors: tuple[type[Exception], ...],
        now_fn: Callable[[], datetime] | None = None,
        _factory_token: object | None = None,
        _config: FoundationConfig | None = None,
    ) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            raise ProviderError(
                "PROVIDER_FACTORY_REQUIRED",
                "Obtain this provider through the configured provider factory.",
                provider_id=f"{source_name}_vn_market_data",
            )
        if not isinstance(source_name, str) or source_name not in _SOURCE_TYPES:
            raise ValueError("source_name must be 'dnse' or 'vietcap'")
        authorization = _authorized_provider(_config)
        if _PROVIDER_SOURCES[authorization.provider_id] != source_name:
            _deny(authorization.provider_id, "PROVIDER_CONFIGURATION_INVALID", "The source does not match the authorized provider.")
        if not isinstance(symbol_types, Mapping) or not symbol_types:
            raise ValueError("symbol_types must be a non-empty explicit mapping")
        cleaned: dict[str, str] = {}
        for symbol, instrument_type in symbol_types.items():
            if (not isinstance(symbol, str) or not symbol or symbol != symbol.strip()
                    or symbol != symbol.upper()):
                raise ValueError("symbols must be non-empty canonical uppercase strings")
            if not isinstance(instrument_type, str) or instrument_type not in _INSTRUMENT_TYPES:
                raise ValueError("instrument type must be explicitly STOCK or INDEX")
            cleaned[symbol] = instrument_type
        if not isinstance(source_unavailable_errors, tuple) or any(
            not isinstance(error_type, type)
            or not issubclass(error_type, Exception)
            for error_type in source_unavailable_errors
        ):
            raise ValueError("source_unavailable_errors must contain exception types")

        if cleaned != _provider_symbol_types(_config):
            _deny(authorization.provider_id, "PROVIDER_UNIVERSE_INVALID", "The symbol mapping must match the configured universe.")
        self._source_name = source_name
        self._config = _config
        self._symbol_types = cleaned
        self._status = ProviderStatus.UNVERIFIED
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._source = source
        self._source_unavailable_errors = source_unavailable_errors

    @property
    def source_name(self) -> str:
        return self._source_name

    @property
    def provider_id(self) -> str:
        # The package endpoint is distinguished from the existing DNSE OpenAPI
        # adapter while retaining the selected upstream source identity.
        return f"{self.source_name}_vn_market_data"

    @property
    def status(self) -> ProviderStatus:
        return self._status

    def fetch_daily(self, request: DailyMarketRequest) -> ProviderBatch:
        authorization = _authorized_provider(self._config)
        if authorization.provider_id != self.provider_id:
            _deny(self.provider_id, "PROVIDER_CONFIGURATION_INVALID", "The source does not match the authorized provider.")
        if not isinstance(request, DailyMarketRequest):
            raise ContractError("INVALID_REQUEST", "An explicit DailyMarketRequest is required.")
        unknown = [symbol for symbol in request.tickers if symbol not in self._symbol_types]
        if unknown:
            raise ContractError(
                "INVALID_INSTRUMENT_TYPE",
                "Every requested symbol needs an explicit STOCK/INDEX mapping.",
                field="tickers",
            )

        self._status = ProviderStatus.UNVERIFIED
        retrieved_at = self._now_fn()
        if (not isinstance(retrieved_at, datetime)
                or retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None):
            raise ContractError("INVALID_TIMESTAMP", "retrieved_at must be timezone-aware.")

        records: list[RawMarketRecord] = []
        for symbol in request.tickers:
            try:
                rows = self._source.get_ohlcv(
                    symbol,
                    request.start_date.isoformat(),
                    request.end_date.isoformat(),
                    is_index=self._symbol_types[symbol] == "INDEX",
                )
            except self._source_unavailable_errors:
                self._status = ProviderStatus.UNAVAILABLE
                raise ProviderUnavailableError(provider_id=self.provider_id) from None
            except ProviderUnavailableError:
                self._status = ProviderStatus.UNAVAILABLE
                raise ProviderUnavailableError(provider_id=self.provider_id) from None

            if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
                raise ProviderError(
                    "VN_MARKET_DATA_INVALID_RESPONSE",
                    "vn-market-data returned an invalid daily row collection.",
                    provider_id=self.provider_id,
                )

            seen_dates: set[date] = set()
            for row in rows:
                if not isinstance(row, Mapping):
                    raise ProviderError(
                        "VN_MARKET_DATA_INVALID_RESPONSE",
                        "vn-market-data returned a daily row with an invalid shape.",
                        provider_id=self.provider_id,
                    )
                raw_date = row.get("date")
                if isinstance(raw_date, date) and not isinstance(raw_date, datetime):
                    trading_date = raw_date
                elif isinstance(raw_date, str):
                    try:
                        trading_date = date.fromisoformat(raw_date)
                    except ValueError:
                        raise ProviderError(
                            "VN_MARKET_DATA_INVALID_RESPONSE",
                            "vn-market-data returned an invalid trading date.",
                            provider_id=self.provider_id,
                        ) from None
                    if trading_date.isoformat() != raw_date:
                        raise ProviderError(
                            "VN_MARKET_DATA_INVALID_RESPONSE",
                            "vn-market-data returned a non-canonical trading date.",
                            provider_id=self.provider_id,
                        )
                else:
                    raise ProviderError(
                        "VN_MARKET_DATA_INVALID_RESPONSE",
                        "vn-market-data returned an invalid trading date.",
                        provider_id=self.provider_id,
                    )

                if not request.start_date <= trading_date <= request.end_date:
                    raise ProviderError(
                        "VN_MARKET_DATA_DATE_OUT_OF_RANGE",
                        "vn-market-data returned a row outside the requested dates.",
                        provider_id=self.provider_id,
                    )
                if trading_date in seen_dates:
                    raise ProviderError(
                        "VN_MARKET_DATA_DUPLICATE_DATE",
                        "vn-market-data returned a duplicate daily record.",
                        provider_id=self.provider_id,
                    )
                seen_dates.add(trading_date)

                if len(records) >= request.max_records:
                    raise ProviderError(
                        "VN_MARKET_DATA_RECORD_LIMIT_EXCEEDED",
                        "vn-market-data returned more records than the request limit.",
                        provider_id=self.provider_id,
                    )

                if any(row.get(field) is None for field in ("open", "high", "low", "close")):
                    raise ProviderError(
                        "VN_MARKET_DATA_MISSING_OHLC",
                        "vn-market-data returned a row missing required OHLC values.",
                        provider_id=self.provider_id,
                    )
                opening = _decimal_or_none(row.get("open"), "open", provider_id=self.provider_id)
                high = _decimal_or_none(row.get("high"), "high", provider_id=self.provider_id)
                low = _decimal_or_none(row.get("low"), "low", provider_id=self.provider_id)
                close = _decimal_or_none(row.get("close"), "close", provider_id=self.provider_id)
                volume = _decimal_or_none(row.get("volume"), "volume", provider_id=self.provider_id)
                if (
                    opening <= 0 or high <= 0 or low <= 0 or close <= 0
                    or not (low <= opening <= high and low <= close <= high)
                ):
                    raise ProviderError(
                        "VN_MARKET_DATA_INVALID_OHLC",
                        "vn-market-data returned inconsistent OHLC values.",
                        provider_id=self.provider_id,
                    )
                if volume is not None and volume < 0:
                    raise ProviderError(
                        "VN_MARKET_DATA_INVALID_VOLUME",
                        "vn-market-data returned a negative volume value.",
                        provider_id=self.provider_id,
                    )

                source_record_id = (
                    f"vn-market-data:{VN_MARKET_DATA_VERSION}:{self.source_name}:"
                    f"{symbol}:{trading_date.isoformat()}"
                )
                provenance = ProviderProvenance(
                    provider_id=self.provider_id,
                    provider_name=f"{_SOURCE_DISPLAY_NAMES[self.source_name]} via vn-market-data",
                    source_record_id=source_record_id,
                    retrieved_at=retrieved_at,
                )
                records.append(RawMarketRecord(
                    record_id=source_record_id,
                    fields={
                        "trading_date": trading_date,
                        "ticker": symbol,
                        "symbol": symbol,
                        "instrument_type": self._symbol_types[symbol],
                        "exchange": None,
                        "open": opening,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": volume,
                        "currency": None,
                        "adjustment_policy": "unknown",
                        "data_status": "unvalidated",
                        "source_adapter": f"vn-market-data@{VN_MARKET_DATA_VERSION}",
                    },
                    provenance=provenance,
                ))

        self._status = ProviderStatus.AVAILABLE
        return ProviderBatch(self.provider_id, self._status, tuple(records))


def _deny(provider_id: str, code: str, message: str) -> None:
    raise ProviderError(code, message, provider_id=provider_id)


def _provider_symbol_types(config: FoundationConfig) -> dict[str, str]:
    stocks = config.universe.stock_tickers
    indices = config.universe.market_indices
    symbols = stocks + indices
    if not stocks or not indices or len(symbols) != len(set(symbols)):
        _deny("vn_market_data", "PROVIDER_UNIVERSE_INVALID", "The configured provider universe is invalid.")
    if any(not isinstance(symbol, str) or not symbol or symbol != symbol.strip()
           or symbol != symbol.upper() for symbol in symbols):
        _deny("vn_market_data", "PROVIDER_UNIVERSE_INVALID", "The configured provider universe is invalid.")
    return {
        **{symbol: "STOCK" for symbol in stocks},
        **{symbol: "INDEX" for symbol in indices},
    }


def _authorized_provider(config: FoundationConfig | None) -> ProviderConfig:
    """Fail closed before source loading and again before every retrieval."""
    if not isinstance(config, FoundationConfig) or config.selection_policy is None:
        _deny("vn_market_data", "PROVIDER_CONFIGURATION_INVALID", "A provider registry configuration is required.")
    selected = config.selection_policy.selected_provider_id
    if selected is None:
        _deny("vn_market_data", "PROVIDER_NOT_SELECTED", "No market-data provider is explicitly selected.")
    if (selected not in IMPLEMENTED_VN_MARKET_DATA_PROVIDER_IDS
            or selected not in _PROVIDER_SOURCES):
        _deny(selected, "PROVIDER_ADAPTER_UNSUPPORTED", "The selected provider has no supported vn-market-data adapter.")

    matches = [item for item in config.sources if item.provider_id == selected]
    if not matches:
        _deny(selected, "PROVIDER_CONFIGURATION_MISSING", "The selected provider is absent from the provider registry.")
    if len(matches) != 1:
        _deny(selected, "PROVIDER_CONFIGURATION_INVALID", "The selected provider is ambiguous in the registry.")
    provider = matches[0]
    if provider.role != "candidate" or provider.required_for_asm is not False:
        _deny(selected, "PROVIDER_CONFIGURATION_INVALID", "The selected provider has an invalid registry role.")
    if provider.availability_status != "available":
        _deny(selected, "PROVIDER_UNAVAILABLE", "The selected provider is not verified as available.")
    if provider.verification_status != "verified" or provider.capabilities_verified is not True:
        _deny(selected, "PROVIDER_UNVERIFIED", "The selected provider capability is not verified.")
    if provider.access_status != "approved":
        _deny(selected, "PROVIDER_ACCESS_UNAPPROVED", "Provider data access is not approved.")
    if provider.permission_status != "approved":
        _deny(selected, "PROVIDER_PERMISSION_UNAPPROVED", "Provider data-use permission is not approved.")
    scopes = provider.permitted_use_cases
    evidence = provider.permission_evidence_ref
    if (not isinstance(scopes, tuple)
            or any(not isinstance(scope, str) or not scope.strip() or scope != scope.strip() for scope in scopes)
            or len(set(scopes)) != len(scopes)
            or _ML_RESEARCH_USE_CASE not in scopes
            or not isinstance(evidence, str) or not evidence.strip()):
        _deny(selected, "PROVIDER_PERMISSION_SCOPE_MISSING", "Permission evidence does not explicitly cover ML research.")
    if config.selection_policy.required_data_type not in provider.supported_data_types:
        _deny(selected, "PROVIDER_DATA_TYPE_UNSUPPORTED", "The selected provider does not declare the required data type.")
    if not {"STOCK", "INDEX"}.issubset(set(provider.supported_instruments or ())):
        _deny(selected, "PROVIDER_INSTRUMENTS_UNVERIFIED", "STOCK and INDEX support are not verified.")
    if "1D" not in set(provider.supported_intervals or ()):
        _deny(selected, "PROVIDER_INTERVAL_UNVERIFIED", "Daily data support is not verified.")
    if config.selection_policy.required_interval != "1d":
        _deny(selected, "PROVIDER_INTERVAL_UNVERIFIED", "The ASM request policy must use daily data.")
    if ((config.project.history_min_years, config.project.history_max_years) != (5, 5)
            or (config.selection_policy.history_min_years, config.selection_policy.history_max_years) != (5, 5)):
        _deny(selected, "PROVIDER_HISTORY_POLICY_INVALID", "The ASM history target must remain five years.")

    if provider.credential_mode == "none":
        if (provider.required_environment_variables
                or not isinstance(provider.credential_configuration_evidence_ref, str)
                or not provider.credential_configuration_evidence_ref.strip()):
            _deny(selected, "PROVIDER_CREDENTIAL_CONFIGURATION_INVALID", "The no-credential configuration lacks evidence.")
    elif provider.credential_mode == "environment":
        _deny(selected, "PROVIDER_CREDENTIAL_MODE_UNSUPPORTED", "This adapter cannot consume the configured credentials.")
    else:
        _deny(selected, "PROVIDER_CREDENTIAL_CONFIGURATION_UNKNOWN", "Provider credential configuration is unknown.")

    return provider


def create_vn_market_data_provider(
    config: FoundationConfig,
    *,
    now_fn: Callable[[], datetime] | None = None,
    _source_loader: Callable[
        [str], tuple[_DailyOHLCVSource, tuple[type[Exception], ...]]
    ] | None = None,
) -> MarketDataProvider:
    """Create the selected adapter only after explicit ML research approval.

    Permission metadata is a trusted configuration assertion, not independent
    proof of provider terms. The adapter rechecks this snapshot on each fetch.
    Credentialed modes are unsupported and rejected without reading secrets.
    The private loader hook is reserved for isolated synthetic tests.
    """
    provider = _authorized_provider(config)
    selected = provider.provider_id
    symbol_types = _provider_symbol_types(config)
    source_name = _PROVIDER_SOURCES[selected]
    try:
        source, unavailable_errors = (_source_loader or _load_source)(source_name)
    except ProviderError:
        raise
    except Exception:
        _deny(selected, "PROVIDER_ADAPTER_INITIALIZATION_FAILED", "The selected provider adapter could not be initialized.")
    return _VnMarketDataDailyProvider(
        source_name,
        symbol_types,
        source=source,
        source_unavailable_errors=unavailable_errors,
        now_fn=now_fn,
        _factory_token=_FACTORY_TOKEN,
        _config=config,
    )


__all__ = ["VN_MARKET_DATA_VERSION", "create_vn_market_data_provider"]
