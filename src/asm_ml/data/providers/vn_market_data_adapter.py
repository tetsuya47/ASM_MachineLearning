"""Daily OHLCV adapter for the pinned ``vn-market-data`` package.

The adapter constructs exactly one package source (DNSE or Vietcap) and invokes
its explicit-date ``get_ohlcv`` method directly. It never calls the package's
cache-first facade or source fallback chain, so this boundary creates no SQLite
cache and cannot mix provider observations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from importlib import import_module  # Retained compatibility seam; never used for provider loading.
from math import isfinite
from typing import Callable, Protocol

from asm_ml.core.errors import (
    ContractError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.providers.contracts import (
    DailyMarketRequest,
    DailyRequestScope,
    DailySourcePage,
    MarketDataProvider,
    ProviderBatch,
    ProviderStatus,
    RetrievalLimits,
)
from asm_ml.data.providers.vn_market_data import (
    DNSESource as _VendoredDNSESource,
    HttpTransport,
    ResponseTooLargeError,
    SourceUnavailable as _VendoredSourceUnavailable,
    TransportCancelledError,
    TransportDeadlineUnsupportedError,
    TransportError,
    TransportTimeoutError,
    VietcapSource as _VendoredVietcapSource,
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


def _raw_market_record(row, *, source_name, symbol, instrument_type, retrieved_at,
                       ordinal, start_date, end_date):
    """Bind the untouched source row before validation or unit conversion.

    The date is an explicitly recorded projection; the original timestamp/body,
    cells, missingness and order remain in source evidence. No price/volume
    coercion or acceptance decision belongs to this adapter.
    """
    provider_id = f"{source_name}_vn_market_data"
    raw_date = row.get("date")
    trading_date = raw_date
    if isinstance(raw_date, str):
        try:
            candidate = date.fromisoformat(raw_date)
        except ValueError:
            pass
        else:
            if candidate.isoformat() == raw_date:
                trading_date = candidate
    evidence = row.get("_raw_evidence")
    evidence = dict(evidence) if isinstance(evidence, Mapping) else {
        "parser_version": "UNKNOWN", "source_bar_index": ordinal,
        "original_body_status": "UNAVAILABLE",
    }
    evidence["date_projection"] = {
        "rule": "source-date ISO projection; source timestamp projection retained by parser",
        "timestamp_projection": "Unix seconds to UTC+07:00 market date",
        "source_semantics_status": "UNVERIFIED",
        "source_date": raw_date,
        "output_date": trading_date,
    }
    scope_issues = ()
    if type(trading_date) is date and not start_date <= trading_date <= end_date:
        scope_issues = ("SOURCE_DATE_OUT_OF_REQUESTED_WINDOW",)
    source_record_id = (
        f"vn-market-data:{VN_MARKET_DATA_VERSION}:{source_name}:{symbol}:"
        f"{trading_date if type(trading_date) is date else 'invalid-date'}:"
        f"{start_date}:{ordinal}"
    )
    fields = {
        "trading_date": trading_date, "ticker": symbol, "symbol": symbol,
        "instrument_type": instrument_type, "exchange": None,
        "currency": None, "adjustment_policy": "unknown",
        "data_status": "unvalidated",
        "source_adapter": f"vn-market-data@{VN_MARKET_DATA_VERSION}",
        "_raw_evidence": evidence, "raw_issues": scope_issues,
        "source_row": {key: value for key, value in row.items() if key != "_raw_evidence"},
    }
    if evidence.get("source_symbol") is not None:
        fields["source_symbol"] = evidence["source_symbol"]
    # Absent keys remain absent; present null, invalid and observed zero remain
    # different source observations. The validator supplies rejection evidence.
    for name in ("open", "high", "low", "close", "volume"):
        presence = evidence.get("field_presence", {})
        wire = {"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"}[name]
        if name in row and presence.get(wire) != "MISSING":
            fields[name] = row[name]
    return RawMarketRecord(
        record_id=source_record_id, fields=fields,
        provenance=ProviderProvenance(
            provider_id=provider_id,
            provider_name=f"{_SOURCE_DISPLAY_NAMES[source_name]} via vn-market-data",
            source_record_id=source_record_id, retrieved_at=retrieved_at,
        ),
    )


class _DailyOHLCVSource(Protocol):
    def get_ohlcv(
        self, symbol: str, start: str, end: str, *, is_index: bool = False
    ) -> Sequence[Mapping[str, object]]: ...


def _load_source(source_name: str) -> tuple[_DailyOHLCVSource, tuple[type[Exception], ...]]:
    """Load the selected vendored v0.4.1 daily source; never initializes a cache."""
    if source_name == "dnse":
        return _VendoredDNSESource(), (_VendoredSourceUnavailable,)
    if source_name == "vietcap":
        return _VendoredVietcapSource(), (_VendoredSourceUnavailable,)
    raise ProviderError(
        "VN_MARKET_DATA_DEPENDENCY_UNAVAILABLE",
        "The pinned vn-market-data source could not be loaded.",
        provider_id=f"{source_name}_vn_market_data",
    )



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

            for ordinal, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    raise ProviderError(
                        "VN_MARKET_DATA_INVALID_RESPONSE", "The source row must be a mapping.",
                        provider_id=self.provider_id,
                    )
                if len(records) >= request.max_records:
                    raise ProviderError(
                        "VN_MARKET_DATA_RECORD_LIMIT_EXCEEDED", "The source exceeded the record budget.",
                        provider_id=self.provider_id,
                    )
                records.append(_raw_market_record(
                    row, source_name=self._source_name, symbol=symbol,
                    instrument_type=self._symbol_types[symbol], retrieved_at=retrieved_at,
                    ordinal=ordinal, start_date=request.start_date, end_date=request.end_date,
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
    The private loader hook is reserved for isolated synthetic tests. Default
    legacy fetching lacks a total deadline and is blocked; real controlled
    retrieval requires an explicit deadline-aware transport via the strict factory.
    """
    provider = _authorized_provider(config)
    selected = provider.provider_id
    if _source_loader is None:
        _deny(selected, "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED", "Legacy direct fetching cannot guarantee total deadlines; use the controlled boundary with a supported transport.")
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


@dataclass(frozen=True, slots=True)
class TransportCapabilityReport:
    """Explicit B7 transport capability assessment; never claims real cancellation."""

    provider_id: str | None
    supported: bool
    code: str
    reason: str
    missing_capabilities: tuple[str, ...]
    cancellation_supported: bool = False
    real_readiness_eligible: bool = False


_MISSING_VN_MARKET_DATA_TRANSPORT_CAPABILITIES = (
    "per_call_timeout_enforcement",
    "transport_cancellation",
    "response_byte_bound",
    "explicit_pagination_cursor",
    "retry_control",
)


def inspect_controlled_transport_capabilities(
    config: FoundationConfig | None,
    *,
    has_explicit_transport: bool = False,
    deadline_supported: bool = False,
) -> TransportCapabilityReport:
    """Inspect whether the configured provider exposes controlled transport bounds.

    When ``has_explicit_transport=False``, reports fail-closed B7 status because
    no live transport is implicitly bound without explicit caller injection.
    Explicit injection alone is insufficient. ``deadline_supported`` is an
    offline caller assertion of the open/read deadline protocol, never proof of
    real blocking-I/O behavior. Default urllib cannot supply that guarantee.
    """
    if not isinstance(config, FoundationConfig) or config.selection_policy is None:
        return TransportCapabilityReport(
            provider_id=None,
            supported=False,
            code="PROVIDER_CONFIGURATION_INVALID",
            reason="A provider registry configuration is required before evaluating transport capabilities.",
            missing_capabilities=_MISSING_VN_MARKET_DATA_TRANSPORT_CAPABILITIES,
        )
    selected = config.selection_policy.selected_provider_id
    if selected is None:
        return TransportCapabilityReport(
            provider_id=None,
            supported=False,
            code="PROVIDER_NOT_SELECTED",
            reason="No market-data provider is selected; real transport bounds remain unresolved (B7).",
            missing_capabilities=_MISSING_VN_MARKET_DATA_TRANSPORT_CAPABILITIES,
        )
    if selected not in IMPLEMENTED_VN_MARKET_DATA_PROVIDER_IDS or selected not in _PROVIDER_SOURCES:
        return TransportCapabilityReport(
            provider_id=selected,
            supported=False,
            code="PROVIDER_ADAPTER_UNSUPPORTED",
            reason="The selected provider has no supported vn-market-data daily adapter.",
            missing_capabilities=_MISSING_VN_MARKET_DATA_TRANSPORT_CAPABILITIES,
        )
    if has_explicit_transport and deadline_supported:
        return TransportCapabilityReport(
            provider_id=selected,
            supported=True,
            code="VENDORED_CONTROLLED_TRANSPORT_AVAILABLE",
            reason=(
                "An explicitly supplied deadline-aware transport contract is available "
                "for offline composition. This assertion is not live operational verification."
            ),
            missing_capabilities=("real_transport_deadline_verification",),
            cancellation_supported=True,
        )
    return TransportCapabilityReport(
        provider_id=selected,
        supported=False,
        code="PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED",
        reason=(
            "An absolute-deadline transport contract has not been supplied; "
            "legacy callable/urllib transport cannot guarantee blocking-read bounds (B7)."
        ),
        missing_capabilities=_MISSING_VN_MARKET_DATA_TRANSPORT_CAPABILITIES,
    )


class _VendoredControlledDailySource:
    """Controlled page source backed by vendored DNSE or Vietcap daily HTTP logic.

    Exposes only ``provider_id`` and ``fetch_page`` (never ``get_ohlcv`` or
    ``fetch_daily``). Performs one bounded HTTP call per ``fetch_page`` using
    explicit date-window pagination, streaming byte cap, per-call timeout, and
    cooperative cancellation. Retries and pacing belong exclusively to
    ``ControlledDailyProvider``.
    """

    def __init__(
        self,
        source_name: str,
        symbol_types: Mapping[str, str],
        *,
        http_transport: HttpTransport,
        page_window_days: int = 365,
        now_fn: Callable[[], datetime] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._source_name = source_name
        self.provider_id = f"{source_name}_vn_market_data"
        self._symbol_types = dict(symbol_types)
        self._page_window_days = page_window_days
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._is_cancelled = is_cancelled
        if source_name == "dnse":
            self._backend = _VendoredDNSESource(transport=http_transport)
        elif source_name == "vietcap":
            self._backend = _VendoredVietcapSource(transport=http_transport)
        else:
            _deny(self.provider_id, "PROVIDER_ADAPTER_UNSUPPORTED", "Unsupported vendored source.")

    def fetch_page(
        self,
        request: DailyMarketRequest,
        *,
        cursor: date,
        timeout_seconds: float,
        max_response_bytes: int,
        remaining_records: int,
        deadline: float,
        monotonic_fn: Callable[[], float],
    ) -> DailySourcePage:
        symbol, = request.tickers
        if symbol not in self._symbol_types:
            raise ContractError(
                "INVALID_INSTRUMENT_TYPE",
                "Every requested symbol needs an explicit STOCK/INDEX mapping.",
                field="tickers",
            )
        chunk_end = min(request.end_date, cursor + timedelta(days=self._page_window_days - 1))
        try:
            status, rows, response_bytes, retry_after = self._backend.fetch_ohlcv_window(
                symbol,
                cursor.isoformat(),
                chunk_end.isoformat(),
                is_index=self._symbol_types[symbol] == "INDEX",
                timeout=timeout_seconds,
                max_bytes=max_response_bytes,
                is_cancelled=self._is_cancelled,
                deadline=deadline,
                monotonic_fn=monotonic_fn,
            )
        except TransportDeadlineUnsupportedError:
            _deny(self.provider_id, "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED", "The transport cannot enforce the required absolute deadline.")
        except TransportCancelledError:
            raise ProviderError(
                "PROVIDER_CANCELLED",
                "The controlled provider request was cancelled.",
                provider_id=self.provider_id,
            ) from None
        except TransportTimeoutError:
            raise ProviderTimeoutError(provider_id=self.provider_id) from None
        except ResponseTooLargeError:
            raise ProviderError(
                "PROVIDER_RESPONSE_TOO_LARGE",
                "The source exceeded the per-response byte budget.",
                provider_id=self.provider_id,
            ) from None
        except TransportError:
            raise ProviderUnavailableError(provider_id=self.provider_id) from None

        if status != 200:
            return DailySourcePage(
                records=(),
                response_bytes=response_bytes,
                next_cursor=None,
                complete=False,
                partial=False,
                status_code=status,
                retry_after_seconds=retry_after,
            )

        retrieved_at = self._now_fn()
        if (
            not isinstance(retrieved_at, datetime)
            or retrieved_at.tzinfo is None
            or retrieved_at.utcoffset() is None
        ):
            raise ContractError("INVALID_TIMESTAMP", "retrieved_at must be timezone-aware.")

        records: list[RawMarketRecord] = []
        for ordinal, row in enumerate(rows):
            if not isinstance(row, Mapping):
                _deny(self.provider_id, "VN_MARKET_DATA_INVALID_RESPONSE", "The source row must be a mapping.")
            if len(records) >= remaining_records:
                _deny(self.provider_id, "PROVIDER_RECORD_LIMIT_EXCEEDED", "The source exceeded the record budget.")
            records.append(_raw_market_record(
                row, source_name=self._source_name, symbol=symbol,
                instrument_type=self._symbol_types[symbol], retrieved_at=retrieved_at,
                ordinal=ordinal, start_date=cursor, end_date=chunk_end,
            ))

        complete = chunk_end >= request.end_date
        next_cursor = None if complete else (chunk_end + timedelta(days=1))
        return DailySourcePage(
            records=tuple(records),
            response_bytes=response_bytes,
            next_cursor=next_cursor,
            complete=complete,
            partial=False,
            status_code=200,
            retry_after_seconds=retry_after,
        )


class _ControlledPageSource(Protocol):
    """Trusted controlled-source boundary; no real implementation is supplied.

    Implementations must enforce timeout/bytes during their own operation.
    The private loader used below is for isolated offline doubles only.
    """

    provider_id: str

    def fetch_page(
        self, request: DailyMarketRequest, *, cursor: date,
        timeout_seconds: float, max_response_bytes: int, remaining_records: int,
    ) -> DailySourcePage: ...


@dataclass(frozen=True, slots=True)
class ControlledFetchResult:
    """Operation accounting only, never calendar/quality/readiness acceptance."""

    batch: ProviderBatch
    completed_symbols: tuple[str, ...]
    pages: int
    requests: int
    response_bytes: int
    elapsed_seconds: float


class ControlledDailyProvider:
    """Explicit dispatch with a current authorization snapshot on every call.

    This additive workflow does not silently upgrade the legacy raw factory.
    A changed snapshot requires disposal/replacement through the factory. It
    does not reload config or sandbox arbitrary Python imports/mutations.
    """

    def __init__(
        self, config: FoundationConfig, *, limits: RetrievalLimits,
        scope: DailyRequestScope, monotonic_fn: Callable[[], float],
        sleep_fn: Callable[[float], None],
        _source_loader: Callable[[str], _ControlledPageSource],
        is_cancelled: Callable[[], bool] | None = None,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _FACTORY_TOKEN:
            _deny("vn_market_data", "PROVIDER_FACTORY_REQUIRED", "Obtain this workflow through the controlled provider factory.")
        provider = _authorized_provider(config)
        self._config_snapshot = config
        self._provider_id = provider.provider_id
        self._limits = limits
        self._scope = scope
        self._monotonic_fn = monotonic_fn
        self._sleep_fn = sleep_fn
        self._source_loader = _source_loader
        self._is_cancelled = is_cancelled
        self._invalidated = False

    @property
    def provider_id(self) -> str:
        return self._provider_id

    def fetch_daily(
        self, request: DailyMarketRequest, *, current_config: FoundationConfig,
    ) -> ControlledFetchResult:
        """Run only an explicitly bounded injected source after preflight.

        A post-return duration/byte violation is detected, not cancelled by
        this function. No real package source is accepted by this workflow.
        Completeness here means explicit terminal pages for requested symbols;
        it does not establish expected-session or historical coverage.
        """
        if self._invalidated:
            _deny(self.provider_id, "PROVIDER_AUTHORIZATION_STALE", "The controlled workflow was invalidated; obtain a replacement.")
        try:
            current = _authorized_provider(current_config)
        except ProviderError:
            self._invalidated = True
            raise
        if current.provider_id != self.provider_id or current_config != self._config_snapshot:
            self._invalidated = True
            _deny(self.provider_id, "PROVIDER_AUTHORIZATION_STALE", "Authorization changed; discard and replace the controlled workflow.")
        if not isinstance(request, DailyMarketRequest):
            raise ContractError("INVALID_REQUEST", "An explicit DailyMarketRequest is required.")
        if (not set(request.tickers).issubset(self._scope.tickers)
                or request.start_date < self._scope.start_date
                or request.end_date > self._scope.end_date
                or request.max_records > self._limits.max_records):
            _deny(self.provider_id, "PROVIDER_REQUEST_SCOPE_EXCEEDED", "The request exceeds its explicit controlled scope or record budget.")

        limits = self._limits
        last_clock: float | None = None

        def clock() -> float:
            nonlocal last_clock
            try:
                value = self._monotonic_fn()
                if type(value) not in (int, float):
                    raise TypeError
                current_clock = float(value)
                if (not isfinite(current_clock)
                        or (last_clock is not None and current_clock < last_clock)):
                    raise ValueError
            except Exception:
                _deny(self.provider_id, "PROVIDER_CLOCK_INVALID", "The supplied monotonic clock is invalid.")
            last_clock = current_clock
            return last_clock

        started = clock()

        def elapsed() -> float:
            value = clock() - started
            if not isfinite(value) or value > limits.total_duration_seconds:
                _deny(self.provider_id, "PROVIDER_DURATION_EXCEEDED", "The controlled operation exceeded its duration budget.")
            return value

        def check_cancelled() -> None:
            if self._is_cancelled is not None:
                try:
                    cancelled = bool(self._is_cancelled())
                except Exception:
                    _deny(self.provider_id, "PROVIDER_CANCELLED", "Cancellation check failed; aborting operation.")
                if cancelled:
                    _deny(self.provider_id, "PROVIDER_CANCELLED", "The controlled operation was cancelled.")

        def wait(delay: float) -> None:
            check_cancelled()
            before = elapsed()
            if before + delay > limits.total_duration_seconds:
                _deny(self.provider_id, "PROVIDER_DURATION_EXCEEDED", "The required wait exceeds the operation duration budget.")
            if delay:
                try:
                    self._sleep_fn(delay)
                except Exception:
                    _deny(self.provider_id, "PROVIDER_DELAY_FAILED", "The supplied controlled wait failed.")
                check_cancelled()
                if elapsed() < before + delay:
                    _deny(self.provider_id, "PROVIDER_DELAY_NOT_HONORED", "The supplied controlled wait did not honor the required delay.")

        check_cancelled()
        try:
            source = self._source_loader(self.provider_id)
        except Exception:
            _deny(self.provider_id, "PROVIDER_CONTROLLED_SOURCE_FAILED", "The controlled source could not be initialized.")
        if (isinstance(source, MarketDataProvider)
                or callable(getattr(source, "fetch_daily", None))
                or callable(getattr(source, "get_ohlcv", None))
                or not callable(getattr(source, "fetch_page", None))
                or getattr(source, "provider_id", None) != self.provider_id):
            _deny(self.provider_id, "PROVIDER_CONTROLLED_SOURCE_UNSUPPORTED", "Legacy or direct-fetch sources are unsupported by the controlled workflow.")
        elapsed()

        records: list[RawMarketRecord] = []
        completed: list[str] = []
        keys: set[tuple[str, date]] = set()
        pages = requests = response_bytes = retries = 0
        last_request_started: float | None = None

        for symbol in request.tickers:
            cursor = request.start_date
            while True:
                if pages >= limits.max_pages:
                    _deny(self.provider_id, "PROVIDER_PAGE_LIMIT_EXCEEDED", "The operation requires more pages than its explicit budget.")
                remaining_records = request.max_records - len(records)
                if remaining_records <= 0:
                    _deny(self.provider_id, "PROVIDER_RECORD_LIMIT_EXCEEDED", "The operation cannot continue within its global record budget.")
                page_request = DailyMarketRequest((symbol,), request.start_date, request.end_date, remaining_records)
                while True:
                    check_cancelled()
                    if pages >= limits.max_pages:
                        _deny(self.provider_id, "PROVIDER_PAGE_LIMIT_EXCEEDED", "The operation exhausted its global page-attempt budget.")
                    if requests >= limits.max_requests:
                        _deny(self.provider_id, "PROVIDER_REQUEST_LIMIT_EXCEEDED", "The operation exhausted its explicit request budget.")
                    if last_request_started is not None:
                        wait(max(0.0, limits.minimum_interval_seconds - (elapsed() - last_request_started)))
                    # Bind the timeout to the same instant used as dispatch start.
                    # A second clock read could consume the remaining duration
                    # while retaining a stale, longer per-call allowance.
                    last_request_started = elapsed()
                    remaining_seconds = limits.total_duration_seconds - last_request_started
                    if remaining_seconds <= 0:
                        _deny(self.provider_id, "PROVIDER_DURATION_EXCEEDED", "No duration budget remains for another request.")
                    requests += 1
                    pages += 1
                    page = None
                    failure = None
                    call_timeout = min(limits.request_timeout_seconds, remaining_seconds)
                    try:
                        deadline_args = ({"deadline": started + last_request_started + call_timeout,
                                          "monotonic_fn": clock}
                                         if isinstance(source, _VendoredControlledDailySource) else {})
                        page = source.fetch_page(
                            page_request, cursor=cursor,
                            timeout_seconds=call_timeout,
                            max_response_bytes=limits.max_response_bytes,
                            remaining_records=remaining_records,
                            **deadline_args,
                        )
                    except (TimeoutError, ProviderTimeoutError):
                        failure = "PROVIDER_TIMEOUT"
                    except ProviderUnavailableError:
                        failure = "PROVIDER_UNAVAILABLE"
                    except ProviderError as exc:
                        if exc.code in {
                            "PROVIDER_CANCELLED",
                            "PROVIDER_RESPONSE_TOO_LARGE",
                            "PROVIDER_RECORD_LIMIT_EXCEEDED",
                            "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED",
                        }:
                            raise
                        _deny(self.provider_id, "PROVIDER_CONTROLLED_SOURCE_FAILED", "The controlled source operation failed.")
                    except Exception:
                        _deny(self.provider_id, "PROVIDER_CONTROLLED_SOURCE_FAILED", "The controlled source operation failed.")
                    call_elapsed = elapsed() - last_request_started
                    if (call_elapsed >= call_timeout if isinstance(source, _VendoredControlledDailySource)
                            else call_elapsed > call_timeout):
                        _deny(self.provider_id, "PROVIDER_TIMEOUT", "The source returned after its per-call deadline; its output was discarded, not cancelled.")
                    retry_after = None
                    if page is None and failure is None:
                        _deny(self.provider_id, "PROVIDER_INVALID_PAGE", "A typed controlled source page is required.")
                    if page is not None:
                        if not isinstance(page, DailySourcePage):
                            _deny(self.provider_id, "PROVIDER_INVALID_PAGE", "A typed controlled source page is required.")
                        response_bytes += page.response_bytes
                        if page.response_bytes > limits.max_response_bytes:
                            _deny(self.provider_id, "PROVIDER_RESPONSE_TOO_LARGE", "The source exceeded the per-response byte budget.")
                        status = page.status_code
                        if 200 <= status < 300:
                            break
                        retry_after = page.retry_after_seconds
                        if status == 429:
                            failure = "PROVIDER_RATE_LIMITED"
                        elif status in (408, 504):
                            failure = "PROVIDER_TIMEOUT"
                        elif status in (500, 502, 503):
                            failure = "PROVIDER_UNAVAILABLE"
                        else:
                            _deny(self.provider_id, "PROVIDER_REQUEST_REJECTED", "The controlled source rejected the request.")
                    if retries >= limits.max_retries:
                        _deny(self.provider_id, failure, "The controlled source exhausted its explicit retry budget.")
                    if pages >= limits.max_pages:
                        _deny(self.provider_id, "PROVIDER_PAGE_LIMIT_EXCEEDED", "The operation exhausted its global page-attempt budget.")
                    if requests >= limits.max_requests:
                        _deny(self.provider_id, "PROVIDER_REQUEST_LIMIT_EXCEEDED", "The operation exhausted its explicit request budget.")
                    delay = limits.retry_delay_seconds if retry_after is None else retry_after
                    if delay > limits.max_retry_delay_seconds:
                        _deny(self.provider_id, "PROVIDER_RETRY_DELAY_EXCEEDED", "The required retry delay exceeds its budget; no early retry was made.")
                    wait(delay)
                    retries += 1

                if page.partial or page.complete != (page.next_cursor is None):
                    _deny(self.provider_id, "PROVIDER_COMPLETENESS_UNVERIFIED", "The page is partial or lacks consistent terminal completion evidence.")
                if len(page.records) > remaining_records:
                    _deny(self.provider_id, "PROVIDER_RECORD_LIMIT_EXCEEDED", "The source exceeded the global remaining record budget.")
                last_date = None
                for record in page.records:
                    if isinstance(source, _VendoredControlledDailySource):
                        # These are raw observations, including invalid dates,
                        # order, duplicates and out-of-window rows. Preserve them
                        # for validator/quarantine rather than hiding evidence.
                        if record.provenance.provider_id != self.provider_id:
                            _deny(self.provider_id, "PROVIDER_RECORD_SCOPE_INVALID", "The raw record provider differs from the selected source.")
                        continue
                    trading_date = record.fields.get("trading_date")
                    ticker = record.fields.get("ticker")
                    if (record.provenance.provider_id != self.provider_id or ticker != symbol
                            or type(trading_date) is not date
                            or not request.start_date <= trading_date <= request.end_date):
                        _deny(self.provider_id, "PROVIDER_RECORD_SCOPE_INVALID", "A returned record differs from the requested provider, symbol or date scope.")
                    if (symbol, trading_date) in keys:
                        _deny(self.provider_id, "PROVIDER_PAGE_OVERLAP", "Controlled pages contain a duplicate logical session key.")
                    if trading_date < cursor:
                        _deny(self.provider_id, "PROVIDER_RECORD_SCOPE_INVALID", "A returned record precedes the requested page cursor.")
                    if last_date is not None and trading_date < last_date:
                        _deny(self.provider_id, "PROVIDER_PAGE_ORDER_INVALID", "Controlled page records are out of order.")
                    keys.add((symbol, trading_date))
                    last_date = trading_date
                records.extend(page.records)
                if page.complete:
                    completed.append(symbol)
                    break
                if (page.next_cursor <= cursor or page.next_cursor > request.end_date
                        or (last_date is not None and page.next_cursor <= last_date)):
                    _deny(self.provider_id, "PROVIDER_CURSOR_INVALID", "The controlled page cursor did not advance within the requested scope.")
                cursor = page.next_cursor

        return ControlledFetchResult(
            ProviderBatch(self.provider_id, ProviderStatus.AVAILABLE, tuple(records)),
            tuple(completed), pages, requests, response_bytes, elapsed(),
        )


def create_controlled_daily_provider(
    config: FoundationConfig, *, limits: RetrievalLimits, scope: DailyRequestScope,
    monotonic_fn: Callable[[], float], sleep_fn: Callable[[float], None],
    http_transport: HttpTransport | None = None,
    page_window_days: int = 365,
    now_fn: Callable[[], datetime] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    _source_loader: Callable[[str], _ControlledPageSource] | None = None,
) -> ControlledDailyProvider:
    """Create the additive strict workflow with explicit transport injection.

    When ``http_transport`` is supplied, uses the vendored DNSE or Vietcap daily
    source with per-call timeout, streaming byte cap, explicit date-window
    pagination, caller-managed retries, and cooperative cancellation. When both
    ``http_transport`` and ``_source_loader`` are omitted, fails closed with
    ``PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`` so no implicit network call occurs.
    """
    provider = _authorized_provider(config)
    if not isinstance(limits, RetrievalLimits) or not isinstance(scope, DailyRequestScope):
        raise ContractError("PROVIDER_LIMITS_REQUIRED", "Explicit typed retrieval limits and request scope are required.")
    symbol_types = _provider_symbol_types(config)
    if not set(scope.tickers).issubset(symbol_types):
        raise ContractError("INVALID_REQUEST_SCOPE", "Controlled scope contains an unconfigured symbol.")
    if not callable(monotonic_fn) or not callable(sleep_fn):
        raise ContractError("PROVIDER_CLOCK_REQUIRED", "Explicit controlled clock and wait functions are required.")
    if is_cancelled is not None and not callable(is_cancelled):
        raise ContractError("INVALID_CONTROLLED_SOURCE", "Cancellation hook must be callable or None.")
    if _source_loader is not None:
        if not callable(_source_loader):
            raise ContractError("INVALID_CONTROLLED_SOURCE", "A controlled source loader must be callable.")
        loader = _source_loader
    elif http_transport is not None:
        if not callable(getattr(http_transport, "open_with_deadline", None)):
            _deny(provider.provider_id, "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED", "The HTTP transport must explicitly bound connection opening and every read by the total deadline.")
        if type(page_window_days) is not int or page_window_days < 1:
            raise ContractError("INVALID_RETRIEVAL_LIMIT", "page_window_days must be a positive integer.", field="page_window_days")
        source_name = _PROVIDER_SOURCES[provider.provider_id]

        def loader(selected_id: str) -> _ControlledPageSource:
            if selected_id != provider.provider_id:
                _deny(selected_id, "PROVIDER_CONFIGURATION_INVALID", "Controlled source identity mismatch.")
            return _VendoredControlledDailySource(
                source_name,
                symbol_types,
                http_transport=http_transport,
                page_window_days=page_window_days,
                now_fn=now_fn,
                is_cancelled=is_cancelled,
            )
    else:
        _deny(provider.provider_id, "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED", "The package source cannot enforce the required controlled transport bounds.")
    return ControlledDailyProvider(
        config, limits=limits, scope=scope, monotonic_fn=monotonic_fn,
        sleep_fn=sleep_fn, _source_loader=loader,
        is_cancelled=is_cancelled,
        _factory_token=_FACTORY_TOKEN,
    )


__all__ = [
    "VN_MARKET_DATA_VERSION", "create_vn_market_data_provider",
    "create_controlled_daily_provider", "ControlledDailyProvider", "ControlledFetchResult",
    "TransportCapabilityReport", "inspect_controlled_transport_capabilities",
]
