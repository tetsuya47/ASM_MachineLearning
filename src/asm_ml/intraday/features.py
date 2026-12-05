"""Causal, nullable Intraday features over checked synthetic quality output.

Windows are clock/segment exact, not silently reinterpreted as arbitrary bars.
No resampling, imputation, Daily feature use, source lookup or model operation.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext
from math import fsum, isfinite, sqrt
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.readiness.evidence import canonical_digest
from .calendar import TradingSession, checked_session
from .contracts import CandleInterval
from .normalization import normalize_record
from .schema import (
    IntradayQualityReport, NormalizedIntradayRecord, RecordDisposition,
    _digest, _symbol, _utc,
)


FEATURE_VERSION = "intraday-features-v1"
FEATURE_NAMES = ("return_1m", "return_5m", "volume_ratio", "volatility_5m",
                 "high_low_range", "session_progress", "market_return")


def _invalid(code="INVALID_INTRADAY_FEATURES", message="Explicit causal Intraday feature inputs are required."):
    raise ContractError(code, message)


@dataclass(frozen=True, slots=True)
class IntradayFeatureConfig:
    target_symbols: tuple[str, ...]
    volume_window: int = 5
    market_symbol: str | None = None
    schema_version: str = "intraday-feature-config-v1"

    def __post_init__(self):
        if (self.schema_version != "intraday-feature-config-v1"
                or not isinstance(self.target_symbols, (tuple, list)) or not 1 <= len(self.target_symbols) <= 100
                or any(not _symbol(symbol) for symbol in self.target_symbols)
                or len(set(self.target_symbols)) != len(self.target_symbols)
                or type(self.volume_window) is not int or not 1 <= self.volume_window <= 60
                or self.market_symbol is not None and (
                    not _symbol(self.market_symbol) or self.market_symbol in self.target_symbols)):
            _invalid("INVALID_INTRADAY_FEATURE_CONFIG", "Explicit unique stocks, bounded volume window and optional separate index are required.")
        object.__setattr__(self, "target_symbols", tuple(self.target_symbols))

    @property
    def content_digest(self):
        return canonical_digest(replace(self))


def _known(record, cutoff):
    candle, lineage = record.candle, record.source_lineage
    clocks = (candle.start, candle.end, candle.retrieved_at, candle.available_at)
    if candle.available_at is None or any(instant is not None and instant > cutoff for instant in clocks):
        return False
    return all(instant is None or instant <= cutoff for instant in (lineage.event_time, lineage.finalized_at))


def _checked_record(record):
    if type(record) is not NormalizedIntradayRecord:
        _invalid()
    checked = replace(record)
    if checked.content_digest != record.content_digest:
        _invalid("INTRADAY_FEATURE_BINDING_CHANGED", "A retained Intraday source no longer matches its binding.")
    return checked


@dataclass(frozen=True, slots=True)
class IntradayFeatureRow:
    current: NormalizedIntradayRecord
    values: tuple[float | None, ...]
    missing_reasons: Mapping[str, str]
    decision_at: datetime
    dependencies: tuple[NormalizedIntradayRecord, ...]
    config_digest: str
    session_digest: str
    schema_version: str = FEATURE_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != FEATURE_VERSION or not _digest(self.config_digest)
                or not _digest(self.session_digest) or not isinstance(self.values, (tuple, list))
                or len(self.values) != len(FEATURE_NAMES)
                or any(value is not None and (type(value) is not float or not isfinite(value)) for value in self.values)
                or not isinstance(self.missing_reasons, Mapping)
                or set(self.missing_reasons) != {name for name, value in zip(FEATURE_NAMES, self.values) if value is None}
                or any(type(value) is not str or not value or len(value) > 128 for value in self.missing_reasons.values())
                or not isinstance(self.dependencies, (tuple, list))):
            _invalid()
        current, cutoff = _checked_record(self.current), _utc(self.decision_at, "decision_at")
        dependencies = tuple(_checked_record(item) for item in self.dependencies)
        keys = tuple(item.key for item in dependencies)
        if (keys != tuple(sorted(set(keys)))
                or any(not _known(item, cutoff) or item.candle.end > current.candle.end
                       or item.session_id != current.session_id or item.candle.interval is not current.candle.interval
                       for item in dependencies)
                or any(value is not None for value in self.values) and (
                    not _known(current, cutoff) or current.key not in keys)):
            _invalid("INTRADAY_FEATURE_LEAKAGE", "Every used dependency must be completed and known by this row's explicit decision cutoff.")
        if not _known(current, cutoff) and (dependencies or any(value is not None for value in self.values)):
            _invalid("INTRADAY_FEATURE_LEAKAGE", "An unavailable current candle cannot provide numeric features.")
        object.__setattr__(self, "current", current)
        object.__setattr__(self, "decision_at", cutoff)
        object.__setattr__(self, "values", tuple(self.values))
        object.__setattr__(self, "missing_reasons", MappingProxyType(dict(sorted(self.missing_reasons.items()))))
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "current": current.content_digest,
            "values": self.values, "missing_reasons": self.missing_reasons, "decision_at": cutoff,
            "dependencies": tuple(item.content_digest for item in dependencies),
            "config_digest": self.config_digest, "session_digest": self.session_digest,
        }))

    @property
    def key(self):
        return self.current.key

    @property
    def symbol(self):
        return self.current.candle.symbol

    @property
    def event_time(self):
        return self.current.candle.start

    @property
    def feature_timestamp(self):
        return self.current.candle.end

    @property
    def source_lineage(self):
        return tuple(item.source_lineage for item in self.dependencies)

    @property
    def source_record_ids(self):
        return tuple(item.raw_record.record_id for item in self.dependencies)

    @property
    def status(self):
        if not _known(self.current, self.decision_at):
            return "UNAVAILABLE"
        missing = {name for name, reason in self.missing_reasons.items() if reason != "NOT_REQUESTED"}
        return "PARTIAL" if missing else "READY"


@dataclass(frozen=True, slots=True)
class IntradayFeatureSet:
    rows: tuple[IntradayFeatureRow, ...]
    config: IntradayFeatureConfig
    interval: CandleInterval
    session: TradingSession
    quality_digest: str
    cutoffs: tuple[tuple[str, datetime, datetime], ...]
    feature_version: str = FEATURE_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.feature_version != FEATURE_VERSION or type(self.config) is not IntradayFeatureConfig
                or type(self.interval) is not CandleInterval or not _digest(self.quality_digest)
                or not isinstance(self.rows, (tuple, list)) or not 1 <= len(self.rows) <= 100_000
                or any(type(row) is not IntradayFeatureRow for row in self.rows)
                or not isinstance(self.cutoffs, (tuple, list))):
            _invalid()
        config, session = replace(self.config), checked_session(self.session)
        rows = tuple(replace(row) for row in self.rows)
        keys = tuple(row.key for row in rows)
        cutoffs = _checked_cutoffs(self.cutoffs)
        if (keys != tuple(sorted(set(keys)))
                or tuple((row.symbol, row.event_time, row.decision_at) for row in rows) != cutoffs
                or any(row.symbol not in config.target_symbols or row.current.candle.instrument_type is not InstrumentType.STOCK
                       or row.current.candle.interval is not self.interval or row.current.session_id != session.session_id
                       or row.config_digest != config.content_digest or row.session_digest != session.content_digest
                       for row in rows)):
            _invalid("INTRADAY_FEATURE_BINDING_CHANGED", "Feature rows must retain their exact stock, schema, session and cutoff bindings.")
        permitted = set(config.target_symbols) | ({config.market_symbol} if config.market_symbol is not None else set())
        if any(item.candle.symbol not in permitted for row in rows for item in row.dependencies):
            _invalid("INTRADAY_FEATURE_BINDING_CHANGED", "Features cannot attach undeclared source series.")
        object.__setattr__(self, "config", config)
        object.__setattr__(self, "session", session)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cutoffs", cutoffs)
        object.__setattr__(self, "content_digest", canonical_digest({
            "feature_version": self.feature_version, "names": FEATURE_NAMES, "config": config,
            "interval": self.interval, "session": session.content_digest, "quality": self.quality_digest,
            "cutoffs": cutoffs, "rows": tuple(row.content_digest for row in rows),
        }))

    @property
    def names(self):
        return FEATURE_NAMES

    @property
    def by_key(self):
        return MappingProxyType({row.key: row for row in self.rows})

    @property
    def real_readiness_eligible(self):
        return False


def _checked_cutoffs(cutoffs):
    if not isinstance(cutoffs, (tuple, list)) or len(cutoffs) > 100_000:
        _invalid("INVALID_INTRADAY_FEATURE_CUTOFF", "Explicit bounded per-stock/start decision cutoffs are required.")
    result = []
    for item in cutoffs:
        if not isinstance(item, (tuple, list)) or len(item) != 3 or not _symbol(item[0]):
            _invalid("INVALID_INTRADAY_FEATURE_CUTOFF", "Each cutoff must name a stock, candle start and aware decision instant.")
        result.append((item[0], _utc(item[1], "candle_start"), _utc(item[2], "decision_at")))
    if len({(symbol, start) for symbol, start, _ in result}) != len(result):
        _invalid("INVALID_INTRADAY_FEATURE_CUTOFF", "A stock/candle cannot have duplicate decision cutoffs.")
    return tuple(sorted(result))


def _window(current, previous_bars, records, cutoff):
    candle = current.candle
    result = []
    for position in range(previous_bars, -1, -1):
        start = candle.start - position * candle.interval.duration
        if start < candle.session_start:
            return None, "INSUFFICIENT_HISTORY"
        item = records.get((candle.symbol, start))
        if item is None:
            return None, "MISSING_INTERVAL"
        if (item.candle.session_start != candle.session_start or item.candle.session_end != candle.session_end
                or item.session_id != current.session_id):
            return None, "SEGMENT_BOUNDARY"
        if item.provenance.identity.content_digest != current.provenance.identity.content_digest:
            return None, "SOURCE_IDENTITY_MISMATCH"
        if not _known(item, cutoff):
            return None, "DEPENDENCY_AFTER_CUTOFF"
        result.append(item)
    return tuple(result), None


def _ratio(numerator, denominator, *, subtract_one=False):
    with localcontext(Context(prec=80)):
        result = numerator / denominator
        if subtract_one:
            result -= 1
        value = float(result)
    if not isfinite(value):
        _invalid("INVALID_INTRADAY_FEATURE_NUMBER", "Derived features must remain finite.")
    return value


def _build_row(current, cutoff, records, config, session):
    values, missing, used = {}, {}, {}

    def admit(window):
        used.update({item.key: item for item in window})

    def undefined(name, reason):
        values[name], missing[name] = None, reason

    if not _known(current, cutoff):
        return IntradayFeatureRow(current, (None,) * len(FEATURE_NAMES),
                                  dict.fromkeys(FEATURE_NAMES, "CURRENT_AFTER_CUTOFF"), cutoff, (),
                                  config.content_digest, session.content_digest)
    admit((current,))
    candle = current.candle

    for name, minutes in (("return_1m", 1), ("return_5m", 5)):
        if minutes == 1 and candle.interval is CandleInterval.FIVE_MINUTES:
            undefined(name, "RESOLUTION_UNAVAILABLE")
            continue
        bars = minutes if candle.interval is CandleInterval.ONE_MINUTE else 1
        window, reason = _window(current, bars, records, cutoff)
        if window is None:
            undefined(name, reason)
        else:
            values[name] = _ratio(window[-1].candle.close, window[0].candle.close, subtract_one=True)
            admit(window)

    window, reason = _window(current, config.volume_window, records, cutoff)
    if window is None:
        undefined("volume_ratio", reason)
    else:
        with localcontext(Context(prec=80)):
            mean = sum((item.candle.volume for item in window[:-1]), Decimal(0)) / config.volume_window
        if mean == 0:
            undefined("volume_ratio", "ZERO_REFERENCE_VOLUME")
        else:
            values["volume_ratio"] = _ratio(candle.volume, mean)
            admit(window)

    if candle.interval is CandleInterval.FIVE_MINUTES:
        undefined("volatility_5m", "RESOLUTION_UNAVAILABLE")
    else:
        window, reason = _window(current, 5, records, cutoff)
        if window is None:
            undefined("volatility_5m", reason)
        else:
            returns = tuple(_ratio(right.candle.close, left.candle.close, subtract_one=True)
                            for left, right in zip(window, window[1:]))
            mean = fsum(returns) / 5
            values["volatility_5m"] = sqrt(fsum((value - mean) ** 2 for value in returns) / 5)
            admit(window)

    with localcontext(Context(prec=80)):
        span = candle.high - candle.low
    values["high_low_range"] = _ratio(span, candle.close)
    values["session_progress"] = float(session.progress_at(candle.end))

    if config.market_symbol is None:
        undefined("market_return", "NOT_REQUESTED")
    else:
        context = records.get((config.market_symbol, candle.start))
        if (context is None or context.candle.instrument_type is not InstrumentType.INDEX
                or context.candle.end != candle.end or context.session_id != current.session_id):
            undefined("market_return", "MARKET_CONTEXT_UNAVAILABLE")
        else:
            window, reason = _window(context, 1, records, cutoff)
            if window is None:
                undefined("market_return", "MARKET_" + reason)
            else:
                values["market_return"] = _ratio(window[-1].candle.close, window[0].candle.close, subtract_one=True)
                admit(window)
    return IntradayFeatureRow(current, tuple(values[name] for name in FEATURE_NAMES), missing, cutoff,
                              tuple(used[key] for key in sorted(used)), config.content_digest, session.content_digest)


def build_intraday_features(quality, *, session, config, cutoffs):
    """Use exact per-row cutoffs and retain None/reason for undefined windows."""
    if type(quality) is not IntradayQualityReport or type(config) is not IntradayFeatureConfig:
        _invalid()
    session, config = checked_session(session), replace(config)
    checked = replace(quality)
    if checked.content_digest != quality.content_digest or quality.calendar_digest != session.content_digest:
        _invalid("INTRADAY_FEATURE_BINDING_CHANGED", "Quality and calendar inputs must retain their recorded binding.")
    if quality.status not in (RecordDisposition.VALID, RecordDisposition.WARNING):
        _invalid("INTRADAY_QUALITY_BLOCKED", "Rejected/quarantined Intraday quality cannot produce features.")
    symbols = set(config.target_symbols) | ({config.market_symbol} if config.market_symbol is not None else set())
    if not symbols.issubset(quality.request.symbols):
        _invalid("INVALID_INTRADAY_FEATURE_CONFIG", "Every target and requested market index must be in the explicit acquisition scope.")
    records = {}
    for record in checked.accepted:
        rebuilt = normalize_record(record.raw_record, session=session, request=checked.request)
        if rebuilt.content_digest != record.content_digest:
            _invalid("INTRADAY_FEATURE_BINDING_CHANGED", "Admitted observations must match their original raw normalization.")
        key = record.candle.symbol, record.candle.start
        if key in records:
            _invalid("INTRADAY_FEATURE_BINDING_CHANGED", "Duplicate input candles cannot enter feature assembly.")
        records[key] = record
    selected = tuple(sorted((record for record in records.values() if record.candle.symbol in config.target_symbols),
                            key=lambda item: item.key))
    if not selected or any(item.candle.instrument_type is not InstrumentType.STOCK for item in selected):
        _invalid("INVALID_INTRADAY_FEATURE_SCOPE", "At least one explicit target-stock observation is required.")
    checked_cutoffs = _checked_cutoffs(cutoffs)
    if (tuple((symbol, start) for symbol, start, _ in checked_cutoffs)
            != tuple((item.candle.symbol, item.candle.start) for item in selected)
            or any(cutoff > checked.request.cutoff for _, _, cutoff in checked_cutoffs)):
        _invalid("INVALID_INTRADAY_FEATURE_CUTOFF", "Cutoffs must bind exactly every target row and cannot follow acquisition cutoff.")
    rows = tuple(_build_row(record, item[2], records, config, session)
                 for record, item in zip(selected, checked_cutoffs))
    return IntradayFeatureSet(rows, config, checked.request.interval, session, quality.content_digest, checked_cutoffs)


__all__ = ["FEATURE_NAMES", "FEATURE_VERSION", "IntradayFeatureConfig", "IntradayFeatureRow",
           "IntradayFeatureSet", "build_intraday_features"]
