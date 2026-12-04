"""Causal, per-instrument Daily technical features; no I/O or readiness approval.

Warm-up and undefined ratios are ``None`` (the contract's NaN equivalent),
never backfilled or replaced by zero. Windows count supplied observations in
the contiguous DailyPanel series, not elapsed calendar days. EMA is seeded by
the first complete window's SMA, then uses alpha=2/(window+1). Wilder RSI uses
the first window of close deltas and subsequent alpha=1/window smoothing;
flat gain/loss gives 50, gain-only 100 and loss-only 0. MACD signal uses the
same SMA-seeded EMA on the finite MACD sequence. Bollinger and volatility use
population standard deviation (ddof=0); volatility is unannualized simple-
return volatility. Return lags refer to the one-session simple return.

All features retain full-prefix lineage conservatively because recursive
EMA/RSI depend on the prefix. Availability is known only if every source in
that prefix has explicit availability. Retrieval never supplies availability.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from math import fsum, hypot, isfinite, log, sqrt
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES, _APPROVED_STOCKS
from .context import MarketContextConfig, ContextDependency, ContextStatus, context_dependencies, utc_cutoff


_FEATURE_VERSION = "daily-technical-v1"
_SYMBOLS = frozenset(_APPROVED_STOCKS + _APPROVED_INDICES)
_CONVENTIONS = MappingProxyType({
    "warmup": "None; no fill or backfill",
    "returns": "close[t]/close[t-window]-1; log(close[t])-log(close[t-window])",
    "ema": "SMA seed; alpha=2/(window+1)",
    "rsi": "Wilder first-window delta seed; alpha=1/window; flat=50, gains=100, losses=0",
    "macd": "fast EMA minus slow EMA; SMA-seeded signal EMA; histogram=line-signal",
    "bollinger": "rolling close mean plus/minus configured population standard deviation multiplier",
    "volatility": "unannualized population standard deviation of one-session simple returns",
    "volume_change": "volume[t]/volume[t-window]-1; prior zero is None",
    "return_lag": "lag of one-session simple return",
    "lineage": "full instrument prefix; unknown availability remains None",
})


def _window(value: object, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ContractError("INVALID_FEATURE_CONFIG", "Feature windows must be positive plain integers.", field=name)
    try:
        str(value)
    except (ValueError, OverflowError):
        raise ContractError("INVALID_FEATURE_CONFIG", "Feature window exceeds canonical representation limits.", field=name) from None


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Explicit configurable windows; defaults are software conventions only."""

    return_windows: tuple[int, ...] = (1,)
    sma_windows: tuple[int, ...] = (5, 20)
    ema_windows: tuple[int, ...] = (12, 26)
    rsi_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_window: int = 20
    bollinger_std: float = 2.0
    volatility_window: int = 20
    volume_change_windows: tuple[int, ...] = (1,)
    close_lags: tuple[int, ...] = (1,)
    return_lags: tuple[int, ...] = (1,)
    schema_version: str = "1.0.0"
    market_context: MarketContextConfig | None = None

    def __post_init__(self) -> None:
        if self.schema_version != "1.0.0":
            raise ContractError("INVALID_FEATURE_CONFIG", "Unsupported feature configuration schema.", field="schema_version")
        if self.market_context is not None and not isinstance(self.market_context, MarketContextConfig):
            raise ContractError("INVALID_CONTEXT_CONFIG", "A typed opt-in market context configuration is required.")
        for name in ("return_windows", "sma_windows", "ema_windows", "volume_change_windows", "close_lags", "return_lags"):
            supplied = getattr(self, name)
            if not isinstance(supplied, (tuple, list)) or not supplied:
                raise ContractError("INVALID_FEATURE_CONFIG", "A nonempty window sequence is required.", field=name)
            for value in supplied:
                _window(value, name)
            if len(set(supplied)) != len(supplied):
                raise ContractError("INVALID_FEATURE_CONFIG", "Feature windows must be unique.", field=name)
            object.__setattr__(self, name, tuple(sorted(supplied)))
        for name in ("rsi_window", "macd_fast", "macd_slow", "macd_signal", "bollinger_window", "volatility_window"):
            _window(getattr(self, name), name)
        if self.macd_fast >= self.macd_slow:
            raise ContractError("INVALID_FEATURE_CONFIG", "MACD fast window must be smaller than its slow window.", field="macd_fast")
        try:
            multiplier = float(self.bollinger_std) if type(self.bollinger_std) in (int, float) else None
            valid = multiplier is not None and isfinite(multiplier) and multiplier > 0
        except (ValueError, OverflowError, TypeError):
            valid = False
        if not valid:
            raise ContractError("INVALID_FEATURE_CONFIG", "Bollinger multiplier must be positive and finite.", field="bollinger_std")
        object.__setattr__(self, "bollinger_std", multiplier)


def _base_names(config: FeatureConfig) -> tuple[str, ...]:
    return (
        *(f"return_{window}" for window in config.return_windows),
        *(f"log_return_{window}" for window in config.return_windows),
        *(f"sma_{window}" for window in config.sma_windows),
        *(f"ema_{window}" for window in config.ema_windows),
        f"rsi_{config.rsi_window}",
        f"macd_{config.macd_fast}_{config.macd_slow}",
        f"macd_signal_{config.macd_fast}_{config.macd_slow}_{config.macd_signal}",
        f"macd_histogram_{config.macd_fast}_{config.macd_slow}_{config.macd_signal}",
        f"bollinger_middle_{config.bollinger_window}",
        f"bollinger_upper_{config.bollinger_window}",
        f"bollinger_lower_{config.bollinger_window}",
        f"volatility_{config.volatility_window}",
        *(f"volume_change_{window}" for window in config.volume_change_windows),
        *(f"close_lag_{window}" for window in config.close_lags),
        *(f"return_lag_{window}" for window in config.return_lags),
    )


def _names(config: FeatureConfig) -> tuple[str, ...]:
    base = _base_names(config)
    context = config.market_context
    if context is None:
        return base
    if any(name not in base for name in context.feature_names):
        raise ContractError("INVALID_CONTEXT_CONFIG", "Context features must exist in the declared technical feature configuration.")
    return base + tuple(f"context_{symbol}_{name}" for symbol in _APPROVED_INDICES for name in context.feature_names)


def _version(config):
    return _FEATURE_VERSION if config.market_context is None else _FEATURE_VERSION + "+market-context-v1"


def _availability(provenance: tuple[ProviderProvenance, ...]) -> datetime | None:
    if any(item.available_at is None for item in provenance):
        return None
    return max(item.available_at for item in provenance)


@dataclass(frozen=True, slots=True)
class FeatureRow:
    symbol: str
    trading_date: date
    instrument_type: InstrumentType
    values: tuple[float | None, ...]
    input_end_session: date
    source_sessions: tuple[date, ...]
    source_record_ids: tuple[str, ...]
    source_provenance: tuple[ProviderProvenance, ...]
    available_at: datetime | None
    latest_retrieved_at: datetime
    source_lineages: tuple[RecordLineage | None, ...] | None = None
    context_dependencies: tuple[ContextDependency, ...] = ()
    prediction_as_of: datetime | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.symbol, str) or self.symbol not in _SYMBOLS
                or type(self.trading_date) is not date or self.input_end_session != self.trading_date):
            raise ContractError("INVALID_FEATURE_ROW", "An approved symbol and matching Daily input end session are required.")
        role = InstrumentType.STOCK if self.symbol in _APPROVED_STOCKS else InstrumentType.INDEX
        if self.instrument_type is not role:
            raise ContractError("INVALID_FEATURE_ROW", "Feature instrument role conflicts with the approved universe.")
        for name in ("values", "source_sessions", "source_record_ids", "source_provenance"):
            supplied = getattr(self, name)
            if not isinstance(supplied, (tuple, list)) or not supplied:
                raise ContractError("INVALID_FEATURE_ROW", "Explicit feature values and prefix lineage are required.", field=name)
            object.__setattr__(self, name, tuple(supplied))
        if any(value is not None and (type(value) is not float or not isfinite(value)) for value in self.values):
            raise ContractError("INVALID_FEATURE_NUMBER", "Feature values must be finite floats or explicit None.")
        sessions = self.source_sessions
        if (any(type(session) is not date for session in sessions)
                or any(left >= right for left, right in zip(sessions, sessions[1:]))
                or sessions[-1] != self.trading_date):
            raise ContractError("INVALID_FEATURE_LINEAGE", "Feature source sessions must be an ordered prefix ending at the input session.")
        provenance = self.source_provenance
        # Legacy rows carry no evidence references. Reshaping an explicitly
        # unknown prefix must not manufacture lineage or retain stale lengths.
        unknown = self.source_lineages is None or (isinstance(self.source_lineages, (tuple, list))
                                                    and all(item is None for item in self.source_lineages))
        lineages = (None,) * len(provenance) if unknown else self.source_lineages
        if (not isinstance(lineages, (tuple, list)) or len(lineages) != len(provenance)
                or any(item is not None and not isinstance(item, RecordLineage) for item in lineages)):
            raise ContractError("INVALID_FEATURE_LINEAGE", "Explicit source lineage references must align with the feature prefix.")
        object.__setattr__(self, "source_lineages", tuple(lineages))
        for item, day, source in zip(lineages, sessions, provenance):
            if item is not None and (item.identity.symbol != self.symbol or item.trading_date != day
                                     or item.provenance != source):
                raise ContractError("INVALID_FEATURE_LINEAGE", "Feature lineage must bind the exact source key and provenance.")
        if (len(sessions) != len(provenance) or len(provenance) != len(self.source_record_ids)
                or any(not isinstance(item, ProviderProvenance) for item in provenance)
                or len({item.provider_id for item in provenance}) != 1
                or self.source_record_ids != tuple(item.source_record_id for item in provenance)):
            raise ContractError("INVALID_FEATURE_LINEAGE", "Source record identities must match the retained provenance.")
        if (self.available_at != _availability(provenance)
                or self.latest_retrieved_at != max(item.retrieved_at for item in provenance)):
            raise ContractError("INVALID_FEATURE_TIMESTAMPS", "Feature timestamps must preserve prefix availability and retrieval semantics.")
        if not isinstance(self.context_dependencies, (tuple, list)) or any(
                not isinstance(item, ContextDependency) for item in self.context_dependencies):
            raise ContractError("INVALID_CONTEXT_DEPENDENCY", "Typed context dependencies are required.")
        object.__setattr__(self, "context_dependencies", tuple(self.context_dependencies))
        if self.prediction_as_of is not None:
            cutoff = utc_cutoff(self.prediction_as_of, self.trading_date)
            object.__setattr__(self, "prediction_as_of", cutoff)
            if (self.instrument_type is not InstrumentType.STOCK or self.available_at is None
                    or max(self.available_at, self.latest_retrieved_at) > cutoff
                    or tuple(item.symbol for item in self.context_dependencies) != _APPROVED_INDICES
                    or any(item.trading_date != self.trading_date for item in self.context_dependencies)
                    or any(item.status is ContextStatus.READY and (
                        item.available_at > cutoff or item.latest_retrieved_at > cutoff) for item in self.context_dependencies)):
                raise ContractError("INVALID_CONTEXT_CUTOFF", "Stock and READY context dependencies must be known by the explicit decision cutoff.")
        elif self.context_dependencies:
            raise ContractError("INVALID_CONTEXT_CUTOFF", "Context dependencies require their explicit decision cutoff.")

    @property
    def key(self) -> tuple[str, date]:
        return self.symbol, self.trading_date

    @property
    def input_start_session(self) -> date:
        return self.source_sessions[0]


@dataclass(frozen=True, slots=True)
class FeatureSet:
    names: tuple[str, ...]
    rows: tuple[FeatureRow, ...]
    dataset_id: str
    panel_digest: str
    evidence_class: EvidenceClass
    config: FeatureConfig
    schema_version: str = "1.0.0"
    prediction_as_of: Mapping[tuple[str, date], datetime] | None = None
    horizon: str = field(default="1d", init=False)
    feature_version: str = field(default=_FEATURE_VERSION, init=False)
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (self.schema_version != "1.0.0" or not isinstance(self.dataset_id, str)
                or not self.dataset_id.strip() or not isinstance(self.panel_digest, str)
                or len(self.panel_digest) != 64 or any(char not in "0123456789abcdef" for char in self.panel_digest)
                or not isinstance(self.evidence_class, EvidenceClass) or not isinstance(self.config, FeatureConfig)):
            raise ContractError("INVALID_FEATURE_SET", "Versioned panel identity, feature config and evidence class are required.")
        if not isinstance(self.names, (tuple, list)) or tuple(self.names) != _names(self.config):
            raise ContractError("INVALID_FEATURE_SCHEMA", "Ordered feature names must match their configuration.")
        if not isinstance(self.rows, (tuple, list)) or any(not isinstance(row, FeatureRow) for row in self.rows):
            raise ContractError("INVALID_FEATURE_SET", "An explicit sequence of FeatureRow values is required.")
        rows, names = tuple(self.rows), tuple(self.names)
        expected_cutoffs = {row.key: row.prediction_as_of for row in rows if row.prediction_as_of is not None}
        supplied = {} if self.prediction_as_of is None else self.prediction_as_of
        if not isinstance(supplied, Mapping) or dict(supplied) != expected_cutoffs:
            raise ContractError("INVALID_CONTEXT_CUTOFF", "Feature decision cutoffs must bind their exact stock rows.")
        if self.config.market_context is None:
            if expected_cutoffs or any(row.context_dependencies for row in rows):
                raise ContractError("INVALID_CONTEXT_CONFIG", "Stock-only features cannot carry an undeclared context join.")
        elif set(expected_cutoffs) != {row.key for row in rows if row.instrument_type is InstrumentType.STOCK}:
            raise ContractError("INVALID_CONTEXT_CUTOFF", "Every observed target stock needs an explicit cutoff.")
        object.__setattr__(self, "prediction_as_of", MappingProxyType(dict(sorted(expected_cutoffs.items()))))
        object.__setattr__(self, "feature_version", _version(self.config))
        keys = tuple(row.key for row in rows)
        if len(set(keys)) != len(keys) or keys != tuple(sorted(keys)):
            raise ContractError("INVALID_FEATURE_ORDER", "Feature keys must be unique and in canonical order.")
        if any(len(row.values) != len(names) for row in rows):
            raise ContractError("INVALID_FEATURE_SCHEMA", "Feature value count must match the ordered feature names.")
        prefixes = {}
        for row in rows:
            previous_sessions, previous_ids, previous_provenance, previous_lineages = prefixes.get(row.symbol, ((), (), (), ()))
            expected = (previous_sessions + (row.trading_date,),
                        previous_ids + (row.source_record_ids[-1],),
                        previous_provenance + (row.source_provenance[-1],),
                        previous_lineages + (row.source_lineages[-1],))
            actual = row.source_sessions, row.source_record_ids, row.source_provenance, row.source_lineages
            if actual != expected:
                raise ContractError("INVALID_FEATURE_LINEAGE", "Every feature row must retain the complete preceding instrument prefix.")
            prefixes[row.symbol] = actual
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "dataset_id": self.dataset_id,
            "panel_digest": self.panel_digest, "evidence_class": self.evidence_class,
            "horizon": self.horizon, "feature_version": self.feature_version,
            "config": self.config, "conventions": _CONVENTIONS, "names": names, "rows": rows,
            "prediction_as_of": tuple((symbol, session, instant)
                                      for (symbol, session), instant in self.prediction_as_of.items()),
        }))

    @property
    def real_readiness_eligible(self) -> bool:
        return False

    @property
    def conventions(self) -> Mapping[str, str]:
        return _CONVENTIONS

    @property
    def by_key(self) -> Mapping[tuple[str, date], FeatureRow]:
        return MappingProxyType({row.key: row for row in self.rows})

    @property
    def lineage(self):
        return SourceLineageCatalog({(row.symbol, day): item for row in self.rows
                                     for day, item in zip(row.source_sessions, row.source_lineages)})

    @property
    def lineage_status(self):
        return self.lineage.completeness


def _number(value: float) -> float:
    if not isfinite(value):
        raise ContractError("FEATURE_NUMERIC_ERROR", "A feature calculation exceeded finite numeric bounds.")
    return float(value)


def _mean(values: list[float]) -> float:
    return _number(fsum(value / len(values) for value in values))


def _std(values: list[float]) -> float:
    mean = _mean(values)
    scale = sqrt(len(values))
    return _number(hypot(*((value - mean) / scale for value in values)))


def _ema(values: list[float | None], window: int) -> list[float | None]:
    if window > len(values):
        return [None] * len(values)
    alpha, seed, state, out = 2.0 / (window + 1), [], None, []
    for value in values:
        if value is None:
            seed, state = [], None
            out.append(None)
            continue
        if state is None:
            seed.append(value)
            if len(seed) == window:
                state = _mean(seed)
        else:
            state = _number(alpha * value + (1.0 - alpha) * state)
        out.append(state)
    return out


def _rsi(closes: list[float], window: int) -> list[float | None]:
    out: list[float | None] = [None] * len(closes)
    if window >= len(closes):
        return out
    deltas = [_number(current - previous) for previous, current in zip(closes, closes[1:])]
    gains = [max(delta, 0.0) for delta in deltas]
    losses = [max(-delta, 0.0) for delta in deltas]
    gain, loss = _mean(gains[:window]), _mean(losses[:window])
    for index in range(window, len(closes)):
        if index > window:
            gain = _number(gain * ((window - 1) / window) + gains[index - 1] / window)
            loss = _number(loss * ((window - 1) / window) + losses[index - 1] / window)
        scale = max(gain, loss)
        out[index] = 50.0 if scale == 0 else _number(100.0 * (gain / scale) / ((gain / scale) + (loss / scale)))
    return out


def _series(closes: list[float], volumes: list[float], config: FeatureConfig) -> dict[str, list[float | None]]:
    count, columns = len(closes), {}
    for window in config.return_windows:
        columns[f"return_{window}"] = [None if index < window else _number(closes[index] / closes[index - window] - 1.0)
                                       for index in range(count)]
        columns[f"log_return_{window}"] = [None if index < window else _number(log(closes[index]) - log(closes[index - window]))
                                           for index in range(count)]
    for window in config.sma_windows:
        columns[f"sma_{window}"] = [None if index + 1 < window else _mean(closes[index + 1 - window:index + 1])
                                    for index in range(count)]
    for window in config.ema_windows:
        columns[f"ema_{window}"] = _ema(closes, window)
    columns[f"rsi_{config.rsi_window}"] = _rsi(closes, config.rsi_window)
    fast, slow = _ema(closes, config.macd_fast), _ema(closes, config.macd_slow)
    macd = [None if left is None or right is None else _number(left - right) for left, right in zip(fast, slow)]
    signal = _ema(macd, config.macd_signal)
    columns[f"macd_{config.macd_fast}_{config.macd_slow}"] = macd
    columns[f"macd_signal_{config.macd_fast}_{config.macd_slow}_{config.macd_signal}"] = signal
    columns[f"macd_histogram_{config.macd_fast}_{config.macd_slow}_{config.macd_signal}"] = [
        None if left is None or right is None else _number(left - right) for left, right in zip(macd, signal)]
    middle, upper, lower, volatility = [], [], [], []
    one_returns = [None] + [_number(current / previous - 1.0) for previous, current in zip(closes, closes[1:])]
    for index in range(count):
        if index + 1 < config.bollinger_window:
            middle.append(None); upper.append(None); lower.append(None)
        else:
            values = closes[index + 1 - config.bollinger_window:index + 1]
            mean, deviation = _mean(values), _std(values)
            width = _number(config.bollinger_std * deviation)
            middle.append(mean); upper.append(_number(mean + width)); lower.append(_number(mean - width))
        volatility.append(None if index < config.volatility_window else _std(one_returns[index + 1 - config.volatility_window:index + 1]))
    columns[f"bollinger_middle_{config.bollinger_window}"] = middle
    columns[f"bollinger_upper_{config.bollinger_window}"] = upper
    columns[f"bollinger_lower_{config.bollinger_window}"] = lower
    columns[f"volatility_{config.volatility_window}"] = volatility
    for window in config.volume_change_windows:
        columns[f"volume_change_{window}"] = [
            None if index < window or volumes[index - window] == 0 else _number(volumes[index] / volumes[index - window] - 1.0)
            for index in range(count)]
    for lag in config.close_lags:
        columns[f"close_lag_{lag}"] = [None if index < lag else closes[index - lag] for index in range(count)]
    for lag in config.return_lags:
        columns[f"return_lag_{lag}"] = [None if index < lag else one_returns[index - lag] for index in range(count)]
    return columns


def build_daily_features(panel: DailyPanel, config: FeatureConfig = FeatureConfig(), *, prediction_as_of=None) -> FeatureSet:
    """Build all required indicators from each observed instrument prefix only.

    No warm-up rows are dropped. Full-panel and per-prefix digests differ when
    inputs change, while previously calculated rows remain identical after a
    future append. Synthetic/development inputs never become real readiness.
    """
    if not isinstance(panel, DailyPanel) or not isinstance(config, FeatureConfig):
        raise ContractError("INVALID_FEATURE_INPUT", "A DailyPanel and typed FeatureConfig are required.")
    names, rows = _base_names(config), []
    _names(config)  # Validate selected context column names before calculation.
    try:
        for symbol in sorted({row.symbol for row in panel.records}):
            observations = panel.records_for(symbol)
            closes, volumes = [], []
            for row in observations:
                close, volume = _number(float(row.close)), _number(float(row.volume))
                if close <= 0 or (row.volume != 0 and volume == 0):
                    raise ContractError("FEATURE_NUMERIC_ERROR", "Source values cannot be represented faithfully by finite feature numbers.")
                closes.append(close); volumes.append(volume)
            columns = _series(closes, volumes, config)
            for index, row in enumerate(observations):
                prefix = observations[:index + 1]
                provenance = tuple(source.provenance for source in prefix)
                rows.append(FeatureRow(
                    symbol=symbol, trading_date=row.trading_date, instrument_type=row.instrument_type,
                    values=tuple(columns[name][index] for name in names), input_end_session=row.trading_date,
                    source_sessions=tuple(source.trading_date for source in prefix),
                    source_record_ids=tuple(source.source_record_id for source in provenance),
                    source_provenance=provenance, available_at=_availability(provenance),
                    latest_retrieved_at=max(source.retrieved_at for source in provenance),
                    source_lineages=tuple(source.lineage for source in prefix),
                ))
    except ContractError:
        raise
    except (ArithmeticError, ValueError, TypeError):
        raise ContractError("FEATURE_NUMERIC_ERROR", "A feature calculation exceeded supported numeric bounds.") from None
    cutoffs = {}
    if config.market_context is not None:
        stock_keys = {row.key for row in rows if row.instrument_type is InstrumentType.STOCK}
        if not isinstance(prediction_as_of, Mapping) or set(prediction_as_of) != stock_keys:
            raise ContractError("INVALID_CONTEXT_CUTOFF", "Supply one explicit cutoff for each observed target stock row.")
        cutoffs = {key: utc_cutoff(value, key[1]) for key, value in prediction_as_of.items()}
        by_key = {row.key: row for row in rows}
        context = config.market_context
        join_config = {"names": context.feature_names, "positions": tuple(names.index(name) for name in context.feature_names),
                       "policy": context.missing_policy}
        joined = []
        for row in rows:
            if row.instrument_type is InstrumentType.STOCK:
                dependencies = context_dependencies(panel, by_key, join_config, cutoffs[row.key], row.trading_date)
                joined.append(replace(row, values=row.values + tuple(value for item in dependencies for value in item.values),
                                      context_dependencies=dependencies, prediction_as_of=cutoffs[row.key]))
            else:
                joined.append(replace(row, values=row.values + (None,) * (len(_APPROVED_INDICES) * len(context.feature_names))))
        rows = joined
    elif prediction_as_of is not None:
        raise ContractError("INVALID_CONTEXT_CONFIG", "Prediction cutoffs require the opt-in context configuration.")
    return FeatureSet(_names(config), tuple(rows), panel.dataset_id, panel.content_digest, panel.evidence_class,
                      config, prediction_as_of=cutoffs)


__all__ = ["FeatureConfig", "FeatureRow", "FeatureSet", "build_daily_features"]
