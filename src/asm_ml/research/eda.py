"""Descriptive Daily EDA; never loads, fills, accepts or selects market data.

Each supplied session scope is reported, including unobserved instruments and
leading/trailing absences. OHLCV statistics remain per instrument and source;
an index level is never aggregated with a stock price. A numeric normalized
volume, even zero, does not establish upstream volume semantics.

Simple returns use consecutive observed sessions in the validated DailyPanel.
Pairwise correlations match both interval endpoints, not just the end date,
so instruments with different session calendars cannot create false pairs.
These are descriptive summaries, with no as-of eligibility or predictive
performance claim. Unknown availability stays unknown.

Statistics use a local 50-digit Decimal context, independent of the caller's
context. Standard deviation is population, unannualized. Correlation requires
at least two paired returns with nonzero variance in both series; otherwise
it is explicitly undefined. Numeric range failure raises ContractError.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Context, Decimal, DecimalException, MAX_EMAX, MIN_EMIN, localcontext
from itertools import combinations
from types import MappingProxyType
from collections.abc import Mapping

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.readiness.evidence import canonical_digest


_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True, slots=True)
class NumericSummary:
    count: int
    minimum: Decimal | None
    maximum: Decimal | None
    mean: Decimal | None
    population_std: Decimal | None


@dataclass(frozen=True, slots=True)
class ReturnObservation:
    start_session: date
    end_session: date
    value: Decimal
    available_at: datetime | None


@dataclass(frozen=True, slots=True)
class SeriesEDA:
    symbol: str
    instrument_type: InstrumentType
    supplied_sessions: tuple[date, ...]
    observed_sessions: tuple[date, ...]
    missing_sessions: tuple[date, ...]
    source_id: str | None
    exchange: str | None
    currency: str | None
    adjustment_policy: str | None
    source_provenance: tuple[ProviderProvenance, ...]
    numeric_statistics: Mapping[str, NumericSummary]
    returns: tuple[ReturnObservation, ...]
    return_statistics: NumericSummary
    unknown_availability_count: int
    numeric_zero_volume_count: int
    volume_semantics: str = field(default="normalized_numeric_only", init=False)

    @property
    def expected_count(self) -> int:
        return len(self.supplied_sessions)

    @property
    def observed_count(self) -> int:
        return len(self.observed_sessions)

    @property
    def missing_count(self) -> int:
        return len(self.missing_sessions)

    @property
    def source_record_ids(self) -> tuple[str, ...]:
        return tuple(item.source_record_id for item in self.source_provenance)


@dataclass(frozen=True, slots=True)
class ReturnCorrelation:
    left_symbol: str
    right_symbol: str
    left_source_id: str | None
    right_source_id: str | None
    paired_intervals: tuple[tuple[date, date], ...]
    value: Decimal | None
    undefined_reason: str | None

    @property
    def paired_count(self) -> int:
        return len(self.paired_intervals)


@dataclass(frozen=True, slots=True)
class DailyEDAReport:
    dataset_id: str
    panel_digest: str
    evidence_class: EvidenceClass
    series: tuple[SeriesEDA, ...]
    correlations: tuple[ReturnCorrelation, ...]
    schema_version: str = field(default="1.0.0", init=False)
    horizon: str = field(default="1d", init=False)
    statistics_convention: str = field(default="decimal50_population_unannualized", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "content_digest", canonical_digest({
            "dataset_id": self.dataset_id, "panel_digest": self.panel_digest,
            "evidence_class": self.evidence_class, "series": self.series,
            "correlations": self.correlations, "schema_version": self.schema_version,
            "horizon": self.horizon, "statistics_convention": self.statistics_convention,
        }))

    @property
    def real_readiness_eligible(self) -> bool:
        return False

    def series_for(self, symbol: str) -> SeriesEDA:
        for item in self.series:
            if item.symbol == symbol:
                return item
        raise ContractError("UNKNOWN_EDA_SYMBOL", "The symbol has no supplied session scope in this report.")


def _summary(values: tuple[Decimal, ...]) -> NumericSummary:
    if not values:
        return NumericSummary(0, None, None, None, None)
    # Scaling avoids overflowing the squared deviations of very large values.
    scale = max(abs(value) for value in values)
    if scale == 0:
        return NumericSummary(len(values), min(values), max(values), Decimal(0), Decimal(0))
    scaled = tuple(value / scale for value in values)
    mean = sum(scaled, Decimal(0)) / len(values)
    variance = sum(((value - mean) ** 2 for value in scaled), Decimal(0)) / len(values)
    return NumericSummary(len(values), min(values), max(values), mean * scale, variance.sqrt() * scale)


def _correlation(left: SeriesEDA, right: SeriesEDA) -> ReturnCorrelation:
    left_values = {(row.start_session, row.end_session): row.value for row in left.returns}
    right_values = {(row.start_session, row.end_session): row.value for row in right.returns}
    intervals = tuple(sorted(left_values.keys() & right_values.keys()))
    value, reason = None, "insufficient_paired_returns"
    if len(intervals) >= 2:
        xs = tuple(left_values[key] for key in intervals)
        ys = tuple(right_values[key] for key in intervals)
        # Normalize before centering/multiplying; correlation is scale invariant.
        xscale, yscale = max(abs(x) for x in xs), max(abs(y) for y in ys)
        if xscale == 0 or yscale == 0:
            reason = "zero_variance"
        else:
            xs, ys = tuple(x / xscale for x in xs), tuple(y / yscale for y in ys)
            xmean, ymean = sum(xs, Decimal(0)) / len(xs), sum(ys, Decimal(0)) / len(ys)
            xd, yd = tuple(x - xmean for x in xs), tuple(y - ymean for y in ys)
            xx = sum((x * x for x in xd), Decimal(0))
            yy = sum((y * y for y in yd), Decimal(0))
            if xx == 0 or yy == 0:
                reason = "zero_variance"
            else:
                xy = sum((x * y for x, y in zip(xd, yd)), Decimal(0))
                value = max(Decimal(-1), min(Decimal(1), xy / (xx * yy).sqrt()))
                reason = None
    return ReturnCorrelation(left.symbol, right.symbol, left.source_id, right.source_id,
                             intervals, value, reason)


def summarize_daily_panel(panel: DailyPanel) -> DailyEDAReport:
    """Summarize an explicit normalized panel without I/O or implicit repair."""
    if not isinstance(panel, DailyPanel):
        raise ContractError("INVALID_EDA_PANEL", "A typed normalized DailyPanel is required.")
    try:
        with localcontext(Context(prec=50, Emax=MAX_EMAX, Emin=MIN_EMIN)):
            summaries = []
            for symbol, sessions in panel.sessions.items():
                rows = panel.records_for(symbol)
                observed = tuple(row.trading_date for row in rows)
                observed_set = frozenset(observed)
                returns = tuple(ReturnObservation(
                    previous.trading_date, current.trading_date, current.close / previous.close - 1,
                    None if previous.available_at is None or current.available_at is None
                    else max(previous.available_at, current.available_at),
                ) for previous, current in zip(rows, rows[1:]))
                first = rows[0] if rows else None
                role = InstrumentType.STOCK if symbol in panel.universe.stock_tickers else InstrumentType.INDEX
                summaries.append(SeriesEDA(
                    symbol, role, sessions, observed,
                    tuple(session for session in sessions if session not in observed_set),
                    first.source if first else None, first.exchange if first else None,
                    first.currency if first else None, first.adjustment_policy if first else None,
                    tuple(row.provenance for row in rows),
                    MappingProxyType({name: _summary(tuple(getattr(row, name) for row in rows)) for name in _FIELDS}),
                    returns, _summary(tuple(row.value for row in returns)),
                    sum(row.available_at is None for row in rows), sum(row.volume == 0 for row in rows),
                ))
            series = tuple(summaries)
            correlations = tuple(_correlation(left, right) for left, right in combinations(series, 2))
            return DailyEDAReport(panel.dataset_id, panel.content_digest, panel.evidence_class,
                                  series, correlations)
    except (DecimalException, OverflowError, ValueError):
        raise ContractError("EDA_NUMERIC_RANGE", "The supplied values exceed the EDA numeric representation range.") from None


__all__ = [
    "DailyEDAReport", "NumericSummary", "ReturnCorrelation", "ReturnObservation",
    "SeriesEDA", "summarize_daily_panel",
]
