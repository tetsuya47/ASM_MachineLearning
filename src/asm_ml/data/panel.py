"""Immutable, caller-supplied Daily observations; no data acceptance or I/O.

Records are deliberately canonicalized by (symbol, trading_date). Sessions are
an explicit caller assertion, never a calendar inferred from weekdays or rows.
This panel is a software input contract, not permission or readiness evidence.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from types import MappingProxyType

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType, NormalizedDailySecurityRecord
from asm_ml.data.lineage import SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES, _APPROVED_STOCKS


class EvidenceClass(str, Enum):
    """Declared input origin; even REAL_MARKET does not imply acceptance."""

    SYNTHETIC = "synthetic"
    OFFLINE_DEVELOPMENT = "offline_development"
    REAL_MARKET = "real_market"


@dataclass(frozen=True, slots=True)
class DailyPanel:
    """Explicit normalized v2 records and per-symbol supplied session scopes.

    The universe must preserve the approved ten stocks and six context indices.
    A panel may contain a subset of them without claiming universe coverage.
    Every observed row needs a supplied session. Observations of each symbol
    must form a contiguous slice of its supplied sessions: leading/trailing
    missing observations are visible, but an internal gap is rejected so a
    later group cannot accidentally bridge it. Input row order is normalized
    explicitly; duplicate logical keys and unordered session scopes are errors.
    Consistent unknown metadata remains unknown, never accepted market data.
    """

    records: tuple[NormalizedDailySecurityRecord, ...]
    universe: UniverseConfig
    sessions: Mapping[str, tuple[date, ...]]
    evidence_class: EvidenceClass
    dataset_id: str
    schema_version: str = "1.0.0"
    ordering_policy: str = field(default="canonical_symbol_date", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.schema_version != "1.0.0":
            raise ContractError("UNSUPPORTED_PANEL_SCHEMA", "Unsupported Daily panel schema version.")
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ContractError("INVALID_DATASET_ID", "An explicit dataset identifier is required.")
        if not isinstance(self.evidence_class, EvidenceClass):
            raise ContractError("INVALID_EVIDENCE_CLASS", "An explicit EvidenceClass is required.")
        if not isinstance(self.universe, UniverseConfig):
            raise ContractError("INVALID_PANEL_UNIVERSE", "A typed approved universe is required.")
        stocks, indices = self.universe.stock_tickers, self.universe.market_indices
        if (not isinstance(stocks, (tuple, list)) or not isinstance(indices, (tuple, list))
                or any(not isinstance(value, str) for value in (*stocks, *indices))
                or len(stocks) != len(_APPROVED_STOCKS) or len(indices) != len(_APPROVED_INDICES)
                or set(stocks) != set(_APPROVED_STOCKS) or set(indices) != set(_APPROVED_INDICES)
                or self.universe.schema_version != "1.0.0"
                or not isinstance(self.universe.cross_sector_status, str)
                or not self.universe.cross_sector_status.strip()):
            raise ContractError("INVALID_PANEL_UNIVERSE", "The approved stock and index roles are required.")
        universe = UniverseConfig(_APPROVED_STOCKS, _APPROVED_INDICES,
                                  self.universe.cross_sector_status, self.universe.schema_version)
        object.__setattr__(self, "universe", universe)
        if not isinstance(self.records, Sequence) or isinstance(self.records, (str, bytes)):
            raise ContractError("INVALID_PANEL_RECORDS", "An explicit sequence of normalized v2 records is required.")
        records = tuple(self.records)
        if not records:
            raise ContractError("EMPTY_PANEL", "At least one normalized Daily observation is required.")
        if any(not isinstance(row, NormalizedDailySecurityRecord) for row in records):
            raise ContractError("INVALID_PANEL_RECORDS", "Only normalized security schema v2 records are supported.")
        if not isinstance(self.sessions, Mapping):
            raise ContractError("INVALID_PANEL_SESSIONS", "An explicit per-symbol session mapping is required.")
        symbols = frozenset(universe.all_tickers)
        scopes: dict[str, tuple[date, ...]] = {}
        for symbol, supplied in self.sessions.items():
            if not isinstance(symbol, str) or symbol not in symbols:
                raise ContractError("UNKNOWN_SESSION_SYMBOL", "Session scope contains an unapproved instrument.")
            if (not isinstance(supplied, Sequence) or isinstance(supplied, (str, bytes))
                    or not supplied or any(type(session) is not date for session in supplied)):
                raise ContractError("INVALID_PANEL_SESSIONS", "Session scopes require explicit nonempty date sequences.")
            scope = tuple(supplied)
            if any(previous >= current for previous, current in zip(scope, scope[1:])):
                raise ContractError("INVALID_SESSION_ORDER", "Supplied sessions must be unique and strictly increasing.")
            scopes[symbol] = scope
        keys, series, observed = set(), {}, {}
        session_positions = {symbol: {session: index for index, session in enumerate(scope)}
                             for symbol, scope in scopes.items()}
        for row in records:
            if row.symbol not in symbols:
                raise ContractError("UNKNOWN_PANEL_SYMBOL", "Observation is outside the approved universe.")
            expected_role = InstrumentType.STOCK if row.symbol in universe.stock_tickers else InstrumentType.INDEX
            if row.instrument_type is not expected_role:
                raise ContractError("PANEL_INSTRUMENT_ROLE_MISMATCH", "Observation conflicts with the approved instrument role.")
            key = row.symbol, row.trading_date
            if key in keys:
                raise ContractError("DUPLICATE_PANEL_KEY", "Duplicate symbol/session observations are not allowed.")
            keys.add(key)
            if row.symbol not in scopes:
                raise ContractError("PANEL_SESSION_SCOPE_REQUIRED", "Every observed instrument needs an explicit session scope.")
            if row.trading_date not in session_positions[row.symbol]:
                raise ContractError("UNKNOWN_PANEL_SESSION", "An observation is outside its supplied session scope.")
            identity = (row.source, row.exchange, row.currency, row.adjustment_policy,
                        row.lineage.identity.series_identity if row.lineage is not None else None)
            if row.symbol in series and series[row.symbol] != identity:
                raise ContractError("PANEL_SERIES_MISMATCH", "Normalized and full source lineage identities must be consistent per series.")
            series[row.symbol] = identity
            observed.setdefault(row.symbol, []).append(session_positions[row.symbol][row.trading_date])
        for positions in observed.values():
            positions.sort()
            if any(current != previous + 1 for previous, current in zip(positions, positions[1:])):
                raise ContractError("PANEL_SESSION_GAP", "An internal missing session cannot be bridged by observed rows.")
        records = tuple(sorted(records, key=lambda row: (row.symbol, row.trading_date)))
        frozen_scopes = MappingProxyType(dict(sorted(scopes.items())))
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "sessions", frozen_scopes)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "dataset_id": self.dataset_id,
            "evidence_class": self.evidence_class, "universe": universe,
            "sessions": frozen_scopes, "records": records,
            "ordering_policy": self.ordering_policy,
        }))

    @property
    def real_readiness_eligible(self) -> bool:
        return False

    @property
    def horizon(self) -> str:
        return "1d"

    @property
    def lineage(self) -> SourceLineageCatalog:
        return SourceLineageCatalog({(row.symbol, row.trading_date): row.lineage for row in self.records})

    @property
    def lineage_status(self) -> str:
        return self.lineage.completeness

    def records_for(self, symbol: str) -> tuple[NormalizedDailySecurityRecord, ...]:
        """Return canonical rows without manufacturing observations for absences."""
        if not isinstance(symbol, str) or symbol not in self.universe.all_tickers:
            raise ContractError("UNKNOWN_PANEL_SYMBOL", "An approved instrument is required.")
        return tuple(row for row in self.records if row.symbol == symbol)


__all__ = ["EvidenceClass", "DailyPanel"]
