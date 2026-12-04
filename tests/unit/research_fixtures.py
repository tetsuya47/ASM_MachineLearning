"""Small generated observations for isolated software tests, never market data."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from asm_ml.config.loader import UniverseConfig
from asm_ml.data.contracts import InstrumentType, NormalizedDailySecurityRecord
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.provenance import ProviderProvenance


UNIVERSE = UniverseConfig(
    ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS"),
    ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX"),
    "pending_lecturer_confirmation",
)
SESSIONS = (date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2))


def normalized_row(symbol, session, close, *, available=True, provider="synthetic-research"):
    kind = InstrumentType.STOCK if symbol in UNIVERSE.stock_tickers else InstrumentType.INDEX
    number = Decimal(str(close))
    instant = datetime(session.year, session.month, session.day, 9, tzinfo=timezone.utc)
    provenance = ProviderProvenance(
        provider, "Synthetic fixture", f"synthetic:{symbol}:{session}", instant + timedelta(minutes=5),
        instant if available else None, "synthetic:availability" if available else None,
        "synthetic:evidence" if available else None,
    )
    return NormalizedDailySecurityRecord(
        session, symbol, kind, "SYNTHETIC_EXCHANGE", "synthetic:exchange",
        number, number + Decimal("1"), number - Decimal("1"), number, Decimal("10"),
        "VND" if kind is InstrumentType.STOCK else None, provenance, "unadjusted",
    )


def daily_panel(*, symbols=("VIC",), closes=(10, 11, 11, 9), sessions=SESSIONS,
                evidence_class=EvidenceClass.SYNTHETIC, dataset_id="synthetic-research-panel"):
    records = tuple(normalized_row(symbol, session, close)
                    for symbol in symbols for session, close in zip(sessions, closes))
    return DailyPanel(records, UNIVERSE, {symbol: sessions for symbol in symbols}, evidence_class, dataset_id)
