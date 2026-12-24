"""DNSE real stock market daily OHLCV ingestion package."""

from asm_ml.data.ingestion.dnse_pipeline import (
    DEFAULT_INDEX_SYMBOLS,
    DEFAULT_STOCK_SYMBOLS,
    DNSE_INDEX_ALIASES,
    DNSEIngestionConfig,
    DNSEIngestionPipeline,
    HttpRequestCounters,
    TrackedDNSEHttpClient,
    compute_history_start_date,
    load_market_index_symbols,
    load_target_stock_symbols,
)
from asm_ml.data.ingestion.models import (
    ALLOWED_REAL_SOURCES,
    CANONICAL_CSV_COLUMNS,
    FORBIDDEN_SYNTHETIC_MARKERS,
    IngestedOHLCVRecord,
    IngestionReport,
    NormalizationResult,
    QuarantinedIngestionRecord,
    SymbolIngestionSummary,
)
from asm_ml.data.ingestion.normalizer import normalize_records
from asm_ml.data.ingestion.storage import (
    DNSEMarketStore,
    StoredSymbolStats,
    WriteBatchResult,
)

__all__ = [
    "ALLOWED_REAL_SOURCES",
    "CANONICAL_CSV_COLUMNS",
    "DEFAULT_INDEX_SYMBOLS",
    "DEFAULT_STOCK_SYMBOLS",
    "DNSE_INDEX_ALIASES",
    "DNSEIngestionConfig",
    "DNSEIngestionPipeline",
    "DNSEMarketStore",
    "FORBIDDEN_SYNTHETIC_MARKERS",
    "HttpRequestCounters",
    "IngestedOHLCVRecord",
    "IngestionReport",
    "NormalizationResult",
    "QuarantinedIngestionRecord",
    "StoredSymbolStats",
    "SymbolIngestionSummary",
    "TrackedDNSEHttpClient",
    "WriteBatchResult",
    "compute_history_start_date",
    "load_market_index_symbols",
    "load_target_stock_symbols",
    "normalize_records",
]
