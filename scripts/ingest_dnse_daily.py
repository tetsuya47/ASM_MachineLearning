"""CLI entry point for real DNSE daily OHLCV ingestion.

Reads DNSE_API_KEY and DNSE_API_SECRET strictly from process environment
variables. Never logs credentials, tokens, or signatures, and never writes to
the locked data/processed/ Test Firewall.
"""

from __future__ import annotations

import argparse
from datetime import date
import logging
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asm_ml.core.errors import AsmMlError  # noqa: E402
from asm_ml.data.ingestion import (  # noqa: E402
    DNSEIngestionConfig,
    DNSEIngestionPipeline,
    DNSEMarketStore,
    TrackedDNSEHttpClient,
    load_market_index_symbols,
    load_target_stock_symbols,
)
from asm_ml.data.providers.dnse_auth import DNSECredentials  # noqa: E402


def _parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest real Vietnam daily OHLCV stock data from DNSE OpenAPI."
    )
    parser.add_argument(
        "--mode",
        choices=("full", "incremental"),
        default="full",
        help="Ingestion mode: 'full' (5-year history) or 'incremental' (only new dates).",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=5,
        help="Target historical lookback in years (default: 5).",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Explicit inclusive start date (YYYY-MM-DD). Overrides --years.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Explicit inclusive end date (YYYY-MM-DD). Defaults to today (Asia/Ho_Chi_Minh).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Optional explicit symbols. Defaults to the 10 target stocks in configs/universe.yaml.",
    )
    parser.add_argument(
        "--include-indices",
        action="store_true",
        help="Also include the 6 market context indices from configs/universe.yaml.",
    )
    parser.add_argument(
        "--indices-only",
        action="store_true",
        help="Fetch only the 6 market context indices from configs/universe.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "data" / "dnse"),
        help="Storage directory for raw/normalized/quarantine/manifests (never data/processed).",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.5,
        help="Minimum local delay in seconds between DNSE HTTP requests (default: 0.5).",
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=None,
        help="Optional date-window chunk size in calendar days (default: single range with nextTime pagination).",
    )
    parser.add_argument(
        "--overlap-days",
        type=int,
        default=0,
        help="Optional overlap days for incremental updates (duplicates are safely ignored).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Structured logging verbosity (never logs secrets).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    try:
        credentials = DNSECredentials.from_environment()
        if args.symbols:
            symbols = tuple(s.strip().upper() for s in args.symbols)
        elif args.indices_only:
            symbols = load_market_index_symbols(REPO_ROOT / "configs")
        elif args.include_indices:
            symbols = load_target_stock_symbols(REPO_ROOT / "configs") + load_market_index_symbols(REPO_ROOT / "configs")
        else:
            symbols = load_target_stock_symbols(REPO_ROOT / "configs")
        config = DNSEIngestionConfig(
            symbols=symbols,
            mode=args.mode,
            history_years=args.years,
            start_date=_parse_date(args.start_date),
            end_date=_parse_date(args.end_date),
            chunk_days=args.chunk_days,
            incremental_overlap_days=args.overlap_days,
        )
        store = DNSEMarketStore(args.output_dir)
        client = TrackedDNSEHttpClient(
            credentials=credentials,
            local_minimum_interval_seconds=args.min_interval,
        )
        pipeline = DNSEIngestionPipeline(store=store, client=client)
        report = pipeline.run(config)
    except AsmMlError as exc:
        logging.getLogger(__name__).error("Ingestion failed [%s]: %s", exc.code, exc.message)
        return 2
    except ValueError as exc:
        logging.getLogger(__name__).error("Invalid arguments: %s", exc)
        return 2

    print(report.to_markdown())
    return 0 if not report.failed_symbols else 1


if __name__ == "__main__":
    raise SystemExit(main())
