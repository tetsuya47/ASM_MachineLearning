"""CLI for real-time DNSE market data ingestion (WebSocket streaming & HTTP intraday polling).

Isolated from scripts/ingest_dnse_daily.py and the 5-year historical store.
Reads DNSE_API_KEY and DNSE_API_SECRET strictly from process environment variables.
Never logs credentials or signatures, and never writes to data/processed/.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import logging
from pathlib import Path
import signal
import sys
import threading


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asm_ml.core.errors import AsmMlError  # noqa: E402
from asm_ml.data.realtime.universe import load_market_index_symbols, load_target_stock_symbols  # noqa: E402
from asm_ml.data.providers.dnse_auth import DNSECredentials  # noqa: E402
from asm_ml.data.realtime import (  # noqa: E402
    DEFAULT_WS_CHANNELS,
    DNSEPollingConfig,
    DNSERealtimeManager,
    DNSERealtimeStore,
    DNSEStreamConfig,
)


def _parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest real-time Vietnam stock market data from DNSE OpenAPI."
    )
    parser.add_argument(
        "--mode",
        choices=("stream", "polling", "status"),
        default="stream",
        help="Connection mode: 'stream' (WebSocket), 'polling' (HTTP intraday OHLCV), or 'status'.",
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
        help="Also include the 6 market context indices from configs/universe.yaml (for --mode polling/status).",
    )
    parser.add_argument(
        "--indices-only",
        action="store_true",
        help="Select only the 6 market context indices from configs/universe.yaml (for --mode polling/status).",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=list(DEFAULT_WS_CHANNELS),
        help="WebSocket channels for --mode stream (default: tick top_price stock_info ohlc security_definition).",
    )
    parser.add_argument(
        "--resolution",
        choices=("1", "3", "5", "15", "30", "1H"),
        default="1",
        help="Intraday OHLCV candle resolution in minutes/hours (default: 1).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Polling interval in seconds for --mode polling (default: 5.0, minimum: 1.0).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional bounded runtime in seconds before graceful shutdown.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional maximum polling cycles before graceful shutdown.",
    )
    parser.add_argument(
        "--session-date",
        default=None,
        help="Optional explicit trading session date (YYYY-MM-DD) for --mode polling.",
    )
    parser.add_argument(
        "--skip-when-closed",
        action="store_true",
        help="Do not fetch the last completed session during closed market hours.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "data" / "dnse" / "realtime"),
        help="Isolated real-time storage directory (never data/processed or historical DB dir).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Logging verbosity (never logs credentials).",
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
        if args.symbols:
            symbols = tuple(s.strip().upper() for s in args.symbols)
        elif args.indices_only:
            symbols = load_market_index_symbols(REPO_ROOT / "configs")
        elif args.include_indices:
            symbols = load_target_stock_symbols(REPO_ROOT / "configs") + load_market_index_symbols(REPO_ROOT / "configs")
        else:
            symbols = load_target_stock_symbols(REPO_ROOT / "configs")
        store = DNSERealtimeStore(args.output_dir)

        if args.mode == "status":
            manager = DNSERealtimeManager(store=store)
            print(json.dumps(manager.get_status_summary(symbols), ensure_ascii=False, indent=2))
            return 0

        credentials = DNSECredentials.from_environment()
        manager = DNSERealtimeManager(store=store, credentials=credentials)

        if args.mode == "polling":
            stop_event = threading.Event()

            def _handle_stop(_signum, _frame):
                logging.getLogger(__name__).info("Shutdown signal received; stopping poller gracefully...")
                stop_event.set()

            signal.signal(signal.SIGINT, _handle_stop)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handle_stop)

            config = DNSEPollingConfig(
                symbols=symbols,
                resolution=args.resolution,
                interval_seconds=args.interval,
                max_cycles=args.max_cycles,
                duration_seconds=args.duration,
                session_date=_parse_date(args.session_date),
                fetch_latest_session_when_closed=not args.skip_when_closed,
            )
            report = manager.run_polling(config, stop_event=stop_event)
            print(report.to_markdown())
            return 0 if report.requests_failed == 0 else 1

        # WebSocket streaming mode
        stop_event = threading.Event()

        def _handle_ws_stop(_signum, _frame):
            logging.getLogger(__name__).info("Shutdown signal received; closing WebSocket gracefully...")
            stop_event.set()

        signal.signal(signal.SIGINT, _handle_ws_stop)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_ws_stop)

        config = DNSEStreamConfig(
            symbols=symbols,
            channels=tuple(args.channels),
            ohlc_resolution=args.resolution,
            duration_seconds=args.duration,
        )
        report = manager.run_stream(config, stop_event=stop_event)
        print(report.to_markdown())
        return 0 if report.requests_failed == 0 else 1

    except AsmMlError as exc:
        logging.getLogger(__name__).error("Real-time ingestion failed [%s]: %s", exc.code, exc.message)
        return 2
    except ValueError as exc:
        logging.getLogger(__name__).error("Invalid arguments: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
