"""Real DNSE market data service for ASM Stock Insight (5-year daily + real-time overlay).

Reuses the repository's existing DNSE real-time modules under ``src/asm_ml/data/realtime/``
(``DNSERealtimeManager``, ``DNSERealtimeStore``, ``DNSEStreamConfig``, ``DNSEPollingConfig``,
and ``classify_market_state``) and reads verified DNSE SQLite stores under ``data/dnse/``.

Never falls back to mock data and never fabricates ML predictions or evaluation metrics
when no trained, approved production model artifact exists.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import threading
from typing import Any

from frontend.services.base import (
    MARKET_INDICES,
    MODEL_NAMES,
    TARGET_TICKERS,
    MarketServiceBase,
    ServiceError,
)


logger = logging.getLogger(__name__)

_ICT = timezone(timedelta(hours=7))
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.core.errors import ContractError  # noqa: E402
from asm_ml.data.realtime.market_state import (  # noqa: E402
    MARKET_TZ,
    MarketSessionState,
    classify_market_state,
    is_market_active,
)
from asm_ml.forecasting.dnse_real_training import RealDNSEArtifactPredictor  # noqa: E402

_DEFAULT_DNSE_DIR = _REPO_ROOT / "data" / "dnse"
_DEFAULT_ARTIFACTS_DIR = _REPO_ROOT / "artifacts" / "dnse_models"

# DNSE REST/WS stock prices are quoted in thousand VND; UI format_vnd expects VND.
_STOCK_DISPLAY_MULTIPLIER = 1000.0
_STALE_ACTIVE_THRESHOLD_SECONDS = 300  # 5 minutes during active trading hours

_SESSION_LABELS_VI: dict[MarketSessionState, str] = {
    MarketSessionState.PRE_MARKET: "Trước giờ mở cửa (Pre-market)",
    MarketSessionState.CONTINUOUS_TRADING: "Đang giao dịch (Phiên sáng)",
    MarketSessionState.LUNCH_BREAK: "Nghỉ trưa",
    MarketSessionState.AFTERNOON_TRADING: "Đang giao dịch (Phiên chiều)",
    MarketSessionState.MARKET_CLOSED: "Thị trường đóng cửa",
    MarketSessionState.TRADING_HALT: "Tạm ngừng giao dịch",
    MarketSessionState.TRADING_HOLIDAY: "Nghỉ lễ giao dịch",
}


def _market_session_info(now: datetime | None = None) -> dict[str, Any]:
    instant = (now or datetime.now(timezone.utc)).astimezone(MARKET_TZ)
    state = classify_market_state(instant)
    active = is_market_active(state)
    label = _SESSION_LABELS_VI.get(state, state.value)
    if state is MarketSessionState.MARKET_CLOSED and instant.weekday() >= 5:
        label = "Thị trường đóng cửa (Cuối tuần)"
    return {
        "market_session_state": state.value,
        "market_session_label": label,
        "is_market_open": active,
    }


def _load_dnse_env_credentials() -> tuple[str, str] | None:
    api_key = os.getenv("DNSE_API_KEY", "").strip()
    api_secret = os.getenv("DNSE_API_SECRET", "").strip()
    if api_key and api_secret and "your_dnse_" not in api_key and "your_api_" not in api_key:
        return api_key, api_secret
    env_file = _REPO_ROOT / ".env"
    if not env_file.exists():
        return None
    parsed: dict[str, str] = {}
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            key = k.strip()
            if key in {"DNSE_API_KEY", "DNSE_API_SECRET"}:
                val = v.strip().strip('"').strip("'")
                if val and "your_dnse_" not in val and "your_api_" not in val:
                    parsed[key] = val
    except OSError:
        return None
    if "DNSE_API_KEY" in parsed and "DNSE_API_SECRET" in parsed:
        return parsed["DNSE_API_KEY"], parsed["DNSE_API_SECRET"]
    return None


def _hose_tick_step(price_k: float) -> float:
    if price_k < 10.0:
        return 0.01
    if price_k < 50.0:
        return 0.05
    return 0.10


def _hose_price_bounds(ref_k: float) -> tuple[float, float]:
    """Compute official HOSE ±7% ceiling & floor prices (thousand VND)."""
    import math

    if ref_k <= 0:
        return 0.0, 0.0
    raw_ceil = ref_k * 1.07
    raw_floor = ref_k * 0.93
    ceil_step = _hose_tick_step(raw_ceil)
    floor_step = _hose_tick_step(raw_floor)
    ceiling = round(math.floor((raw_ceil + 1e-9) / ceil_step) * ceil_step, 2)
    floor_p = round(math.ceil((raw_floor - 1e-9) / floor_step) * floor_step, 2)
    return ceiling, floor_p


def _parse_poll_interval() -> float:
    raw = os.getenv("DNSE_POLL_INTERVAL_SECONDS", "10").strip()
    try:
        val = float(raw)
        return max(5.0, min(3600.0, val))
    except ValueError:
        return 10.0


class DNSEMarketService(MarketServiceBase):
    """Serves real DNSE historical 5-year daily + real-time/intraday data."""

    is_mock: bool = False

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        artifacts_dir: str | Path | None = None,
        enable_live_stream: bool | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else _DEFAULT_DNSE_DIR
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else _DEFAULT_ARTIFACTS_DIR
        self.stocks_db = self.data_dir / "market_data.sqlite"
        self.indices_db = self.data_dir / "indices" / "market_data.sqlite"
        self.realtime_db = self.data_dir / "realtime" / "realtime_market.sqlite"
        self._journal_path = self.data_dir / "prediction_journal.json"
        self._predictor = RealDNSEArtifactPredictor(self.artifacts_dir)
        self._predictors: dict[str, RealDNSEArtifactPredictor] = {
            "1d": self._predictor,
            "5d": RealDNSEArtifactPredictor(self.artifacts_dir.parent / "dnse_models_5d"),
            "20d": RealDNSEArtifactPredictor(self.artifacts_dir.parent / "dnse_models_20d"),
        }
        self._recent_predictions: list[dict[str, Any]] = self._load_prediction_journal()
        self._meta_map = {item["ticker"]: item for item in TARGET_TICKERS}
        self._cache_lock = threading.RLock()
        self._daily_base_cache: dict[tuple[str, str, float], tuple[tuple[int, int, int, int], tuple[dict[str, Any], ...]]] = {}
        self._rt_latest_cache: tuple[tuple[int, int, int, int], dict[str, dict[str, Any]]] | None = None
        self._intraday_cache: dict[str, tuple[tuple[int, int, int, int], dict[str, Any]]] = {}
        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._daily_sync_thread: threading.Thread | None = None
        self._daily_sync_status = "standby"
        self._last_daily_sync_at: str | None = None
        self._stream_mode = os.getenv("DNSE_REALTIME_MODE", "hybrid").strip().lower() or "hybrid"
        if self._stream_mode not in {"stream", "poll", "hybrid"}:
            self._stream_mode = "hybrid"
        self._stream_status = "standby"
        self._last_error: str | None = None
        self._stream_started_at: str | None = None

        auto_stream = (
            enable_live_stream
            if enable_live_stream is not None
            else os.getenv("DNSE_WEB_LIVE_STREAM", "true").strip().lower() not in {"0", "false", "no", "off"}
        )
        if auto_stream:
            self._start_background_realtime()
            auto_daily = os.getenv("DNSE_AUTO_DAILY_SYNC", "true").strip().lower() not in {"0", "false", "no", "off"}
            if auto_daily:
                self._start_background_daily_sync()

    @property
    def realtime_status(self) -> str:
        return self._stream_status

    @property
    def realtime_connected(self) -> bool:
        return self._stream_status in {"connected", "polling"}

    def stop_background_realtime(self) -> None:
        self._stream_stop.set()

    def _start_background_daily_sync(self) -> None:
        creds_pair = _load_dnse_env_credentials()
        if creds_pair is None:
            self._daily_sync_status = "no_credentials"
            return

        def _sync_once() -> None:
            from asm_ml.data.ingestion import (
                DNSEIngestionConfig,
                DNSEIngestionPipeline,
                DNSEMarketStore,
                TrackedDNSEHttpClient,
            )
            from asm_ml.data.providers.dnse_auth import DNSECredentials

            self._daily_sync_status = "syncing"
            credentials = DNSECredentials(creds_pair[0], creds_pair[1])
            client = TrackedDNSEHttpClient(
                credentials=credentials,
                local_minimum_interval_seconds=0.4,
            )
            stock_syms = tuple(item["ticker"] for item in TARGET_TICKERS)
            idx_syms = tuple(MARKET_INDICES)

            stock_store = DNSEMarketStore(self.data_dir)
            DNSEIngestionPipeline(store=stock_store, client=client).run(
                DNSEIngestionConfig(
                    symbols=stock_syms,
                    mode="incremental",
                    incremental_overlap_days=2,
                )
            )
            idx_store = DNSEMarketStore(self.data_dir / "indices")
            DNSEIngestionPipeline(store=idx_store, client=client).run(
                DNSEIngestionConfig(
                    symbols=idx_syms,
                    mode="incremental",
                    incremental_overlap_days=2,
                )
            )
            self._last_daily_sync_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")
            self._daily_sync_status = "synced"

        def _daily_worker() -> None:
            last_synced_slot: str | None = None
            while not self._stream_stop.is_set():
                now_ict = datetime.now(timezone.utc).astimezone(MARKET_TZ)
                # Sync immediately on startup, once per trading day, and again after 15:15 ATC final close
                slot = f"{now_ict.date().isoformat()}:{'post_close' if (now_ict.hour > 15 or (now_ict.hour == 15 and now_ict.minute >= 15)) else 'intraday'}"
                if slot != last_synced_slot:
                    try:
                        _sync_once()
                        last_synced_slot = slot
                    except Exception as exc:
                        self._daily_sync_status = f"error:{type(exc).__name__}"
                        logger.warning("Background DNSE daily sync failed: %s", type(exc).__name__)
                self._stream_stop.wait(900.0)  # Re-check every 15 minutes

        self._daily_sync_thread = threading.Thread(
            target=_daily_worker,
            name="dnse-auto-daily-sync",
            daemon=True,
        )
        self._daily_sync_thread.start()

    def _start_background_realtime(self) -> None:
        creds_pair = _load_dnse_env_credentials()
        if creds_pair is None:
            self._stream_status = "no_credentials"
            self._last_error = "Chưa cấu hình DNSE_API_KEY / DNSE_API_SECRET."
            return

        ws_url_override = os.getenv("DNSE_WS_URL", "").strip() or None
        poll_interval = _parse_poll_interval()
        mode = self._stream_mode

        def _worker() -> None:
            try:
                from asm_ml.data.providers.dnse_auth import DNSECredentials
                from asm_ml.data.realtime import (
                    DNSE_WS_URL,
                    DNSEPollingConfig,
                    DNSERealtimeManager,
                    DNSERealtimeStore,
                    DNSEStreamConfig,
                )

                credentials = DNSECredentials(creds_pair[0], creds_pair[1])
                store = DNSERealtimeStore(self.data_dir / "realtime")
                manager = DNSERealtimeManager(store=store, credentials=credentials)
                symbols = tuple(item["ticker"] for item in TARGET_TICKERS)
                self._stream_started_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")

                if mode == "poll":
                    self._stream_status = "polling"
                    poll_cfg = DNSEPollingConfig(
                        symbols=symbols,
                        resolution="1",
                        interval_seconds=poll_interval,
                        fetch_latest_session_when_closed=True,
                    )
                    manager.run_polling(poll_cfg, stop_event=self._stream_stop)
                    if not self._stream_stop.is_set():
                        self._stream_status = "stopped"
                    return

                if mode == "hybrid":
                    try:
                        self._stream_status = "polling"
                        warmup_cfg = DNSEPollingConfig(
                            symbols=symbols,
                            resolution="1",
                            interval_seconds=max(5.0, min(15.0, poll_interval)),
                            max_cycles=1,
                            fetch_latest_session_when_closed=True,
                        )
                        manager.run_polling(warmup_cfg, stop_event=self._stream_stop)
                    except Exception as poll_exc:
                        logger.warning("Hybrid initial poll failed: %s", type(poll_exc).__name__)

                    def _hybrid_poll_loop() -> None:
                        hybrid_interval = max(5.0, min(15.0, poll_interval))
                        loop_cfg = DNSEPollingConfig(
                            symbols=symbols,
                            resolution="1",
                            interval_seconds=hybrid_interval,
                            fetch_latest_session_when_closed=False,
                        )
                        while not self._stream_stop.wait(hybrid_interval):
                            if not _market_session_info()["is_market_open"]:
                                continue
                            try:
                                manager.run_polling(
                                    DNSEPollingConfig(
                                        symbols=loop_cfg.symbols,
                                        resolution="1",
                                        interval_seconds=loop_cfg.interval_seconds,
                                        max_cycles=1,
                                        fetch_latest_session_when_closed=False,
                                    ),
                                    stop_event=self._stream_stop,
                                )
                            except Exception as loop_exc:
                                logger.warning("Hybrid periodic intraday poll error: %s", type(loop_exc).__name__)

                    threading.Thread(
                        target=_hybrid_poll_loop,
                        name="dnse-hybrid-intraday-poller",
                        daemon=True,
                    ).start()

                self._stream_status = "connected"
                stream_cfg = DNSEStreamConfig(
                    symbols=symbols,
                    channels=("tick", "top_price", "stock_info", "ohlc", "security_definition"),
                    url=ws_url_override or DNSE_WS_URL,
                    max_reconnects=100,
                    recv_timeout_seconds=2.0,
                )
                report = manager.run_stream(stream_cfg, stop_event=self._stream_stop)
                if not self._stream_stop.is_set():
                    if report.requests_failed > 0 and report.requests_succeeded == 0:
                        self._stream_status = "error:auth_or_connection"
                        self._last_error = "Không thể xác thực hoặc kết nối luồng WebSocket DNSE."
                    else:
                        self._stream_status = "disconnected"
            except Exception as exc:
                self._stream_status = f"error:{type(exc).__name__}"
                self._last_error = f"Luồng DNSE real-time tạm gián đoạn ({type(exc).__name__})."
                logger.warning("Background DNSE real-time worker stopped: %s", type(exc).__name__)

        self._stream_status = "connecting"
        self._stream_thread = threading.Thread(
            target=_worker, name="dnse-web-realtime-stream", daemon=True
        )
        self._stream_thread.start()

    @staticmethod
    def _db_file_sig(db_path: Path) -> tuple[int, int, int, int]:
        """Return (mtime_ns, size, wal_mtime_ns, wal_size) so WAL writes invalidate caches immediately."""
        try:
            st = db_path.stat()
            m1, s1 = st.st_mtime_ns, st.st_size
        except OSError:
            m1, s1 = 0, 0
        wal_path = Path(f"{db_path}-wal")
        try:
            wst = wal_path.stat()
            m2, s2 = wst.st_mtime_ns, wst.st_size
        except OSError:
            m2, s2 = 0, 0
        return (m1, s1, m2, s2)

    @staticmethod
    def _query_db(db_path: Path, query: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        if not db_path.exists():
            return []
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            return conn.execute(query, params).fetchall()

    def _load_realtime_latest_map(self) -> dict[str, dict[str, Any]]:
        """Read newest real-time event per symbol from realtime_market.sqlite (mtime/WAL cached)."""
        if not self.realtime_db.exists():
            return {}
        sig = self._db_file_sig(self.realtime_db)
        with self._cache_lock:
            if self._rt_latest_cache is not None and self._rt_latest_cache[0] == sig:
                return self._rt_latest_cache[1]
        rows = self._query_db(
            self.realtime_db,
            """
            SELECT symbol, data_type, event_timestamp, trading_date,
                   last_price, open, high, low, close, volume, received_at,
                   market_state, source, channel_or_endpoint, bid_price, ask_price
            FROM latest_market_state
            ORDER BY event_timestamp DESC
            """,
        )
        priority = {"tick": 3, "market_quote": 2, "intraday_ohlcv": 1}
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            (
                sym, dtype, ev_ts, t_date, last_p, o, h, l, c, vol,
                recv_at, m_state, source, chan, bid_p, ask_p,
            ) = row
            price_str = last_p or c
            if not price_str:
                continue
            cand = {
                "symbol": sym,
                "data_type": dtype,
                "event_timestamp": ev_ts,
                "trading_date": t_date,
                "price": float(price_str),
                "open": float(o) if o else None,
                "high": float(h) if h else None,
                "low": float(l) if l else None,
                "close": float(c) if c else None,
                "volume": int(float(vol)) if vol else None,
                "received_at": recv_at,
                "market_state": m_state,
                "source": source,
                "channel_or_endpoint": chan,
                "bid_price": float(bid_p) if bid_p else None,
                "ask_price": float(ask_p) if ask_p else None,
                "_prio": priority.get(dtype, 0),
            }
            existing = latest.get(sym)
            if existing is None or (cand["event_timestamp"], cand["_prio"]) > (
                existing["event_timestamp"],
                existing["_prio"],
            ):
                latest[sym] = cand
        # Aggregate full-session intraday OHLCV (open, high, low, cumulative volume)
        # so an in-progress/lunch-break session shows full-day OHLCV instead of a single 1m bar.
        agg_rows = self._query_db(
            self.realtime_db,
            """
            SELECT symbol, trading_date,
                   MIN(CAST(low AS REAL)),
                   MAX(CAST(high AS REAL)),
                   SUM(CAST(volume AS REAL))
            FROM realtime_events
            WHERE data_type = 'intraday_ohlcv'
            GROUP BY symbol, trading_date
            """,
        )
        agg_map: dict[tuple[str, str], tuple[float | None, float | None, int | None]] = {
            (r[0], r[1]): (
                float(r[2]) if r[2] is not None else None,
                float(r[3]) if r[3] is not None else None,
                int(round(float(r[4]))) if r[4] is not None else None,
            )
            for r in agg_rows
        }
        first_open_rows = self._query_db(
            self.realtime_db,
            """
            SELECT r.symbol, r.trading_date, CAST(r.open AS REAL)
            FROM realtime_events r
            INNER JOIN (
                SELECT symbol, trading_date, MIN(event_timestamp) AS min_ts
                FROM realtime_events
                WHERE data_type = 'intraday_ohlcv'
                GROUP BY symbol, trading_date
            ) f ON r.symbol = f.symbol AND r.trading_date = f.trading_date AND r.event_timestamp = f.min_ts
            WHERE r.data_type = 'intraday_ohlcv'
            """,
        )
        open_map: dict[tuple[str, str], float] = {
            (r[0], r[1]): float(r[2]) for r in first_open_rows if r[2] is not None
        }
        for sym, cand in latest.items():
            key = (sym, cand["trading_date"])
            if key in agg_map:
                low_s, high_s, vol_s = agg_map[key]
                if key in open_map:
                    cand["open"] = open_map[key]
                if low_s is not None:
                    cand["low"] = min(low_s, cand["price"]) if cand["low"] is None else min(low_s, cand["low"], cand["price"])
                if high_s is not None:
                    cand["high"] = max(high_s, cand["price"]) if cand["high"] is None else max(high_s, cand["high"], cand["price"])
                if vol_s is not None and cand["data_type"] == "intraday_ohlcv":
                    cand["volume"] = vol_s
        with self._cache_lock:
            self._rt_latest_cache = (sig, latest)
        return latest

    def _freshness_info(
        self,
        session_date: str | None,
        rt_map: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        session_info = _market_session_info(now_utc)
        rt_timestamps = [v["event_timestamp"] for v in rt_map.values() if v.get("event_timestamp")]
        newest_iso = max(rt_timestamps) if rt_timestamps else None
        newest_dt: datetime | None = None
        if newest_iso:
            try:
                newest_dt = datetime.fromisoformat(newest_iso).astimezone(_ICT)
            except ValueError:
                newest_dt = None

        is_stale = False
        stale_reason: str | None = None

        if newest_dt is None:
            is_stale = True
            stale_reason = "Chưa có bản ghi intraday/real-time; đang hiển thị dữ liệu lịch sử DNSE theo ngày."
        elif session_info["is_market_open"]:
            age_sec = (now_utc - newest_dt.astimezone(timezone.utc)).total_seconds()
            if age_sec > _STALE_ACTIVE_THRESHOLD_SECONDS:
                is_stale = True
                stale_reason = (
                    f"Dữ liệu real-time cập nhật lần cuối cách đây {int(age_sec // 60)} phút "
                    f"(trạng thái luồng: {self._stream_status})."
                )
        else:
            stale_reason = f"Đang hiển thị phiên giao dịch gần nhất ({session_info['market_session_label']})."

        if self._stream_status.startswith("error:") or self._stream_status == "no_credentials":
            is_stale = True
            stale_reason = self._last_error or f"Luồng real-time DNSE chưa sẵn sàng ({self._stream_status})."

        if newest_dt is not None:
            updated_label = f"{newest_dt.strftime('%d/%m/%Y %H:%M')} ICT · DNSE ({session_info['market_session_label']})"
            last_rt_iso = newest_dt.isoformat(timespec="seconds")
        else:
            updated_label = f"{session_date or '—'} · DNSE ({session_info['market_session_label']})"
            last_rt_iso = None

        return {
            **session_info,
            "is_stale": is_stale,
            "stale_reason": stale_reason,
            "last_realtime_timestamp": last_rt_iso,
            "updated_at": updated_label,
            "realtime_status": self._stream_status,
            "realtime_connected": self.realtime_connected,
            "realtime_mode": self._stream_mode,
            "last_error": self._last_error,
        }

    def _load_series(
        self,
        db_path: Path,
        symbol: str,
        *,
        multiplier: float,
        realtime_entry: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        cache_key = (str(db_path), symbol, multiplier)
        sig = self._db_file_sig(db_path)
        with self._cache_lock:
            cached = self._daily_base_cache.get(cache_key)
        if cached is not None and cached[0] == sig:
            base_series = cached[1]
        else:
            rows = self._query_db(
                db_path,
                """
                SELECT trading_date, open, high, low, close, volume
                FROM daily_ohlcv
                WHERE symbol = ?
                ORDER BY trading_date ASC
                """,
                (symbol,),
            )
            built: list[dict[str, Any]] = []
            prev_close: float | None = None
            for t_date, o, h, l, c, v in rows:
                open_v = round(float(o) * multiplier, 2)
                high_v = round(float(h) * multiplier, 2)
                low_v = round(float(l) * multiplier, 2)
                close_v = round(float(c) * multiplier, 2)
                vol_v = int(round(float(v)))
                if prev_close is None or prev_close == 0:
                    change = 0.0
                    change_pct = 0.0
                else:
                    change = round(close_v - prev_close, 2)
                    change_pct = round((change / prev_close) * 100.0, 2)
                built.append(
                    {
                        "trading_date": t_date,
                        "open": open_v,
                        "high": high_v,
                        "low": low_v,
                        "close": close_v,
                        "volume": vol_v,
                        "change": change,
                        "change_pct": change_pct,
                    }
                )
                prev_close = close_v
            base_series = tuple(built)
            with self._cache_lock:
                self._daily_base_cache[cache_key] = (sig, base_series)

        series: list[dict[str, Any]] = list(base_series)

        if realtime_entry is not None and series:
            rt_date = realtime_entry["trading_date"]
            rt_price = round(realtime_entry["price"] * multiplier, 2)
            last_row = series[-1]
            if rt_date > last_row["trading_date"]:
                ref_close = last_row["close"]
                change = round(rt_price - ref_close, 2)
                change_pct = round((change / ref_close) * 100.0, 2) if ref_close else 0.0
                open_p = round(realtime_entry["open"] * multiplier, 2) if realtime_entry["open"] else rt_price
                high_p = round(realtime_entry["high"] * multiplier, 2) if realtime_entry["high"] else max(open_p, rt_price)
                low_p = round(realtime_entry["low"] * multiplier, 2) if realtime_entry["low"] else min(open_p, rt_price)
                series.append(
                    {
                        "trading_date": rt_date,
                        "open": open_p,
                        "high": max(high_p, open_p, rt_price),
                        "low": min(low_p, open_p, rt_price),
                        "close": rt_price,
                        "volume": realtime_entry["volume"] or 0,
                        "change": change,
                        "change_pct": change_pct,
                    }
                )
            elif rt_date == last_row["trading_date"]:
                last_row = dict(last_row)
                ref_close = series[-2]["close"] if len(series) >= 2 else last_row["open"]
                change = round(rt_price - ref_close, 2)
                change_pct = round((change / ref_close) * 100.0, 2) if ref_close else 0.0
                last_row["close"] = rt_price
                last_row["high"] = max(last_row["high"], rt_price)
                last_row["low"] = min(last_row["low"], rt_price)
                last_row["change"] = change
                last_row["change_pct"] = change_pct
                if realtime_entry["data_type"] in {"tick", "market_quote"} and realtime_entry["volume"]:
                    last_row["volume"] = max(last_row["volume"], realtime_entry["volume"])
                series[-1] = last_row
        return series

    def get_stocks(self) -> dict[str, Any]:
        if not self.stocks_db.exists():
            raise ServiceError(
                "Dữ liệu thực DNSE chưa sẵn sàng (thiếu data/dnse/market_data.sqlite). "
                "Vui lòng chạy scripts/ingest_dnse_daily.py để tải dữ liệu lịch sử DNSE."
            )
        rt_map = self._load_realtime_latest_map()
        items: list[dict[str, Any]] = []
        latest_dates: list[str] = []

        for meta in TARGET_TICKERS:
            ticker = meta["ticker"]
            rt_entry = rt_map.get(ticker)
            series = self._load_series(
                self.stocks_db,
                ticker,
                multiplier=_STOCK_DISPLAY_MULTIPLIER,
                realtime_entry=rt_entry,
            )
            if not series:
                continue
            latest = series[-1]
            latest_dates.append(latest["trading_date"])
            items.append(
                {
                    "ticker": ticker,
                    "name": meta["name"],
                    "sector": meta["sector"],
                    "trading_date": latest["trading_date"],
                    "open": latest["open"],
                    "high": latest["high"],
                    "low": latest["low"],
                    "close": latest["close"],
                    "change": latest["change"],
                    "change_pct": latest["change_pct"],
                    "volume": latest["volume"],
                    "data_source": "DNSE OpenAPI",
                    "realtime_data_type": rt_entry["data_type"] if rt_entry else "daily_ohlcv",
                    "event_timestamp": rt_entry["event_timestamp"] if rt_entry else None,
                }
            )

        session_date = max(latest_dates) if latest_dates else None
        freshness = self._freshness_info(session_date, rt_map)
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI (Dữ liệu thực & Real-time)",
            "session_date": session_date,
            **freshness,
            "items": items,
        }

    def get_stock_detail(self, ticker: str) -> dict[str, Any]:
        code = ticker.upper()
        meta = self._meta_map.get(code)
        if meta is None:
            return {
                "is_mock": False,
                "data_source": "DNSE OpenAPI (Dữ liệu thực & Real-time)",
                "data_status": "Mã không nằm trong danh mục 10 cổ phiếu mục tiêu",
                "ticker": code,
                "name": code,
                "sector": "—",
                "session_date": "—",
                "updated_at": "—",
                "history": [],
            }
        if not self.stocks_db.exists():
            raise ServiceError(
                "Dữ liệu thực DNSE chưa sẵn sàng (thiếu data/dnse/market_data.sqlite)."
            )
        rt_map = self._load_realtime_latest_map()
        history = self._load_series(
            self.stocks_db,
            code,
            multiplier=_STOCK_DISPLAY_MULTIPLIER,
            realtime_entry=rt_map.get(code),
        )
        session_date = history[-1]["trading_date"] if history else "—"
        freshness = self._freshness_info(session_date, rt_map)
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI (Dữ liệu thực & Real-time)",
            "data_status": f"Dữ liệu thực DNSE ({len(history)} phiên) · {freshness['market_session_label']}",
            "ticker": code,
            "name": meta["name"],
            "sector": meta["sector"],
            "session_date": session_date,
            **freshness,
            "history": history,
        }

    def get_intraday_series(self, ticker: str) -> dict[str, Any]:
        """Return real 1-minute intraday OHLCV bars for the latest trading session (mtime/WAL cached)."""
        code = ticker.strip().upper()
        if not self.realtime_db.exists():
            return {"is_mock": False, "ticker": code, "trading_date": None, "bars": []}
        sig = self._db_file_sig(self.realtime_db)
        with self._cache_lock:
            cached = self._intraday_cache.get(code)
            if cached is not None and cached[0] == sig:
                return cached[1]
        latest_row = self._query_db(
            self.realtime_db,
            """
            SELECT MAX(trading_date)
            FROM realtime_events
            WHERE symbol = ? AND data_type = 'intraday_ohlcv'
            """,
            (code,),
        )
        t_date = latest_row[0][0] if latest_row and latest_row[0][0] else None
        if not t_date:
            return {"is_mock": False, "ticker": code, "trading_date": None, "bars": []}
        rows = self._query_db(
            self.realtime_db,
            """
            SELECT event_timestamp, open, high, low, close, volume
            FROM realtime_events
            WHERE symbol = ? AND data_type = 'intraday_ohlcv' AND trading_date = ?
            ORDER BY event_timestamp ASC
            """,
            (code, t_date),
        )
        bars: list[dict[str, Any]] = []
        for ev_ts, o, h, l, c, v in rows:
            if not (o and h and l and c):
                continue
            try:
                ts_ict = datetime.fromisoformat(str(ev_ts)).astimezone(_ICT).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                ts_ict = str(ev_ts)
            bars.append(
                {
                    "trading_date": ts_ict,
                    "open": round(float(o) * _STOCK_DISPLAY_MULTIPLIER, 2),
                    "high": round(float(h) * _STOCK_DISPLAY_MULTIPLIER, 2),
                    "low": round(float(l) * _STOCK_DISPLAY_MULTIPLIER, 2),
                    "close": round(float(c) * _STOCK_DISPLAY_MULTIPLIER, 2),
                    "volume": int(round(float(v))) if v else 0,
                }
            )
        result = {
            "is_mock": False,
            "data_source": "DNSE OpenAPI Intraday (1m)",
            "ticker": code,
            "trading_date": str(t_date),
            "count": len(bars),
            "bars": bars,
        }
        with self._cache_lock:
            self._intraday_cache[code] = (sig, result)
        return result

    def get_market_latest(self) -> dict[str, Any]:
        if not self.indices_db.exists():
            raise ServiceError(
                "Dữ liệu chỉ số thực DNSE chưa sẵn sàng (thiếu data/dnse/indices/market_data.sqlite)."
            )
        rt_map = self._load_realtime_latest_map()
        items: list[dict[str, Any]] = []
        latest_dates: list[str] = []

        for idx in MARKET_INDICES:
            series = self._load_series(
                self.indices_db,
                idx,
                multiplier=1.0,
                realtime_entry=rt_map.get(idx),
            )
            if not series:
                continue
            latest = series[-1]
            latest_dates.append(latest["trading_date"])
            items.append(
                {
                    "index_code": idx,
                    "trading_date": latest["trading_date"],
                    "close": latest["close"],
                    "change": latest["change"],
                    "change_pct": latest["change_pct"],
                    "data_source": "DNSE OpenAPI",
                }
            )

        session_date = max(latest_dates) if latest_dates else None
        freshness = self._freshness_info(session_date, rt_map)
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI (Dữ liệu thực & Real-time)",
            "session_date": session_date,
            **freshness,
            "items": items,
        }

    def get_realtime_latest(self) -> dict[str, Any]:
        """Return latest persisted real-time states from DNSERealtimeStore."""
        rt_map = self._load_realtime_latest_map()
        items: list[dict[str, Any]] = []
        for meta in TARGET_TICKERS:
            sym = meta["ticker"]
            entry = rt_map.get(sym)
            if entry is None:
                continue
            items.append(
                {
                    "symbol": sym,
                    "name": meta["name"],
                    "data_type": entry["data_type"],
                    "trading_date": entry["trading_date"],
                    "event_timestamp": entry["event_timestamp"],
                    "received_at": entry["received_at"],
                    "price_vnd": round(entry["price"] * _STOCK_DISPLAY_MULTIPLIER, 2),
                    "open_vnd": round(entry["open"] * _STOCK_DISPLAY_MULTIPLIER, 2) if entry["open"] is not None else None,
                    "high_vnd": round(entry["high"] * _STOCK_DISPLAY_MULTIPLIER, 2) if entry["high"] is not None else None,
                    "low_vnd": round(entry["low"] * _STOCK_DISPLAY_MULTIPLIER, 2) if entry["low"] is not None else None,
                    "volume": entry["volume"],
                    "bid_price_vnd": round(entry["bid_price"] * _STOCK_DISPLAY_MULTIPLIER, 2) if entry["bid_price"] is not None else None,
                    "ask_price_vnd": round(entry["ask_price"] * _STOCK_DISPLAY_MULTIPLIER, 2) if entry["ask_price"] is not None else None,
                    "source": entry["source"],
                    "channel_or_endpoint": entry["channel_or_endpoint"],
                    "market_state": entry["market_state"],
                }
            )
        session_dates = [it["trading_date"] for it in items if it.get("trading_date")]
        session_date = max(session_dates) if session_dates else None
        freshness = self._freshness_info(session_date, rt_map)
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI Realtime",
            "session_date": session_date,
            **freshness,
            "count": len(items),
            "items": items,
        }

    def get_price_board(self) -> dict[str, Any]:
        """Return real DNSE data shaped for the Vietnamese electronic price board (Bảng giá)."""
        if not self.stocks_db.exists() or not self.indices_db.exists():
            raise ServiceError("Dữ liệu thực DNSE chưa sẵn sàng cho bảng giá.")

        rt_map = self._load_realtime_latest_map()

        # Latest real bid/ask from order_book or market_quote if received via DNSE WebSocket
        ob_rows = self._query_db(
            self.realtime_db,
            """
            SELECT symbol, data_type, bid_price, bid_volume, ask_price, ask_volume, matched_volume, volume
            FROM latest_market_state
            WHERE data_type IN ('order_book', 'market_quote', 'tick', 'intraday_ohlcv')
            """,
        )
        book_map: dict[str, dict[str, float | int | None]] = {}
        last_vol_map: dict[str, int | None] = {}
        for sym, dtype, bp, bv, ap, av, mv, vol in ob_rows:
            entry = book_map.setdefault(
                sym,
                {"bid_price": None, "bid_volume": None, "ask_price": None, "ask_volume": None},
            )
            if bp is not None and (entry["bid_price"] is None or dtype == "order_book"):
                entry["bid_price"] = round(float(bp), 2)
            if bv is not None and (entry["bid_volume"] is None or dtype == "order_book"):
                entry["bid_volume"] = int(round(float(bv)))
            if ap is not None and (entry["ask_price"] is None or dtype == "order_book"):
                entry["ask_price"] = round(float(ap), 2)
            if av is not None and (entry["ask_volume"] is None or dtype == "order_book"):
                entry["ask_volume"] = int(round(float(av)))
            if dtype == "tick" and mv is not None:
                last_vol_map[sym] = int(round(float(mv)))
            elif sym not in last_vol_map and vol is not None:
                last_vol_map[sym] = int(round(float(vol)))

        freshness = self._freshness_info(None, rt_map)
        state_val = freshness["market_session_state"]
        session_code = (
            "Live"
            if freshness["is_market_open"]
            else ("Break" if state_val == "lunch_break" else "Closed")
        )

        # Build 6 index sparklines + summary rows (real DNSE daily + intraday if newer)
        index_rows: list[dict[str, Any]] = []
        for idx in MARKET_INDICES:
            series = self._load_series(
                self.indices_db,
                idx,
                multiplier=1.0,
                realtime_entry=rt_map.get(idx),
            )
            if not series:
                continue
            latest = series[-1]
            prev_close = series[-2]["close"] if len(series) >= 2 else latest["open"]
            tail = series[-22:]
            index_rows.append(
                {
                    "index_code": idx,
                    "trading_date": latest["trading_date"],
                    "close": latest["close"],
                    "ref_close": prev_close,
                    "change": latest["change"],
                    "change_pct": latest["change_pct"],
                    "volume": latest["volume"],
                    "sparkline_dates": [r["trading_date"] for r in tail],
                    "sparkline_closes": [r["close"] for r in tail],
                    "sparkline_volumes": [r["volume"] for r in tail],
                }
            )

        # Build 10 stock price-board rows (prices in thousand VND matching HOSE/SSI board display)
        stock_rows: list[dict[str, Any]] = []
        latest_dates: list[str] = []
        for meta in TARGET_TICKERS:
            ticker = meta["ticker"]
            series = self._load_series(
                self.stocks_db,
                ticker,
                multiplier=1.0,
                realtime_entry=rt_map.get(ticker),
            )
            if not series:
                continue
            latest = series[-1]
            ref_price = series[-2]["close"] if len(series) >= 2 else latest["open"]
            ceiling, floor_p = _hose_price_bounds(ref_price)
            latest_dates.append(latest["trading_date"])
            ob = book_map.get(ticker, {})
            stock_rows.append(
                {
                    "ticker": ticker,
                    "name": meta["name"],
                    "sector": meta["sector"],
                    "trading_date": latest["trading_date"],
                    "session_code": session_code,
                    "ceiling": ceiling,
                    "floor": floor_p,
                    "ref_price": round(ref_price, 2),
                    "bid_price": ob.get("bid_price"),
                    "bid_volume": ob.get("bid_volume"),
                    "match_price": round(latest["close"], 2),
                    "match_volume": last_vol_map.get(ticker),
                    "change": round(latest["change"], 2),
                    "change_pct": round(latest["change_pct"], 2),
                    "ask_price": ob.get("ask_price"),
                    "ask_volume": ob.get("ask_volume"),
                    "total_volume": int(latest["volume"]),
                    "open": round(latest["open"], 2),
                    "high": round(latest["high"], 2),
                    "low": round(latest["low"], 2),
                }
            )

        session_date = max(latest_dates) if latest_dates else None
        freshness = self._freshness_info(session_date, rt_map)
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI (Dữ liệu thực & Real-time)",
            "session_date": session_date,
            "session_code": session_code,
            **freshness,
            "indices": index_rows,
            "stocks": stock_rows,
        }

    def _get_predictor(self, horizon: str = "1d") -> tuple[str, RealDNSEArtifactPredictor]:
        hz = str(horizon or "1d").strip().lower()
        if hz not in self._predictors:
            raise ServiceError(f"Kỳ hạn dự báo '{horizon}' chưa được hỗ trợ (chọn 1d, 5d hoặc 20d).")
        return hz, self._predictors[hz]

    def predict_next_session(
        self,
        ticker: str,
        *,
        model_name: str | None = None,
        horizon: str = "1d",
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        code = (ticker or "HPG").strip().upper()
        if code not in self._meta_map:
            raise ServiceError(f"Mã {code} không nằm trong danh mục 10 cổ phiếu mục tiêu.")
        if not self.stocks_db.exists() or not self.indices_db.exists():
            raise ServiceError("Thiếu kho dữ liệu thực DNSE (cổ phiếu hoặc chỉ số) để tính đặc trưng dự báo.")
        hz, predictor = self._get_predictor(horizon)
        if not predictor.is_available:
            raise ServiceError(
                f"Chưa có artifact mô hình Machine Learning cho kỳ hạn {hz} ({code})."
            )
        rt_map = self._load_realtime_latest_map()
        # Use raw DNSE price scale (multiplier=1.0) matching the exact scale used during training
        raw_series = self._load_series(
            self.stocks_db,
            code,
            multiplier=1.0,
            realtime_entry=rt_map.get(code),
        )
        if as_of_date:
            cutoff = str(as_of_date).strip()[:10]
            raw_series = [r for r in raw_series if str(r.get("trading_date", "")) <= cutoff]
            if len(raw_series) < 60:
                raise ServiceError(
                    f"Chưa đủ 60 phiên lịch sử tính đến ngày {cutoff} để tạo dự báo cho {code} (hiện có {len(raw_series)})."
                )
        try:
            result = predictor.predict_latest_session(
                code,
                raw_series,
                self.indices_db,
                model_name=model_name,
            )
        except ContractError as exc:
            raise ServiceError(str(exc)) from exc
        self._recent_predictions.insert(0, dict(result))
        del self._recent_predictions[200:]
        self._save_prediction_journal()
        return result

    def _load_prediction_journal(self) -> list[dict[str, Any]]:
        try:
            if not self._journal_path.exists():
                return []
            raw = json.loads(self._journal_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [dict(item) for item in raw[:200] if isinstance(item, dict)]
        except (OSError, ValueError, TypeError):
            pass
        return []

    def _save_prediction_journal(self) -> None:
        try:
            self._journal_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._journal_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._recent_predictions[:200], ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._journal_path)
        except OSError:
            pass

    def reconcile_prediction(self, record: dict[str, Any]) -> dict[str, Any]:
        """Auto-reconcile a prediction once the target future completed daily close (t+h) is stored."""
        updated = dict(record)
        ticker = str(updated.get("ticker") or "").strip().upper()
        input_session = str(updated.get("input_session") or "").strip()
        if not ticker or not input_session or not self.stocks_db.exists():
            return updated

        hz = str(updated.get("horizon") or "1d").strip().lower()
        offset = int(updated.get("horizon_sessions") or {"1d": 1, "5d": 5, "20d": 20}.get(hz, 1))
        rows = self._query_db(
            self.stocks_db,
            """
            SELECT trading_date, close
            FROM daily_ohlcv
            WHERE symbol = ? AND trading_date >= ?
            ORDER BY trading_date ASC
            LIMIT ?
            """,
            (ticker, input_session, offset + 1),
        )
        if len(rows) < offset + 1 or str(rows[0][0]) != input_session:
            return updated

        base_close = float(rows[0][1])
        next_date = str(rows[offset][0])
        next_close = float(rows[offset][1])
        actual_label = 1 if next_close > base_close else 0
        actual_pct = ((next_close / base_close) - 1.0) * 100.0 if base_close > 0 else None
        updated["actual_label"] = actual_label
        updated["actual_session"] = next_date
        updated["base_close_vnd"] = round(base_close * _STOCK_DISPLAY_MULTIPLIER, 2)
        updated["actual_close_vnd"] = round(next_close * _STOCK_DISPLAY_MULTIPLIER, 2)
        if actual_pct is not None:
            updated["actual_change_pct"] = round(actual_pct, 2)
        pred_label = updated.get("predicted_label")
        if pred_label in (0, 1):
            updated["actual_match"] = bool(int(pred_label) == actual_label)
        return updated

    def reconcile_predictions(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.reconcile_prediction(item) for item in records]

    def get_prediction_history(self) -> dict[str, Any]:
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI + Real Trained Model Artifacts",
            "items": self.reconcile_predictions(list(self._recent_predictions)),
        }

    def get_models(self) -> dict[str, Any]:
        if self._predictor.is_available:
            try:
                reg = self._predictor.load_registry()
                trained_at = str(reg.get("trained_at", ""))[:10]
                return {
                    "is_mock": False,
                    "artifact_available": True,
                    "trained_at": reg.get("trained_at"),
                    "feature_version": reg.get("feature_version"),
                    "models": [
                        {
                            "name": m["name"],
                            "model_id": m["model_id"],
                            "role": m["role"],
                            "version": f"v{m['version']} ({trained_at})",
                            "status": "Đã huấn luyện trên dữ liệu thực DNSE (JSON codec · SHA-256)",
                        }
                        for m in reg.get("models", [])
                    ],
                }
            except ContractError:
                pass
        return {
            "is_mock": False,
            "artifact_available": False,
            "models": [
                {
                    "name": name,
                    "role": "Mô hình đối chiếu ASM",
                    "version": None,
                    "status": "Chưa có artifact huấn luyện trên dữ liệu DNSE thực tế",
                }
                for name in MODEL_NAMES
            ],
        }

    def get_metrics(self, ticker: str = "HPG", *, horizon: str = "1d") -> dict[str, Any]:
        code = (ticker or "HPG").upper()
        hz, predictor = self._get_predictor(horizon)
        if predictor.is_available:
            try:
                return predictor.load_evaluation(code)
            except ContractError as exc:
                available_note = str(exc)
        else:
            available_note = (
                f"Chưa có artifact mô hình huấn luyện cho kỳ hạn {hz} trên dữ liệu DNSE thực tế."
            )
        return {
            "is_mock": False,
            "supported": False,
            "ticker": code,
            "ticker_scope": f"{code} — Chưa có kết quả đánh giá mô hình trên dữ liệu DNSE thực tế",
            "available_note": available_note,
            "evaluation_set": None,
            "evaluation_period": None,
            "sample_count": 0,
            "threshold": 0.50,
            "averaging": "binary (lớp dương = 1: Tăng)",
            "recent_20_period": None,
            "models": [],
            "roc_curves": {},
            "recent_20_sessions": [],
            "recent_20_by_model": {},
        }

    def get_health(self) -> dict[str, Any]:
        stock_count_rows = self._query_db(self.stocks_db, "SELECT COUNT(*) FROM daily_ohlcv")
        index_count_rows = self._query_db(self.indices_db, "SELECT COUNT(*) FROM daily_ohlcv")
        rt_count_rows = self._query_db(self.realtime_db, "SELECT COUNT(*) FROM realtime_events")
        stock_rows = stock_count_rows[0][0] if stock_count_rows else 0
        index_rows = index_count_rows[0][0] if index_count_rows else 0
        rt_rows = rt_count_rows[0][0] if rt_count_rows else 0
        rt_map = self._load_realtime_latest_map()
        freshness = self._freshness_info(None, rt_map)
        data_ready = self.stocks_db.exists() and stock_rows > 0
        model_ready = self._predictor.is_available
        model_note = (
            f"Mô hình ML thực: đã nạp {len(MODEL_NAMES)} mô hình theo docs (JSON codec + SHA-256) cho 10 mã."
            if model_ready
            else "Mô hình ML thực: chưa có artifact huấn luyện."
        )
        return {
            "is_mock": False,
            "data_source": "DNSE OpenAPI",
            "status": "dnse_realtime_connected" if data_ready else "dnse_data_unavailable",
            "backend_connected": data_ready,
            "historical_stock_records": stock_rows,
            "historical_index_records": index_rows,
            "realtime_event_records": rt_rows,
            "trained_model_available": model_ready,
            "daily_sync_status": self._daily_sync_status,
            "last_daily_sync_at": self._last_daily_sync_at,
            **freshness,
            "message": (
                f"Dữ liệu thực DNSE OpenAPI: {stock_rows:,} bản ghi cổ phiếu (5 năm), "
                f"{index_rows:,} bản ghi 6 chỉ số, {rt_rows:,} bản ghi intraday/real-time. "
                f"Trạng thái sàn: {freshness['market_session_label']}. "
                f"Luồng real-time ({self._stream_mode}): {self._stream_status} · "
                f"Đồng bộ ngày tự động: {self._daily_sync_status}. "
                f"{model_note}"
            ),
        }


__all__ = ["DNSEMarketService"]
