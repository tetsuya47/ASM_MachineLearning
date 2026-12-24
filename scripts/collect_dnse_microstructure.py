"""Standalone CLI for DNSE Microstructure Research Collector (Phase 1 & Phase 2).

Strictly isolated from Production SQLite, Production models, and live DNSE realtime.
Supports single-instance PID locking, rotating file logs, session-aware auto duration,
status reporting, and clean stop.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import subprocess
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from asm_ml.data.providers.dnse_auth import DNSECredentials  # noqa: E402
from asm_ml.data.research_microstructure import (  # noqa: E402
    DEFAULT_REPORTS_DIR,
    DEFAULT_RESEARCH_DB_PATH,
    DNSEMicrostructureCollector,
    ResearchMicrostructureStore,
    assess_microstructure_readiness,
    generate_daily_quality_report,
)
from asm_ml.forecasting.dnse_real_training import load_target_stock_symbols  # noqa: E402

_ICT = timezone(timedelta(hours=7))
DEFAULT_PID_PATH = _ROOT / "data" / "dnse" / "research_microstructure.pid"
DEFAULT_LOG_PATH = _ROOT / "data" / "dnse" / "logs" / "microstructure_collector.log"


def _setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("dnse_microstructure_cli")
    if not log.handlers:
        handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(handler)
    return log


def _load_env_silently(env_file: Path) -> None:
    """Populate missing env vars from .env in-memory without ever printing or logging values."""
    if not env_file.exists():
        return
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in {"DNSE_API_KEY", "DNSE_API_SECRET"} and v and not os.environ.get(k):
                os.environ[k] = v
    except OSError:
        pass


def is_pid_alive(pid: int) -> bool:
    """Check whether an OS process with `pid` is currently running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_active_pid(pid_path: Path) -> int | None:
    if not pid_path.exists():
        return None
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if is_pid_alive(pid):
        return pid
    return None


def acquire_pid_lock(pid_path: Path) -> tuple[bool, int | None]:
    """Acquire single-instance lockfile; returns (acquired, existing_pid_if_blocked)."""
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    active = read_active_pid(pid_path)
    if active is not None and active != os.getpid():
        return False, active
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    return True, None


def release_pid_lock(pid_path: Path) -> None:
    try:
        if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            pid_path.unlink(missing_ok=True)
    except OSError:
        pass


def compute_session_remaining_seconds(now_ict: datetime | None = None) -> float:
    """Return seconds remaining until 15:05 ICT on Mon-Fri if within [08:45, 15:05), else 0."""
    now = now_ict.astimezone(_ICT) if now_ict else datetime.now(_ICT)
    if now.weekday() >= 5:
        return 0.0
    start = now.replace(hour=8, minute=45, second=0, microsecond=0)
    end = now.replace(hour=15, minute=5, second=0, microsecond=0)
    if now < start or now >= end:
        return 0.0
    return max(0.0, (end - now).total_seconds())


def stop_running_collector(pid_path: Path) -> dict[str, object]:
    active = read_active_pid(pid_path)
    if active is None:
        pid_path.unlink(missing_ok=True)
        return {"status": "NOT_RUNNING", "stopped_pid": None}
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(active), "/T", "/F"], capture_output=True, check=False)
        else:
            os.kill(active, signal.SIGTERM)
    except OSError as exc:
        return {"status": "STOP_ERROR", "pid": active, "error": str(exc)}
    pid_path.unlink(missing_ok=True)
    return {"status": "STOPPED", "stopped_pid": active}


def main() -> int:
    parser = argparse.ArgumentParser(description="DNSE Microstructure Research Collector (Phase 1 & 2)")
    parser.add_argument("--db-path", default=str(_ROOT / DEFAULT_RESEARCH_DB_PATH), help="Research SQLite path")
    parser.add_argument("--reports-dir", default=str(_ROOT / DEFAULT_REPORTS_DIR), help="Daily quality reports directory")
    parser.add_argument("--config-dir", default=str(_ROOT / "configs"), help="Config directory")
    parser.add_argument("--pid-path", default=str(DEFAULT_PID_PATH), help="PID lockfile path")
    parser.add_argument("--log-path", default=str(DEFAULT_LOG_PATH), help="Log file path")
    parser.add_argument("--status", action="store_true", help="Print collector & research SQLite status")
    parser.add_argument("--readiness", action="store_true", help="Run Phase 3 Data Readiness Monitor (read-only)")
    parser.add_argument("--daily-report", action="store_true", help="Generate Phase 4 Daily Data Quality Report")
    parser.add_argument("--min-sessions", type=int, default=60, help="Minimum common sessions for DATA_READY")
    parser.add_argument("--stop", action="store_true", help="Stop running collector process")
    parser.add_argument("--aggregate-date", default=None, help="Recompute daily features for YYYY-MM-DD")
    parser.add_argument("--run", action="store_true", help="Run live WebSocket collector")
    parser.add_argument("--session-auto", action="store_true", help="Run until 15:05 ICT if within trading hours")
    parser.add_argument("--duration-seconds", type=float, default=60.0, help="Collection duration in seconds")
    args = parser.parse_args()

    pid_path = Path(args.pid_path)
    log_path = Path(args.log_path)
    store = ResearchMicrostructureStore(args.db_path)
    symbols = load_target_stock_symbols(Path(args.config_dir))

    if args.readiness:
        report = assess_microstructure_readiness(
            args.db_path,
            target_symbols=symbols,
            min_sessions=args.min_sessions,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.daily_report:
        report = generate_daily_quality_report(
            args.db_path,
            reports_dir=args.reports_dir,
            target_symbols=symbols,
            min_sessions=args.min_sessions,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.stop:
        print(json.dumps(stop_running_collector(pid_path), ensure_ascii=False, indent=2))
        return 0

    if args.aggregate_date:
        results = [
            store.compute_and_store_daily_features(symbol=sym, trading_date=args.aggregate_date)
            for sym in symbols
        ]
        print(json.dumps({"aggregated_date": args.aggregate_date, "rows": len(results)}, ensure_ascii=False, indent=2))
        return 0

    if args.run or args.session_auto:
        log = _setup_logging(log_path)
        _load_env_silently(_ROOT / ".env")
        duration = float(args.duration_seconds)
        if args.session_auto:
            duration = compute_session_remaining_seconds()
            if duration <= 0.0:
                msg = {"status": "MARKET_CLOSED", "message": "Outside trading hours (Mon-Fri 08:45-15:05 ICT)."}
                log.info("Skipping collection: outside trading hours.")
                print(json.dumps(msg, ensure_ascii=False, indent=2))
                return 0

        acquired, existing_pid = acquire_pid_lock(pid_path)
        if not acquired:
            msg = {"status": "ALREADY_RUNNING", "pid": existing_pid}
            log.info("Collector already running (pid=%s); exiting without duplicate.", existing_pid)
            print(json.dumps(msg, ensure_ascii=False, indent=2))
            return 0

        try:
            api_key = os.environ.get("DNSE_API_KEY", "").strip()
            api_secret = os.environ.get("DNSE_API_SECRET", "").strip()
            if not api_key or not api_secret:
                err = {"status": "MISSING_CREDENTIALS", "error": "DNSE_API_KEY and DNSE_API_SECRET not found."}
                log.error("Missing DNSE credentials in environment.")
                print(json.dumps(err, ensure_ascii=False, indent=2))
                return 2

            log.info("Starting microstructure collector pid=%s duration=%.1fs symbols=%d", os.getpid(), duration, len(symbols))
            creds = DNSECredentials(api_key=api_key, api_secret=api_secret)
            collector = DNSEMicrostructureCollector(creds, symbols, db_path=args.db_path, max_reconnects=100)
            summary = collector.run(duration_seconds=duration)
            report = generate_daily_quality_report(
                args.db_path,
                reports_dir=args.reports_dir,
                target_symbols=symbols,
                min_sessions=args.min_sessions,
            )
            summary["readiness_status"] = report["status"]
            summary["daily_report_paths"] = report["report_paths"]
            log.info("Collector finished: %s", json.dumps(summary, ensure_ascii=False))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        finally:
            release_pid_lock(pid_path)

    # Default / --status
    active_pid = read_active_pid(pid_path)
    report = store.status_report()
    report["collector_running"] = active_pid is not None
    report["collector_pid"] = active_pid
    report["log_path"] = str(log_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
