"""Isolated Capital Management service & SQLite store (frontend/.local/capital_management.sqlite).

Never touches Production SQLite (data/dnse/market_data.sqlite), AI V1 models, or .env.
Integrates live market quotes from get_market_service() for real-time NAV valuation.
"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from frontend.services import get_market_service
from frontend.services.base import TARGET_TICKERS

_ICT = timezone(timedelta(hours=7))
DEFAULT_CAPITAL_DB = Path(__file__).resolve().parents[1] / ".local" / "capital_management.sqlite"
_TICKER_SET = frozenset(m["ticker"] for m in TARGET_TICKERS)

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS capital_accounts (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    initial_capital REAL NOT NULL,
    cash_balance REAL NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_positions (
    ticker TEXT PRIMARY KEY,
    quantity INTEGER NOT NULL,
    avg_cost REAL NOT NULL,
    target_weight_pct REAL NOT NULL DEFAULT 10.0,
    stop_loss_pct REAL NOT NULL DEFAULT 7.0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_transactions (
    tx_id TEXT PRIMARY KEY,
    tx_type TEXT NOT NULL,
    ticker TEXT,
    quantity INTEGER NOT NULL DEFAULT 0,
    price REAL NOT NULL DEFAULT 0.0,
    fee_bps REAL NOT NULL DEFAULT 15.0,
    net_amount REAL NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_risk_rules (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    max_risk_per_trade_pct REAL NOT NULL DEFAULT 2.0,
    default_stop_loss_pct REAL NOT NULL DEFAULT 7.0,
    max_drawdown_pct REAL NOT NULL DEFAULT 15.0,
    max_position_pct REAL NOT NULL DEFAULT 25.0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_sync_logs (
    sync_id TEXT PRIMARY KEY,
    synced_at TEXT NOT NULL,
    source TEXT NOT NULL,
    tickers_synced INTEGER NOT NULL,
    status TEXT NOT NULL,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS capital_orders (
    order_id TEXT PRIMARY KEY,
    side TEXT NOT NULL,
    ticker TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    limit_price REAL NOT NULL,
    order_mode TEXT NOT NULL DEFAULT 'LIMIT',
    status TEXT NOT NULL DEFAULT 'PENDING',
    note TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_goals (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    target_nav REAL NOT NULL DEFAULT 650000000.0,
    target_profit_pct REAL NOT NULL DEFAULT 20.0,
    target_annual_dividend REAL NOT NULL DEFAULT 25000000.0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_price_alerts (
    alert_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    condition TEXT NOT NULL,
    target_price REAL NOT NULL,
    note TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capital_journal (
    entry_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    action TEXT NOT NULL,
    strategy TEXT NOT NULL,
    thesis TEXT NOT NULL,
    outcome TEXT NOT NULL DEFAULT 'OPEN',
    pnl_amount REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
"""


def _now_ict() -> str:
    return datetime.now(_ICT).isoformat(timespec="seconds")


def _to_vnd(price: float | None) -> float:
    if price is None:
        return 0.0
    p = float(price)
    return p * 1000.0 if 0.0 < p < 1000.0 else p


class CapitalManagementService:
    """Manages portfolio capital, trades, allocation targets, risk rules, and DNSE price sync."""

    def __init__(self, db_path: Path = DEFAULT_CAPITAL_DB) -> None:
        self.db_path = db_path
        self._div_cache: tuple[float, dict[str, float]] = (0.0, {})
        self._init_db()

    def _fetch_dividend_yields(self) -> dict[str, float]:
        """Fetch latest real dividend yield (%) per ticker from VNDirect Finfo (cached 15 min)."""
        now_mono = time.monotonic()
        if now_mono - self._div_cache[0] < 900.0 and self._div_cache[1]:
            return self._div_cache[1]
        tickers_csv = ",".join(sorted(_TICKER_SET))
        url = f"https://api-finfo.vndirect.com.vn/v4/ratios?q=code:{tickers_csv}~itemCode:51033&size=60&sort=reportDate:desc"
        try:
            with httpx.Client(timeout=5.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    seen: dict[str, float] = {}
                    for row in resp.json().get("data") or []:
                        tk = str(row.get("code") or "").upper()
                        if tk and tk not in seen and row.get("value") is not None:
                            seen[tk] = round(float(row["value"]) * 100.0, 2)
                    if seen:
                        self._div_cache = (now_mono, seen)
                        return seen
        except Exception:
            pass
        return self._div_cache[1]

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            if conn.execute("SELECT COUNT(*) FROM capital_accounts").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO capital_accounts (id, initial_capital, cash_balance, updated_at) VALUES (1, 500000000.0, 500000000.0, ?)",
                    (now,),
                )
            if conn.execute("SELECT COUNT(*) FROM capital_risk_rules").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO capital_risk_rules (id, max_risk_per_trade_pct, default_stop_loss_pct, max_drawdown_pct, max_position_pct, updated_at) VALUES (1, 2.0, 7.0, 15.0, 25.0, ?)",
                    (now,),
                )
            if conn.execute("SELECT COUNT(*) FROM capital_goals").fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO capital_goals (id, target_nav, target_profit_pct, target_annual_dividend, updated_at) VALUES (1, 650000000.0, 20.0, 25000000.0, ?)",
                    (now,),
                )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(capital_transactions)").fetchall()}
            if "tax_amount" not in cols:
                conn.execute("ALTER TABLE capital_transactions ADD COLUMN tax_amount REAL NOT NULL DEFAULT 0.0")
            if "realized_pnl" not in cols:
                conn.execute("ALTER TABLE capital_transactions ADD COLUMN realized_pnl REAL NOT NULL DEFAULT 0.0")
            conn.commit()

    def _fetch_live_prices(self) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        try:
            svc, cfg = get_market_service()
            stocks = svc.get_stocks()
            health = svc.get_health()
            price_map: dict[str, dict[str, Any]] = {}
            for item in stocks.get("items") or []:
                tk = str(item.get("ticker") or "").upper()
                if tk:
                    price_map[tk] = {
                        "price_vnd": _to_vnd(item.get("close")),
                        "change_pct": float(item.get("change_pct") or 0.0),
                        "name": item.get("name", tk),
                    }
            meta = {
                "data_source": cfg.data_source,
                "is_mock": bool(stocks.get("is_mock")),
                "market_status": "Live" if health.get("is_market_open") else "Ngoài giờ",
                "updated_at": stocks.get("updated_at") or _now_ict(),
                "trading_api_connected": False,
                "trading_api_note": "Chỉ kết nối dữ liệu giá DNSE OpenAPI; chưa kết nối API đặt lệnh/số dư tài khoản thật.",
            }
            return price_map, meta
        except Exception as exc:
            return {}, {
                "data_source": "unavailable",
                "is_mock": False,
                "market_status": "Lỗi kết nối",
                "updated_at": _now_ict(),
                "trading_api_connected": False,
                "trading_api_note": f"Không lấy được giá DNSE: {exc}",
            }

    def get_snapshot(self) -> dict[str, Any]:
        prices, dnse_meta = self._fetch_live_prices()
        div_yields = self._fetch_dividend_yields()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            acc = dict(conn.execute("SELECT * FROM capital_accounts WHERE id = 1").fetchone())
            rules = dict(conn.execute("SELECT * FROM capital_risk_rules WHERE id = 1").fetchone())
            pos_rows = [dict(r) for r in conn.execute("SELECT * FROM capital_positions ORDER BY ticker ASC").fetchall()]
            tx_rows = [dict(r) for r in conn.execute("SELECT * FROM capital_transactions ORDER BY rowid DESC LIMIT 200").fetchall()]
            sync_rows = [dict(r) for r in conn.execute("SELECT * FROM capital_sync_logs ORDER BY rowid DESC LIMIT 50").fetchall()]
            order_rows = [dict(r) for r in conn.execute("SELECT * FROM capital_orders ORDER BY rowid DESC LIMIT 100").fetchall()]
            goals_row = dict(conn.execute("SELECT * FROM capital_goals WHERE id = 1").fetchone())
            alert_rows = [dict(r) for r in conn.execute("SELECT * FROM capital_price_alerts WHERE active = 1 ORDER BY rowid DESC").fetchall()]
            journal_rows = [dict(r) for r in conn.execute("SELECT * FROM capital_journal ORDER BY rowid DESC LIMIT 100").fetchall()]
            div_sum_row = conn.execute("SELECT COALESCE(SUM(net_amount), 0.0) FROM capital_transactions WHERE tx_type = 'DIVIDEND'").fetchone()
            dividends_received = float(div_sum_row[0] or 0.0)
            realized_sum_row = conn.execute("SELECT COALESCE(SUM(realized_pnl), 0.0) FROM capital_transactions").fetchone()
            realized_trading_pnl = float(realized_sum_row[0] or 0.0)

        cash = float(acc["cash_balance"])
        initial_cap = float(acc["initial_capital"])
        market_value = 0.0
        cost_value = 0.0
        est_annual_dividend = 0.0
        enriched_pos: list[dict[str, Any]] = []

        for p in pos_rows:
            tk = p["ticker"]
            qty = int(p["quantity"])
            if qty <= 0:
                continue
            avg_c = float(p["avg_cost"])
            cur_p = float((prices.get(tk) or {}).get("price_vnd") or avg_c)
            mv = qty * cur_p
            cv = qty * avg_c
            pnl = mv - cv
            pnl_pct = (pnl / cv * 100.0) if cv > 0 else 0.0
            dy_pct = div_yields.get(tk)
            est_div = mv * (dy_pct / 100.0) if dy_pct is not None else 0.0
            market_value += mv
            cost_value += cv
            est_annual_dividend += est_div
            sl_pct = float(p.get("stop_loss_pct") or rules["default_stop_loss_pct"])
            stop_price = avg_c * (1.0 - sl_pct / 100.0)
            enriched_pos.append({
                **p,
                "current_price": cur_p,
                "market_value": mv,
                "cost_value": cv,
                "unrealized_pnl": pnl,
                "unrealized_pnl_pct": pnl_pct,
                "dividend_yield_pct": dy_pct,
                "est_annual_dividend": est_div,
                "stop_price": stop_price,
                "stop_triggered": cur_p <= stop_price,
            })

        nav = cash + market_value
        total_pnl = nav - initial_cap
        total_pnl_pct = (total_pnl / initial_cap * 100.0) if initial_cap > 0 else 0.0
        unrealized_total_pnl = market_value - cost_value
        realized_total_pnl = realized_trading_pnl + dividends_received
        portfolio_div_yield_pct = (est_annual_dividend / market_value * 100.0) if market_value > 0 else 0.0
        dividends_received_pct = (dividends_received / initial_cap * 100.0) if initial_cap > 0 else 0.0
        max_pos_pct = float(rules["max_position_pct"])
        for p in enriched_pos:
            w = (p["market_value"] / nav * 100.0) if nav > 0 else 0.0
            p["actual_weight_pct"] = round(w, 2)
            p["over_limit"] = w > max_pos_pct

        # Evaluate Price Alerts against live DNSE prices
        evaluated_alerts: list[dict[str, Any]] = []
        for al in alert_rows:
            cur_p = float((prices.get(al["ticker"]) or {}).get("price_vnd") or 0.0)
            tgt = float(al["target_price"])
            triggered = (cur_p >= tgt) if (al["condition"] == "ABOVE" and cur_p > 0) else ((cur_p <= tgt) if (al["condition"] == "BELOW" and cur_p > 0) else False)
            evaluated_alerts.append({**al, "current_price": cur_p, "triggered": triggered})

        return {
            "account": {
                "initial_capital": initial_cap,
                "cash_balance": cash,
                "market_value": market_value,
                "cost_value": cost_value,
                "nav": nav,
                "total_pnl": total_pnl,
                "total_pnl_pct": total_pnl_pct,
                "unrealized_pnl": unrealized_total_pnl,
                "realized_pnl": realized_total_pnl,
                "cash_ratio_pct": (cash / nav * 100.0) if nav > 0 else 100.0,
                "equity_ratio_pct": (market_value / nav * 100.0) if nav > 0 else 0.0,
                "dividends_received": dividends_received,
                "dividends_received_pct": dividends_received_pct,
                "est_annual_dividend": est_annual_dividend,
                "portfolio_dividend_yield_pct": portfolio_div_yield_pct,
            },
            "positions": enriched_pos,
            "transactions": tx_rows,
            "orders": order_rows,
            "goals": goals_row,
            "price_alerts": evaluated_alerts,
            "journal": journal_rows,
            "risk_rules": rules,
            "sync_logs": sync_rows,
            "dnse_meta": dnse_meta,
            "live_prices": prices,
        }

    def record_transaction(
        self,
        *,
        tx_type: str,
        ticker: str | None = None,
        quantity: int = 0,
        price_vnd: float = 0.0,
        fee_bps: float = 15.0,
        note: str = "",
    ) -> dict[str, Any]:
        ttype = str(tx_type).strip().upper()
        if ttype not in {"BUY", "SELL", "DEPOSIT", "WITHDRAW", "DIVIDEND", "STOCK_DIVIDEND"}:
            raise ValueError("Loại giao dịch không hợp lệ (BUY, SELL, DEPOSIT, WITHDRAW, DIVIDEND, STOCK_DIVIDEND).")
        now = _now_ict()
        tx_id = uuid4().hex[:16]

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            acc = conn.execute("SELECT initial_capital, cash_balance FROM capital_accounts WHERE id = 1").fetchone()
            cash = float(acc["cash_balance"])
            init_cap = float(acc["initial_capital"])

            if ttype == "DIVIDEND":
                amt = float(price_vnd)
                if amt <= 0:
                    raise ValueError("Số tiền cổ tức nhận được phải lớn hơn 0.")
                tk = str(ticker or "").strip().upper() or None
                new_cash = cash + amt
                conn.execute("UPDATE capital_accounts SET cash_balance=?, updated_at=? WHERE id=1", (new_cash, now))
                conn.execute(
                    "INSERT INTO capital_transactions (tx_id, tx_type, ticker, quantity, price, fee_bps, tax_amount, realized_pnl, net_amount, note, created_at) VALUES (?, ?, ?, 0, ?, 0.0, 0.0, 0.0, ?, ?, ?)",
                    (tx_id, ttype, tk, amt, amt, note.strip(), now),
                )
            elif ttype == "STOCK_DIVIDEND":
                tk = str(ticker or "").strip().upper()
                if tk not in _TICKER_SET or quantity <= 0:
                    raise ValueError("Cần chọn mã hợp lệ và số lượng cổ phiếu cổ tức > 0.")
                pos = conn.execute("SELECT quantity, avg_cost FROM capital_positions WHERE ticker=?", (tk,)).fetchone()
                cur_qty = int(pos["quantity"]) if pos else 0
                cur_avg = float(pos["avg_cost"]) if pos else 0.0
                new_qty = cur_qty + quantity
                new_avg = (cur_qty * cur_avg) / new_qty if new_qty > 0 else 0.0
                conn.execute(
                    """
                    INSERT INTO capital_positions (ticker, quantity, avg_cost, target_weight_pct, stop_loss_pct, updated_at)
                    VALUES (?, ?, ?, COALESCE((SELECT target_weight_pct FROM capital_positions WHERE ticker=?), 10.0),
                            COALESCE((SELECT stop_loss_pct FROM capital_positions WHERE ticker=?), 7.0), ?)
                    ON CONFLICT(ticker) DO UPDATE SET quantity=excluded.quantity, avg_cost=excluded.avg_cost, updated_at=excluded.updated_at
                    """,
                    (tk, new_qty, new_avg, tk, tk, now),
                )
                conn.execute(
                    "INSERT INTO capital_transactions (tx_id, tx_type, ticker, quantity, price, fee_bps, tax_amount, realized_pnl, net_amount, note, created_at) VALUES (?, ?, ?, ?, 0.0, 0.0, 0.0, 0.0, 0.0, ?, ?)",
                    (tx_id, ttype, tk, quantity, note.strip() or "Nhận cổ tức bằng cổ phiếu", now),
                )
            elif ttype in {"DEPOSIT", "WITHDRAW"}:
                amt = float(price_vnd)
                if amt <= 0:
                    raise ValueError("Số tiền nạp/rút phải lớn hơn 0.")
                if ttype == "WITHDRAW" and amt > cash:
                    raise ValueError("Số dư tiền mặt không đủ để rút.")
                new_cash = cash + amt if ttype == "DEPOSIT" else cash - amt
                new_init = init_cap + amt if ttype == "DEPOSIT" else max(0.0, init_cap - amt)
                conn.execute("UPDATE capital_accounts SET initial_capital=?, cash_balance=?, updated_at=? WHERE id=1", (new_init, new_cash, now))
                conn.execute(
                    "INSERT INTO capital_transactions (tx_id, tx_type, ticker, quantity, price, fee_bps, tax_amount, realized_pnl, net_amount, note, created_at) VALUES (?, ?, NULL, 0, ?, 0.0, 0.0, 0.0, ?, ?, ?)",
                    (tx_id, ttype, amt, amt if ttype == "DEPOSIT" else -amt, note.strip(), now),
                )
            else:
                tk = str(ticker or "").strip().upper()
                if tk not in _TICKER_SET:
                    raise ValueError(f"Mã cổ phiếu {tk} không nằm trong danh sách hỗ trợ.")
                if quantity <= 0 or price_vnd <= 0:
                    raise ValueError("Khối lượng và giá phải lớn hơn 0.")
                gross = float(quantity) * float(price_vnd)
                fee = gross * (float(fee_bps) / 10000.0)
                tax = gross * 0.001 if ttype == "SELL" else 0.0
                pos = conn.execute("SELECT quantity, avg_cost, target_weight_pct, stop_loss_pct FROM capital_positions WHERE ticker=?", (tk,)).fetchone()
                cur_qty = int(pos["quantity"]) if pos else 0
                cur_avg = float(pos["avg_cost"]) if pos else 0.0
                realized = 0.0

                if ttype == "BUY":
                    total_out = gross + fee
                    if total_out > cash:
                        raise ValueError(f"Tiền mặt khả dụng ({cash:,.0f} đ) không đủ để mua ({total_out:,.0f} đ).")
                    new_qty = cur_qty + quantity
                    new_avg = ((cur_qty * cur_avg) + total_out) / new_qty
                    new_cash = cash - total_out
                    conn.execute(
                        """
                        INSERT INTO capital_positions (ticker, quantity, avg_cost, target_weight_pct, stop_loss_pct, updated_at)
                        VALUES (?, ?, ?, COALESCE((SELECT target_weight_pct FROM capital_positions WHERE ticker=?), 10.0),
                                COALESCE((SELECT stop_loss_pct FROM capital_positions WHERE ticker=?), 7.0), ?)
                        ON CONFLICT(ticker) DO UPDATE SET quantity=excluded.quantity, avg_cost=excluded.avg_cost, updated_at=excluded.updated_at
                        """,
                        (tk, new_qty, new_avg, tk, tk, now),
                    )
                    net_amt = -total_out
                else:
                    if quantity > cur_qty:
                        raise ValueError(f"Khối lượng nắm giữ {tk} ({cur_qty:,}) không đủ để bán ({quantity:,}).")
                    total_in = gross - fee - tax
                    realized = (float(price_vnd) - cur_avg) * quantity - fee - tax
                    new_qty = cur_qty - quantity
                    new_cash = cash + total_in
                    if new_qty == 0:
                        conn.execute("DELETE FROM capital_positions WHERE ticker=?", (tk,))
                    else:
                        conn.execute("UPDATE capital_positions SET quantity=?, updated_at=? WHERE ticker=?", (new_qty, now, tk))
                    net_amt = total_in

                conn.execute("UPDATE capital_accounts SET cash_balance=?, updated_at=? WHERE id=1", (new_cash, now))
                conn.execute(
                    "INSERT INTO capital_transactions (tx_id, tx_type, ticker, quantity, price, fee_bps, tax_amount, realized_pnl, net_amount, note, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (tx_id, ttype, tk, quantity, float(price_vnd), float(fee_bps), tax, realized, net_amt, note.strip(), now),
                )
            conn.commit()
        return self.get_snapshot()

    def place_demo_order(
        self,
        *,
        side: str,
        ticker: str,
        quantity: int,
        limit_price: float,
        order_mode: str = "LIMIT",
        note: str = "",
    ) -> dict[str, Any]:
        s = str(side).strip().upper()
        tk = str(ticker).strip().upper()
        mode = str(order_mode).strip().upper()
        if s not in {"BUY", "SELL"} or tk not in _TICKER_SET or quantity <= 0 or limit_price <= 0:
            raise ValueError("Thông tin lệnh DEMO không hợp lệ.")
        now = _now_ict()
        oid = uuid4().hex[:12]

        # Validate buying power / share balance upfront
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cash = float(conn.execute("SELECT cash_balance FROM capital_accounts WHERE id = 1").fetchone()["cash_balance"])
            pos = conn.execute("SELECT quantity FROM capital_positions WHERE ticker=?", (tk,)).fetchone()
            held = int(pos["quantity"]) if pos else 0
            if s == "BUY" and (quantity * limit_price * 1.0015) > cash:
                raise ValueError("Sức mua tiền ảo không đủ cho lệnh chờ này.")
            if s == "SELL" and quantity > held:
                raise ValueError(f"Số lượng sở hữu {tk} ({held:,}) không đủ.")

            status = "FILLED" if mode == "MARKET" else "PENDING"
            conn.execute(
                """
                INSERT INTO capital_orders (order_id, side, ticker, quantity, limit_price, order_mode, status, note, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (oid, s, tk, int(quantity), float(limit_price), mode, status, note.strip(), now, now),
            )
            conn.commit()
        if mode == "MARKET":
            return self.record_transaction(tx_type=s, ticker=tk, quantity=int(quantity), price_vnd=float(limit_price), note=f"[DEMO {oid}] {note}".strip())
        return self.get_snapshot()

    def cancel_demo_order(self, order_id: str) -> dict[str, Any]:
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE capital_orders SET status='CANCELLED', updated_at=? WHERE order_id=? AND status='PENDING'", (now, order_id))
            conn.commit()
        return self.get_snapshot()

    def match_pending_orders(self) -> dict[str, Any]:
        prices, _ = self._fetch_live_prices()
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            pending = [dict(r) for r in conn.execute("SELECT * FROM capital_orders WHERE status='PENDING'").fetchall()]
        for od in pending:
            cur_p = float((prices.get(od["ticker"]) or {}).get("price_vnd") or 0.0)
            if cur_p <= 0:
                continue
            can_fill = (od["side"] == "BUY" and cur_p <= float(od["limit_price"])) or (od["side"] == "SELL" and cur_p >= float(od["limit_price"]))
            if can_fill:
                try:
                    self.record_transaction(tx_type=od["side"], ticker=od["ticker"], quantity=int(od["quantity"]), price_vnd=cur_p, note=f"[Khớp lệnh chờ {od['order_id']}]")
                    with sqlite3.connect(self.db_path) as conn:
                        conn.execute("UPDATE capital_orders SET status='FILLED', updated_at=? WHERE order_id=?", (now, od["order_id"]))
                        conn.commit()
                except ValueError:
                    pass
        return self.get_snapshot()

    def update_goals(self, *, target_nav: float, target_profit_pct: float, target_annual_dividend: float) -> dict[str, Any]:
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE capital_goals SET target_nav=?, target_profit_pct=?, target_annual_dividend=?, updated_at=? WHERE id=1",
                (float(target_nav), float(target_profit_pct), float(target_annual_dividend), now),
            )
            conn.commit()
        return self.get_snapshot()

    def add_price_alert(self, *, ticker: str, condition: str, target_price: float, note: str = "") -> dict[str, Any]:
        tk = str(ticker).strip().upper()
        cond = str(condition).strip().upper()
        if tk not in _TICKER_SET or cond not in {"ABOVE", "BELOW"} or target_price <= 0:
            raise ValueError("Cảnh báo giá không hợp lệ.")
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO capital_price_alerts (alert_id, ticker, condition, target_price, note, active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                (uuid4().hex[:12], tk, cond, float(target_price), note.strip(), now),
            )
            conn.commit()
        return self.get_snapshot()

    def add_journal_entry(self, *, ticker: str, action: str, strategy: str, thesis: str, outcome: str = "OPEN", pnl_amount: float = 0.0) -> dict[str, Any]:
        tk = str(ticker).strip().upper()
        if tk not in _TICKER_SET or not thesis.strip():
            raise ValueError("Cần chọn mã và nhập lý do đầu tư.")
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO capital_journal (entry_id, ticker, action, strategy, thesis, outcome, pnl_amount, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (uuid4().hex[:12], tk, action.upper(), strategy.strip(), thesis.strip(), outcome.upper(), float(pnl_amount), now),
            )
            conn.commit()
        return self.get_snapshot()

    def update_target_allocation(self, ticker: str, target_weight_pct: float) -> dict[str, Any]:
        tk = str(ticker).strip().upper()
        if tk not in _TICKER_SET:
            raise ValueError("Mã cổ phiếu không hợp lệ.")
        if not (0.0 <= float(target_weight_pct) <= 100.0):
            raise ValueError("Tỷ trọng mục tiêu phải từ 0% đến 100%.")
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO capital_positions (ticker, quantity, avg_cost, target_weight_pct, stop_loss_pct, updated_at)
                VALUES (?, 0, 0.0, ?, 7.0, ?)
                ON CONFLICT(ticker) DO UPDATE SET target_weight_pct=excluded.target_weight_pct, updated_at=excluded.updated_at
                """,
                (tk, float(target_weight_pct), now),
            )
            conn.commit()
        return self.get_snapshot()

    def update_risk_rules(
        self,
        *,
        max_risk_per_trade_pct: float,
        default_stop_loss_pct: float,
        max_drawdown_pct: float,
        max_position_pct: float,
    ) -> dict[str, Any]:
        now = _now_ict()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE capital_risk_rules
                SET max_risk_per_trade_pct=?, default_stop_loss_pct=?, max_drawdown_pct=?, max_position_pct=?, updated_at=?
                WHERE id=1
                """,
                (float(max_risk_per_trade_pct), float(default_stop_loss_pct), float(max_drawdown_pct), float(max_position_pct), now),
            )
            conn.commit()
        return self.get_snapshot()

    def sync_dnse_prices(self) -> dict[str, Any]:
        prices, meta = self._fetch_live_prices()
        now = _now_ict()
        status = "SUCCESS" if prices else "FAILED"
        detail = f"Đồng bộ giá {len(prices)} mã từ {meta['data_source']} ({meta['market_status']})."
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO capital_sync_logs (sync_id, synced_at, source, tickers_synced, status, detail) VALUES (?, ?, ?, ?, ?, ?)",
                (uuid4().hex[:16], now, str(meta["data_source"]), len(prices), status, detail),
            )
            conn.commit()
        return self.get_snapshot()


_CAPITAL_SINGLETON: CapitalManagementService | None = None


def get_capital_service() -> CapitalManagementService:
    global _CAPITAL_SINGLETON
    if _CAPITAL_SINGLETON is None:
        _CAPITAL_SINGLETON = CapitalManagementService()
    return _CAPITAL_SINGLETON
