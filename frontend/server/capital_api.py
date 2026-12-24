"""FastAPI endpoints for the integrated Capital Management module (/api/capital/*)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from frontend.services.capital_service import get_capital_service

capital_router = APIRouter(prefix="/api/capital", tags=["capital"])


class TransactionRequest(BaseModel):
    tx_type: str
    ticker: str | None = None
    quantity: int = 0
    price_vnd: float = 0.0
    fee_bps: float = 15.0
    note: str = ""


class RiskRulesRequest(BaseModel):
    max_risk_per_trade_pct: float
    default_stop_loss_pct: float
    max_drawdown_pct: float
    max_position_pct: float


@capital_router.get("/summary")
def capital_summary():
    return get_capital_service().get_snapshot()


@capital_router.post("/transactions")
def create_transaction(payload: TransactionRequest):
    try:
        return get_capital_service().record_transaction(
            tx_type=payload.tx_type,
            ticker=payload.ticker,
            quantity=payload.quantity,
            price_vnd=payload.price_vnd,
            fee_bps=payload.fee_bps,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@capital_router.post("/risk-rules")
def save_risk_rules(payload: RiskRulesRequest):
    return get_capital_service().update_risk_rules(**payload.model_dump())


@capital_router.post("/sync-dnse")
def sync_dnse():
    return get_capital_service().sync_dnse_prices()
