"""Load configured stock and market-index symbols."""

import json
from pathlib import Path


def _load_symbols(config_dir: str | Path, role: str) -> tuple[str, ...]:
    path = Path(config_dir) / "universe.yaml"
    payload = json.loads(path.read_text(encoding="utf-8"))
    instruments = payload.get("instruments")

    if not isinstance(instruments, list):
        raise ValueError("configs/universe.yaml has no valid instruments list")

    symbols = tuple(
        str(item["ticker"]).strip().upper()
        for item in instruments
        if isinstance(item, dict)
        and item.get("role") == role
        and isinstance(item.get("ticker"), str)
        and item["ticker"].strip()
    )
    if not symbols:
        raise ValueError(f"No symbols configured for role: {role}")
    return symbols


def load_target_stock_symbols(config_dir: str | Path) -> tuple[str, ...]:
    return _load_symbols(config_dir, "prediction_target")


def load_market_index_symbols(config_dir: str | Path) -> tuple[str, ...]:
    return _load_symbols(config_dir, "market_context")
