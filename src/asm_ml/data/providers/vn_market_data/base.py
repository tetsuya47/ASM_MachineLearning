"""DataSource contract and exception hierarchy.

Vendored from ``ternlabs/vn-market-data`` v0.4.1 (commit
``89c8d55054613509b1fd9db7226bcea0b7817c03``), MIT License, Copyright (c) 2026 Mino.
"""

from __future__ import annotations


class NotSupported(Exception):
    """This source does not implement this capability."""


class SourceUnavailable(Exception):
    """Transient unavailability (rate-limited / network / 5xx / byte overrun)."""


class SourceUnreachable(SourceUnavailable):
    """Network failure (connection, timeout, 5xx), distinct from quota refusal."""


class DataSource:
    """Base class — daily OHLCV sources implement ``get_ohlcv``."""

    name: str = "base"

    def get_ohlcv(
        self, symbol: str, start: str, end: str, *, is_index: bool = False
    ) -> list[dict]:
        raise NotSupported("get_ohlcv")
