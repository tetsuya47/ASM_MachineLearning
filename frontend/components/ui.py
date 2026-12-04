"""Shared Dash Bootstrap UI components for ASM Stock Insight."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import html


def compact_demo_notice(is_mock: bool, api_base_url: str) -> html.Div:
    """Render a compact, non-intrusive mode notice with expandable explanation."""
    if is_mock:
        return html.Div(
            className="d-flex flex-wrap align-items-center gap-2 mb-3",
            children=[
                html.Span("Dữ liệu minh họa phục vụ trình diễn", className="small text-muted"),
                html.Span(
                    "(Xem giải thích)",
                    id="demo-info-target",
                    className="small",
                    style={"color": "var(--asm-accent)", "cursor": "pointer", "textDecoration": "underline"},
                ),
                dbc.Tooltip(
                    "Chế độ Demo sử dụng dữ liệu daily giả lập ổn định (không phải dữ liệu thị trường thực và không phải Realtime).",
                    target="demo-info-target",
                    placement="bottom",
                ),
            ],
        )
    return html.Div(
        className="small text-muted mb-3",
        children=f"Kết nối Backend API (dữ liệu phiên daily): {api_base_url}",
    )


def status_badge(text: str, color_hex: str) -> html.Span:
    """Render status badge with both color and text label."""
    return html.Span(text, className="asm-status-badge", style={"--badge-color": color_hex})



def kpi_card(
    title: str,
    value: str,
    subtext: str = "",
    badge_text: str | None = None,
    badge_color: str = "#94A3B8",
    compact: bool = False,
    accent: bool = False,
) -> html.Div:
    """Render a financial KPI card with optional compact or violet-accent variant."""
    title_children: list = [title]
    if badge_text:
        title_children.append(status_badge(badge_text, badge_color))
    classes = ["asm-card-compact" if compact else "asm-card"]
    if accent:
        classes.append("asm-card-accent")
    return html.Div(
        className=" ".join(classes),
        children=[
            html.Div(title_children, className="asm-card-label"),
            html.Div(value, className="asm-card-value"),
            html.Div(subtext, className="asm-card-label mt-1 mb-0") if subtext else None,
        ],
    )


def api_error_box(message: str, page_key: str) -> dbc.Alert:
    """Render understandable API error message with pattern-matched retry button."""
    return dbc.Alert(
        [
            html.Div(f"Lỗi kết nối backend: {message}", className="mb-2 fw-semibold"),
            dbc.Button(
                "Thử lại",
                id={"type": "retry-btn", "page": page_key},
                color="danger",
                size="sm",
            ),
        ],
        color="danger",
        className="my-2",
    )
