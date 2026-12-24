"""Vietnamese electronic stock price board (SSI iBoard style) backed by real DNSE data."""

from __future__ import annotations

from urllib.parse import quote
import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, dcc, html
import plotly.graph_objects as go

from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.base import TARGET_TICKERS, ServiceError


dash.register_page(__name__, path="/bang-gia", name="Bảng giá")

_CODES = frozenset(item["ticker"] for item in TARGET_TICKERS)
_SPARKLINE_INDICES = ("VNINDEX", "VN30", "HNX30", "HNXINDEX")
_INDEX_SHORT = {
    "VNINDEX": "VNINDEX",
    "VN30": "VN30",
    "VN100": "VN100",
    "HNXINDEX": "HNXINDEX",
    "HNX30": "HNX30",
    "HNXUPCOMINDEX": "UPCOM",
}
_SPARK_CONFIG = {"displayModeBar": False, "staticPlot": True, "responsive": True}


def _fmt_price_k(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{float(val):.2f}"


def _fmt_vol(val: int | float | None) -> str:
    if val is None or val <= 0:
        return "—"
    return f"{int(round(float(val))):,}"


def _fmt_vol_millions(val: int | float | None) -> str:
    if val is None or val <= 0:
        return "—"
    return f"{float(val) / 1_000_000:.2f}"


def _fmt_signed(val: float | None, *, suffix: str = "") -> str:
    if val is None:
        return "—"
    num = float(val)
    sign = "+" if num > 0 else ""
    return f"{sign}{num:.2f}{suffix}"


def _price_color_class(
    price: float | None,
    ref_price: float,
    ceiling: float,
    floor_p: float,
) -> str:
    if price is None:
        return "pb-muted"
    if ceiling > 0 and price >= ceiling - 1e-6:
        return "pb-ceil"
    if floor_p > 0 and price <= floor_p + 1e-6:
        return "pb-floor"
    if price > ref_price + 1e-6:
        return "pb-up"
    if price < ref_price - 1e-6:
        return "pb-down"
    return "pb-ref"


def _build_index_sparkline_svg(idx: dict) -> tuple[str, float | None, list[str]]:
    """Build a crisp geometry-only SVG data-URI sparkline (no stretched SVG text).

    Returns ``(svg_data_uri, ref_top_pct, axis_date_labels)`` so text overlays
    render with native crisp HTML typography at any viewport width.
    """
    closes = [float(c) for c in (idx.get("sparkline_closes") or []) if c is not None]
    volumes = [float(v) for v in (idx.get("sparkline_volumes") or []) if v is not None]
    dates = idx.get("sparkline_dates") or []
    ref = float(idx.get("ref_close") or (closes[0] if closes else 0.0))
    change = float(idx.get("change") or 0.0)
    line_color = "#22c55e" if change > 0 else ("#ef4444" if change < 0 else "#facc15")
    fill_color = (
        "rgba(34,197,94,0.14)"
        if change > 0
        else ("rgba(239,68,68,0.15)" if change < 0 else "rgba(250,204,21,0.12)")
    )
    w, h = 240.0, 82.0
    ref_top_pct: float | None = None
    axis_labels: list[str] = []
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(w)} {int(h)}" preserveAspectRatio="none">']
    # Subtle horizontal grid lines
    for gy in (0.25, 0.5, 0.75):
        parts.append(
            f'<line x1="0" y1="{h * gy:.1f}" x2="{w:.0f}" y2="{h * gy:.1f}" '
            f'stroke="rgba(148,163,184,0.08)" stroke-width="1" vector-effect="non-scaling-stroke"/>'
        )
    if len(closes) >= 2:
        c_min, c_max = min(closes + [ref]), max(closes + [ref])
        span = max(c_max - c_min, abs(ref) * 0.005, 0.5)
        y_low = c_min - span * 0.25
        y_high = c_max + span * 0.16
        y_span = max(y_high - y_low, 1e-6)
        n = len(closes)
        if volumes and max(volumes) > 0:
            v_max = max(volumes)
            bar_w = max(w / max(n, 1) * 0.62, 1.4)
            for i, v in enumerate(volumes[:n]):
                bh = (v / v_max) * (h * 0.30)
                bx = (i / max(n - 1, 1)) * (w - bar_w)
                parts.append(
                    f'<rect x="{bx:.1f}" y="{h - bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                    f'fill="rgba(148,163,184,0.24)"/>'
                )
        pts = [
            f"{(i / (n - 1)) * w:.1f},{h - ((v - y_low) / y_span) * (h - 6.0) - 3.0:.1f}"
            for i, v in enumerate(closes)
        ]
        poly_pts = " ".join(pts)
        area_pts = f"0,{h:.1f} {poly_pts} {w:.1f},{h:.1f}"
        parts.append(f'<polygon points="{area_pts}" fill="{fill_color}"/>')
        parts.append(
            f'<polyline points="{poly_pts}" fill="none" stroke="{line_color}" '
            f'stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>'
        )
        if ref > 0:
            ry = h - ((ref - y_low) / y_span) * (h - 6.0) - 3.0
            parts.append(
                f'<line x1="0" y1="{ry:.1f}" x2="{w:.0f}" y2="{ry:.1f}" '
                f'stroke="rgba(226,232,240,0.52)" stroke-width="1" stroke-dasharray="3,3" vector-effect="non-scaling-stroke"/>'
            )
            ref_top_pct = max(8.0, min(78.0, (ry / h) * 100.0))
        if dates:
            tick_idx = [0, n // 2, n - 1] if n >= 3 else [0, n - 1]
            axis_labels = [str(dates[ti])[5:] if ti < len(dates) else "" for ti in tick_idx]
    parts.append("</svg>")
    return "data:image/svg+xml;utf8," + quote("".join(parts), safe=":/,;=() "), ref_top_pct, axis_labels


def _render_sparkline_card(idx: dict, session_label: str) -> html.Article:
    code = _INDEX_SHORT.get(idx["index_code"], idx["index_code"])
    change = float(idx.get("change") or 0.0)
    ref = float(idx.get("ref_close") or 0.0)
    cls = "pb-up" if change > 0 else ("pb-down" if change < 0 else "pb-ref")
    arrow = "▲" if change > 0 else ("▼" if change < 0 else "■")
    svg_src, ref_top_pct, axis_labels = _build_index_sparkline_svg(idx)
    stage_children: list[object] = [
        html.Img(
            src=svg_src,
            alt=code,
            className="pb-spark-img",
        )
    ]
    if ref > 0 and ref_top_pct is not None:
        stage_children.append(
            html.Span(
                f"{ref:,.2f}",
                className="pb-spark-ref-pill",
                style={"top": f"{ref_top_pct:.1f}%"},
            )
        )
    return html.Article(
        className="pb-spark-card",
        children=[
            html.Div(stage_children, className="pb-spark-stage"),
            html.Div(
                [html.Span(lbl) for lbl in axis_labels],
                className="pb-spark-axis",
            ) if axis_labels else html.Div(className="pb-spark-axis"),
            html.Div(
                className="pb-spark-foot",
                children=[
                    html.Div(
                        [
                            html.Strong(code, className="pb-spark-code"),
                            html.Span(
                                f"{arrow} {idx['close']:,.2f} ({_fmt_signed(change)} {_fmt_signed(idx.get('change_pct'), suffix='%')})",
                                className=f"pb-spark-val {cls}",
                            ),
                        ],
                        className="pb-spark-row",
                    ),
                    html.Div(
                        [
                            html.Span(f"KL: {_fmt_vol(idx.get('volume'))} CP", className="pb-spark-meta"),
                            html.Span(session_label, className="pb-spark-state"),
                        ],
                        className="pb-spark-row",
                    ),
                ],
            ),
        ],
    )


def _render_index_summary_table(indices: list[dict], session_code: str) -> html.Div:
    rows = []
    for idx in indices:
        code = _INDEX_SHORT.get(idx["index_code"], idx["index_code"])
        change = float(idx.get("change") or 0.0)
        cls = "pb-up" if change > 0 else ("pb-down" if change < 0 else "pb-ref")
        rows.append(
            html.Tr(
                [
                    html.Td(code, className="pb-idx-name"),
                    html.Td(f"{idx['close']:,.2f}", className=f"pb-num {cls}"),
                    html.Td(_fmt_signed(change), className=f"pb-num {cls}"),
                    html.Td(_fmt_signed(idx.get("change_pct"), suffix="%"), className=f"pb-num {cls}"),
                    html.Td(_fmt_vol_millions(idx.get("volume")), className="pb-num pb-vol"),
                    html.Td(session_code, className="pb-center pb-muted"),
                ]
            )
        )
    return html.Div(
        className="pb-idx-table-card",
        children=[
            html.Table(
                className="pb-idx-table",
                children=[
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Chỉ số"),
                                html.Th("Điểm", className="pb-num"),
                                html.Th("+/-", className="pb-num"),
                                html.Th("%", className="pb-num"),
                                html.Th("KL (Tr)", className="pb-num"),
                                html.Th("Phiên", className="pb-center"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
            )
        ],
    )


def _render_price_table(stocks: list[dict]) -> html.Div:
    body_rows = []
    for s in stocks:
        code = s["ticker"]
        ref = float(s["ref_price"])
        ceil_p = float(s["ceiling"])
        floor_p = float(s["floor"])
        match_p = float(s["match_price"])
        m_cls = _price_color_class(match_p, ref, ceil_p, floor_p)
        bid_cls = _price_color_class(s.get("bid_price"), ref, ceil_p, floor_p)
        ask_cls = _price_color_class(s.get("ask_price"), ref, ceil_p, floor_p)
        open_cls = _price_color_class(s.get("open"), ref, ceil_p, floor_p)
        high_cls = _price_color_class(s.get("high"), ref, ceil_p, floor_p)
        low_cls = _price_color_class(s.get("low"), ref, ceil_p, floor_p)

        body_rows.append(
            html.Tr(
                className="pb-row",
                children=[
                    html.Td(
                        html.Button(
                            code,
                            id={"type": "pb-open-stock", "ticker": code},
                            n_clicks=0,
                            type="button",
                            title=f"{s.get('name', code)} ({s.get('sector', '')}) — Nhấn để phân tích & dự báo ML",
                            className=f"pb-ticker-btn {m_cls}",
                        ),
                        className="pb-sticky-col",
                    ),
                    html.Td(_fmt_price_k(ceil_p), className="pb-num pb-ceil"),
                    html.Td(_fmt_price_k(floor_p), className="pb-num pb-floor"),
                    html.Td(_fmt_price_k(ref), className="pb-num pb-ref"),
                    html.Td(s.get("session_code", "—"), className="pb-center pb-session-cell"),
                    html.Td(_fmt_price_k(s.get("bid_price")), className=f"pb-num {bid_cls}"),
                    html.Td(_fmt_vol(s.get("bid_volume")), className=f"pb-num {bid_cls}"),
                    html.Td(_fmt_price_k(match_p), className=f"pb-num pb-match-col pb-bold {m_cls}"),
                    html.Td(_fmt_vol(s.get("match_volume")), className=f"pb-num pb-match-col {m_cls}"),
                    html.Td(_fmt_signed(s.get("change")), className=f"pb-num pb-match-col {m_cls}"),
                    html.Td(_fmt_signed(s.get("change_pct"), suffix="%"), className=f"pb-num pb-match-col {m_cls}"),
                    html.Td(_fmt_price_k(s.get("ask_price")), className=f"pb-num {ask_cls}"),
                    html.Td(_fmt_vol(s.get("ask_volume")), className=f"pb-num {ask_cls}"),
                    html.Td(_fmt_vol(s.get("total_volume")), className="pb-num pb-vol"),
                    html.Td(_fmt_price_k(s.get("open")), className=f"pb-num {open_cls}"),
                    html.Td(_fmt_price_k(s.get("high")), className=f"pb-num {high_cls}"),
                    html.Td(_fmt_price_k(s.get("low")), className=f"pb-num {low_cls}"),
                ],
            )
        )

    if not body_rows:
        body_rows = [
            html.Tr(
                html.Td(
                    "Không có mã cổ phiếu phù hợp bộ lọc.",
                    colSpan=17,
                    className="pb-empty-cell",
                )
            )
        ]

    return html.Div(
        className="pb-table-scroll",
        children=[
            html.Table(
                className="pb-table",
                children=[
                    html.Thead(
                        [
                            html.Tr(
                                [
                                    html.Th("CK", rowSpan=2, className="pb-sticky-col"),
                                    html.Th("Trần", rowSpan=2, className="pb-num"),
                                    html.Th("Sàn", rowSpan=2, className="pb-num"),
                                    html.Th("TC", rowSpan=2, className="pb-num"),
                                    html.Th("Phiên", rowSpan=2, className="pb-center"),
                                    html.Th("Bên mua (DNSE Live)", colSpan=2, className="pb-center pb-group-head"),
                                    html.Th("Khớp lệnh", colSpan=4, className="pb-center pb-group-head pb-match-head"),
                                    html.Th("Bên bán (DNSE Live)", colSpan=2, className="pb-center pb-group-head"),
                                    html.Th("Tổng KL", rowSpan=2, className="pb-num"),
                                    html.Th("Mở", rowSpan=2, className="pb-num"),
                                    html.Th("Cao", rowSpan=2, className="pb-num"),
                                    html.Th("Thấp", rowSpan=2, className="pb-num"),
                                ]
                            ),
                            html.Tr(
                                [
                                    html.Th("Giá 1", className="pb-num pb-sub-head"),
                                    html.Th("KL 1", className="pb-num pb-sub-head"),
                                    html.Th("Giá", className="pb-num pb-sub-head pb-match-head"),
                                    html.Th("KL", className="pb-num pb-sub-head pb-match-head"),
                                    html.Th("+/-", className="pb-num pb-sub-head pb-match-head"),
                                    html.Th("+/- (%)", className="pb-num pb-sub-head pb-match-head"),
                                    html.Th("Giá 1", className="pb-num pb-sub-head"),
                                    html.Th("KL 1", className="pb-num pb-sub-head"),
                                ]
                            ),
                        ]
                    ),
                    html.Tbody(body_rows),
                ],
            )
        ],
    )


_FILTER_OPTIONS = [
    ("Danh mục ASM (10)", "all"),
    ("Theo dõi", "watchlist"),
    ("Ngân hàng", "bank"),
    ("Bất động sản", "real_estate"),
    ("Tăng", "up"),
    ("Giảm", "down"),
    ("Đứng giá", "flat"),
]


def layout() -> html.Div:
    return html.Div(
        className="pb-shell",
        children=[
            dcc.Store(id="pb-filter-store", storage_type="memory", data="all"),
            dcc.Store(id="pb-board-sig-store", storage_type="memory"),
            html.Div(
                className="pb-top-strip",
                children=[
                    html.Div(id="pb-spark-wrap", className="pb-spark-grid"),
                    html.Div(id="pb-idx-table-wrap"),
                ],
            ),
            html.Div(
                className="pb-toolbar",
                children=[
                    html.Div(
                        className="pb-toolbar-left",
                        children=[
                            dbc.Input(
                                id="pb-search",
                                type="search",
                                debounce=250,
                                placeholder="Tìm kiếm CK…",
                                className="pb-search-input",
                                name="pb-search",
                            ),
                            html.Div(
                                className="pb-filter-tabs",
                                role="tablist",
                                children=[
                                    html.Button(
                                        label,
                                        id={"type": "pb-filter-btn", "value": val},
                                        n_clicks=0,
                                        type="button",
                                        className="pb-tab-btn active" if val == "all" else "pb-tab-btn",
                                    )
                                    for label, val in _FILTER_OPTIONS
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="pb-status-meta", className="pb-toolbar-right"),
                ],
            ),
            html.Div(id="pb-board-body"),
            html.Div(
                className="pb-footnote",
                children=[
                    html.Span("Đơn vị giá: 1.000 VNĐ · Khối lượng: Cổ phiếu · Nguồn: DNSE OpenAPI (Dữ liệu thực & WebSocket Real-time)."),
                    html.Span("Nhấn vào mã CK bất kỳ để mở trang Phân tích & Dự báo ML. Cột Bên mua / Bên bán cập nhật trực tiếp từ DNSE trong giờ khớp lệnh."),
                ],
            ),
        ],
    )


@callback(
    Output("pb-filter-store", "data"),
    Input({"type": "pb-filter-btn", "value": ALL}, "n_clicks"),
    State("pb-filter-store", "data"),
    prevent_initial_call=True,
)
def _select_pb_filter(clicks, current):
    trigger = dash.ctx.triggered_id
    if not any(clicks or []) or not isinstance(trigger, dict):
        return dash.no_update
    val = trigger.get("value")
    return val if val and val != current else dash.no_update


@callback(
    Output({"type": "pb-filter-btn", "value": ALL}, "className"),
    Input("pb-filter-store", "data"),
    State({"type": "pb-filter-btn", "value": ALL}, "id"),
)
def _highlight_pb_filter(active_val, button_ids):
    active = active_val or "all"
    return [
        "pb-tab-btn active" if item["value"] == active else "pb-tab-btn"
        for item in button_ids
    ]


@callback(
    Output("pb-spark-wrap", "children"),
    Input("url", "pathname"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
)
def _render_price_board_sparks(pathname, _retry):
    if pathname != "/bang-gia":
        return dash.no_update
    service, _ = get_market_service()
    try:
        if hasattr(service, "get_price_board"):
            board = service.get_price_board()
        else:
            return []
    except ServiceError:
        return []
    indices = board.get("indices") or []
    idx_map = {item["index_code"]: item for item in indices}
    session_label = board.get("market_session_label") or "—"
    return [
        _render_sparkline_card(idx_map[code], session_label)
        for code in _SPARKLINE_INDICES
        if code in idx_map
    ]


@callback(
    Output("pb-idx-table-wrap", "children"),
    Output("pb-status-meta", "children"),
    Output("pb-board-body", "children"),
    Output("pb-board-sig-store", "data"),
    Input("url", "pathname"),
    Input("pb-search", "value"),
    Input("pb-filter-store", "data"),
    Input("watchlist-store", "data"),
    Input("live-data-tick-store", "data"),
    Input("realtime-refresh-interval", "n_intervals"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
    State("pb-board-sig-store", "data"),
)
def _render_price_board(pathname, search, filter_key, watchlist, _live_tick=0, _n_intervals=0, _retry=None, prev_sig=None):
    if pathname != "/bang-gia":
        return (dash.no_update,) * 4

    service, _ = get_market_service()
    try:
        if hasattr(service, "get_price_board"):
            board = service.get_price_board()
        else:
            raise ServiceError("Chế độ hiện tại chưa hỗ trợ bảng giá điện tử DNSE.")
    except ServiceError as exc:
        return html.Div(), "", api_error_box(str(exc), "price_board"), None

    indices = board.get("indices") or []
    stocks = list(board.get("stocks") or [])
    board_sig = [
        search or "",
        filter_key or "all",
        watchlist or [],
        board.get("session_date"),
        board.get("market_session_state"),
        [[s["ticker"], s.get("match_price"), s.get("total_volume"), s.get("bid_price"), s.get("ask_price")] for s in stocks],
        [[i["index_code"], i.get("close"), i.get("volume")] for i in indices],
    ]
    if dash.ctx.triggered_id in {"live-data-tick-store", "realtime-refresh-interval"} and prev_sig == board_sig:
        return (dash.no_update,) * 4

    session_code = board.get("session_code") or "—"
    idx_table = _render_index_summary_table(indices, session_code)
    q = (search or "").strip().casefold()
    if q:
        stocks = [
            s
            for s in stocks
            if q in s["ticker"].casefold()
            or q in str(s.get("name", "")).casefold()
            or q in str(s.get("sector", "")).casefold()
        ]
    wl_set = set(watchlist or [])
    if filter_key == "watchlist":
        stocks = [s for s in stocks if s["ticker"] in wl_set]
    elif filter_key == "bank":
        stocks = [s for s in stocks if "ngân hàng" in str(s.get("sector", "")).casefold()]
    elif filter_key == "real_estate":
        stocks = [s for s in stocks if "bất động sản" in str(s.get("sector", "")).casefold()]
    elif filter_key == "up":
        stocks = [s for s in stocks if float(s.get("change") or 0) > 0]
    elif filter_key == "down":
        stocks = [s for s in stocks if float(s.get("change") or 0) < 0]
    elif filter_key == "flat":
        stocks = [s for s in stocks if float(s.get("change") or 0) == 0]

    rt_ok = bool(board.get("realtime_connected"))
    status_pill = html.Span(
        [
            html.Span(className="pb-live-dot is-on" if rt_ok else "pb-live-dot"),
            board.get("updated_at") or "DNSE",
        ],
        className="pb-status-chip",
    )
    return idx_table, status_pill, _render_price_table(stocks), board_sig


@callback(
    Output("selected-ticker-store", "data", allow_duplicate=True),
    Output("analysis-tab-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input({"type": "pb-open-stock", "ticker": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _open_stock_from_board(clicks):
    trigger = dash.ctx.triggered_id
    if not any(clicks or []) or not isinstance(trigger, dict):
        return dash.no_update, dash.no_update, dash.no_update
    code = trigger.get("ticker")
    if code in _CODES:
        return code, "tab-overview", "/phan-tich"
    return dash.no_update, dash.no_update, dash.no_update
