"""DNSE Lightspeed-inspired Market Overview workspace backed by real DNSE data & v4.2.0 ML metrics."""

from __future__ import annotations

from urllib.parse import quote
import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.base import TARGET_TICKERS, ServiceError
from frontend.utils.formatters import format_date_vi, format_index, format_ratio_vi


dash.register_page(__name__, path="/", name="Thị trường")

_CODES = frozenset(item["ticker"] for item in TARGET_TICKERS)
_INDEX_ORDER = ("VN30", "VNINDEX", "HNX30", "HNXINDEX", "HNXUPCOMINDEX", "VN100")
_INDEX_LABELS = {
    "VNINDEX": "VNINDEX",
    "VN30": "VN30",
    "VN100": "VN100",
    "HNXINDEX": "HNXINDEX",
    "HNX30": "HNX30",
    "HNXUPCOMINDEX": "UPCOM",
}
_SPARK_CONFIG = {"displayModeBar": False, "staticPlot": True, "responsive": True}
_CHART_CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": True}


def _fmt_price_k(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{float(val):,.2f}"


def _fmt_vol_int(val: int | float | None) -> str:
    if val is None or val <= 0:
        return "—"
    return f"{int(round(float(val))):,}"


def _fmt_vol_m(val: int | float | None) -> str:
    if val is None or val <= 0:
        return "—"
    v = float(val)
    if v >= 1_000_000:
        return f"{v / 1_000_000:.2f} Triệu CP"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K CP"
    return f"{int(round(v)):,} CP"


def _price_cls(price: float | None, ref: float, ceil_p: float, floor_p: float) -> str:
    if price is None:
        return "is-muted"
    if ceil_p > 0 and price >= ceil_p - 1e-6:
        return "is-ceil"
    if floor_p > 0 and price <= floor_p + 1e-6:
        return "is-floor"
    if price > ref + 1e-6:
        return "is-up"
    if price < ref - 1e-6:
        return "is-down"
    return "is-ref"


def _build_dnse_sparkline_svg(idx: dict) -> str:
    """Build a lightweight inline SVG data-URI sparkline (zero Plotly JS overhead)."""
    closes = [float(c) for c in (idx.get("sparkline_closes") or []) if c is not None]
    ref = float(idx.get("ref_close") or (closes[0] if closes else 0.0))
    change = float(idx.get("change") or 0.0)
    line_color = "#22c55e" if change > 0 else ("#ef4444" if change < 0 else "#f59e0b")
    fill_color = (
        "rgba(34,197,94,0.18)"
        if change > 0
        else ("rgba(239,68,68,0.18)" if change < 0 else "rgba(245,158,11,0.15)")
    )
    w, h = 140.0, 44.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(w)} {int(h)}" preserveAspectRatio="none">']
    if len(closes) >= 2:
        y_min = min(min(closes), ref) if ref > 0 else min(closes)
        y_max = max(max(closes), ref) if ref > 0 else max(closes)
        pad = max((y_max - y_min) * 0.14, 0.25)
        lo, hi = y_min - pad, y_max + pad
        span = max(hi - lo, 1e-6)
        n = len(closes)
        pts = [
            f"{(i / (n - 1)) * w:.1f},{h - ((v - lo) / span) * (h - 4.0) - 2.0:.1f}"
            for i, v in enumerate(closes)
        ]
        poly_pts = " ".join(pts)
        area_pts = f"0,{h:.1f} {poly_pts} {w:.1f},{h:.1f}"
        if ref > 0:
            ry = h - ((ref - lo) / span) * (h - 4.0) - 2.0
            parts.append(
                f'<line x1="0" y1="{ry:.1f}" x2="{w:.0f}" y2="{ry:.1f}" '
                f'stroke="rgba(148,163,184,0.55)" stroke-width="1" stroke-dasharray="2,2" vector-effect="non-scaling-stroke"/>'
            )
        parts.append(f'<polygon points="{area_pts}" fill="{fill_color}"/>')
        parts.append(
            f'<polyline points="{poly_pts}" fill="none" stroke="{line_color}" '
            f'stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>'
        )
    parts.append("</svg>")
    return "data:image/svg+xml;utf8," + quote("".join(parts), safe=":/,;=() ")


def _aggregate_intraday_bars(bars: list[dict], bucket_minutes: int = 3) -> list[dict]:
    """Group dense 1-minute bars into clean 3-minute OHLCV candles for legible candlestick bodies."""
    if len(bars) <= 75:
        return bars
    grouped: list[dict] = []
    cur_key: str | None = None
    cur_bar: dict | None = None
    for row in bars:
        ts = str(row.get("trading_date") or "")
        # Expected format: "YYYY-MM-DD HH:MM"
        if len(ts) >= 16 and ":" in ts[-5:]:
            hh = ts[-5:-3]
            mm = int(ts[-2:])
            b_mm = (mm // bucket_minutes) * bucket_minutes
            key = f"{ts[:-5]}{hh}:{b_mm:02d}"
        else:
            key = ts
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        v = float(row.get("volume") or 0.0)
        if key != cur_key:
            if cur_bar is not None:
                grouped.append(cur_bar)
            cur_key = key
            cur_bar = {"trading_date": key, "open": o, "high": h, "low": l, "close": c, "volume": v}
        else:
            assert cur_bar is not None
            cur_bar["high"] = max(cur_bar["high"], h)
            cur_bar["low"] = min(cur_bar["low"], l)
            cur_bar["close"] = c
            cur_bar["volume"] += v
    if cur_bar is not None:
        grouped.append(cur_bar)
    return grouped


def _ema_series(values: list[float], span: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _aggregate_weekly_bars(bars: list[dict]) -> list[dict]:
    """Aggregate long daily history into weekly OHLCV candles for readable 'Tất cả' view."""
    if len(bars) <= 350:
        return bars
    from datetime import datetime
    buckets: dict[tuple[int, int], list[dict]] = {}
    for row in bars:
        raw_d = str(row.get("trading_date") or "")[:10]
        try:
            iso = datetime.strptime(raw_d, "%Y-%m-%d").isocalendar()
            key = (iso.year, iso.week)
        except ValueError:
            key = (0, len(buckets))
        buckets.setdefault(key, []).append(row)
    out: list[dict] = []
    for grp in buckets.values():
        last = grp[-1]
        out.append({
            "trading_date": str(last.get("trading_date") or "")[:10],
            "open": float(grp[0]["open"]),
            "high": max(float(r["high"]) for r in grp),
            "low": min(float(r["low"]) for r in grp),
            "close": float(last["close"]),
            "volume": sum(float(r.get("volume") or 0.0) for r in grp),
        })
    return out


def _build_quick_candlestick(
    history: list[dict],
    range_key: str,
    theme: str,
    *,
    ticker: str = "HPG",
    intraday_bars: list[dict] | None = None,
    ref_price: float | None = None,
) -> tuple[go.Figure, bool]:
    light = theme == "light"
    is_intraday = (range_key == "1D") and bool(intraday_bars)
    if is_intraday:
        tail = _aggregate_intraday_bars(intraday_bars or [], bucket_minutes=3)
    else:
        bars_map = {"1D": 30, "1M": 22, "3M": 66, "6M": 132, "1Y": 252, "ALL": len(history)}
        tail = history[-bars_map.get(range_key, 66) :] if history else []
        if range_key == "ALL":
            tail = _aggregate_weekly_bars(tail)

    up_col = "#089981"
    down_col = "#f23645"
    up_vol = "rgba(8,153,129,0.42)"
    down_vol = "rgba(242,54,69,0.42)"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=[0.77, 0.23],
    )
    y_range = None
    last_close: float | None = None
    last_is_up = True

    if tail:
        def _fmt_cat(raw_val: str) -> str:
            if is_intraday and len(raw_val) >= 5:
                return raw_val[-5:]
            if len(raw_val) >= 10 and raw_val[4] == "-" and raw_val[7] == "-":
                return f"{raw_val[8:10]}/{raw_val[5:7]}/{raw_val[2:4]}" if range_key in {"1Y", "ALL"} else f"{raw_val[8:10]}/{raw_val[5:7]}"
            return raw_val[5:] if len(raw_val) > 5 else raw_val

        dates = [_fmt_cat(str(r["trading_date"])) for r in tail]
        full_labels = [str(r["trading_date"]) for r in tail]
        opens = [r["open"] / 1000.0 if r["open"] > 1000 else float(r["open"]) for r in tail]
        highs = [r["high"] / 1000.0 if r["high"] > 1000 else float(r["high"]) for r in tail]
        lows = [r["low"] / 1000.0 if r["low"] > 1000 else float(r["low"]) for r in tail]
        closes = [r["close"] / 1000.0 if r["close"] > 1000 else float(r["close"]) for r in tail]
        vols = [float(r.get("volume") or 0.0) for r in tail]
        vol_colors = [up_vol if c >= o else down_vol for o, c in zip(opens, closes)]
        last_close = closes[-1]
        base_ref = float(ref_price) if (ref_price and ref_price > 0) else opens[0]
        last_is_up = last_close >= base_ref

        hover_texts = [
            f"<b>{lbl}</b><br>Mở: {o:.2f} · Cao: {h:.2f}<br>Thấp: {l:.2f} · Đóng: <b>{c:.2f}</b><br>KL: {int(round(v)):,}"
            for lbl, o, h, l, c, v in zip(full_labels, opens, highs, lows, closes, vols)
        ]

        fig.add_trace(
            go.Candlestick(
                x=dates,
                open=opens,
                high=highs,
                low=lows,
                close=closes,
                increasing={"line": {"color": up_col, "width": 1.2}, "fillcolor": up_col},
                decreasing={"line": {"color": down_col, "width": 1.2}, "fillcolor": down_col},
                whiskerwidth=0.25,
                text=hover_texts,
                hoverinfo="text",
                name="Nến",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        # Overlay EMA 9 + VWAP (intraday) or EMA 20 (daily)
        if len(closes) >= 5:
            ema9 = _ema_series(closes, 9)
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=ema9,
                    mode="lines",
                    line={"color": "#f59e0b", "width": 1.25},
                    name="EMA 9",
                    hovertemplate="EMA 9: %{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )
            if is_intraday:
                cum_pv = 0.0
                cum_v = 0.0
                vwap: list[float] = []
                for h, l, c, v in zip(highs, lows, closes, vols):
                    tp = (h + l + c) / 3.0
                    cum_pv += tp * max(v, 1.0)
                    cum_v += max(v, 1.0)
                    vwap.append(cum_pv / cum_v)
                overlay_y, overlay_name = vwap, "VWAP"
            else:
                overlay_y, overlay_name = _ema_series(closes, 20), "EMA 20"
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=overlay_y,
                    mode="lines",
                    line={"color": "#38bdf8", "width": 1.3},
                    name=overlay_name,
                    hovertemplate=f"{overlay_name}: " + "%{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        # Reference price line (TC) on 1D Live
        if is_intraday and ref_price and ref_price > 0:
            fig.add_hline(
                y=float(ref_price),
                line_dash="dot",
                line_color="rgba(245,158,11,0.75)",
                line_width=1.1,
                row=1,
                col=1,
            )

        # Live last-price line + right-axis pill badge
        live_col = up_col if last_is_up else down_col
        fig.add_hline(
            y=last_close,
            line_dash="dash",
            line_color=live_col,
            line_width=1.0,
            opacity=0.8,
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=1.005,
            xref="paper",
            y=last_close,
            yref="y",
            text=f"<b>{last_close:.2f}</b>",
            showarrow=False,
            xanchor="left",
            font={"color": "#ffffff", "size": 10.5},
            bgcolor=live_col,
            borderpad=3,
        )

        # Tight auto-scaled price axis so candles fill vertically
        y_lo = min(lows + ([float(ref_price)] if (is_intraday and ref_price and ref_price > 0) else []))
        y_hi = max(highs + ([float(ref_price)] if (is_intraday and ref_price and ref_price > 0) else []))
        pad = max((y_hi - y_lo) * 0.14, y_hi * 0.002, 0.04)
        y_range = [y_lo - pad, y_hi + pad]

        fig.add_trace(
            go.Bar(
                x=dates,
                y=vols,
                marker={"color": vol_colors, "line": {"width": 0}},
                name="KL",
                showlegend=False,
                hovertemplate="KL: %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    grid_col = "rgba(15,23,42,0.07)" if light else "rgba(148,163,184,0.09)"
    txt_col = "#475569" if light else "#94a3b8"
    spike_col = "rgba(71,85,105,0.42)" if light else "rgba(148,163,184,0.48)"
    hover_bg = "#ffffff" if light else "#1b202c"
    hover_bd = "#cbd5e1" if light else "#334155"
    fig.update_layout(
        margin={"l": 6, "r": 58, "t": 12, "b": 22},
        height=315,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_rangeslider_visible=False,
        dragmode="pan",
        uirevision=f"ov-{ticker}-{range_key}-{theme}",
        hovermode="x",
        bargap=0.26,
        font={"color": txt_col, "size": 11},
        legend={
            "orientation": "h",
            "x": 0.01,
            "y": 0.99,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 10.5, "color": txt_col},
        },
        hoverlabel={"bgcolor": hover_bg, "bordercolor": hover_bd, "font": {"size": 11.5, "color": "#0f172a" if light else "#f1f5f9"}},
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=grid_col,
        tickfont={"size": 10, "color": txt_col},
        type="category",
        nticks=8 if is_intraday else 7,
        fixedrange=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=spike_col,
        spikethickness=1,
        spikedash="dash",
    )
    fig.update_yaxes(
        row=1,
        col=1,
        side="right",
        showgrid=True,
        gridcolor=grid_col,
        tickformat=".2f",
        tickfont={"size": 10.5, "color": txt_col},
        range=y_range,
        fixedrange=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=spike_col,
        spikethickness=1,
        spikedash="dash",
    )
    fig.update_yaxes(
        row=2,
        col=1,
        side="right",
        showgrid=False,
        nticks=2,
        fixedrange=True,
        tickfont={"size": 9.5, "color": txt_col},
    )
    return fig, is_intraday


def layout() -> html.Div:
    return html.Div(
        className="dnse-ov-page",
        children=[
            dcc.Store(id="dnse-ov-active-ticker", storage_type="memory", data="HPG"),
            dcc.Store(id="dnse-ov-sector-tab", storage_type="memory", data="all"),
            dcc.Store(id="dnse-ov-range", storage_type="memory", data="1D"),
            dcc.Store(id="dnse-ov-detail-tab", storage_type="memory", data="orderbook"),
            dcc.Store(id="dnse-ov-side-tab", storage_type="memory", data="market"),
            dcc.Store(id="dnse-ov-board-sig", storage_type="memory", data=None),
            dcc.Store(id="dnse-ov-detail-sig", storage_type="memory", data=None),
            # 1. Top Index Sparkline Strip (silent zero-flicker updates)
            html.Div(id="dnse-ov-indices-strip"),
            # 2. Main 2-Column Workspace
            html.Div(
                className="dnse-ov-main-grid",
                children=[
                    # Left 72%: Filter Bar + Split Stock List + Quick Chart/Orderbook
                    html.Div(
                        className="dnse-ov-left-shell",
                        children=[
                            html.Div(
                                className="dnse-ov-cat-bar",
                                children=[
                                    html.Div(
                                        id="dnse-ov-sector-buttons",
                                        className="dnse-ov-cat-tabs",
                                        children=[
                                            html.Button("Tất cả (10)", id={"type": "dnse-ov-sector", "val": "all"}, n_clicks=0, className="dnse-ov-cat-btn is-active"),
                                            html.Button("Ngân hàng", id={"type": "dnse-ov-sector", "val": "Ngân hàng"}, n_clicks=0, className="dnse-ov-cat-btn"),
                                            html.Button("Bất động sản", id={"type": "dnse-ov-sector", "val": "Bất động sản"}, n_clicks=0, className="dnse-ov-cat-btn"),
                                            html.Button("Thép & Năng lượng", id={"type": "dnse-ov-sector", "val": "other"}, n_clicks=0, className="dnse-ov-cat-btn"),
                                        ],
                                    ),
                                    html.Div(id="mkt-session-badge", className="dnse-ov-session-pill"),
                                ],
                            ),
                            html.Div(
                                className="dnse-ov-filter-bar",
                                children=[
                                    dbc.Input(
                                        id="mkt-search",
                                        placeholder="Tìm mã cổ phiếu…",
                                        type="search",
                                        debounce=True,
                                        className="dnse-ov-search",
                                        name="market-search",
                                    ),
                                    html.Div(id="dnse-ov-breadth-pills", className="dnse-ov-breadth-wrap"),
                                ],
                            ),
                            html.Div(
                                className="dnse-ov-split-workspace",
                                children=[
                                    html.Div(id="dnse-ov-stock-list-wrap", className="dnse-ov-list-pane"),
                                    html.Div(
                                        className="dnse-ov-detail-pane",
                                        children=[
                                            html.Div(
                                                className="dnse-ov-detail-card",
                                                children=[
                                                    html.Div(id="dnse-ov-detail-head-wrap"),
                                                    dcc.Graph(
                                                        id="dnse-ov-chart",
                                                        config=_CHART_CONFIG,
                                                        style={"height": "315px", "width": "100%"},
                                                    ),
                                                    html.Div(id="dnse-ov-detail-bottom-wrap"),
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    # Right 28%: "Thị trường" Top Gainers / Top Losers / Top Volume / Watchlist
                    html.Aside(
                        className="dnse-ov-right-sidebar",
                        children=[
                            html.Div(
                                id="dnse-ov-side-tabs-wrap",
                                className="dnse-ov-side-tabs",
                                children=[
                                    html.Button("Thị trường", id={"type": "dnse-ov-sidetab", "val": "market"}, n_clicks=0, className="dnse-ov-side-tab is-active"),
                                    html.Button("Theo dõi", id={"type": "dnse-ov-sidetab", "val": "watchlist"}, n_clicks=0, className="dnse-ov-side-tab"),
                                ],
                            ),
                            html.Div(id="dnse-ov-sidebar-body", className="dnse-ov-sidebar-body"),
                        ],
                    ),
                ],
            ),
        ],
    )


@callback(
    Output("dnse-ov-indices-strip", "children"),
    Output("mkt-session-badge", "children"),
    Output("dnse-ov-breadth-pills", "children"),
    Output("dnse-ov-stock-list-wrap", "children"),
    Output("dnse-ov-sidebar-body", "children"),
    Output("dnse-ov-board-sig", "data"),
    Input("url", "pathname"),
    Input("theme-store", "data"),
    Input("watchlist-store", "data"),
    Input("mkt-search", "value"),
    Input("dnse-ov-sector-tab", "data"),
    Input("dnse-ov-active-ticker", "data"),
    Input("dnse-ov-side-tab", "data"),
    Input("live-data-tick-store", "data"),
    Input("realtime-refresh-interval", "n_intervals"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
    State("dnse-ov-board-sig", "data"),
)
def _render_dnse_overview(pathname, theme, watchlist, search, sector_tab, active_ticker, side_tab, _tick, _n, _retry, prev_sig=None):
    if pathname not in {"/", "/thi-truong"}:
        return (dash.no_update,) * 6

    service, config = get_market_service()
    cur_theme = theme or "dark"
    try:
        board = service.get_price_board()
    except ServiceError as exc:
        err = api_error_box(str(exc), "market_overview")
        return err, "Chưa tải được", html.Div(), html.Div(), html.Div(), None

    indices = board.get("indices") or []
    stocks = board.get("stocks") or []

    # Skip DOM rebuild on background live tick if market prices/volumes & UI filters are unchanged
    board_sig = [
        cur_theme,
        search or "",
        sector_tab or "all",
        (active_ticker or "HPG").upper(),
        side_tab or "market",
        watchlist or [],
        board.get("session_date"),
        board.get("market_session_state"),
        [[s["ticker"], s.get("match_price"), s.get("total_volume")] for s in stocks],
        [[i["index_code"], i.get("close"), i.get("volume")] for i in indices],
    ]
    if dash.ctx.triggered_id in {"live-data-tick-store", "realtime-refresh-interval"} and prev_sig == board_sig:
        return (dash.no_update,) * 6

    # 1. Top Index Sparkline Strip (ordered VN30, VNINDEX, HNX30, HNXINDEX, UPCOM, VN100)
    idx_map = {item["index_code"]: item for item in indices}
    ordered_indices = [idx_map[k] for k in _INDEX_ORDER if k in idx_map][:6]
    idx_cards = []
    for item in ordered_indices:
        chg = float(item.get("change") or 0.0)
        chg_pct = float(item.get("change_pct") or 0.0)
        cls = "is-up" if chg > 0 else ("is-down" if chg < 0 else "is-ref")
        sign = "+" if chg > 0 else ""
        idx_cards.append(
            html.Article(
                className="dnse-ov-idx-card",
                children=[
                    html.Div(
                        className="dnse-ov-idx-top",
                        children=[
                            html.Span(_INDEX_LABELS.get(item["index_code"], item["index_code"]), className="dnse-ov-idx-name"),
                            html.Div(
                                className=f"dnse-ov-idx-chg {cls}",
                                children=[
                                    html.Span(f"{sign}{chg_pct:.2f}%"),
                                    html.Small(f"{sign}{chg:.2f}"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="dnse-ov-idx-mid",
                        children=[
                            html.Div(
                                className="dnse-ov-idx-left",
                                children=[
                                    html.Strong(format_index(item.get("close")), className=f"dnse-ov-idx-val {cls}"),
                                    html.Span(_fmt_vol_m(item.get("volume")), className="dnse-ov-idx-vol"),
                                ],
                            ),
                            html.Div(
                                className="dnse-ov-idx-spark",
                                children=html.Img(
                                    src=_build_dnse_sparkline_svg(item),
                                    alt=_INDEX_LABELS.get(item["index_code"], item["index_code"]),
                                    style={"height": "44px", "width": "100%", "display": "block"},
                                ),
                            ),
                        ],
                    ),
                ],
            )
        )
    indices_strip = html.Div(idx_cards, className="dnse-ov-idx-grid")

    # Session badge
    is_live = bool(board.get("is_market_open"))
    sess_text = board.get("market_session_label") or format_date_vi(board.get("session_date"))
    session_badge = html.Div(
        [
            html.Span(className=f"pb-live-dot {'is-on' if is_live else ''}"),
            html.Span(f"{sess_text} · {format_date_vi(board.get('session_date'))}"),
        ],
        className="dnse-ov-session-inner",
    )

    # 2. Breadth Pills ("Thống kê biến động": Trần / Tăng / Tham chiếu / Giảm / Sàn)
    c_ceil = c_up = c_ref = c_down = c_floor = 0
    for s in stocks:
        cls = _price_cls(s.get("match_price"), float(s.get("ref_price") or 0), float(s.get("ceiling") or 0), float(s.get("floor") or 0))
        if cls == "is-ceil":
            c_ceil += 1
        elif cls == "is-up":
            c_up += 1
        elif cls == "is-floor":
            c_floor += 1
        elif cls == "is-down":
            c_down += 1
        else:
            c_ref += 1
    breadth_pills = html.Div(
        className="dnse-ov-breadth-row",
        children=[
            html.Span("Thống kê biến động", className="dnse-ov-breadth-title"),
            html.Span([html.Span("↗ "), str(c_ceil)], className="dnse-pill is-ceil", title="Mã tăng trần"),
            html.Span([html.Span("↗ "), str(c_up)], className="dnse-pill is-up", title="Mã tăng giá"),
            html.Span([html.Span("— "), str(c_ref)], className="dnse-pill is-ref", title="Mã đứng giá"),
            html.Span([html.Span("↘ "), str(c_down)], className="dnse-pill is-down", title="Mã giảm giá"),
            html.Span([html.Span("↘ "), str(c_floor)], className="dnse-pill is-floor", title="Mã giảm sàn"),
        ],
    )

    # 3. Compact Left Stock List (filtered by sector + search)
    q = (search or "").strip().casefold()
    filtered = []
    for s in stocks:
        sec = s.get("sector") or ""
        if sector_tab == "Ngân hàng" and sec != "Ngân hàng":
            continue
        if sector_tab == "Bất động sản" and sec != "Bất động sản":
            continue
        if sector_tab == "other" and sec in {"Ngân hàng", "Bất động sản"}:
            continue
        if q and not (q in s["ticker"].casefold() or q in (s.get("name") or "").casefold() or q in sec.casefold()):
            continue
        filtered.append(s)

    active_code = (active_ticker or "HPG").upper()
    list_rows = []
    for s in filtered:
        code = s["ticker"]
        cls = _price_cls(s.get("match_price"), float(s.get("ref_price") or 0), float(s.get("ceiling") or 0), float(s.get("floor") or 0))
        chg = float(s.get("change") or 0.0)
        chg_pct = float(s.get("change_pct") or 0.0)
        sign = "+" if chg > 0 else ""
        list_rows.append(
            html.Button(
                id={"type": "dnse-ov-pick", "ticker": code},
                n_clicks=0,
                type="button",
                className=f"dnse-ov-stock-row {'is-active' if code == active_code else ''}",
                children=[
                    html.Div(
                        className="dnse-ov-col-sym",
                        children=[
                            html.Strong(code, className=f"dnse-ov-sym-code {cls}"),
                            html.Small(s.get("sector", ""), className="dnse-ov-sym-sec"),
                        ],
                    ),
                    html.Div(
                        className=f"dnse-ov-col-px {cls}",
                        children=[
                            html.Strong(_fmt_price_k(s.get("match_price"))),
                            html.Small(f"{sign}{chg:.2f} ({sign}{chg_pct:.2f}%)"),
                        ],
                    ),
                    html.Div(_fmt_vol_int(s.get("total_volume")), className="dnse-ov-col-vol"),
                ],
            )
        )

    stock_list_pane = html.Div(
        className="dnse-ov-list-inner",
        children=[
            html.Div(
                className="dnse-ov-list-head",
                children=[html.Span("Mã CK"), html.Span("Giá khớp", className="text-end"), html.Span("Tổng KL", className="text-end")],
            ),
            html.Div(list_rows or html.P("Không có mã phù hợp.", className="dnse-ov-empty"), className="dnse-ov-list-scroll"),
        ],
    )

    # 4. Right Sidebar: "Thị trường" (Top Gainers, Top Losers, Top Volume) OR "Theo dõi"
    def _rank_row(s: dict, mode: str) -> html.Button:
        code = s["ticker"]
        cls = _price_cls(s.get("match_price"), float(s.get("ref_price") or 0), float(s.get("ceiling") or 0), float(s.get("floor") or 0))
        chg_pct = float(s.get("change_pct") or 0.0)
        sign = "+" if chg_pct > 0 else ""
        right_top = _fmt_vol_m(s.get("total_volume")) if mode == "vol" else _fmt_price_k(s.get("match_price"))
        right_bot = _fmt_price_k(s.get("match_price")) if mode == "vol" else f"{sign}{chg_pct:.2f}%"
        return html.Button(
            id={"type": "dnse-ov-side-pick", "ticker": code},
            n_clicks=0,
            type="button",
            className=f"dnse-ov-rank-row {'is-active' if code == active_code else ''}",
            children=[
                html.Span(code[:3], className="dnse-ov-rank-avatar"),
                html.Div(
                    className="dnse-ov-rank-ident",
                    children=[html.Strong(code), html.Small(s.get("name", code))],
                ),
                html.Div(
                    className=f"dnse-ov-rank-val {cls if mode != 'vol' else ''}",
                    children=[
                        html.Strong(right_top),
                        html.Small(right_bot, className=cls),
                    ],
                ),
            ],
        )

    if side_tab == "watchlist":
        watch_set = watchlist or ["HPG", "VCB", "VIC"]
        s_map = {s["ticker"]: s for s in stocks}
        watch_rows = [_rank_row(s_map[c], "px") for c in watch_set if c in s_map]
        sidebar_body = html.Div(
            [
                html.Div("Danh sách theo dõi của bạn", className="dnse-ov-rank-head"),
                html.Div(watch_rows or html.P("Chưa có mã theo dõi.", className="dnse-ov-empty")),
            ]
        )
    else:
        top_up = sorted(stocks, key=lambda x: float(x.get("change_pct") or 0.0), reverse=True)[:4]
        top_down = sorted(stocks, key=lambda x: float(x.get("change_pct") or 0.0))[:4]
        top_vol = sorted(stocks, key=lambda x: int(x.get("total_volume") or 0), reverse=True)[:4]
        sidebar_body = html.Div(
            [
                html.Div([html.Span("↗ ", className="is-up"), "Top cổ phiếu tăng giá"], className="dnse-ov-rank-head"),
                html.Div([_rank_row(s, "px") for s in top_up], className="dnse-ov-rank-group"),
                html.Div([html.Span("↘ ", className="is-down"), "Top cổ phiếu giảm giá"], className="dnse-ov-rank-head"),
                html.Div([_rank_row(s, "px") for s in top_down], className="dnse-ov-rank-group"),
                html.Div([html.Span("▮ ", className="is-ref"), "Top khối lượng giao dịch"], className="dnse-ov-rank-head"),
                html.Div([_rank_row(s, "vol") for s in top_vol], className="dnse-ov-rank-group"),
            ]
        )

    return indices_strip, session_badge, breadth_pills, stock_list_pane, sidebar_body, board_sig


@callback(
    Output("dnse-ov-detail-head-wrap", "children"),
    Output("dnse-ov-chart", "figure"),
    Output("dnse-ov-detail-bottom-wrap", "children"),
    Output("dnse-ov-detail-sig", "data"),
    Input("url", "pathname"),
    Input("dnse-ov-active-ticker", "data"),
    Input("dnse-ov-range", "data"),
    Input("dnse-ov-detail-tab", "data"),
    Input("theme-store", "data"),
    Input("live-data-tick-store", "data"),
    Input("realtime-refresh-interval", "n_intervals"),
    State("dnse-ov-detail-sig", "data"),
)
def _render_dnse_detail_pane(pathname, active_ticker, range_key, detail_tab, theme, _tick=0, _n_intervals=0, prev_sig=None):
    if pathname not in {"/", "/thi-truong"}:
        return (dash.no_update,) * 4

    code = (active_ticker or "HPG").upper()
    cur_theme = theme or "dark"
    cur_range = range_key or "1D"
    service, _ = get_market_service()
    try:
        board = service.get_price_board()
        detail = service.get_stock_detail(code)
    except ServiceError as exc:
        return api_error_box(str(exc), "market_detail"), go.Figure(), html.Div(), None

    s_row = next((s for s in (board.get("stocks") or []) if s["ticker"] == code), None)
    if not s_row:
        return html.Div("Chọn một cổ phiếu bên trái để xem chi tiết.", className="dnse-ov-empty"), go.Figure(), html.Div(), None

    cls = _price_cls(s_row.get("match_price"), float(s_row.get("ref_price") or 0), float(s_row.get("ceiling") or 0), float(s_row.get("floor") or 0))
    chg = float(s_row.get("change") or 0.0)
    chg_pct = float(s_row.get("change_pct") or 0.0)
    sign = "+" if chg > 0 else ""
    arrow = "▲" if chg > 0 else ("▼" if chg < 0 else "■")

    intraday_bars = None
    if cur_range == "1D" and hasattr(service, "get_intraday_series"):
        try:
            intraday_bars = service.get_intraday_series(code).get("bars") or None
        except ServiceError:
            intraday_bars = None

    last_bar = intraday_bars[-1] if intraday_bars else None
    detail_sig = [
        code,
        cur_range,
        detail_tab or "orderbook",
        cur_theme,
        s_row.get("trading_date"),
        s_row.get("match_price"),
        s_row.get("total_volume"),
        s_row.get("bid_price"),
        s_row.get("ask_price"),
        len(intraday_bars or []),
        last_bar.get("trading_date") if last_bar else None,
        last_bar.get("close") if last_bar else None,
        last_bar.get("volume") if last_bar else None,
    ]
    if dash.ctx.triggered_id in {"live-data-tick-store", "realtime-refresh-interval"} and prev_sig == detail_sig:
        return (dash.no_update,) * 4

    # In-place Plotly.react() chart update (zero flicker, preserves zoom/pan via uirevision)
    fig, is_intraday = _build_quick_candlestick(
        detail.get("history") or [],
        cur_range,
        cur_theme,
        ticker=code,
        intraday_bars=intraday_bars,
        ref_price=s_row.get("ref_price"),
    )

    # Sub-tab content
    if detail_tab == "ml":
        try:
            metrics = service.get_metrics(ticker=code)
            sel_name = metrics.get("selected_model_name", "—")
            sel_row = next((m for m in (metrics.get("models") or []) if m.get("model") == sel_name), {})
            rf_row = next((m for m in (metrics.get("models") or []) if m.get("model") == "Random Forest"), {})
            tab_content = html.Div(
                className="dnse-ov-ml-panel",
                children=[
                    html.Div(
                        className="dnse-ov-ml-grid",
                        children=[
                            html.Div([html.Span("Mô hình chọn (Val)"), html.Strong(sel_name)], className="dnse-ov-kv"),
                            html.Div([html.Span("Accuracy (100% phiên)"), html.Strong(format_ratio_vi(sel_row.get("accuracy"), 3))], className="dnse-ov-kv"),
                            html.Div([html.Span("Balanced Acc"), html.Strong(format_ratio_vi(sel_row.get("balanced_accuracy"), 3))], className="dnse-ov-kv"),
                            html.Div([html.Span("Acc lọc (tin cậy cao)"), html.Strong(format_ratio_vi(sel_row.get("selective_accuracy"), 3), className="is-up")], className="dnse-ov-kv"),
                            html.Div([html.Span("Độ phủ (Coverage)"), html.Strong(format_ratio_vi(sel_row.get("selective_coverage"), 3))], className="dnse-ov-kv"),
                            html.Div([html.Span("RF Acc lọc (toàn bộ)"), html.Strong(f"{format_ratio_vi(rf_row.get('selective_accuracy'), 3)} ({format_ratio_vi(rf_row.get('selective_coverage'), 2)})")], className="dnse-ov-kv"),
                        ],
                    ),
                    html.Div(
                        className="dnse-ov-ml-actions",
                        children=[
                            html.Span(f"Baseline đa số (Train): {format_ratio_vi(metrics.get('majority_baseline_accuracy'), 3)} · Readiness: {metrics.get('data_readiness_status', 'NOT_READY')}", className="dnse-ov-footnote"),
                            html.Button(f"Chạy dự báo ML cho {code} →", id={"type": "dnse-ov-nav", "tab": "tab-ml"}, n_clicks=0, type="button", className="dnse-ov-cta-btn"),
                        ],
                    ),
                ],
            )
        except ServiceError:
            tab_content = html.P("Chưa có dữ liệu mô hình ML cho mã này.", className="dnse-ov-empty")
    elif detail_tab == "info":
        tab_content = html.Div(
            className="dnse-ov-ml-grid",
            children=[
                html.Div([html.Span("Doanh nghiệp"), html.Strong(s_row.get("name", code))], className="dnse-ov-kv"),
                html.Div([html.Span("Nhóm ngành"), html.Strong(s_row.get("sector", "—"))], className="dnse-ov-kv"),
                html.Div([html.Span("Phiên gần nhất"), html.Strong(format_date_vi(s_row.get("trading_date")))], className="dnse-ov-kv"),
                html.Div([html.Span("Nguồn dữ liệu"), html.Strong("DNSE Real-time & Daily SQLite")], className="dnse-ov-kv"),
            ],
        )
    else:
        bid_p, bid_v = s_row.get("bid_price"), s_row.get("bid_volume")
        ask_p, ask_v = s_row.get("ask_price"), s_row.get("ask_volume")
        tot_depth = (bid_v or 0) + (ask_v or 0)
        bid_w = f"{(bid_v / tot_depth * 100):.1f}%" if tot_depth > 0 and bid_v else "0%"
        ask_w = f"{(ask_v / tot_depth * 100):.1f}%" if tot_depth > 0 and ask_v else "0%"
        tab_content = html.Div(
            className="dnse-ov-orderbook",
            children=[
                html.Div(
                    className="dnse-ov-ob-head",
                    children=[html.Span("KL"), html.Span("Mua", className="is-up"), html.Span("Bán", className="is-down"), html.Span("KL", className="text-end")],
                ),
                html.Div(
                    className="dnse-ov-ob-row",
                    children=[
                        html.Div(
                            className="dnse-ov-ob-side is-bid",
                            children=[
                                html.Div(className="dnse-ov-ob-bar is-bid", style={"width": bid_w}),
                                html.Span(_fmt_vol_int(bid_v), className="dnse-ov-ob-vol"),
                                html.Strong(_fmt_price_k(bid_p), className="is-up"),
                            ],
                        ),
                        html.Div(
                            className="dnse-ov-ob-side is-ask",
                            children=[
                                html.Div(className="dnse-ov-ob-bar is-ask", style={"width": ask_w}),
                                html.Strong(_fmt_price_k(ask_p), className="is-down"),
                                html.Span(_fmt_vol_int(ask_v), className="dnse-ov-ob-vol text-end"),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    className="dnse-ov-ohlc-strip",
                    children=[
                        html.Div([html.Span("Trần"), html.Strong(_fmt_price_k(s_row.get("ceiling")), className="is-ceil")], className="dnse-ov-kv-sm"),
                        html.Div([html.Span("Tham chiếu"), html.Strong(_fmt_price_k(s_row.get("ref_price")), className="is-ref")], className="dnse-ov-kv-sm"),
                        html.Div([html.Span("Sàn"), html.Strong(_fmt_price_k(s_row.get("floor")), className="is-floor")], className="dnse-ov-kv-sm"),
                        html.Div([html.Span("Mở cửa"), html.Strong(_fmt_price_k(s_row.get("open")))], className="dnse-ov-kv-sm"),
                        html.Div([html.Span("Cao nhất"), html.Strong(_fmt_price_k(s_row.get("high")), className="is-up")], className="dnse-ov-kv-sm"),
                        html.Div([html.Span("Thấp nhất"), html.Strong(_fmt_price_k(s_row.get("low")), className="is-down")], className="dnse-ov-kv-sm"),
                    ],
                ),
            ],
        )

    head_block = html.Div(
        className="dnse-ov-detail-head",
        children=[
            html.Div(
                className="dnse-ov-detail-ident",
                children=[
                    html.Strong(code, className="dnse-ov-detail-code"),
                    html.Span(s_row.get("name", ""), className="dnse-ov-detail-name"),
                ],
            ),
            html.Div(
                className="dnse-ov-detail-pricebox",
                children=[
                    html.Strong(_fmt_price_k(s_row.get("match_price")), className=f"dnse-ov-detail-px {cls}"),
                    html.Span(f"{arrow} {sign}{chg:.2f} ({sign}{chg_pct:.2f}%)", className=f"dnse-ov-detail-chg {cls}"),
                    html.Small(_fmt_vol_m(s_row.get("total_volume")), className="dnse-ov-detail-vol"),
                ],
            ),
            html.Button("Phân tích sâu →", id={"type": "dnse-ov-nav", "tab": "tab-overview"}, n_clicks=0, type="button", className="dnse-ov-open-btn"),
        ],
    )
    bottom_block = html.Div(
        children=[
            html.Div(
                className="dnse-ov-range-bar",
                children=[
                    html.Div(
                        className="dnse-ov-range-group",
                        children=[
                            html.Button(
                                lbl,
                                id={"type": "dnse-ov-rng", "val": val},
                                n_clicks=0,
                                type="button",
                                className=f"dnse-ov-rng-btn {'is-active' if cur_range == val else ''}",
                            )
                            for lbl, val in [("1d Live", "1D"), ("1m", "1M"), ("3m", "3M"), ("6m", "6M"), ("1y", "1Y"), ("Tất cả", "ALL")]
                        ],
                    ),
                    html.Span(
                        f"Nến 1p Real-time ({len(intraday_bars or [])} nến) · {format_date_vi(s_row.get('trading_date'))}"
                        if is_intraday
                        else f"Phiên {format_date_vi(s_row.get('trading_date'))} · (UTC+7)",
                        className="dnse-ov-footnote",
                    ),
                ],
            ),
            html.Div(
                className="dnse-ov-subtabs",
                children=[
                    html.Button(
                        lbl,
                        id={"type": "dnse-ov-dtab", "val": val},
                        n_clicks=0,
                        type="button",
                        className=f"dnse-ov-subtab {'is-active' if (detail_tab or 'orderbook') == val else ''}",
                    )
                    for lbl, val in [("Bước giá & Phiên", "orderbook"), ("Tín hiệu ML v4.3.0", "ml"), ("Thông tin", "info")]
                ],
            ),
            tab_content,
        ],
    )
    return head_block, fig, bottom_block, detail_sig


@callback(
    Output("dnse-ov-active-ticker", "data"),
    Input({"type": "dnse-ov-pick", "ticker": ALL}, "n_clicks"),
    Input({"type": "dnse-ov-side-pick", "ticker": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _select_active_ticker(list_clicks, side_clicks):
    trigger = dash.ctx.triggered_id
    if not isinstance(trigger, dict):
        return dash.no_update
    clicks = list_clicks if trigger.get("type") == "dnse-ov-pick" else side_clicks
    if not any(clicks or []):
        return dash.no_update
    code = str(trigger.get("ticker") or "").upper()
    return code if code in _CODES else dash.no_update


@callback(
    Output("dnse-ov-sector-tab", "data"),
    Output("dnse-ov-sector-buttons", "children"),
    Input({"type": "dnse-ov-sector", "val": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _switch_sector_tab(clicks):
    if not any(clicks or []):
        return dash.no_update, dash.no_update
    trigger = dash.ctx.triggered_id
    val = trigger.get("val", "all") if isinstance(trigger, dict) else "all"
    tabs = [("Tất cả (10)", "all"), ("Ngân hàng", "Ngân hàng"), ("Bất động sản", "Bất động sản"), ("Thép & Năng lượng", "other")]
    btns = [
        html.Button(lbl, id={"type": "dnse-ov-sector", "val": v}, n_clicks=0, className=f"dnse-ov-cat-btn {'is-active' if v == val else ''}")
        for lbl, v in tabs
    ]
    return val, btns


@callback(
    Output("dnse-ov-range", "data"),
    Input({"type": "dnse-ov-rng", "val": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _switch_range(clicks):
    if not any(clicks or []):
        return dash.no_update
    trigger = dash.ctx.triggered_id
    return trigger.get("val", "3M") if isinstance(trigger, dict) else dash.no_update


@callback(
    Output("dnse-ov-detail-tab", "data"),
    Input({"type": "dnse-ov-dtab", "val": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _switch_detail_tab(clicks):
    if not any(clicks or []):
        return dash.no_update
    trigger = dash.ctx.triggered_id
    return trigger.get("val", "orderbook") if isinstance(trigger, dict) else dash.no_update


@callback(
    Output("dnse-ov-side-tab", "data"),
    Output("dnse-ov-side-tabs-wrap", "children"),
    Input({"type": "dnse-ov-sidetab", "val": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _switch_side_tab(clicks):
    if not any(clicks or []):
        return dash.no_update, dash.no_update
    trigger = dash.ctx.triggered_id
    val = trigger.get("val", "market") if isinstance(trigger, dict) else "market"
    btns = [
        html.Button("Thị trường", id={"type": "dnse-ov-sidetab", "val": "market"}, n_clicks=0, className=f"dnse-ov-side-tab {'is-active' if val == 'market' else ''}"),
        html.Button("Theo dõi", id={"type": "dnse-ov-sidetab", "val": "watchlist"}, n_clicks=0, className=f"dnse-ov-side-tab {'is-active' if val == 'watchlist' else ''}"),
    ]
    return val, btns


@callback(
    Output("selected-ticker-store", "data", allow_duplicate=True),
    Output("analysis-tab-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input({"type": "dnse-ov-nav", "tab": ALL}, "n_clicks"),
    State("dnse-ov-active-ticker", "data"),
    prevent_initial_call=True,
)
def _jump_to_analysis(nav_clicks, active_code):
    if not any(nav_clicks or []):
        return dash.no_update, dash.no_update, dash.no_update
    trigger = dash.ctx.triggered_id
    tab = trigger.get("tab", "tab-overview") if isinstance(trigger, dict) else "tab-overview"
    return (active_code or "HPG"), tab, "/phan-tich"
