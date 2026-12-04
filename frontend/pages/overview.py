"""Daily market workspace: project-universe breadth, numeric grid and watchlist."""

from __future__ import annotations

from collections import Counter

import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, callback, dcc, html

from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.base import TARGET_TICKERS, ServiceError
from frontend.utils.formatters import (
    ag_grid_options, ag_grid_theme_class, format_change, format_date_vi,
    format_index, format_vnd, grid_value_formatter,
)

dash.register_page(__name__, path="/thi-truong", name="Thị trường")

_CODES = frozenset(item["ticker"] for item in TARGET_TICKERS)
_INDEX_LABELS = {
    "VNINDEX": "VN-Index", "VN30": "VN30", "VN100": "VN100",
    "HNXINDEX": "HNX-Index", "HNX30": "HNX30", "HNXUPCOMINDEX": "UPCoM",
}
_NUMERIC_TREND = {
    "styleConditions": [
        {"condition": "params.data.change > 0", "style": {"color": "var(--asm-up)", "fontWeight": "600"}},
        {"condition": "params.data.change < 0", "style": {"color": "var(--asm-down)", "fontWeight": "600"}},
    ],
    "defaultStyle": {"color": "var(--asm-muted)"},
}


def layout() -> html.Div:
    return html.Div(className="asm-market-page", children=[
        html.Div(className="v2-page-heading", children=[
            html.Div([
                html.H1("Toàn cảnh thị trường", className="asm-page-title"),
                html.P("Nhìn thị trường rộng hơn. Theo dõi cổ phiếu sát hơn.", className="asm-page-description"),
            ]),
            html.Div(id="mkt-session-badge", className="asm-session-stamp"),
        ]),
        dcc.Loading(html.Div(id="mkt-index-cards"), color="#1677ff", type="circle"),
        html.Div(className="asm-market-toolbar", children=[
            html.Div([
                html.H2("Danh mục nghiên cứu", className="asm-section-title"),
                html.Span("10 cổ phiếu · Dữ liệu theo phiên", className="asm-toolbar-note"),
            ], className="asm-market-toolbar-title"),
            html.Div([
                html.Label("Tìm trong danh mục cổ phiếu", htmlFor="mkt-search", className="visually-hidden"),
                dbc.Input(id="mkt-search", placeholder="Tìm mã, doanh nghiệp hoặc ngành…", type="search", debounce=True,
                          className="asm-market-search", name="market-search"),
                dbc.RadioItems(id="mkt-direction-filter", value="all", className="asm-filter-segmented btn-group",
                    inputClassName="btn-check", labelClassName="btn btn-outline-secondary btn-sm", labelCheckedClassName="active",
                    options=[{"label": "Tất cả", "value": "all"}, {"label": "Tăng", "value": "up"},
                             {"label": "Giảm", "value": "down"}, {"label": "Đứng giá", "value": "flat"}]),
            ], className="asm-market-toolbar-controls"),
        ]),
        dcc.Loading(html.Div(id="mkt-body"), color="#1677ff", type="circle"),
    ])


@callback(
    Output("mkt-index-cards", "children"), Input("url", "pathname"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
)
def _render_indices(pathname, _retry):
    if pathname != "/thi-truong":
        return dash.no_update
    service, config = get_market_service()
    try:
        market = service.get_market_latest()
    except ServiceError as exc:
        return api_error_box(str(exc), "market_indices")
    items = market.get("items") or []
    if not items:
        return html.Div("Chưa có dữ liệu chỉ số cho phiên đang xem.", className="asm-panel asm-inline-note")
    cards = []
    for item in items:
        change = item.get("change")
        trend = "is-up" if (change or 0) > 0 else "is-down" if (change or 0) < 0 else "is-flat"
        icon = "↗" if (change or 0) > 0 else "↘" if (change or 0) < 0 else "—"
        cards.append(html.Article([
            html.Div([
                html.Span(_INDEX_LABELS.get(item.get("index_code"), item.get("index_code", "—"))),
                html.Span(icon, className=f"v2-index-icon {trend}", **{"aria-hidden": "true"}),
            ], className="v2-index-top"),
            html.Div([html.Strong(format_index(item.get("close"))), html.Span("điểm")], className="v2-index-value"),
            html.Div(format_change(change, item.get("change_pct"), is_index=True), className=f"v2-index-change {trend}"),
        ], className="v2-index-card"))
    return html.Div([
        html.Div(cards, className="v2-index-grid"),
        html.Div("Chỉ số thị trường minh họa" if config.use_mock else "Chỉ số theo phiên gần nhất", className="v2-index-caption"),
    ], className="v2-market-indices")


def _watchlist_panel(items: list[dict], watchlist: list[str]) -> html.Div:
    stock_map = {item["ticker"]: item for item in items}
    rows = []
    for code in watchlist:
        stock = stock_map.get(code)
        if not stock:
            continue
        change = float(stock.get("change_pct", 0))
        css = "is-up" if change > 0 else "is-down" if change < 0 else "is-flat"
        rows.append(html.Button(id={"type": "mkt-watch-stock", "ticker": code}, n_clicks=0, className="asm-watchlist-row", children=[
            html.Div([
                html.Span(code, className="v2-watch-ticker-mark", **{"aria-hidden": "true"}),
                html.Div([html.Strong(code), html.Small(stock.get("name", code))], className="asm-watchlist-identity"),
            ], className="v2-watch-identity-row"),
            html.Div([html.Strong(format_vnd(stock.get("close"))),
                      html.Small(f"{change:+.2f}%".replace(".", ","), className=css)], className="asm-watchlist-price"),
        ]))
    return html.Div(className="asm-panel asm-market-watchlist", children=[
        html.Div([html.H3("Danh sách theo dõi", className="asm-section-title"), html.Span("Của bạn", className="v2-subtle-badge")], className="asm-panel-head"),
        html.Div(rows or html.P("Thêm mã từ trang phân tích để bắt đầu theo dõi.", className="asm-meta-label")),
        dcc.Link(["Quản lý danh sách", html.Span("→")], href="/", className="asm-panel-footer-link"),
    ])


def _sector_panel(items: list[dict]) -> html.Div:
    sectors = Counter(item.get("sector") or "Chưa phân loại" for item in items)
    total = len(items) or 1
    rows = [html.Div([
        html.Div([html.Span(name), html.Span(f"{count} mã", className="asm-meta-label")], className="asm-sector-label"),
        html.Div(html.Div(style={"width": f"{count / total * 100:.2f}%"}), className="asm-sector-track"),
    ], className="asm-sector-row") for name, count in sectors.most_common()]
    return html.Div([
        html.Div([html.H3("Phân bổ theo ngành", className="asm-section-title"), html.P("Tỷ trọng theo số cổ phiếu", className="asm-meta-label mb-0 mt-1")], className="asm-panel-heading"),
        html.Div(rows),
        html.P("Theo số mã trong danh mục nghiên cứu; không đại diện toàn thị trường.", className="asm-panel-footnote"),
    ], className="asm-panel asm-sector-panel")


@callback(
    Output("mkt-session-badge", "children"), Output("mkt-body", "children"),
    Input("url", "pathname"), Input("theme-store", "data"), Input("watchlist-store", "data"),
    Input("mkt-search", "value"), Input("mkt-direction-filter", "value"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
)
def _render_market(pathname, theme, watchlist, search, direction, _retry):
    if pathname != "/thi-truong":
        return dash.no_update, dash.no_update
    service, config = get_market_service()
    try:
        stocks = service.get_stocks()
    except ServiceError as exc:
        return "Chưa tải được phiên", api_error_box(str(exc), "market")

    items = stocks.get("items", [])
    total = len(items)
    up = sum(1 for item in items if item.get("change", 0) > 0)
    down = sum(1 for item in items if item.get("change", 0) < 0)
    flat = total - up - down
    breadth = html.Div([
        html.Div([
            html.H3("Độ rộng danh mục", className="asm-section-title"),
            html.P(f"Diễn biến {total} cổ phiếu trong phiên gần nhất", className="asm-meta-label mb-0 mt-1"),
        ], className="asm-breadth-heading"),
        html.Div([
            html.Div([
                html.Div([html.Strong(str(up), className="is-up"), html.Span("mã tăng", className="v2-breadth-label")]),
                html.Div([html.Strong(str(flat), className="is-flat"), html.Span("đứng giá", className="v2-breadth-label")]),
                html.Div([html.Strong(str(down), className="is-down"), html.Span("mã giảm", className="v2-breadth-label")]),
            ], className="asm-breadth-counts"),
            html.Div([
                html.Span(className="breadth-up", style={"width": f"{up / (total or 1) * 100}%"}),
                html.Span(className="breadth-flat", style={"width": f"{flat / (total or 1) * 100}%"}),
                html.Span(className="breadth-down", style={"width": f"{down / (total or 1) * 100}%"}),
            ], className="asm-breadth-track", role="img", **{"aria-label": f"{up} mã tăng, {flat} mã đứng giá, {down} mã giảm"}),
        ], className="asm-breadth-distribution"),
    ], className="asm-panel asm-market-breadth v2-market-breadth")

    query = (search or "").strip().casefold()
    filtered = [item for item in items if not query or any(query in str(item.get(key, "")).casefold() for key in ("ticker", "name", "sector"))]
    if direction == "up":
        filtered = [item for item in filtered if item.get("change", 0) > 0]
    elif direction == "down":
        filtered = [item for item in filtered if item.get("change", 0) < 0]
    elif direction == "flat":
        filtered = [item for item in filtered if item.get("change", 0) == 0]
    rows = [dict(item, status="Tăng" if item.get("change", 0) > 0 else "Giảm" if item.get("change", 0) < 0 else "Đứng giá") for item in filtered]
    grid = dag.AgGrid(
        id="mkt-stocks-grid", rowData=rows, getRowId="params.data.ticker",
        columnDefs=[
            {"field": "ticker", "colId": "ticker", "headerName": "Mã CK", "pinned": "left", "width": 90, "cellClass": "asm-grid-ticker"},
            {"field": "name", "headerName": "Doanh nghiệp", "minWidth": 155, "flex": 1},
            {"field": "close", "headerName": "Giá đóng cửa", "type": "rightAligned", "width": 140,
             "filter": "agNumberColumnFilter", "valueFormatter": grid_value_formatter("vnd")},
            {"field": "change", "headerName": "Thay đổi", "type": "rightAligned", "width": 165,
             "filter": "agNumberColumnFilter", "valueFormatter": grid_value_formatter("change"), "cellStyle": _NUMERIC_TREND},
            {"field": "status", "headerName": "Xu hướng", "width": 115, "cellStyle": _NUMERIC_TREND},
            {"field": "volume", "headerName": "Khối lượng", "type": "rightAligned", "width": 130,
             "filter": "agNumberColumnFilter", "valueFormatter": grid_value_formatter("volume")},
        ],
        defaultColDef={"sortable": True, "filter": True, "resizable": True, "suppressHeaderMenuButton": True},
        dashGridOptions=ag_grid_options(pagination=False, auto_height=True),
        className=ag_grid_theme_class(theme), style={"width": "100%", "minWidth": "710px"},
    )
    table_panel = html.Div([
        html.Div([
            html.Div([html.H3("Bảng giá cổ phiếu", className="asm-section-title"), html.P("Giá đóng cửa và khối lượng theo phiên", className="asm-meta-label mb-0 mt-1")]),
            html.Span(f"{len(rows)} / {total} mã", className="asm-table-counter"),
        ], className="asm-panel-heading asm-panel-heading-inline"),
        html.Div(grid, className="asm-grid-wrap v3-desktop-market-grid"),
        html.Div([
            html.Div([html.Span("Cổ phiếu"), html.Span("Giá / Thay đổi")], className="v3-mobile-price-head"),
            *[html.Button([
                html.Div([html.Strong(item["ticker"]), html.Span(item.get("name", ""))], className="v3-mobile-stock-name"),
                html.Div([html.Strong(format_vnd(item.get("close"))), html.Span(format_change(item.get("change"), item.get("change_pct")),
                     className="is-up" if item.get("change", 0) > 0 else "is-down" if item.get("change", 0) < 0 else "is-flat")], className="v3-mobile-stock-price"),
            ], id={"type": "mkt-mobile-stock", "ticker": item["ticker"]}, n_clicks=0, type="button", className="v3-mobile-stock-row") for item in filtered],
            html.P("Không có cổ phiếu phù hợp.", className="asm-meta-label py-3") if not filtered else None,
        ], className="v3-mobile-prices"),
        html.Div([html.Span("Chọn một dòng để phân tích cổ phiếu."), html.Span("Dữ liệu minh họa" if config.use_mock else "Dữ liệu API")], className="asm-grid-caption"),
    ], className="asm-panel asm-market-table-panel")
    body = html.Div([
        breadth,
        html.Div([table_panel, html.Aside([_watchlist_panel(items, watchlist or []), _sector_panel(items)], className="asm-market-sidebar")], className="asm-market-layout"),
    ])
    return html.Div([html.Span("Phiên giao dịch"), html.Strong(format_date_vi(stocks.get("session_date")))]), body


@callback(
    Output("selected-ticker-store", "data", allow_duplicate=True),
    Output("analysis-tab-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input({"type": "mkt-watch-stock", "ticker": ALL}, "n_clicks"),
    Input({"type": "mkt-mobile-stock", "ticker": ALL}, "n_clicks"),
    Input("mkt-stocks-grid", "cellClicked"), prevent_initial_call=True,
)
def _open_stock_analysis(clicks, mobile_clicks, cell):
    trigger = dash.ctx.triggered_id
    if isinstance(trigger, dict) and trigger.get("type") in {"mkt-watch-stock", "mkt-mobile-stock"}:
        if not any((mobile_clicks if trigger["type"] == "mkt-mobile-stock" else clicks) or []):
            return dash.no_update, dash.no_update, dash.no_update
        code = trigger.get("ticker")
    elif trigger == "mkt-stocks-grid" and cell:
        code = cell.get("rowId")
        if code not in _CODES and cell.get("colId") == "ticker":
            code = cell.get("value")
    else:
        code = None
    if code in _CODES:
        return code, "tab-overview", "/"
    return dash.no_update, dash.no_update, dash.no_update
