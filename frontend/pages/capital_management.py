"""Capital Management workspace integrated directly into StockInsight (/quan-ly-von)."""
from __future__ import annotations

import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, dcc, html

from frontend.services.base import TARGET_TICKERS
from frontend.services.capital_service import get_capital_service
from frontend.utils.formatters import ag_grid_options, ag_grid_theme_class, format_vnd

dash.register_page(__name__, path="/quan-ly-von", name="Quản lý vốn")

_CAP_TABS = [
    ("tab-cap-overview", "Tổng quan"),
    ("tab-cap-portfolio", "Danh mục"),
    ("tab-cap-trades", "Giao dịch"),
    ("tab-cap-allocation", "Phân bổ vốn"),
    ("tab-cap-risk", "Quản trị rủi ro"),
    ("tab-cap-dnse", "Kết nối DNSE"),
    ("tab-cap-sync", "Lịch sử đồng bộ"),
]
_TICKER_OPTIONS = [{"label": f"{m['ticker']} · {m['name']}", "value": m["ticker"]} for m in TARGET_TICKERS]
_GRAPH_CFG = {"displayModeBar": False, "responsive": True}


def _kpi_card(label: str, value: str, sub: str = "", cls: str = "") -> dbc.Col:
    return dbc.Col(
        html.Div([
            html.Div(label, className="asm-meta-label"),
            html.Div(value, className=f"asm-kpi-value {cls}".strip(), style={"fontSize": "1.35rem", "fontWeight": "700", "margin": "4px 0"}),
            html.Div(sub, className="asm-meta-label", style={"fontSize": "0.78rem"}) if sub else None,
        ], className="asm-panel h-100"),
        xs=12, md=6, lg=3, className="mb-3",
    )


def _render_overview(snap: dict, theme: str) -> html.Div:
    acc = snap["account"]
    pos = snap["positions"]
    pnl = acc["total_pnl"]
    pnl_cls = "text-success" if pnl >= 0 else "text-danger"
    pnl_sign = "+" if pnl > 0 else ""
    is_dark = theme == "dark"
    text_hex = "#e8edf3" if is_dark else "#202936"

    labels = ["Tiền mặt"] + [p["ticker"] for p in pos]
    values = [max(0.0, acc["cash_balance"])] + [max(0.0, p["market_value"]) for p in pos]
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.55, textinfo="label+percent")])
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 12, "r": 12, "t": 16, "b": 16},
        height=270,
        font={"color": text_hex, "size": 12},
        legend={"font": {"color": text_hex}},
    )

    return html.Div([
        dbc.Row([
            _kpi_card("Tổng tài sản (NAV)", format_vnd(acc["nav"]), f"Vốn gốc: {format_vnd(acc['initial_capital'])}"),
            _kpi_card("Tiền mặt khả dụng", format_vnd(acc["cash_balance"]), f"Tỷ trọng tiền: {acc['cash_ratio_pct']:.1f}%".replace(".", ",")),
            _kpi_card("Giá trị cổ phiếu", format_vnd(acc["market_value"]), f"{len(pos)} mã đang nắm giữ"),
            _kpi_card("Lãi / Lỗ tạm tính", f"{pnl_sign}{format_vnd(pnl)}", f"{pnl_sign}{acc['total_pnl_pct']:.2f}%".replace(".", ","), pnl_cls),
        ]),
        dbc.Row([
            dbc.Col(html.Div([
                html.H3("Cơ cấu phân bổ tài sản", className="asm-section-title mb-2"),
                dcc.Graph(figure=fig, config=_GRAPH_CFG, responsive=True),
            ], className="asm-panel h-100"), xs=12, lg=6, className="mb-3"),
            dbc.Col(html.Div([
                html.H3("Tóm tắt trạng thái tài khoản", className="asm-section-title mb-2"),
                html.Div([html.Span("Nguồn giá tham chiếu", className="asm-meta-label"), html.Strong(str(snap["dnse_meta"]["data_source"]).upper())], className="asm-kv-row"),
                html.Div([html.Span("Trạng thái thị trường", className="asm-meta-label"), html.Strong(snap["dnse_meta"]["market_status"])], className="asm-kv-row"),
                html.Div([html.Span("Tỷ trọng cổ phiếu / NAV", className="asm-meta-label"), html.Strong(f"{acc['equity_ratio_pct']:.1f}%".replace(".", ","))], className="asm-kv-row"),
                html.Div([html.Span("% Cổ tức danh mục (ước tính/năm)", className="asm-meta-label"), html.Strong(f"{acc.get('portfolio_dividend_yield_pct', 0.0):.2f}% ({format_vnd(acc.get('est_annual_dividend', 0.0))})".replace(".", ","))], className="asm-kv-row"),
                html.Div([html.Span("Cổ tức tiền mặt đã nhận", className="asm-meta-label"), html.Strong(f"{acc.get('dividends_received_pct', 0.0):.2f}% vốn ({format_vnd(acc.get('dividends_received', 0.0))})".replace(".", ","))], className="asm-kv-row"),
                html.Div([html.Span("Số lệnh đã ghi nhận", className="asm-meta-label"), html.Strong(f"{len(snap['transactions'])}")], className="asm-kv-row"),
                html.Div([html.Span("Giới hạn rủi ro / lệnh", className="asm-meta-label"), html.Strong(f"{snap['risk_rules']['max_risk_per_trade_pct']:.1f}%".replace(".", ","))], className="asm-kv-row"),
            ], className="asm-panel h-100"), xs=12, lg=6, className="mb-3"),
        ]),
    ])


def _render_portfolio(snap: dict, theme: str) -> html.Div:
    pos = snap["positions"]
    if not pos:
        return html.Div([
            html.H3("Danh mục vị thế hiện tại", className="asm-section-title mb-2"),
            html.P("Chưa có vị thế cổ phiếu nào. Bạn có thể ghi nhận lệnh Mua tại tab Giao dịch.", className="asm-meta-label mb-0"),
        ], className="asm-panel")

    rows = [{
        "ticker": p["ticker"],
        "quantity": f"{p['quantity']:,}",
        "avg_cost": format_vnd(p["avg_cost"]),
        "current_price": format_vnd(p["current_price"]),
        "market_value": format_vnd(p["market_value"]),
        "pnl": f"{'+' if p['unrealized_pnl'] > 0 else ''}{format_vnd(p['unrealized_pnl'])}",
        "pnl_pct": f"{p['unrealized_pnl_pct']:+.2f}%".replace(".", ","),
        "div_yield": f"{p['dividend_yield_pct']:.2f}%".replace(".", ",") if p.get("dividend_yield_pct") is not None else "—",
        "est_div": format_vnd(p.get("est_annual_dividend", 0.0)),
        "weight": f"{p['actual_weight_pct']:.1f}%".replace(".", ","),
        "stop_price": format_vnd(p["stop_price"]),
    } for p in pos]
    cols = [
        {"field": "ticker", "headerName": "Mã", "width": 85},
        {"field": "quantity", "headerName": "Khối lượng", "width": 115},
        {"field": "avg_cost", "headerName": "Giá vốn TB", "width": 125},
        {"field": "current_price", "headerName": "Giá DNSE", "width": 125},
        {"field": "market_value", "headerName": "Giá trị TT", "width": 145},
        {"field": "pnl", "headerName": "Lãi/Lỗ", "width": 135},
        {"field": "pnl_pct", "headerName": "% Lãi/Lỗ", "width": 110},
        {"field": "div_yield", "headerName": "% Cổ tức", "width": 105},
        {"field": "est_div", "headerName": "Cổ tức/năm", "width": 130},
        {"field": "weight", "headerName": "Tỷ trọng", "width": 100},
        {"field": "stop_price", "headerName": "Ngưỡng cắt lỗ", "width": 130},
    ]
    return html.Div([
        html.H3("Danh mục cổ phiếu đang nắm giữ", className="asm-section-title mb-2"),
        dag.AgGrid(
            rowData=rows,
            columnDefs=cols,
            className=ag_grid_theme_class(theme),
            dashGridOptions={**ag_grid_options(pagination=False), "domLayout": "autoHeight"},
            style={"width": "100%"},
        ),
    ], className="asm-panel")


def _render_trades(snap: dict, theme: str) -> html.Div:
    txs = snap["transactions"]
    rows = [{
        "created_at": str(t["created_at"])[:19].replace("T", " "),
        "tx_type": t["tx_type"],
        "ticker": t["ticker"] or "TIỀN MẶT",
        "quantity": f"{t['quantity']:,}" if t["quantity"] else "—",
        "price": format_vnd(t["price"]),
        "net_amount": f"{'+' if t['net_amount'] > 0 else ''}{format_vnd(t['net_amount'])}",
        "note": t["note"] or "—",
    } for t in txs]
    cols = [
        {"field": "created_at", "headerName": "Thời gian", "width": 170},
        {"field": "tx_type", "headerName": "Loại", "width": 100},
        {"field": "ticker", "headerName": "Mã", "width": 105},
        {"field": "quantity", "headerName": "KL", "width": 100},
        {"field": "price", "headerName": "Đơn giá / Số tiền", "width": 150},
        {"field": "net_amount", "headerName": "Dòng tiền ròng", "width": 155},
        {"field": "note", "headerName": "Ghi chú", "flex": 1, "minWidth": 150},
    ]
    return html.Div([
        dbc.Row([
            dbc.Col(html.Div([
                html.H3("Ghi nhận giao dịch mới", className="asm-section-title mb-3"),
                dbc.Row([
                    dbc.Col([html.Label("Loại lệnh", className="asm-meta-label"), dcc.Dropdown(id="cap-tx-type", options=[
                        {"label": "Mua cổ phiếu (BUY)", "value": "BUY"},
                        {"label": "Bán cổ phiếu (SELL)", "value": "SELL"},
                        {"label": "Nhận cổ tức (DIVIDEND)", "value": "DIVIDEND"},
                        {"label": "Nạp tiền (DEPOSIT)", "value": "DEPOSIT"},
                        {"label": "Rút tiền (WITHDRAW)", "value": "WITHDRAW"},
                    ], value="BUY", clearable=False)], xs=12, md=3, className="mb-2"),
                    dbc.Col([html.Label("Mã cổ phiếu", className="asm-meta-label"), dcc.Dropdown(id="cap-tx-ticker", options=_TICKER_OPTIONS, value="HPG", clearable=False)], xs=12, md=3, className="mb-2"),
                    dbc.Col([html.Label("Khối lượng (CP)", className="asm-meta-label"), dbc.Input(id="cap-tx-qty", type="number", min=0, step=100, value=1000)], xs=6, md=3, className="mb-2"),
                    dbc.Col([html.Label("Giá (VNĐ) / Số tiền", className="asm-meta-label"), dbc.Input(id="cap-tx-price", type="number", min=0, step=100, value=20000)], xs=6, md=3, className="mb-2"),
                ]),
                dbc.Row([
                    dbc.Col([dbc.Input(id="cap-tx-note", placeholder="Ghi chú giao dịch (tùy chọn)...")], xs=12, md=9, className="mb-2"),
                    dbc.Col([html.Button("Thực hiện giao dịch", id="cap-tx-submit", n_clicks=0, className="btn btn-success w-100")], xs=12, md=3, className="mb-2"),
                ]),
                html.Div(id="cap-tx-feedback"),
            ], className="asm-panel mb-3"), xs=12),
        ]),
        html.Div([
            html.H3("Sổ lệnh & lịch sử giao dịch", className="asm-section-title mb-2"),
            dag.AgGrid(
                rowData=rows,
                columnDefs=cols,
                className=ag_grid_theme_class(theme),
                dashGridOptions={**ag_grid_options(pagination=True, page_size=10), "domLayout": "autoHeight"},
                style={"width": "100%"},
            ) if rows else html.P("Chưa có giao dịch nào được ghi nhận.", className="asm-meta-label mb-0"),
        ], className="asm-panel"),
    ])


def _render_allocation(snap: dict, theme: str) -> html.Div:
    nav = snap["account"]["nav"]
    pos_map = {p["ticker"]: p for p in snap["positions"]}
    prices = snap["live_prices"]
    rows = []
    for m in TARGET_TICKERS:
        tk = m["ticker"]
        p = pos_map.get(tk) or {}
        cur_p = float((prices.get(tk) or {}).get("price_vnd") or p.get("current_price") or 0.0)
        actual_w = float(p.get("actual_weight_pct") or 0.0)
        target_w = float(p.get("target_weight_pct") or 10.0)
        diff_vnd = (target_w - actual_w) / 100.0 * nav
        sug_shares = int(diff_vnd / cur_p) if cur_p > 0 else 0
        rows.append({
            "ticker": tk,
            "sector": m.get("sector", "—"),
            "actual_w": f"{actual_w:.1f}%".replace(".", ","),
            "target_w": f"{target_w:.1f}%".replace(".", ","),
            "diff_vnd": f"{'+' if diff_vnd > 0 else ''}{format_vnd(diff_vnd)}",
            "sug_shares": f"{sug_shares:+,} CP",
        })
    cols = [
        {"field": "ticker", "headerName": "Mã", "width": 90},
        {"field": "sector", "headerName": "Nhóm ngành", "width": 160},
        {"field": "actual_w", "headerName": "Tỷ trọng thực tế", "width": 140},
        {"field": "target_w", "headerName": "Mục tiêu (%)", "width": 130},
        {"field": "diff_vnd", "headerName": "Chênh lệch giá trị", "width": 165},
        {"field": "sug_shares", "headerName": "Gợi ý cân bằng", "width": 150},
    ]
    return html.Div([
        html.Div([
            html.H3("Điều chỉnh tỷ trọng mục tiêu", className="asm-section-title mb-3"),
            dbc.Row([
                dbc.Col([dcc.Dropdown(id="cap-alloc-ticker", options=_TICKER_OPTIONS, value="HPG", clearable=False)], xs=12, md=5, className="mb-2"),
                dbc.Col([dbc.Input(id="cap-alloc-pct", type="number", min=0, max=100, step=1, value=15, placeholder="Tỷ trọng %")], xs=8, md=4, className="mb-2"),
                dbc.Col([html.Button("Lưu mục tiêu", id="cap-alloc-submit", n_clicks=0, className="btn btn-outline-info w-100")], xs=4, md=3, className="mb-2"),
            ]),
            html.Div(id="cap-alloc-feedback"),
        ], className="asm-panel mb-3"),
        html.Div([
            html.H3("Bảng phân bổ vốn theo mục tiêu", className="asm-section-title mb-2"),
            dag.AgGrid(
                rowData=rows,
                columnDefs=cols,
                className=ag_grid_theme_class(theme),
                dashGridOptions={**ag_grid_options(pagination=False), "domLayout": "autoHeight"},
                style={"width": "100%"},
            ),
        ], className="asm-panel"),
    ])


def _render_risk(snap: dict) -> html.Div:
    rules = snap["risk_rules"]
    pos = snap["positions"]
    alerts = []
    for p in pos:
        if p.get("stop_triggered"):
            alerts.append(f"⚠ {p['ticker']}: Giá hiện tại ({format_vnd(p['current_price'])}) đã chạm ngưỡng cắt lỗ ({format_vnd(p['stop_price'])}).")
        if p.get("over_limit"):
            alerts.append(f"⚠ {p['ticker']}: Tỷ trọng {p['actual_weight_pct']:.1f}% vượt giới hạn tối đa {rules['max_position_pct']:.1f}%.")

    return html.Div([
        dbc.Row([
            dbc.Col(html.Div([
                html.H3("Quy tắc quản trị rủi ro danh mục", className="asm-section-title mb-3"),
                dbc.Row([
                    dbc.Col([html.Label("Rủi ro tối đa / lệnh (%)", className="asm-meta-label"), dbc.Input(id="cap-risk-trade", type="number", min=0.1, max=10, step=0.5, value=rules["max_risk_per_trade_pct"])], xs=6, className="mb-2"),
                    dbc.Col([html.Label("Cắt lỗ mặc định (%)", className="asm-meta-label"), dbc.Input(id="cap-risk-sl", type="number", min=1, max=30, step=0.5, value=rules["default_stop_loss_pct"])], xs=6, className="mb-2"),
                    dbc.Col([html.Label("Max Drawdown (%)", className="asm-meta-label"), dbc.Input(id="cap-risk-dd", type="number", min=2, max=50, step=1, value=rules["max_drawdown_pct"])], xs=6, className="mb-3"),
                    dbc.Col([html.Label("Tỷ trọng tối đa / mã (%)", className="asm-meta-label"), dbc.Input(id="cap-risk-pos", type="number", min=5, max=100, step=1, value=rules["max_position_pct"])], xs=6, className="mb-3"),
                ]),
                html.Button("Lưu quy tắc rủi ro", id="cap-risk-save", n_clicks=0, className="btn btn-outline-info"),
                html.Div(id="cap-risk-feedback", className="mt-2"),
            ], className="asm-panel h-100"), xs=12, lg=6, className="mb-3"),
            dbc.Col(html.Div([
                html.H3("Tính khối lượng vị thế (Position Sizing)", className="asm-section-title mb-3"),
                dbc.Row([
                    dbc.Col([html.Label("Giá vào lệnh (VNĐ)", className="asm-meta-label"), dbc.Input(id="cap-ps-entry", type="number", min=100, step=100, value=20000)], xs=6, className="mb-2"),
                    dbc.Col([html.Label("Giá cắt lỗ (VNĐ)", className="asm-meta-label"), dbc.Input(id="cap-ps-stop", type="number", min=100, step=100, value=18600)], xs=6, className="mb-3"),
                ]),
                html.Div(id="cap-ps-output"),
                html.Hr(),
                html.H4("Cảnh báo rủi ro hiện tại", className="asm-section-title mb-2", style={"fontSize": "0.95rem"}),
                html.Ul([html.Li(a, className="text-warning") for a in alerts]) if alerts else html.P("Không có vị thế vi phạm ngưỡng cắt lỗ hoặc giới hạn tỷ trọng.", className="asm-meta-label mb-0"),
            ], className="asm-panel h-100"), xs=12, lg=6, className="mb-3"),
        ]),
    ])


def _render_dnse(snap: dict) -> html.Div:
    meta = snap["dnse_meta"]
    prices = snap["live_prices"]
    return html.Div([
        html.Div([
            html.Div([
                html.H3("Trạng thái kết nối DNSE OpenAPI", className="asm-section-title"),
                html.Span("Giá thị trường Live" if not meta["is_mock"] else "Dữ liệu Demo", className="asm-status-pill"),
            ], className="asm-panel-head mb-3"),
            html.Div([html.Span("Luồng giá cổ phiếu (Market Data)", className="asm-meta-label"), html.Strong(f"{meta['data_source'].upper()} · {len(prices)} mã ({meta['market_status']})")], className="asm-kv-row"),
            html.Div([html.Span("Cập nhật gần nhất", className="asm-meta-label"), html.Strong(str(meta["updated_at"]))], className="asm-kv-row"),
            html.Div([html.Span("API Giao dịch / Số dư tài khoản thật", className="asm-meta-label"), html.Strong("Chưa kết nối (chỉ đọc dữ liệu giá thị trường)")], className="asm-kv-row"),
            dbc.Alert(meta["trading_api_note"], color="info", className="mt-3 mb-3"),
            html.Button("Đồng bộ giá DNSE ngay", id="cap-dnse-sync-btn", n_clicks=0, className="btn btn-success"),
            html.Div(id="cap-dnse-sync-feedback", className="mt-2"),
        ], className="asm-panel"),
    ])


def _render_sync_logs(snap: dict, theme: str) -> html.Div:
    logs = snap["sync_logs"]
    rows = [{
        "synced_at": str(r["synced_at"])[:19].replace("T", " "),
        "source": r["source"],
        "tickers_synced": r["tickers_synced"],
        "status": r["status"],
        "detail": r["detail"],
    } for r in logs]
    cols = [
        {"field": "synced_at", "headerName": "Thời điểm đồng bộ", "width": 175},
        {"field": "source", "headerName": "Nguồn", "width": 110},
        {"field": "tickers_synced", "headerName": "Số mã", "width": 95},
        {"field": "status", "headerName": "Trạng thái", "width": 115},
        {"field": "detail", "headerName": "Chi tiết", "flex": 1, "minWidth": 200},
    ]
    return html.Div([
        html.H3("Lịch sử đồng bộ giá DNSE", className="asm-section-title mb-2"),
        dag.AgGrid(
            rowData=rows,
            columnDefs=cols,
            className=ag_grid_theme_class(theme),
            dashGridOptions={**ag_grid_options(pagination=True, page_size=12), "domLayout": "autoHeight"},
            style={"width": "100%"},
        ) if rows else html.P("Chưa có lượt đồng bộ thủ công nào. Bấm 'Đồng bộ giá DNSE ngay' ở tab Kết nối DNSE để ghi nhật ký.", className="asm-meta-label mb-0"),
    ], className="asm-panel")


layout = html.Div([
    dcc.Store(id="cap-active-tab", storage_type="session", data="tab-cap-overview"),
    dcc.Store(id="cap-refresh-store", storage_type="memory", data=0),
    html.Div([
        html.Div([
            html.H1("Quản lý vốn", className="asm-page-title"),
            html.P("Theo dõi NAV, danh mục, sổ lệnh, phân bổ tỷ trọng, quản trị rủi ro và đồng bộ giá DNSE.", className="asm-page-description"),
        ]),
        html.Span("Capital Management", className="v2-ml-badge"),
    ], className="asm-workspace-heading v6-analysis-heading"),
    html.Div(
        html.Div(
            id="cap-tabs",
            role="tablist",
            className="nav nav-tabs",
            **{"aria-label": "Menu quản lý vốn"},
            children=[
                html.Button(
                    label,
                    id={"type": "cap-tab-btn", "tab": tid},
                    n_clicks=0,
                    role="tab",
                    className="nav-link active" if tid == "tab-cap-overview" else "nav-link",
                )
                for tid, label in _CAP_TABS
            ],
        ),
        className="asm-sticky-tabs mb-3",
    ),
    html.Div(id="cap-tab-content"),
])


@callback(
    Output("cap-active-tab", "data"),
    Input({"type": "cap-tab-btn", "tab": ALL}, "n_clicks"),
    State("cap-active-tab", "data"),
    prevent_initial_call=True,
)
def _select_cap_tab(clicks, current):
    trig = dash.ctx.triggered_id
    if not isinstance(trig, dict) or not any(clicks or []):
        return dash.no_update
    return trig.get("tab") or current


@callback(
    Output({"type": "cap-tab-btn", "tab": ALL}, "className"),
    Input("cap-active-tab", "data"),
    Input({"type": "cap-tab-btn", "tab": ALL}, "id"),
)
def _highlight_cap_tabs(active_tab, ids):
    cur = active_tab or "tab-cap-overview"
    return ["nav-link active" if item["tab"] == cur else "nav-link" for item in ids]


@callback(
    Output("cap-tab-content", "children"),
    Input("cap-active-tab", "data"),
    Input("cap-refresh-store", "data"),
    Input("theme-store", "data"),
    Input("live-data-tick-store", "data"),
    Input("realtime-refresh-interval", "n_intervals"),
)
def _render_cap_tab(active_tab: str | None, _refresh: int, theme: str | None, _live_tick: int | None = None, _n_intervals: int | None = None):
    cur = active_tab or "tab-cap-overview"
    try:
        trig = dash.ctx.triggered_id
    except Exception:
        trig = None
    if trig in {"live-data-tick-store", "realtime-refresh-interval"} and cur in {"tab-cap-trades", "tab-cap-risk"}:
        return dash.no_update
    cur_theme = theme or "light"
    snap = get_capital_service().get_snapshot()
    if cur == "tab-cap-overview":
        return _render_overview(snap, cur_theme)
    if cur == "tab-cap-portfolio":
        return _render_portfolio(snap, cur_theme)
    if cur == "tab-cap-trades":
        return _render_trades(snap, cur_theme)
    if cur == "tab-cap-allocation":
        return _render_allocation(snap, cur_theme)
    if cur == "tab-cap-risk":
        return _render_risk(snap)
    if cur == "tab-cap-dnse":
        return _render_dnse(snap)
    return _render_sync_logs(snap, cur_theme)


@callback(
    Output("cap-tx-feedback", "children"),
    Output("cap-refresh-store", "data", allow_duplicate=True),
    Input("cap-tx-submit", "n_clicks"),
    State("cap-tx-type", "value"),
    State("cap-tx-ticker", "value"),
    State("cap-tx-qty", "value"),
    State("cap-tx-price", "value"),
    State("cap-tx-note", "value"),
    State("cap-refresh-store", "data"),
    prevent_initial_call=True,
)
def _submit_tx(n_clicks, tx_type, ticker, qty, price, note, rev):
    if not n_clicks:
        return dash.no_update, dash.no_update
    try:
        get_capital_service().record_transaction(
            tx_type=tx_type,
            ticker=ticker,
            quantity=int(qty or 0),
            price_vnd=float(price or 0),
            note=str(note or ""),
        )
        return dbc.Alert("Đã ghi nhận giao dịch và cập nhật danh mục.", color="success", className="mt-2 mb-0"), (rev or 0) + 1
    except Exception as exc:
        return dbc.Alert(str(exc), color="danger", className="mt-2 mb-0"), dash.no_update


@callback(
    Output("cap-alloc-feedback", "children"),
    Output("cap-refresh-store", "data", allow_duplicate=True),
    Input("cap-alloc-submit", "n_clicks"),
    State("cap-alloc-ticker", "value"),
    State("cap-alloc-pct", "value"),
    State("cap-refresh-store", "data"),
    prevent_initial_call=True,
)
def _submit_alloc(n_clicks, ticker, pct, rev):
    if not n_clicks:
        return dash.no_update, dash.no_update
    try:
        get_capital_service().update_target_allocation(ticker, float(pct or 0))
        return dbc.Alert(f"Đã cập nhật tỷ trọng mục tiêu cho {ticker}.", color="success", className="mt-2 mb-0"), (rev or 0) + 1
    except Exception as exc:
        return dbc.Alert(str(exc), color="danger", className="mt-2 mb-0"), dash.no_update


@callback(
    Output("cap-risk-feedback", "children"),
    Output("cap-refresh-store", "data", allow_duplicate=True),
    Input("cap-risk-save", "n_clicks"),
    State("cap-risk-trade", "value"),
    State("cap-risk-sl", "value"),
    State("cap-risk-dd", "value"),
    State("cap-risk-pos", "value"),
    State("cap-refresh-store", "data"),
    prevent_initial_call=True,
)
def _save_risk(n_clicks, r_trade, r_sl, r_dd, r_pos, rev):
    if not n_clicks:
        return dash.no_update, dash.no_update
    get_capital_service().update_risk_rules(
        max_risk_per_trade_pct=float(r_trade or 2.0),
        default_stop_loss_pct=float(r_sl or 7.0),
        max_drawdown_pct=float(r_dd or 15.0),
        max_position_pct=float(r_pos or 25.0),
    )
    return dbc.Alert("Đã lưu quy tắc quản trị rủi ro.", color="success", className="mb-0"), (rev or 0) + 1


@callback(
    Output("cap-ps-output", "children"),
    Input("cap-ps-entry", "value"),
    Input("cap-ps-stop", "value"),
    Input("cap-refresh-store", "data"),
)
def _calc_position_size(entry, stop, _rev):
    e = float(entry or 0)
    s = float(stop or 0)
    if e <= 0 or s <= 0 or s >= e:
        return html.P("Giá vào lệnh phải lớn hơn giá cắt lỗ.", className="asm-meta-label mb-0")
    snap = get_capital_service().get_snapshot()
    nav = snap["account"]["nav"]
    risk_pct = snap["risk_rules"]["max_risk_per_trade_pct"]
    max_pos_pct = snap["risk_rules"]["max_position_pct"]
    risk_budget = nav * (risk_pct / 100.0)
    risk_per_share = e - s
    qty_by_risk = int((risk_budget / risk_per_share) // 100 * 100)
    qty_by_cap = int(((nav * max_pos_pct / 100.0) / e) // 100 * 100)
    rec_qty = max(0, min(qty_by_risk, qty_by_cap))
    return html.Div([
        html.Div([html.Span("Ngân sách rủi ro / lệnh", className="asm-meta-label"), html.Strong(format_vnd(risk_budget))], className="asm-kv-row"),
        html.Div([html.Span("Khối lượng khuyến nghị (lô 100)", className="asm-meta-label"), html.Strong(f"{rec_qty:,} CP ({format_vnd(rec_qty * e)})")], className="asm-kv-row"),
    ])


@callback(
    Output("cap-dnse-sync-feedback", "children"),
    Output("cap-refresh-store", "data", allow_duplicate=True),
    Input("cap-dnse-sync-btn", "n_clicks"),
    State("cap-refresh-store", "data"),
    prevent_initial_call=True,
)
def _sync_dnse_now(n_clicks, rev):
    if not n_clicks:
        return dash.no_update, dash.no_update
    snap = get_capital_service().sync_dnse_prices()
    latest = snap["sync_logs"][0] if snap["sync_logs"] else {}
    return dbc.Alert(latest.get("detail", "Đã đồng bộ giá DNSE."), color="success" if latest.get("status") == "SUCCESS" else "warning", className="mb-0"), (rev or 0) + 1
