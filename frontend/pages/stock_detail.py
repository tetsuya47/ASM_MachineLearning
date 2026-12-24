"""Stock analysis workspace. Presentation only; data contracts are preserved."""
from __future__ import annotations
import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import pandas as pd
from dash import ALL, Input, Output, State, callback, dcc, html
from frontend.components.charts import build_stock_analysis_chart
from frontend.components.ui import api_error_box
from frontend.pages.model_comparison import render_model_eval_tab_layout
from frontend.pages.prediction import render_prediction_tab_layout
from frontend.services import get_market_service
from frontend.services.account_service import persist_watchlist
from frontend.services.base import TARGET_TICKERS, ServiceError
from frontend.utils.formatters import (
    ag_grid_options, ag_grid_theme_class, grid_value_formatter,
    dataframe_to_csv_bytes, format_change, format_date_vi, format_vnd, format_volume,
    trend_label_and_color,
)
dash.register_page(__name__, path="/phan-tich", name="Phân tích cổ phiếu")
_TICKER_OPTIONS = [{"label": f"{m['ticker']} · {m['name']}", "value": m["ticker"]} for m in TARGET_TICKERS]
_SECTOR_DESC: dict[str, str] = {
    "VIC": "Tập đoàn Vingroup — doanh nghiệp đa ngành trong lĩnh vực bất động sản, công nghiệp và dịch vụ.",
    "VHM": "Vinhomes — phát triển và kinh doanh bất động sản nhà ở tại Việt Nam.",
    "VCB": "Vietcombank — ngân hàng thương mại cổ phần hoạt động trong lĩnh vực tài chính ngân hàng.",
    "BID": "BIDV — ngân hàng thương mại cổ phần có quy mô tài sản lớn tại Việt Nam.",
    "CTG": "VietinBank — ngân hàng thương mại cổ phần cung cấp dịch vụ tài chính doanh nghiệp và bán lẻ.",
    "TCB": "Techcombank — ngân hàng thương mại cổ phần tập trung vào bán lẻ và doanh nghiệp.",
    "VPB": "VPBank — ngân hàng thương mại cổ phần hoạt động trong mảng bán lẻ và tài chính tiêu dùng.",
    "MBB": "MBBank — ngân hàng thương mại cổ phần cung cấp dịch vụ ngân hàng số và tài chính.",
    "HPG": "Hòa Phát — tập đoàn sản xuất thép xây dựng, thép cuộn cán nóng và sản phẩm công nghiệp.",
    "GAS": "PV Gas — tổng công ty hoạt động trong lĩnh vực thu gom, vận chuyển và phân phối khí.",
}


_RANGE_SESSION_COUNTS: dict[str, int] = {"1D": 1, "5D": 5, "1M": 22, "3M": 66, "6M": 132, "1Y": 252}


def _filter_history(df, range_code):
    if df.empty or range_code in {"ALL", "5Y"}:
        return df
    return df.tail(_RANGE_SESSION_COUNTS.get(range_code, 66)).reset_index(drop=True)


def _quote_metric(label, value):
    return html.Div([html.Span(label), html.Strong(value)], className="v2-quote-metric")


def _quote_header(code, detail, latest, is_watched):
    change = float(latest["change"])
    _, color = trend_label_and_color(change)
    source_label = "Dữ liệu minh họa" if detail.get("is_mock") else "Dữ liệu thực DNSE (Real-time)"
    return html.Section([
        html.Div([
            html.Div([
                html.Div(code, className="stock-monogram"),
                html.Div([
                    html.Div([html.H1(code, className="quote-symbol"), html.Span(detail.get("sector", ""), className="sector-pill")], className="quote-symbol-row"),
                    html.Div(detail.get("name", code), className="quote-company"),
                ], className="v2-company-copy"),
            ], className="quote-identity"),
            html.Button("★ Đang theo dõi" if is_watched else "＋ Theo dõi", id="sa-toggle-watch-btn", n_clicks=0,
                        className="asm-follow-button is-followed" if is_watched else "asm-follow-button",
                        **{"aria-pressed": str(is_watched).lower()}),
        ], className="v2-quote-top"),
        html.Div([
            html.Div([
                html.Div("Giá đóng cửa", className="quote-label"),
                html.Div([html.Div(format_vnd(latest["close"]), className="asm-price-hero", style={"color": color}),
                          html.Div([html.Span("↗ " if change > 0 else "↘ " if change < 0 else "— "),
                                    format_change(change, float(latest["change_pct"]))], className="quote-change", style={"color": color})], className="v2-quote-price-line"),
            ], className="quote-price-block"),
            html.Div([
                html.Span([html.Span(className="tiny-dot"), source_label], className="v2-data-note"),
                html.Span(
                    detail.get("updated_at")
                    if (not detail.get("is_mock") and detail.get("updated_at"))
                    else f"Phiên {format_date_vi(detail.get('session_date'))} · Theo ngày",
                    className="quote-session",
                ),
                html.Span(
                    f"⚠ {detail.get('stale_reason')}",
                    className="quote-session",
                    style={"color": "var(--asm-down)"} if detail.get("is_stale") else {},
                ) if (not detail.get("is_mock") and detail.get("is_stale") and detail.get("stale_reason")) else None,
            ], className="v2-quote-source"),
        ], className="v2-quote-body"),
        html.Div([
            _quote_metric("Đóng cửa trước", format_vnd(float(latest["close"]) - change)),
            _quote_metric("Mở cửa", format_vnd(latest["open"])),
            _quote_metric("Cao nhất", format_vnd(latest["high"])),
            _quote_metric("Thấp nhất", format_vnd(latest["low"])),
            _quote_metric("Khối lượng", format_volume(latest["volume"])),
            _quote_metric("Phiên giao dịch", format_date_vi(detail.get("session_date"))),
        ], className="v2-quote-metrics"),
    ], className="asm-stock-header v2-stock-header")


def _render_overview_tab_content(df, code, chart_type, range_code, theme, watchlist, stock_map, intraday_bars=None):
    is_intraday = (range_code == "1D") and bool(intraday_bars)
    if is_intraday:
        filtered = pd.DataFrame(intraday_bars)
        fig = build_stock_analysis_chart(filtered, code, chart_type=chart_type, theme=theme, intraday=True)
    else:
        filtered = _filter_history(df, range_code)
        visible_sessions = None if range_code in {"ALL", "5Y"} else _RANGE_SESSION_COUNTS.get(range_code, 66)
        fig = build_stock_analysis_chart(df, code, chart_type=chart_type, theme=theme, intraday=False, visible_sessions=visible_sessions)
    latest = df.iloc[-1]
    if is_intraday and len(filtered) > 0:
        prev_close = float(df.iloc[-2]["close"]) if len(df) >= 2 else float(filtered.iloc[0]["open"])
        period_pct = (float(filtered.iloc[-1]["close"]) / prev_close - 1) * 100 if prev_close else None
        period_note = f"trong {len(filtered)} nến 1 phút (phiên gần nhất)"
    else:
        period_pct = (float(filtered.iloc[-1]["close"]) / float(filtered.iloc[0]["close"]) - 1) * 100 if len(filtered) > 1 and float(filtered.iloc[0]["close"]) else None
        period_note = f"trong {len(filtered)} phiên đang xem"
    period_label = "—" if period_pct is None else f"{period_pct:+.2f}%".replace(".", ",")
    period_cls = "positive" if (period_pct or 0) >= 0 else "negative"
    active_range = "5Y" if range_code == "ALL" else range_code
    chart = html.Section([
        html.Div([
            html.Div([html.H2("Biểu đồ giá", className="asm-section-title"), html.P("Diễn biến giá và khối lượng giao dịch", className="asm-meta-label mb-0")]),
            html.Div([html.Span(period_label, className=f"chart-period-value {period_cls}"), html.Span(period_note, className="asm-meta-label")], className="chart-period"),
        ], className="asm-panel-head chart-heading"),
        html.Div([
            dbc.RadioItems(id="sa-chart-type", className="btn-group asm-segmented", inputClassName="btn-check", labelClassName="btn btn-outline-info btn-sm", labelCheckedClassName="active", options=[{"label": "Nến", "value": "candlestick"}, {"label": "Đường", "value": "line"}], value=chart_type),
            dbc.RadioItems(
                id="sa-range-filter",
                className="btn-group asm-segmented asm-range-selector",
                inputClassName="btn-check",
                labelClassName="btn btn-outline-info btn-sm",
                labelCheckedClassName="active",
                options=[
                    {"label": "1D", "value": "1D"},
                    {"label": "5D", "value": "5D"},
                    {"label": "1M", "value": "1M"},
                    {"label": "3M", "value": "3M"},
                    {"label": "6M", "value": "6M"},
                    {"label": "1Y", "value": "1Y"},
                    {"label": "5Y", "value": "5Y"},
                ],
                value=active_range,
            ),
        ], className="chart-toolbar"),
        html.Div([
            html.Span(code, className="v2-chart-ticker"),
            *[html.Span([html.Span(label), html.Strong(format_vnd(latest[field]))], className="v2-chart-summary-item")
              for label, field in [("Mở", "open"), ("Cao", "high"), ("Thấp", "low"), ("Đóng", "close")]],
        ], className="v2-chart-summary"),
        dcc.Graph(
            id="sa-price-chart",
            figure=fig,
            responsive=True,
            config={
                "displayModeBar": "hover",
                "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                "responsive": True,
                "scrollZoom": True,
            },
            className="asm-stock-chart",
        ),
        html.Div([html.Span([html.Span(className="legend-line"), "Giá cổ phiếu · VND"]), html.Span("Khối lượng · cổ phiếu"), html.Span("1 nến = 1 phút (Intraday DNSE)" if is_intraday else "1 nến = 1 phiên giao dịch", className="chart-footnote")], className="chart-legend"),
    ], className="asm-panel asm-chart-panel")
    low, high, close = float(latest["low"]), float(latest["high"]), float(latest["close"])
    recent_count = min(20, len(df))
    position = min(100, max(0, (close-low)/(high-low)*100)) if high > low else 50
    stats = html.Section([
        html.Div([html.H2("Thông tin giao dịch", className="asm-section-title"), html.Span("Theo ngày", className="asm-small-tag")], className="asm-panel-head"),
        html.Div([html.Span("Khối lượng phiên", className="asm-meta-label"), html.Strong(format_volume(latest["volume"]))], className="asm-kv-row"),
        html.Div([html.Span(f"Khối lượng TB {recent_count} phiên", className="asm-meta-label"), html.Strong(format_volume(df.tail(20)["volume"].mean()))], className="asm-kv-row"),
        html.Div([html.Span(f"Cao nhất {recent_count} phiên", className="asm-meta-label"), html.Strong(format_vnd(df.tail(20)["high"].max()))], className="asm-kv-row"),
        html.Div([html.Span(f"Thấp nhất {recent_count} phiên", className="asm-meta-label"), html.Strong(format_vnd(df.tail(20)["low"].min()))], className="asm-kv-row"),
        html.Div([html.Div([html.Span("Biên độ phiên gần nhất"), html.Span("VND")], className="range-caption"), html.Div(html.Span(style={"left": f"{position}%"}, className="day-range-marker"), className="day-range-track"), html.Div([html.Span(format_vnd(low)), html.Span(format_vnd(high))], className="range-values")], className="day-range"),
    ], className="asm-panel trading-stats-panel")
    rows = []
    for wl_code in watchlist:
        s = stock_map.get(wl_code)
        if not s:
            continue
        _, color = trend_label_and_color(s.get("change"))
        rows.append(html.Button([
            html.Div([html.Span(wl_code[:1], className="v2-watchlist-avatar"), html.Div([html.Span(wl_code, className="watchlist-code"), html.Span(s.get("name", ""), className="watchlist-company")])], className="watchlist-identity"),
            html.Div([html.Strong(format_vnd(s.get("close"))), html.Span(f"{s.get('change_pct',0):+.2f}%".replace(".", ","), style={"color": color})], className="watchlist-prices"),
        ], id={"type": "sa-wl-btn", "ticker": wl_code}, n_clicks=0, className="asm-watchlist-row selected" if wl_code == code else "asm-watchlist-row"))
    watch = html.Section([
        html.Div([html.H2("Danh sách theo dõi", className="asm-section-title"), html.Button("Chỉnh sửa", id="sa-wl-edit-btn", className="asm-text-button", title="Chọn các mã cổ phiếu để theo dõi")], className="asm-panel-head"),
        dbc.Collapse(dcc.Dropdown(id="sa-wl-dropdown", options=_TICKER_OPTIONS, value=watchlist, multi=True, placeholder="Chọn mã theo dõi", className="mb-3"), id="sa-wl-collapse", is_open=False),
        html.Div(rows if rows else html.P("Chưa tải được dữ liệu danh sách theo dõi." if watchlist else "Thêm mã để theo dõi tại đây.", className="asm-meta-label")),
        dcc.Link(["Khám phá danh mục", html.Span("↗")], href="/", className="panel-bottom-link"),
    ], className="asm-panel watchlist-panel")
    intro = html.Section([
        html.Div([html.Div([html.H2("Về doanh nghiệp", className="asm-section-title"), html.P(_SECTOR_DESC.get(code, "Thông tin doanh nghiệp chưa có."), className="intro-description")]), html.Button("Tìm hiểu thêm", id="sa-intro-toggle", className="asm-text-button")], className="company-intro-row"),
        dbc.Collapse(html.P("Thông tin mô tả phục vụ nhận diện doanh nghiệp. Các dữ liệu tài chính và định giá chỉ được bổ sung khi có nguồn xác minh.", className="asm-meta-label mt-3"), id="sa-intro-collapse", is_open=False),
    ], className="asm-panel company-intro-panel")
    cta = html.Section([
        html.Div("ML", className="v2-cta-icon", **{"aria-hidden": "true"}),
        html.Div([html.H3("Thêm một góc nhìn cho phiên kế tiếp", className="asm-section-title"), html.P("Khám phá dự báo xu hướng và đối chiếu các mô hình Machine Learning.", className="asm-meta-label mb-0")], className="v2-cta-copy"),
        html.Button("Khám phá dự báo ML →", id="sa-open-prediction-btn", n_clicks=0, className="btn btn-primary"),
    ], className="v2-analysis-cta")
    return html.Div([
        html.Div([chart, cta, intro], className="analysis-primary"),
        html.Aside([watch, stats], className="analysis-sidebar"),
    ], className="analysis-grid")


def _render_history_tab_content(df, code, range_code, theme):
    filtered = _filter_history(df, range_code)
    if filtered.empty:
        return html.Div("Chưa có dữ liệu cho khoảng thời gian này.", className="asm-empty-state")
    columns = []
    for field, name, kind, width in [("trading_date", "Phiên giao dịch", "date", 145), ("open", "Mở cửa", "vnd", 130), ("high", "Cao nhất", "vnd", 130), ("low", "Thấp nhất", "vnd", 130), ("close", "Đóng cửa", "vnd", 140), ("change", "Thay đổi", "change", 165), ("volume", "Khối lượng", "volume", 150)]:
        col = {"field": field, "headerName": name, "minWidth": width, "flex": 1, "valueFormatter": grid_value_formatter(kind)}
        if field != "trading_date":
            col["type"] = "rightAligned"
        if field == "change":
            col["cellStyle"] = {"styleConditions": [{"condition": "params.value > 0", "style": {"color": "var(--asm-up)"}}, {"condition": "params.value < 0", "style": {"color": "var(--asm-down)"}}]}
        columns.append(col)
    grid = dag.AgGrid(id="sa-history-grid", rowData=filtered.iloc[::-1].to_dict("records"), columnDefs=columns, defaultColDef={"sortable": True, "filter": True, "resizable": True}, dashGridOptions=ag_grid_options(pagination=True, page_size=15), className=ag_grid_theme_class(theme), style={"height": "500px", "width": "100%"})
    return html.Section([
        html.Div([html.Div([html.H2(f"Lịch sử giao dịch · {code}", className="asm-section-title"), html.P(f"{format_date_vi(filtered['trading_date'].iloc[0])} — {format_date_vi(filtered['trading_date'].iloc[-1])} · {len(filtered)} phiên", className="asm-meta-label mb-0")]), html.Button("↓ Tải dữ liệu CSV", id="sa-csv-btn", className="btn btn-primary btn-sm")], className="asm-panel-head"),
        html.Div([html.Label("Khoảng thời gian", htmlFor="sa-history-range", className="asm-meta-label"), dcc.Dropdown(id="sa-history-range", options=[{"label": label, "value": value} for label, value in [("1 ngày", "1D"), ("5 ngày", "5D"), ("1 tháng", "1M"), ("3 tháng", "3M"), ("6 tháng", "6M"), ("1 năm", "1Y"), ("5 năm (Tất cả)", "5Y")]], value="5Y" if range_code == "ALL" else range_code, clearable=False)], className="history-range-control"),
        html.Div(grid, className="asm-grid-wrap"),
    ], className="asm-panel history-panel")


def layout():
    return html.Div([
        dcc.Download(id="sa-csv-download"),
        dcc.Store(id="sa-chart-type-store", storage_type="session", data="candlestick"),
        dcc.Store(id="sa-range-store", storage_type="session", data="3M"),
        html.Div([
        html.Div(html.Div(id="analysis-tabs", role="tablist", className="nav nav-tabs", **{"aria-label": "Nội dung phân tích"}, children=[
            html.Button(label, id={"type": "analysis-tab-btn", "tab": tab}, n_clicks=0, role="tab", className="nav-link", **{"aria-selected": "false", "aria-controls": target})
            for label, tab, target in [("Tổng quan", "tab-overview", "sa-tab-overview-wrap"), ("Lịch sử giá", "tab-history", "sa-tab-history-wrap"), ("Dự báo ML", "tab-ml", "sa-tab-ml-wrap"), ("Đánh giá mô hình", "tab-eval", "sa-tab-eval-wrap")]
        ]), className="asm-sticky-tabs"),
        html.Div(id="sa-ticker-select-wrap", className="workspace-ticker-select"),
        ], className="asm-workspace-heading v6-analysis-heading"),
        dcc.Store(id="sa-last-sig-store", storage_type="memory", data=None),
        dcc.Loading(html.Div(id="sa-stock-header"), type="dot", color="#21c6a4", delay_show=1500),
        html.Div(id="sa-tab-overview-wrap"),
        html.Div(id="sa-tab-history-wrap", style={"display": "none"}),
        html.Div(id="sa-tab-ml-wrap", children=render_prediction_tab_layout(), style={"display": "none"}),
        html.Div(id="sa-tab-eval-wrap", children=render_model_eval_tab_layout(), style={"display": "none"}),
    ])


@callback(
    Output("sa-ticker-select-wrap", "children"),
    Input("url", "pathname"),
    Input("selected-ticker-store", "data"),
)
def _sync_sa_ticker(pathname: str, stored_ticker: str | None):
    if pathname in {"/phan-tich", "/stock-detail", "/prediction", "/model-comparison"} and stored_ticker:
        code = stored_ticker if stored_ticker in {m["ticker"] for m in TARGET_TICKERS} else "HPG"
        return dcc.Dropdown(id="sa-ticker-select", options=_TICKER_OPTIONS, value=code, clearable=False)
    return dash.no_update


@callback(
    Output("selected-ticker-store", "data", allow_duplicate=True),
    Input("sa-ticker-select", "value"),
    State("selected-ticker-store", "data"),
    prevent_initial_call=True,
)
def _push_sa_ticker(ticker: str | None, current: str | None):
    return ticker if ticker and ticker != current else dash.no_update


@callback(
    Output("analysis-tab-store", "data", allow_duplicate=True),
    Input({"type": "analysis-tab-btn", "tab": ALL}, "n_clicks"),
    State("analysis-tab-store", "data"),
    prevent_initial_call=True,
)
def _save_active_tab(clicks: list[int | None], stored_tab: str | None):
    trigger = dash.ctx.triggered_id
    if not isinstance(trigger, dict) or not any(clicks or []):
        return dash.no_update
    active_tab = trigger.get("tab")
    return active_tab if active_tab and active_tab != stored_tab else dash.no_update


@callback(
    Output("analysis-tab-store", "data", allow_duplicate=True),
    Input("sa-open-prediction-btn", "n_clicks"),
    prevent_initial_call=True,
)
def _open_prediction_from_overview(n_clicks):
    return "tab-ml" if n_clicks else dash.no_update


@callback(
    Output({"type": "analysis-tab-btn", "tab": ALL}, "className"),
    Output({"type": "analysis-tab-btn", "tab": ALL}, "aria-selected"),
    Output({"type": "analysis-tab-btn", "tab": ALL}, "tabIndex"),
    Input("analysis-tab-store", "data"),
    Input({"type": "analysis-tab-btn", "tab": ALL}, "id"),
)
def _highlight_analysis_tab(active_tab, button_ids):
    active = active_tab or "tab-overview"
    return (["nav-link active" if item["tab"] == active else "nav-link" for item in button_ids],
            ["true" if item["tab"] == active else "false" for item in button_ids],
            [0 if item["tab"] == active else -1 for item in button_ids])


@callback(
    Output("sa-tab-overview-wrap", "style"),
    Output("sa-tab-history-wrap", "style"),
    Output("sa-tab-ml-wrap", "style"),
    Output("sa-tab-eval-wrap", "style"),
    Input("analysis-tab-store", "data"),
)
def _switch_tab_visibility(active_tab: str | None):
    tab = active_tab or "tab-overview"
    show = {"display": "block"}
    hide = {"display": "none"}
    return (
        show if tab == "tab-overview" else hide,
        show if tab == "tab-history" else hide,
        show if tab == "tab-ml" else hide,
        show if tab == "tab-eval" else hide,
    )


@callback(
    Output("sa-stock-header", "children"),
    Output("sa-tab-overview-wrap", "children"),
    Output("sa-tab-history-wrap", "children"),
    Output("sa-last-sig-store", "data"),
    Input("url", "pathname"),
    Input("selected-ticker-store", "data"),
    Input("sa-chart-type-store", "data"),
    Input("sa-range-store", "data"),
    Input("theme-store", "data"),
    Input("watchlist-store", "data"),
    Input("live-data-tick-store", "data"),
    Input("realtime-refresh-interval", "n_intervals"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
    State("sa-last-sig-store", "data"),
)
def _render_stock_analysis_hub(
    pathname: str,
    stored_ticker: str | None,
    chart_type: str | None,
    range_code: str | None,
    theme: str | None,
    watchlist: list[str] | None,
    _live_tick: int | None,
    _n_intervals: int | None,
    _retry: list[int | None],
    prev_sig=None,
):
    if pathname not in {"/phan-tich", "/stock-detail", "/prediction", "/model-comparison"}:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update

    code = stored_ticker if stored_ticker in {item["ticker"] for item in TARGET_TICKERS} else "HPG"
    cur_theme = theme or "light"
    cur_type = chart_type or "candlestick"
    cur_range = range_code or "3M"
    wl = watchlist or []

    service, _ = get_market_service()
    try:
        detail = service.get_stock_detail(code)
    except ServiceError as exc:
        err = api_error_box(str(exc), "stock_analysis")
        return err, html.Div(), html.Div(), None

    # The watchlist is optional: retain the quote and chart if only it fails.
    try:
        stocks_data = service.get_stocks()
    except ServiceError:
        stocks_data = {"items": []}

    history = detail.get("history", [])
    if not history:
        empty = dbc.Alert(f"Thiếu dữ liệu lịch sử OHLCV cho mã {code}.", color="secondary")
        return empty, html.Div(), html.Div(), None

    intraday_bars = None
    if cur_range == "1D" and hasattr(service, "get_intraday_series"):
        try:
            intraday_bars = service.get_intraday_series(code).get("bars") or None
        except ServiceError:
            intraday_bars = None

    last_hist = history[-1]
    last_bar = intraday_bars[-1] if intraday_bars else None
    sig = [
        code, cur_theme, cur_type, cur_range, wl,
        last_hist.get("trading_date"), last_hist.get("close"), last_hist.get("volume"),
        len(intraday_bars or []),
        last_bar.get("trading_date") if last_bar else None,
        last_bar.get("close") if last_bar else None,
    ]
    if dash.ctx.triggered_id in {"live-data-tick-store", "realtime-refresh-interval"} and prev_sig == sig:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update

    df = pd.DataFrame(history)
    latest = df.iloc[-1]
    is_watched = code in wl

    header_block = _quote_header(code, detail, latest, is_watched)

    stock_map = {s["ticker"]: s for s in stocks_data.get("items", [])}
    overview_tab = _render_overview_tab_content(df, code, cur_type, cur_range, cur_theme, wl, stock_map, intraday_bars=intraday_bars)
    history_tab = _render_history_tab_content(df, code, cur_range, cur_theme)
    return header_block, overview_tab, history_tab, sig


@callback(
    Output("sa-chart-type-store", "data"),
    Input("sa-chart-type", "value"),
    State("sa-chart-type-store", "data"),
    prevent_initial_call=True,
)
def _update_chart_type(val: str | None, current: str | None):
    return val if val and val != current else dash.no_update


@callback(
    Output("sa-range-store", "data"),
    Input("sa-range-filter", "value"),
    Input("sa-history-range", "value"),
    State("sa-range-store", "data"),
    prevent_initial_call=True,
)
def _update_range(chart_range: str | None, history_range: str | None, current: str | None):
    value = history_range if dash.ctx.triggered_id == "sa-history-range" else chart_range
    return value if value and value != current else dash.no_update


@callback(
    Output("sa-wl-collapse", "is_open"),
    Input("sa-wl-edit-btn", "n_clicks"),
    State("sa-wl-collapse", "is_open"),
    prevent_initial_call=True,
)
def _toggle_sa_wl(n: int | None, is_open: bool):
    return (not is_open) if n else dash.no_update


@callback(
    Output("sa-intro-collapse", "is_open"),
    Input("sa-intro-toggle", "n_clicks"),
    State("sa-intro-collapse", "is_open"),
    prevent_initial_call=True,
)
def _toggle_sa_intro(n: int | None, is_open: bool):
    return (not is_open) if n else dash.no_update


@callback(
    Output("watchlist-store", "data", allow_duplicate=True),
    Input("sa-wl-dropdown", "value"),
    State("watchlist-store", "data"),
    prevent_initial_call=True,
)
def _save_sa_wl_dropdown(val: list[str] | None, current: list[str] | None):
    selected = val or []
    return persist_watchlist(selected) if selected != (current or []) else dash.no_update


@callback(
    Output("watchlist-store", "data", allow_duplicate=True),
    Input("sa-toggle-watch-btn", "n_clicks"),
    State("selected-ticker-store", "data"),
    State("watchlist-store", "data"),
    prevent_initial_call=True,
)
def _toggle_watch_ticker(n: int | None, ticker: str | None, watchlist: list[str] | None):
    if not n:
        return dash.no_update
    code = ticker or "HPG"
    cur = list(watchlist or [])
    if code in cur:
        cur.remove(code)
    else:
        cur.append(code)
    return persist_watchlist(cur)


@callback(
    Output("selected-ticker-store", "data", allow_duplicate=True),
    Input({"type": "sa-wl-btn", "ticker": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def _switch_ticker_from_wl(clicks: list[int]):
    ctx = dash.callback_context
    if not ctx.triggered or not any(clicks or []):
        return dash.no_update
    trig = ctx.triggered_id
    if isinstance(trig, dict) and "ticker" in trig:
        return trig["ticker"]
    return dash.no_update


@callback(
    Output("sa-csv-download", "data"),
    Input("sa-csv-btn", "n_clicks"),
    State("selected-ticker-store", "data"),
    State("sa-range-store", "data"),
    State("sa-history-grid", "virtualRowData"),
    prevent_initial_call=True,
)
def _download_sa_csv(n: int | None, ticker: str | None, range_code: str | None, visible_rows=None):
    if not n:
        return dash.no_update
    code = ticker or "HPG"
    rng = range_code or "3M"
    if visible_rows is not None:
        df = pd.DataFrame(visible_rows)
    else:
        service, _ = get_market_service()
        try:
            df = _filter_history(pd.DataFrame(service.get_stock_detail(code).get("history", [])), rng)
        except ServiceError:
            return dash.no_update
    if df.empty:
        return dash.no_update
    df = df[[c for c in ["trading_date", "open", "high", "low", "close", "volume", "change", "change_pct"] if c in df.columns]]
    return dcc.send_bytes(dataframe_to_csv_bytes(df), f"{code}_ohlcv_{rng}.csv")
