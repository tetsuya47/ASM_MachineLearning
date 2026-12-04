"""Next-session classification workspace and per-browser prediction journal."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, dcc, html
from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.account_service import accounts, current_user, session_token
from frontend.services.base import ServiceError
from frontend.utils.formatters import (TREND_CELL_STYLE, ag_grid_options, ag_grid_theme_class,
    format_date_vi, format_datetime_vi, format_prob_vi)


def _pred_label_vi(label: int | None, empty_text: str = "Chưa đối chiếu") -> str:
    return {1: "Tăng", 0: "Giảm/đứng giá"}.get(label, empty_text)


def _initial_result_placeholder(code: str | None = None) -> html.Div:
    return html.Div(className="asm-panel asm-prediction-result asm-empty-state v2-prediction-empty", children=[
        html.Div("✦", className="v2-ml-symbol", **{"aria-hidden": "true"}),
        html.Span("Phân tích bằng Machine Learning", className="v2-ml-badge"),
        html.H3("Một góc nhìn cho phiên tới", className="asm-section-title"),
        html.P(f"Tạo dự báo cho {code or 'mã đang chọn'} để xem xu hướng và xác suất của hai lớp.", className="asm-meta-label"),
        html.Div([html.Span("↗ Tăng", className="v2-class-label is-up"), html.Span("↘ Giảm hoặc đứng giá", className="v2-class-label is-down")], className="v2-prediction-classes"),
    ])


def _result_fact(label: str, value: str) -> html.Div:
    return html.Div([html.Span(label, className="asm-meta-label"), html.Strong(value)], className="asm-result-fact")


def _request_time_display(item: dict) -> str:
    """Show actual UI request seconds while keeping simulated source time separate."""
    created = item.get("created_at")
    if created:
        try:
            return datetime.fromisoformat(str(created)).astimezone(timezone(timedelta(hours=7))).strftime("%d/%m/%Y %H:%M:%S")
        except ValueError:
            pass
    return format_datetime_vi(item.get("predicted_at"))


def _render_prediction_result_card(res: dict) -> html.Div:
    code = res.get("ticker", "—")
    label = res.get("predicted_label")
    p_up, p_down = res.get("probability_up"), res.get("probability_down")
    color = "var(--asm-up)" if label == 1 else "var(--asm-down)"
    return html.Div(className="asm-panel asm-prediction-result v2-prediction-result", children=[
        html.Div([
            html.Div([html.Span("Kết quả phân loại", className="v2-kicker"), html.H3(f"{code} · Phiên kế tiếp", className="asm-section-title")]),
            html.Span("Dữ liệu minh họa" if res.get("is_mock") else "Kết quả từ API", className="asm-status-pill"),
        ], className="asm-panel-head"),
        html.Div([
            html.Div([html.Span("↗" if label == 1 else "↘", className="v2-direction-icon", **{"aria-hidden": "true"}), html.Div([html.Span("Xu hướng ước tính", className="asm-meta-label"), html.Strong(_pred_label_vi(label), className="asm-result-direction")])], className="v2-result-hero", style={"color": color}),
            html.Span("Kỳ dự báo · 1 phiên", className="v2-result-horizon"),
        ], className="v2-result-headline"),
        html.Div([
            html.Div([
                html.Div([html.Span([html.Span(className="v2-probability-dot"), "Xác suất tăng"]), html.Strong(format_prob_vi(p_up))], className="v2-probability-item is-up"),
                html.Div([html.Span([html.Span(className="v2-probability-dot"), "Giảm hoặc đứng giá"]), html.Strong(format_prob_vi(p_down))], className="v2-probability-item is-down"),
            ], className="v2-probability-pair"),
            html.Div([
                html.Div(style={"width": f"{max(0, min(1, p_up or 0)) * 100:.4f}%", "backgroundColor": "var(--asm-up)"}),
                html.Div(style={"width": f"{max(0, min(1, p_down or 0)) * 100:.4f}%", "backgroundColor": "var(--asm-down)"}),
            ], className="asm-prob-bar-track", role="img", **{"aria-label": f"Tăng {format_prob_vi(p_up)}, giảm hoặc đứng giá {format_prob_vi(p_down)}"}),
        ], className="v2-probability-block"),
        html.Div([
            _result_fact("Phiên cơ sở", format_date_vi(res.get("input_session"))),
            _result_fact("Thời điểm tạo · UTC+7", _request_time_display(res)),
            _result_fact("Mô hình", f"{res.get('model_name', '—')} · {res.get('model_version', '—')}"),
            _result_fact("Đối chiếu thực tế", _pred_label_vi(res.get("actual_label"))),
        ], className="asm-result-facts"),
        html.P("Kết quả minh họa, chưa chạy mô hình thực. Xác suất không phải độ chính xác hay khuyến nghị giao dịch."
            if res.get("is_mock") else "Xác suất mô hình ước tính cho phiên giao dịch kế tiếp, không phải dự báo mức giá hay khuyến nghị giao dịch.", className="asm-inline-note v2-ml-note mb-0"),
    ])


def render_prediction_tab_layout() -> html.Div:
    """Build the form/result workspace without inference on page load."""
    return html.Div([
        html.Div([
            html.Div([html.H2("Dự báo xu hướng", className="asm-section-title"), html.P("Thêm góc nhìn từ mô hình cho phiên giao dịch kế tiếp.", className="asm-page-description")]),
            html.Span(["✦ ", "Machine Learning"], className="v2-ml-badge"),
        ], className="v2-section-heading"),
        html.Div([
            html.Div([
                html.Div([html.Span("01", className="v2-step-token"), html.H3("Thiết lập dự báo", className="asm-section-title")], className="v2-form-heading"),
                html.P("Sử dụng dữ liệu của cổ phiếu đang xem.", className="asm-meta-label mb-4"),
                html.Label("Mã cổ phiếu", htmlFor="pred-ticker-display", className="asm-meta-label mb-1"),
                dbc.Input(id="pred-ticker-display", value="HPG", disabled=True, className="mb-3"),
                html.Label("Phiên dữ liệu cơ sở", htmlFor="pred-input-session", className="asm-meta-label mb-1"),
                dbc.Input(id="pred-input-session", value="—", disabled=True, className="mb-3"),
                html.Div([html.Span("Kỳ dự báo", className="asm-meta-label"), html.Strong("1 phiên giao dịch")], className="asm-kv-row mb-4"),
                dbc.Button([html.Span("✦ ", **{"aria-hidden": "true"}), "Tạo dự báo"], id="pred-run-btn", color="primary", className="w-100 v2-ml-primary"),
                html.P("Dữ liệu theo ngày. Phiên tiếp theo phụ thuộc lịch giao dịch.", className="asm-inline-note mt-3 mb-0"),
            ], className="asm-panel asm-prediction-form"),
            dcc.Loading(html.Div(id="pred-result-box", children=_initial_result_placeholder(), className="h-100"), color="#7367f0"),
        ], className="asm-prediction-grid mb-4"),
        html.Div([
            html.Div([html.Div([html.H3("Nhật ký dự báo", className="asm-section-title"), html.P("Theo dõi và đối chiếu các lần tạo dự báo.", className="asm-meta-label mb-0")]), html.Span("Lưu theo tài khoản khi đăng nhập", className="asm-status-pill")], className="asm-panel-head mb-3"),
            html.Div(id="pred-history-container"),
        ], className="asm-panel asm-history-panel"),
    ], className="v2-ml-workspace")


@callback(Output("pred-ticker-display", "value"), Output("pred-input-session", "value"),
    Input("selected-ticker-store", "data"), Input("analysis-tab-store", "data"))
def _sync_pred_form(ticker: str | None, active_tab: str | None):
    if active_tab != "tab-ml":
        return dash.no_update, dash.no_update
    code = (ticker or "HPG").upper()
    service, _ = get_market_service()
    try:
        session = format_date_vi(service.get_stock_detail(code).get("session_date"))
    except ServiceError:
        session = "Chưa tải được phiên dữ liệu"
    return code, session


@callback(Output("pred-result-box", "children"), Input("analysis-tab-store", "data"),
    Input("selected-ticker-store", "data"), Input("prediction-history-store", "data"))
def _restore_pred_on_tab(active_tab: str | None, ticker: str | None, session_history: list[dict] | None):
    if active_tab != "tab-ml":
        return dash.no_update
    code = (ticker or "HPG").upper()
    matching = next((row for row in (session_history or []) if row.get("ticker") == code), None)
    return _render_prediction_result_card(matching) if matching else _initial_result_placeholder(code)


@callback(Output("pred-result-box", "children", allow_duplicate=True), Output("prediction-history-store", "data"),
    Input("pred-run-btn", "n_clicks"), Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
    State("selected-ticker-store", "data"), State("prediction-history-store", "data"),
    running=[(Output("pred-run-btn", "disabled"), True, False)], prevent_initial_call=True)
def _run_prediction(n_clicks: int | None, retry_clicks: list[int | None], ticker: str | None, session_history: list[dict] | None):
    # Mounting a new pattern component must not replay a previous form click.
    trigger = dash.ctx.triggered_id
    if trigger == "pred-run-btn":
        if not n_clicks:
            return dash.no_update, dash.no_update
    elif isinstance(trigger, dict) and trigger.get("page") == "prediction":
        if not any(retry_clicks or []):
            return dash.no_update, dash.no_update
    else:
        return dash.no_update, dash.no_update

    code = (ticker or "HPG").upper()
    account = current_user()
    account_token = session_token() if account else None
    service, config = get_market_service()
    try:
        res = dict(service.predict_next_session(code))
    except ServiceError as exc:
        return api_error_box(str(exc), "prediction"), dash.no_update
    if res.get("ticker", code) != code:
        return api_error_box("Kết quả trả về không khớp mã cổ phiếu đang chọn.", "prediction"), dash.no_update
    if res.get("predicted_label") not in (0, 1):
        return dbc.Alert(res.get("note", "Chưa đủ dữ liệu để tạo dự báo."), color="warning"), dash.no_update

    # Preserve the source prediction timestamp and independently record the UI request.
    res["created_at"] = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    res["ui_request_id"] = uuid4().hex
    res.setdefault("is_mock", config.use_mock)
    if account:
        from frontend.server.service import AccountError
        try:
            accounts().save_prediction(account_token, res)
        except AccountError:
            return dbc.Alert("Phiên đăng nhập đã thay đổi. Tải lại trang trước khi tiếp tục.", color="warning"), dash.no_update
    updated_history = [res, *(session_history or [])][:200]
    # Render from the history store against the currently selected ticker.
    # A slow request must not place an earlier symbol's result under a new quote.
    return dash.no_update, updated_history


def _build_history_grid(items: list[dict], theme: str | None, grid_id: str = "pred-journal-grid") -> dag.AgGrid:
    rows = []
    for item in items:
        created = item.get("created_at") or item.get("predicted_at")
        rows.append({
            "ticker": item.get("ticker", "—"), "created_at": created,
            "created_display": _request_time_display(item), "input_session": item.get("input_session"),
            "session_display": format_date_vi(item.get("input_session")),
            "predicted": _pred_label_vi(item.get("predicted_label")),
            "probability_up": item.get("probability_up"),
            "prob_display": f"Tăng {format_prob_vi(item.get('probability_up'))} · Giảm/đứng giá {format_prob_vi(item.get('probability_down'))}",
            "actual": _pred_label_vi(item.get("actual_label")),
        })
    return dag.AgGrid(
        id=grid_id,
        rowData=rows, columnDefs=[
            {"field": "ticker", "headerName": "Mã", "width": 80, "pinned": "left"},
            {"field": "created_at", "headerName": "Thời điểm tạo", "width": 185, "valueFormatter": {"function": "params.data.created_display"}},
            {"field": "input_session", "headerName": "Phiên cơ sở", "width": 130, "valueFormatter": {"function": "params.data.session_display"}},
            {"field": "predicted", "headerName": "Xu hướng", "cellStyle": TREND_CELL_STYLE, "width": 145},
            {"field": "probability_up", "headerName": "Xác suất ước tính", "minWidth": 290, "flex": 1, "valueFormatter": {"function": "params.data.prob_display"}},
            {"field": "actual", "headerName": "Thực tế", "width": 140},
        ], defaultColDef={"sortable": True, "resizable": True, "filter": True},
        dashGridOptions=ag_grid_options(pagination=True, page_size=10, auto_height=True), className=ag_grid_theme_class(theme),
        style={"width": "100%", "minWidth": "740px"})


@callback(Output("pred-history-container", "children"), Input("prediction-history-store", "data"),
    Input("analysis-tab-store", "data"), Input("theme-store", "data"))
def _render_prediction_history(session_history: list[dict] | None, active_tab: str | None, theme: str | None):
    if active_tab != "tab-ml":
        return dash.no_update
    service, config = get_market_service()
    session_items = session_history or []
    current = html.Div(_build_history_grid(session_items, theme), className="asm-grid-wrap mt-3") if session_items else html.Div([html.Span("◷", className="v2-journal-empty-symbol", **{"aria-hidden": "true"}), html.Strong("Chưa có dự báo trong phiên này"), html.P("Các lần tạo dự báo mới sẽ xuất hiện tại đây để bạn theo dõi.", className="asm-meta-label mb-0")], className="v2-journal-empty")
    try:
        preloaded = service.get_prediction_history().get("items", [])
        historical = html.Div(_build_history_grid(preloaded, theme, "pred-demo-journal-grid"), className="asm-grid-wrap mt-3") if preloaded else html.Div("Chưa có dữ liệu lịch sử.", className="asm-inline-note py-4")
    except ServiceError as exc:
        historical = html.Div(api_error_box(str(exc), "prediction"), className="pt-3")
    return dbc.Tabs([
        dbc.Tab(current, label=f"{"Tài khoản" if current_user() else "Trong phiên này"} · {len(session_items)}", tab_id="hist-session"),
        dbc.Tab(historical, label="Lịch sử minh họa" if config.use_mock else "Lịch sử từ API", tab_id="hist-preloaded"),
    ], active_tab="hist-session" if session_items else "hist-preloaded")
