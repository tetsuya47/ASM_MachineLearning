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
from frontend.services.base import HORIZON_OPTIONS, MODEL_NAMES, ServiceError
from frontend.utils.formatters import (TREND_CELL_STYLE, ag_grid_options, ag_grid_theme_class,
    format_date_vi, format_datetime_vi, format_prob_vi, format_ratio_vi)


def _pred_label_vi(label: int | None, empty_text: str = "Chưa đối chiếu") -> str:
    return {1: "Tăng", 0: "Giảm/đứng giá"}.get(label, empty_text)


def _actual_outcome_vi(item: dict) -> str:
    actual = item.get("actual_label")
    if actual not in (0, 1):
        return "Chưa đối chiếu (chờ phiên đích đóng cửa)"
    base = _pred_label_vi(actual)
    pred = item.get("predicted_label")
    match_text = ""
    if pred in (0, 1):
        match_text = " · Khớp" if int(pred) == int(actual) else " · Lệch"
    pct = item.get("actual_change_pct")
    pct_text = ""
    if pct is not None:
        sign = "+" if float(pct) > 0 else ""
        pct_text = f" ({sign}{float(pct):.2f}%)".replace(".", ",")
    session = item.get("actual_session")
    suffix = f" · {format_date_vi(session)}" if session else ""
    return f"{base}{match_text}{pct_text}{suffix}"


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


def _horizon_badge(res: dict) -> str:
    hz = str(res.get("horizon") or "1d").lower()
    return {"1d": "Kỳ dự báo · 1 phiên", "5d": "Kỳ dự báo · 1 tuần (5p)", "20d": "Kỳ dự báo · 1 tháng (20p)"}.get(hz, f"Kỳ dự báo · {hz}")


def _target_session_display(item: dict) -> str:
    """Return the exact realized target session or estimated next trading session."""
    hz = str(item.get("horizon") or "1d").strip().lower()
    offset = int(item.get("horizon_sessions") or {"1d": 1, "5d": 5, "20d": 20}.get(hz, 1))
    exact = item.get("actual_session") or item.get("target_session")
    if exact:
        return f"{format_date_vi(exact)} (Phiên +{offset})"
    base = str(item.get("input_session") or "").strip()[:10]
    if not base:
        return "—"
    try:
        dt = datetime.strptime(base, "%Y-%m-%d").date()
    except ValueError:
        return "—"
    remaining = offset
    while remaining > 0:
        dt += timedelta(days=1)
        if dt.weekday() < 5:
            remaining -= 1
    return f"~{dt.strftime('%d/%m/%Y')} (Phiên +{offset})"


_INDEX_STRIP_ORDER = (
    ("VN30", "VN30"),
    ("VNINDEX", "VNINDEX"),
    ("HNX30", "HNX30"),
    ("HNXINDEX", "HNXINDEX"),
    ("HNXUPCOMINDEX", "UPCOM"),
)


def _compute_return_band(history: list[dict], horizon: str) -> dict[str, float] | None:
    """Compute historical h-session up/down return percentiles from real OHLCV history."""
    step = {"1d": 1, "5d": 5, "20d": 20}.get(str(horizon or "1d").lower(), 1)
    closes = [float(row["close"]) for row in history if row.get("close") is not None and float(row["close"]) > 0]
    if len(closes) <= step + 5:
        return None
    recent = closes[-min(len(closes), 252 + step):]
    rets = [(recent[i] / recent[i - step] - 1.0) * 100.0 for i in range(step, len(recent))]
    if not rets:
        return None
    ups = [r for r in rets if r > 0]
    downs = sorted(r for r in rets if r < 0)
    avg_up = sum(ups) / len(ups) if ups else 0.0
    avg_down = sum(downs) / len(downs) if downs else 0.0
    p10_down = downs[max(0, int(len(downs) * 0.2) - 1)] if downs else 0.0
    return {"avg_up": avg_up, "avg_down": avg_down, "risk_down": p10_down, "step": step}


def _render_market_risk_block(code: str, horizon: str) -> html.Div | None:
    """Render live 5-index % strip + historical up/down % reference for risk/stop-loss awareness."""
    try:
        service, _ = get_market_service()
    except Exception:
        return None

    idx_items = []
    try:
        ov = service.get_market_overview()
        idx_map = {item.get("index_code"): item for item in (ov.get("indices") or []) if isinstance(item, dict)}
        for raw_key, label in _INDEX_STRIP_ORDER:
            item = idx_map.get(raw_key)
            if not item:
                continue
            pct = float(item.get("change_pct") or 0.0)
            cls_color = "var(--asm-up)" if pct > 0 else ("var(--asm-down)" if pct < 0 else "var(--asm-muted)")
            sign = "+" if pct > 0 else ""
            pct_txt = f"{sign}{pct:.2f}%".replace(".", ",")
            idx_items.append(
                html.Div([
                    html.Span(label, className="asm-meta-label", style={"fontSize": "0.82rem", "display": "block"}),
                    html.Strong(pct_txt, style={"color": cls_color, "fontSize": "0.98rem"}),
                ], style={
                    "padding": "6px 10px",
                    "borderRadius": "8px",
                    "border": "1px solid var(--asm-border)",
                    "background": "rgba(148, 163, 184, 0.05)",
                    "minWidth": "82px",
                })
            )
    except Exception:
        idx_items = []

    band = None
    try:
        detail = service.get_stock_detail(code)
        band = _compute_return_band(detail.get("history") or [], horizon)
    except Exception:
        band = None

    if not idx_items and not band:
        return None

    children: list = []
    if idx_items:
        children.append(html.Div([
            html.Div("Biến động % thị trường hiện tại (cập nhật trực tiếp)", className="asm-meta-label mb-2"),
            html.Div(idx_items, style={"display": "flex", "flexWrap": "wrap", "gap": "8px"}),
        ], className="mb-3"))
    if band:
        hz_lbl = f"{int(band['step'])} phiên"
        up_txt = f"+{band['avg_up']:.2f}%".replace(".", ",")
        down_txt = f"{band['avg_down']:.2f}%".replace(".", ",")
        risk_txt = f"{band['risk_down']:.2f}%".replace(".", ",")
        children.append(html.Div([
            html.Div(f"Biên độ tăng/giảm lịch sử của {code} (khung {hz_lbl} · tham khảo cắt lỗ)", className="asm-meta-label mb-2"),
            html.Div([
                _result_fact("Tăng TB các nhịp tăng", html.Span(up_txt, style={"color": "var(--asm-up)"})),
                _result_fact("Giảm TB các nhịp giảm", html.Span(down_txt, style={"color": "var(--asm-down)"})),
                _result_fact("Ngưỡng giảm sâu tham khảo", html.Span(risk_txt, style={"color": "var(--asm-down)"})),
            ], className="asm-result-facts mb-1"),
        ]))

    return html.Div(children, style={
        "marginTop": "12px",
        "paddingTop": "12px",
        "borderTop": "1px solid var(--asm-border)",
    })


def _render_prediction_result_card(res: dict) -> html.Div:
    code = res.get("ticker", "—")
    label = res.get("predicted_label")
    p_up, p_down = res.get("probability_up"), res.get("probability_down")
    color = "var(--asm-up)" if label == 1 else "var(--asm-down)"
    hz_title = {"1d": "Phiên kế tiếp", "5d": "1 tuần (5 phiên)", "20d": "1 tháng (20 phiên)"}.get(str(res.get("horizon") or "1d").lower(), "Phiên kế tiếp")
    return html.Div(className="asm-panel asm-prediction-result v2-prediction-result", children=[
        html.Div([
            html.Div([html.Span("Kết quả phân loại", className="v2-kicker"), html.H3(f"{code} · {hz_title}", className="asm-section-title")]),
            html.Span("Dữ liệu minh họa" if res.get("is_mock") else "Mô hình thực DNSE", className="asm-status-pill"),
        ], className="asm-panel-head"),
        html.Div([
            html.Div([html.Span("↗" if label == 1 else "↘", className="v2-direction-icon", **{"aria-hidden": "true"}), html.Div([html.Span("Xu hướng ước tính", className="asm-meta-label"), html.Strong(_pred_label_vi(label), className="asm-result-direction")])], className="v2-result-hero", style={"color": color}),
            html.Span(_horizon_badge(res), className="v2-result-horizon"),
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
            _result_fact("Dự báo cho phiên", _target_session_display(res)),
            _result_fact("Thời điểm tạo · UTC+7", _request_time_display(res)),
            _result_fact("Mô hình", f"{res.get('model_name', '—')} · {res.get('model_version', '—')}"),
            _result_fact("Ngưỡng phân loại", format_ratio_vi(res.get("decision_threshold", 0.5), 2)),
            _result_fact("Tín hiệu chọn lọc", str(res.get("signal_label") or "Chưa kích hoạt")),
            _result_fact("Đối chiếu thực tế", _actual_outcome_vi(res)),
        ], className="asm-result-facts"),
        _render_market_risk_block(code, str(res.get("horizon") or "1d")),
        html.P("Kết quả minh họa, chưa chạy mô hình thực. Xác suất không phải độ chính xác hay khuyến nghị giao dịch."
            if res.get("is_mock") else "Xác suất mô hình ước tính cho phiên giao dịch kế tiếp; phần % chỉ số và biên độ tăng/giảm là số liệu thực tế để tham khảo quản trị rủi ro, không phải khuyến nghị giao dịch.", className="asm-inline-note v2-ml-note mb-0"),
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
                html.Label("Chọn ngày tạo dự báo (ngày/tháng/năm)", htmlFor="pred-as-of-date", className="asm-meta-label mb-1"),
                html.Div(
                    dcc.DatePickerSingle(
                        id="pred-as-of-date",
                        date=None,
                        display_format="DD/MM/YYYY",
                        placeholder="Mặc định: phiên mới nhất",
                        clearable=True,
                        first_day_of_week=1,
                    ),
                    className="asm-date-picker-wrap mb-3",
                ),
                html.Label("Kỳ hạn dự báo", htmlFor="pred-horizon-select", className="asm-meta-label mb-1"),
                dcc.Dropdown(
                    id="pred-horizon-select",
                    options=HORIZON_OPTIONS,
                    value="1d",
                    clearable=False,
                    className="mb-3",
                ),
                html.Label("Mô hình dự báo", htmlFor="pred-model-select", className="asm-meta-label mb-1"),
                dcc.Dropdown(
                    id="pred-model-select",
                    options=[{"label": "Tự động (Tốt nhất theo Walk-Forward & Val)", "value": "auto"}]
                    + [{"label": m, "value": m} for m in MODEL_NAMES],
                    value="auto",
                    clearable=False,
                    className="mb-4",
                ),
                dbc.Button([html.Span("✦ ", **{"aria-hidden": "true"}), "Tạo dự báo"], id="pred-run-btn", color="primary", className="w-100 v2-ml-primary"),
                html.P("1d là kỳ hạn chuẩn ASM; 5d (1 tuần) và 20d (1 tháng) là nhánh nghiên cứu mở rộng với purge gap đúng bằng kỳ hạn.", className="asm-inline-note mt-3 mb-0"),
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
    if matching:
        service, _ = get_market_service()
        if hasattr(service, "reconcile_prediction"):
            matching = service.reconcile_prediction(matching)
        return _render_prediction_result_card(matching)
    return _initial_result_placeholder(code)


@callback(Output("pred-result-box", "children", allow_duplicate=True), Output("prediction-history-store", "data"),
    Input("pred-run-btn", "n_clicks"), Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
    State("selected-ticker-store", "data"), State("pred-model-select", "value"),
    State("pred-horizon-select", "value"), State("pred-as-of-date", "date"),
    State("prediction-history-store", "data"),
    running=[(Output("pred-run-btn", "disabled"), True, False)], prevent_initial_call=True)
def _run_prediction(n_clicks: int | None, retry_clicks: list[int | None], ticker: str | None, selected_model: str | None, selected_horizon: str | None, selected_date: str | None, session_history: list[dict] | None):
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
    chosen_model = None if (not selected_model or selected_model == "auto") else str(selected_model)
    chosen_horizon = str(selected_horizon or "1d").strip().lower()
    as_of = str(selected_date).strip()[:10] if selected_date else None
    try:
        try:
            res = dict(service.predict_next_session(code, model_name=chosen_model, horizon=chosen_horizon, as_of_date=as_of))
        except TypeError:
            res = dict(service.predict_next_session(code))
    except ServiceError as exc:
        return api_error_box(str(exc), "prediction"), dash.no_update
    if hasattr(service, "reconcile_prediction"):
        res = service.reconcile_prediction(res)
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
            "ticker": item.get("ticker", "—"), "horizon": item.get("horizon", "1d"), "created_at": created,
            "created_display": _request_time_display(item), "input_session": item.get("input_session"),
            "session_display": format_date_vi(item.get("input_session")),
            "target_session": item.get("actual_session") or item.get("target_session") or item.get("input_session"),
            "target_display": _target_session_display(item),
            "predicted": _pred_label_vi(item.get("predicted_label")),
            "probability_up": item.get("probability_up"),
            "prob_display": f"Tăng {format_prob_vi(item.get('probability_up'))} · Giảm/đứng giá {format_prob_vi(item.get('probability_down'))}",
            "actual": _actual_outcome_vi(item),
        })
    return dag.AgGrid(
        id=grid_id,
        rowData=rows, columnDefs=[
            {"field": "ticker", "headerName": "Mã", "width": 75, "pinned": "left"},
            {"field": "horizon", "headerName": "Kỳ hạn", "width": 75},
            {"field": "created_at", "headerName": "Thời điểm tạo", "width": 175, "valueFormatter": {"function": "params.data.created_display"}},
            {"field": "input_session", "headerName": "Phiên cơ sở", "width": 130, "valueFormatter": {"function": "params.data.session_display"}},
            {"field": "target_session", "headerName": "Dự báo cho phiên", "width": 175, "valueFormatter": {"function": "params.data.target_display"}},
            {"field": "predicted", "headerName": "Xu hướng", "cellStyle": TREND_CELL_STYLE, "width": 145},
            {"field": "probability_up", "headerName": "Xác suất ước tính", "minWidth": 290, "flex": 1, "valueFormatter": {"function": "params.data.prob_display"}},
            {"field": "actual", "headerName": "Thực tế", "minWidth": 190},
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
    if hasattr(service, "reconcile_predictions"):
        session_items = service.reconcile_predictions(session_items)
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
