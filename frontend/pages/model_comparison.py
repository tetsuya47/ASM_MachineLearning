"""Model evaluation workspace with strict selected-symbol context."""
from __future__ import annotations

import re

import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import pandas as pd
from dash import ALL, Input, Output, callback, dcc, html

from frontend.components.charts import build_confusion_matrix_chart, build_metrics_bar_chart, build_roc_curve_chart
from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.base import MODEL_NAMES, ServiceError
from frontend.utils.formatters import (
    MATCH_CELL_STYLE, TREND_CELL_STYLE, ag_grid_options, ag_grid_theme_class,
    format_date_vi, format_prob_vi, format_ratio_vi, prediction_label_text,
)

_METRIC_OPTIONS = [
    {"label": "F1-score", "value": "f1_score"}, {"label": "Accuracy", "value": "accuracy"},
    {"label": "Precision", "value": "precision"}, {"label": "Recall", "value": "recall"},
    {"label": "ROC-AUC", "value": "roc_auc"}, {"label": "Tất cả chỉ số", "value": "all"},
]
_METRIC_KEYS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
_RATIO_FORMATTER = {"function": "params.value == null ? '—' : Number(params.value).toLocaleString('vi-VN', {minimumFractionDigits: 3, maximumFractionDigits: 3})"}
_GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}


def _context_matches(data: dict, code: str) -> bool:
    """Reject explicit symbol contradictions instead of relabelling fixtures."""
    actual = str(data.get("ticker") or "").upper()
    if actual and actual != code:
        return False
    scope = str(data.get("ticker_scope") or "")
    match = re.match(r"^([A-Z][A-Z0-9]{1,9})\b", scope)
    if match and match.group(1) != code:
        return False
    rows = data.get("recent_20_sessions") or []
    return all(not row.get("ticker") or str(row["ticker"]).upper() == code for row in rows)


def _unavailable(code: str, note: str = "") -> html.Div:
    return html.Div(className="asm-panel asm-empty-state", children=[
        html.Div("◫", className="v2-ml-symbol", **{"aria-hidden": "true"}),
        html.H3(f"Chưa có kết quả cho {code}", className="asm-section-title"),
        html.P(note or "Chọn cổ phiếu đã có dữ liệu đánh giá để xem kết quả.", className="asm-meta-label mt-2 mb-0"),
        html.P("Bảng và biểu đồ chỉ xuất hiện khi dữ liệu khớp mã cổ phiếu đang chọn.", className="asm-inline-note mt-3 mb-0"),
    ])


def _empty_matrix(model_name: str, theme: str):
    fig = build_confusion_matrix_chart([[0, 0], [0, 0]], model_name, theme)
    fig.data = []
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text="Chưa có dữ liệu ma trận", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    return fig


def render_model_eval_tab_layout() -> html.Div:
    return html.Div([
        html.Div([
            html.Div([
                html.H3(id="mc-eval-heading", children="Đánh giá mô hình", className="asm-section-title"),
                html.P("So sánh bốn phương pháp trên cùng dữ liệu và điều kiện đánh giá.", className="asm-page-description"),
            ]),
            html.Span(["✦ ", "Phân tích mô hình"], className="v2-ml-badge"),
        ], className="v2-section-heading"),
        html.Div([
            html.Div([html.Label("Mô hình đối chiếu", htmlFor="mc-model-select", className="asm-meta-label"), dcc.Dropdown(id="mc-model-select", options=[{"label": m, "value": m} for m in MODEL_NAMES], value=MODEL_NAMES[0], clearable=False)], className="asm-model-select"),
            html.Div([html.Label("Chỉ số so sánh", htmlFor="mc-metric-select", className="asm-meta-label"), dcc.Dropdown(id="mc-metric-select", options=_METRIC_OPTIONS, value="f1_score", clearable=False)], className="asm-metric-select"),
            html.P("Đổi mô hình để xem ma trận và kết quả đối chiếu từng phiên.", className="asm-meta-label mb-0"),
        ], className="asm-panel v2-eval-toolbar"),
        dcc.Loading(html.Div(id="mc-top-section"), color="#7367f0"),
        dbc.Row(id="mc-charts-row", children=[
            dbc.Col(html.Div([
                html.H3(id="mc-cm-title", children="Ma trận phân loại", className="asm-section-title"),
                html.P("Số phiên dự báo đúng và sai theo từng lớp.", className="asm-meta-label"),
                dcc.Loading(dcc.Graph(id="mc-cm-graph", config=_GRAPH_CONFIG, responsive=True, style={"height": "340px", "width": "100%"}), color="#7367f0"),
            ], className="asm-panel h-100"), xs=12, lg=6, className="mb-3"),
            dbc.Col(html.Div([
                html.H3("Đường cong ROC", className="asm-section-title"),
                html.P("Khả năng phân biệt hai lớp tại các ngưỡng xác suất.", className="asm-meta-label"),
                dcc.Loading(html.Div(id="mc-roc-wrap"), color="#7367f0"),
            ], className="asm-panel h-100"), xs=12, lg=6, className="mb-3"),
        ], className="g-3 mb-1"),
        html.Div(id="mc-20-card", className="asm-panel", children=[
            html.H3(id="mc-20-title", children="Đối chiếu 20 phiên", className="asm-section-title mb-1"),
            html.Div(id="mc-20-meta", className="asm-meta-label mb-3"),
            dcc.Loading(html.Div(id="mc-sessions-20-wrap", className="asm-grid-wrap"), color="#7367f0"),
        ]),
    ], className="v2-evaluation-workspace")


@callback(
    Output("mc-eval-heading", "children"), Output("mc-top-section", "children"),
    Output("mc-roc-wrap", "children"), Output("mc-charts-row", "style"), Output("mc-20-card", "style"),
    Input("analysis-tab-store", "data"), Input("selected-ticker-store", "data"),
    Input("mc-metric-select", "value"), Input("theme-store", "data"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
)
def _render_model_comparison(active_tab: str | None, ticker: str | None, metric_key: str, theme: str | None, _retry: list[int | None]):
    if active_tab != "tab-eval":
        return (dash.no_update,) * 5
    code = (ticker or "HPG").upper()
    heading = f"Đánh giá mô hình · {code}"
    service, _ = get_market_service()
    try:
        data = service.get_metrics(ticker=code)
    except ServiceError as exc:
        return heading, api_error_box(str(exc), "model_comparison"), html.Div(), {"display": "none"}, {"display": "none"}
    if not _context_matches(data, code):
        return heading, _unavailable(code, "Nguồn dữ liệu trả về thuộc mã khác. Kết quả đó không được dùng cho cổ phiếu đang xem."), html.Div(), {"display": "none"}, {"display": "none"}
    models = data.get("models") or []
    if not models:
        return heading, _unavailable(code, data.get("available_note", "")), html.Div(), {"display": "none"}, {"display": "none"}

    cur_theme = theme or "light"
    best = {key: max((row[key] for row in models if row.get(key) is not None), default=None) for key in _METRIC_KEYS}
    rows = []
    for row in models:
        item = {"model": row["model"], "sample_count": row.get("sample_count", data.get("sample_count"))}
        item.update({key: row.get(key) for key in _METRIC_KEYS})
        item["best_metrics"] = [key for key in _METRIC_KEYS if item[key] is not None and best[key] is not None and abs(item[key] - best[key]) < 1e-9]
        rows.append(item)
    best_style = {"styleConditions": [{"condition": "params.data && params.data.best_metrics && params.data.best_metrics.includes(params.colDef.field)", "style": {"color": "var(--asm-accent)", "fontWeight": "700"}}]}
    descriptions = {
        "accuracy": "Tỷ lệ dự báo đúng trên tất cả mẫu", "precision": "Tỷ lệ thực sự tăng trong các dự báo tăng",
        "recall": "Tỷ lệ phát hiện đúng các phiên tăng", "f1_score": "Trung bình điều hòa Precision và Recall",
        "roc_auc": "Diện tích ROC tính từ xác suất lớp Tăng",
    }
    columns = [
        {"field": "model", "headerName": "Mô hình", "minWidth": 170, "flex": 1, "tooltipField": "model"},
        {"field": "sample_count", "headerName": "Mẫu", "width": 60, "type": "rightAligned"},
    ]
    for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-score"), ("roc_auc", "ROC-AUC")]:
        columns.append({"field": key, "headerName": label, "headerTooltip": descriptions[key], "width": 82, "type": "rightAligned", "valueFormatter": _RATIO_FORMATTER, "cellStyle": best_style})
    metrics_grid = dag.AgGrid(id="mc-metrics-grid", rowData=rows, columnDefs=columns,
        defaultColDef={"sortable": True, "resizable": True},
        dashGridOptions=ag_grid_options(pagination=False, auto_height=True), className=ag_grid_theme_class(cur_theme),
        style={"width": "100%", "minWidth": "680px"})

    period = f"{format_date_vi(data.get('evaluation_period_start'))} – {format_date_vi(data.get('evaluation_period_end'))}"
    ranked = [item for item in models if item.get("f1_score") is not None]
    highest = max(ranked, key=lambda item: item["f1_score"]) if ranked else None
    best_f1 = format_ratio_vi(highest["f1_score"], 3) if highest else "—"
    tied = [item["model"] for item in ranked if highest and abs(item["f1_score"] - highest["f1_score"]) < 1e-9]
    summary = html.Div([
        html.Div([html.Span("Mẫu đánh giá", className="asm-meta-label"), html.Strong(f"{data.get('sample_count', '—')} phiên"), html.Span([code, " · ", "Minh họa" if data.get("is_mock") else "Dữ liệu API"], className="asm-meta-label")], className="asm-panel v2-eval-stat"),
        html.Div([html.Span("Khoảng thời gian", className="asm-meta-label"), html.Strong(period, className="v2-eval-period"), html.Span(f"Ngưỡng phân loại: {format_ratio_vi(data.get('threshold', .5), 2)}", className="asm-meta-label")], className="asm-panel v2-eval-stat"),
        html.Div([html.Span("F1-score cao nhất trong bộ đánh giá", className="asm-meta-label"), html.Strong(best_f1, className="v2-ml-text"), html.Span(" · ".join(tied) or "Chưa có chỉ số", className="asm-meta-label")], className="asm-panel v2-eval-stat"),
    ], className="v2-eval-summary")
    details = dbc.Accordion([dbc.AccordionItem(
        html.Div([
            html.P(f"Tập: {data.get('evaluation_set', '—')}", className="mb-1"),
            html.P(f"Cách tính: {data.get('averaging', 'binary')} · Lớp dương: 1 = Tăng.", className="mb-1"),
            html.P("Giá trị nhấn màu là cao nhất trong từng cột của cùng bộ đánh giá. ROC-AUC tính từ xác suất; không suy ra từ ma trận.", className="mb-0"),
        ], className="asm-meta-label"), title="Phương pháp & phạm vi đánh giá")], start_collapsed=True, className="mb-3")
    table_panel = html.Div([
        html.Div([html.Div([html.H3("So sánh các mô hình", className="asm-section-title"), html.P("Chỉ số dạng tỷ lệ từ 0 đến 1; ô được nhấn màu là cao nhất trong từng cột.", className="asm-meta-label mb-0")]), html.Span("4 mô hình", className="asm-status-pill")], className="asm-panel-head"),
        html.Div(metrics_grid, className="asm-grid-wrap"),
        html.Div("Số liệu minh họa, chưa phải kết quả huấn luyện thực." if data.get("is_mock") else "Các chỉ số áp dụng cho tập đánh giá và ngưỡng đã ghi.", className="asm-inline-note mt-3"),
    ], className="asm-panel h-100 v2-metrics-panel")
    bar_panel = html.Div([
        html.H3("Hiệu quả trên tập đánh giá", className="asm-section-title"),
        html.P(next((opt["label"] for opt in _METRIC_OPTIONS if opt["value"] == metric_key), "F1-score"), className="asm-meta-label mb-2"),
        dcc.Graph(figure=build_metrics_bar_chart(pd.DataFrame(models), metric_key or "f1_score", cur_theme), config=_GRAPH_CONFIG, responsive=True, style={"height": "310px" if metric_key == "all" else "260px", "width": "100%"}),
    ], className="asm-panel h-100 v2-metric-chart")
    top = html.Div([summary, details, dbc.Row([
        dbc.Col(table_panel, xs=12, xl=7, className="mb-3"),
        dbc.Col(bar_panel, xs=12, xl=5, className="mb-3"),
    ], className="g-3")])
    curves = data.get("roc_curves") or {}
    roc = dcc.Graph(figure=build_roc_curve_chart(curves, cur_theme), config=_GRAPH_CONFIG, responsive=True, style={"height": "340px", "width": "100%"}) if curves else html.Div("Chưa đủ dữ liệu để vẽ ROC.", className="asm-inline-note py-4")
    return heading, top, roc, {"display": "flex"}, {"display": "block"}


@callback(
    Output("mc-cm-title", "children"), Output("mc-cm-graph", "figure"),
    Output("mc-20-title", "children"), Output("mc-20-meta", "children"), Output("mc-sessions-20-wrap", "children"),
    Input("analysis-tab-store", "data"), Input("selected-ticker-store", "data"),
    Input("mc-model-select", "value"), Input("theme-store", "data"),
)
def _update_model_details(active_tab: str | None, ticker: str | None, model_name: str, theme: str | None):
    if active_tab != "tab-eval":
        return (dash.no_update,) * 5
    code, selected, cur_theme = (ticker or "HPG").upper(), model_name or MODEL_NAMES[0], theme or "light"
    service, _ = get_market_service()
    try:
        data = service.get_metrics(ticker=code)
    except ServiceError:
        return f"Ma trận · {selected}", dash.no_update, f"Đối chiếu · {code}", "", html.Div()
    models = data.get("models") or []
    if not models or not _context_matches(data, code):
        return f"Ma trận · {selected}", dash.no_update, f"Đối chiếu · {code}", "", html.Div()
    row = next((item for item in models if item.get("model") == selected), None)
    cm = row.get("confusion_matrix") if row else None
    matrix = build_confusion_matrix_chart(cm, selected, cur_theme) if cm else _empty_matrix(selected, cur_theme)
    by_model = data.get("recent_20_by_model") or {}
    sessions = by_model.get(selected)
    if sessions is None:
        sessions = [item for item in data.get("recent_20_sessions", []) if item.get("model") == selected]
    sessions = [item for item in sessions if str(item.get("ticker", code)).upper() == code and item.get("model", selected) == selected]
    meta = f"{format_date_vi(data.get('recent_20_start'))} – {format_date_vi(data.get('recent_20_end'))} · {code} · {selected}"
    if not sessions:
        return f"Ma trận · {selected}", matrix, f"Đối chiếu 20 phiên · {code}", meta, html.Div("Chưa có dữ liệu đối chiếu cho mô hình này.", className="asm-inline-note py-3")
    rows = [{
        "session_no": item["session_no"], "trading_date": item["trading_date"],
        "date_display": format_date_vi(item["trading_date"]), "ticker": item["ticker"],
        "probability_up": item.get("probability_up"), "prob_display": format_prob_vi(item.get("probability_up")),
        "predicted": prediction_label_text(item.get("predicted_label")),
        "actual": prediction_label_text(item.get("actual_label")),
        "match": "Chưa đối chiếu" if item.get("actual_label") is None else ("Khớp" if item.get("predicted_label") == item.get("actual_label") else "Lệch"),
    } for item in sessions]
    grid = dag.AgGrid(id="mc-sessions-grid", rowData=rows, columnDefs=[
        {"field": "session_no", "headerName": "#", "width": 65, "type": "rightAligned"},
        {"field": "trading_date", "headerName": "Phiên", "width": 125, "valueFormatter": {"function": "params.data.date_display"}},
        {"field": "ticker", "headerName": "Mã", "width": 85},
        {"field": "probability_up", "headerName": "Xác suất tăng", "width": 130, "type": "rightAligned", "valueFormatter": {"function": "params.data.prob_display"}},
        {"field": "predicted", "headerName": "Dự báo", "width": 150, "cellStyle": TREND_CELL_STYLE},
        {"field": "actual", "headerName": "Thực tế", "width": 150, "cellStyle": TREND_CELL_STYLE},
        {"field": "match", "headerName": "Đối chiếu", "minWidth": 120, "flex": 1, "cellStyle": MATCH_CELL_STYLE},
    ], defaultColDef={"sortable": True, "resizable": True, "filter": True},
        dashGridOptions=ag_grid_options(pagination=True, page_size=10), className=ag_grid_theme_class(cur_theme),
        style={"height": "365px", "width": "100%", "minWidth": "740px"})
    return f"Ma trận · {selected}", matrix, f"Đối chiếu 20 phiên · {code}", meta, grid
