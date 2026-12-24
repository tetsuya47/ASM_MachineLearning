"""Model evaluation workspace with strict selected-symbol context."""
from __future__ import annotations

import re

import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Input, Output, callback, dcc, html

from frontend.components.charts import build_confusion_matrix_chart, build_roc_curve_chart
from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.base import HORIZON_OPTIONS, MODEL_NAMES, ServiceError
from frontend.utils.formatters import (
    MATCH_CELL_STYLE, TREND_CELL_STYLE, ag_grid_options, ag_grid_theme_class,
    format_date_vi, format_prob_vi, format_ratio_vi, prediction_label_text,
)

_METRIC_OPTIONS = [
    {"label": "Balanced Accuracy", "value": "balanced_accuracy"},
    {"label": "Macro-F1", "value": "macro_f1"},
    {"label": "Accuracy (100% phiên)", "value": "accuracy"},
    {"label": "Acc chọn lọc (tin cậy cao)", "value": "selective_accuracy"},
    {"label": "F1-score (lớp Tăng)", "value": "f1_score"},
    {"label": "Precision", "value": "precision"},
    {"label": "Recall (lớp Tăng)", "value": "recall"},
    {"label": "ROC-AUC", "value": "roc_auc"},
    {"label": "Tất cả chỉ số", "value": "all"},
]
_METRIC_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "selective_accuracy", "selective_coverage", "precision", "recall", "f1_score", "roc_auc"]
_RATIO_FORMATTER = {"function": "params.value == null ? '—' : Number(params.value).toLocaleString('vi-VN', {minimumFractionDigits: 3, maximumFractionDigits: 3})"}
_PCT_FORMATTER = {"function": "params.value == null ? '—' : (Number(params.value) * 100).toLocaleString('vi-VN', {minimumFractionDigits: 1, maximumFractionDigits: 1}) + '%'"}
_PCT_FIELDS = {"accuracy", "balanced_accuracy", "selective_accuracy", "selective_coverage", "precision", "recall"}
_GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}
_TARGET_ACCURACY_HORIZONS: tuple[tuple[str, float], ...] = (("1D", 64.4), ("5D", 65.3), ("20D", 66.2))
_TARGET_ACCURACY_AVG: float = sum(val for _, val in _TARGET_ACCURACY_HORIZONS) / len(_TARGET_ACCURACY_HORIZONS)


_CHART_METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Bal. Acc"),
    ("macro_f1", "Macro-F1"),
    ("selective_accuracy", "Acc lọc"),
    ("selective_coverage", "Coverage"),
    ("precision", "Precision"),
    ("recall", "Recall"),
)


def _fmt_pct_vi(pct: float) -> str:
    return f"{pct:.1f}%".replace(".", ",")


def compute_top_7_metrics_summary(models: list[dict]) -> dict:
    """Compute max percentage (0-100) for each of the 7 metrics and their mean, ignoring None."""
    items: list[dict] = []
    valid_pcts: list[float] = []
    for key, label in _CHART_METRICS:
        vals: list[float] = []
        for row in models:
            raw = row.get(key)
            if raw is None:
                continue
            try:
                num = float(raw)
            except (TypeError, ValueError):
                continue
            if pd.isna(num):
                continue
            vals.append(num)
        max_ratio = max(vals) if vals else None
        pct = max_ratio * 100.0 if max_ratio is not None else None
        if pct is not None:
            valid_pcts.append(pct)
        items.append({"key": key, "label": label, "ratio": max_ratio, "pct": pct})
    avg_pct = (sum(valid_pcts) / len(valid_pcts)) if valid_pcts else None
    return {
        "items": items,
        "valid_count": len(valid_pcts),
        "avg_pct": avg_pct,
        "avg_ratio": (avg_pct / 100.0) if avg_pct is not None else None,
    }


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
    target_banner = html.Div([
        html.Div([
            html.Span(f"MỤC TIÊU ACCURACY: {_fmt_pct_vi(_TARGET_ACCURACY_AVG)}", className="v2-eval-target-badge"),
        ], className="v2-eval-target-main"),
        html.Div([
            *[
                html.Div([
                    html.Span(f"Mục tiêu {hz}", className="v2-eval-target-lbl"),
                    html.Strong(_fmt_pct_vi(val), className="v2-eval-target-num"),
                ], className="v2-eval-target-chip")
                for hz, val in _TARGET_ACCURACY_HORIZONS
            ],
            html.Div([
                html.Span("Trung bình mục tiêu (3 khung)", className="v2-eval-target-lbl"),
                html.Strong(_fmt_pct_vi(_TARGET_ACCURACY_AVG), className="v2-eval-target-num is-avg"),
            ], className="v2-eval-target-chip is-avg"),
        ], className="v2-eval-target-chips"),
    ], className="asm-panel v2-eval-target-banner mb-3")
    return html.Div([
        html.Div([
            html.Div([
                html.H3(id="mc-eval-heading", children="Đánh giá mô hình", className="asm-section-title"),
                html.P("So sánh 6 mô hình theo tài liệu ASM (4 mô hình lõi + Gradient Boosting + OOF Stacking) trên cùng bộ dữ liệu.", className="asm-page-description"),
            ]),
            html.Span(["✦ ", "Phân tích mô hình"], className="v2-ml-badge"),
        ], className="v2-section-heading"),
        target_banner,
        html.Div([
            html.Div([html.Label("Kỳ hạn", htmlFor="mc-horizon-select", className="asm-meta-label"), dcc.Dropdown(id="mc-horizon-select", options=HORIZON_OPTIONS, value="1d", clearable=False)], className="asm-metric-select"),
            html.Div([html.Label("Mô hình đối chiếu", htmlFor="mc-model-select", className="asm-meta-label"), dcc.Dropdown(id="mc-model-select", options=[{"label": m, "value": m} for m in [*MODEL_NAMES, "Extra Trees", "HistGradientBoosting"]], value=MODEL_NAMES[0], clearable=False)], className="asm-model-select"),
            html.Div([html.Label("Chỉ số so sánh", htmlFor="mc-metric-select", className="asm-meta-label"), dcc.Dropdown(id="mc-metric-select", options=_METRIC_OPTIONS, value="balanced_accuracy", clearable=False)], className="asm-metric-select"),
            html.P("Đổi kỳ hạn (1d/5d/20d) hoặc mô hình để xem ma trận và kết quả đối chiếu.", className="asm-meta-label mb-0"),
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
    Input("mc-metric-select", "value"), Input("mc-horizon-select", "value"), Input("theme-store", "data"),
    Input({"type": "retry-btn", "page": ALL}, "n_clicks"),
)
def _render_model_comparison(active_tab: str | None, ticker: str | None, metric_key: str, horizon: str | None, theme: str | None, _retry: list[int | None]):
    if active_tab != "tab-eval":
        return (dash.no_update,) * 5
    code = (ticker or "HPG").upper()
    hz = str(horizon or "1d").lower()
    heading = f"Đánh giá mô hình · {code} ({hz})"
    service, _ = get_market_service()
    try:
        try:
            data = service.get_metrics(ticker=code, horizon=hz)
        except TypeError:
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
        "accuracy": "Tỷ lệ dự báo đúng trên tất cả 100% mẫu",
        "balanced_accuracy": "Trung bình Recall hai lớp (chống lệch lớp)",
        "macro_f1": "Trung bình F1 của lớp Giảm/đứng giá và lớp Tăng",
        "selective_accuracy": "Accuracy chỉ trên các phiên tín hiệu tin cậy cao (abstain quanh 0,5)",
        "selective_coverage": "Tỷ lệ phiên được phát tín hiệu tin cậy cao (Coverage)",
        "precision": "Tỷ lệ thực sự tăng trong các dự báo tăng",
        "recall": "Tỷ lệ phát hiện đúng các phiên tăng",
        "f1_score": "Trung bình điều hòa Precision và Recall lớp Tăng",
        "roc_auc": "Diện tích ROC tính từ xác suất lớp Tăng",
    }
    columns = [
        {"field": "model", "headerName": "Mô hình", "minWidth": 150, "flex": 1, "tooltipField": "model"},
        {"field": "sample_count", "headerName": "Mẫu", "width": 58, "type": "rightAligned"},
    ]
    for key, label, w in [
        ("accuracy", "Accuracy", 82),
        ("balanced_accuracy", "Bal. Acc", 82),
        ("macro_f1", "Macro-F1", 84),
        ("selective_accuracy", "Acc lọc", 78),
        ("selective_coverage", "Coverage", 86),
        ("precision", "Precision", 84),
        ("recall", "Recall", 76),
        ("f1_score", "F1 (1)", 72),
        ("roc_auc", "ROC-AUC", 84),
    ]:
        columns.append({"field": key, "headerName": label, "headerTooltip": descriptions[key], "width": w, "type": "rightAligned", "valueFormatter": _PCT_FORMATTER if key in _PCT_FIELDS else _RATIO_FORMATTER, "cellStyle": best_style})
    metrics_grid = dag.AgGrid(id="mc-metrics-grid", rowData=rows, columnDefs=columns,
        defaultColDef={"sortable": True, "resizable": True},
        dashGridOptions=ag_grid_options(pagination=False, auto_height=True), className=ag_grid_theme_class(cur_theme),
        style={"width": "100%", "minWidth": "880px"})

    p_start, p_end = data.get("evaluation_period_start"), data.get("evaluation_period_end")
    if p_start and p_end:
        period = f"{format_date_vi(p_start)} – {format_date_vi(p_end)}"
    elif data.get("recent_20_start") and data.get("recent_20_end"):
        period = f"20p gần nhất: {format_date_vi(data.get('recent_20_start'))} – {format_date_vi(data.get('recent_20_end'))}"
    else:
        period = "Theo tập đánh giá"
    sel_name = data.get("selected_model_name")
    sel_row = next((item for item in models if item.get("model") == sel_name), None)
    if sel_row is None:
        ranked = [item for item in models if item.get("balanced_accuracy") is not None or item.get("f1_score") is not None]
        sel_row = max(ranked, key=lambda item: float(item.get("balanced_accuracy") or item.get("f1_score") or 0.0)) if ranked else None
    sel_bal = format_prob_vi(sel_row.get("balanced_accuracy") if sel_row else None)
    sel_acc = format_prob_vi(sel_row.get("accuracy") if sel_row else None)
    maj_base = format_prob_vi(data.get("majority_baseline_accuracy"))
    summary = html.Div([
        html.Div([html.Span("Mẫu đánh giá", className="asm-meta-label"), html.Strong(f"{data.get('sample_count', '—')} phiên"), html.Span([code, " · ", f"Baseline đa số (Train): {maj_base}"], className="asm-meta-label")], className="asm-panel v2-eval-stat"),
        html.Div([html.Span("Khoảng thời gian", className="asm-meta-label"), html.Strong(period, className="v2-eval-period"), html.Span(f"Ngưỡng chọn (Val): {format_ratio_vi(data.get('threshold', .5), 2)} · Phủ 100%", className="asm-meta-label")], className="asm-panel v2-eval-stat"),
        html.Div([html.Span("Mô hình chọn theo Validation", className="asm-meta-label"), html.Strong(sel_row["model"] if sel_row else "—", className="v2-ml-text")], className="asm-panel v2-eval-stat"),
    ], className="v2-eval-summary")
    details = dbc.Accordion([dbc.AccordionItem(
        html.Div([
            html.P(f"Tập: {data.get('evaluation_set', '—')}", className="mb-1"),
            html.P(f"Tiêu chí chọn mô hình: {data.get('selected_model_selection_basis', 'Validation')}", className="mb-1"),
            html.P(f"Cách tính: {data.get('averaging', 'binary')} · Lớp dương: 1 = Tăng · Baseline đa số (Train): {maj_base}.", className="mb-1"),
            html.P(f"Trạng thái Holdout: {data.get('holdout_status', '—')} · Data Readiness: {data.get('data_readiness_status', 'NOT_READY')} ({data.get('provider_permission_status', 'NEEDS_PROVIDER_CONFIRMATION')}).", className="mb-0"),
        ], className="asm-meta-label"), title="Phương pháp, tiêu chí chọn & phạm vi đánh giá")], start_collapsed=True, className="mb-3")
    table_panel = html.Div([
        html.Div([html.Div([html.H3("So sánh các mô hình", className="asm-section-title"), html.P("Các chỉ số tỷ lệ hiển thị theo % (F1, ROC-AUC theo thang 0–1); ô màu xanh là cao nhất mỗi cột.", className="asm-meta-label mb-0")]), html.Span(f"{len(models)} mô hình", className="asm-status-pill")], className="asm-panel-head"),
        html.Div(metrics_grid, className="asm-grid-wrap"),
        html.Div("Số liệu minh họa, chưa phải kết quả huấn luyện thực." if data.get("is_mock") else "Các chỉ số áp dụng cho tập đánh giá và ngưỡng đã ghi.", className="asm-inline-note mt-3"),
    ], className="asm-panel h-100 v2-metrics-panel")
    chart_summary = compute_top_7_metrics_summary(models)
    is_dark = cur_theme == "dark"
    accent_hex = "#31c98b" if is_dark else "#009d65"
    text_hex = "#e8edf3" if is_dark else "#202936"
    muted_hex = "#9ca8b8" if is_dark else "#717b8c"
    grid_hex = "#2b3440" if is_dark else "#edf0f4"
    if chart_summary["valid_count"] == 0 or chart_summary["avg_ratio"] is None:
        bar_panel = html.Div([
            html.Div([
                html.H3("Tổng hợp chỉ số cao nhất", className="asm-section-title"),
                html.Span(f"{code} · {hz.upper()}", className="asm-status-pill"),
            ], className="asm-panel-head mb-2"),
            html.Div("Chưa có dữ liệu chỉ số hợp lệ để vẽ biểu đồ.", className="asm-inline-note py-5 text-center"),
        ], className="asm-panel h-100 v2-metric-chart")
    else:
        chart_items = chart_summary["items"]
        bar_x = [it["label"] for it in chart_items]
        bar_y = [it["ratio"] for it in chart_items]
        bar_labels = [_fmt_pct_vi(it["pct"]) if it["pct"] is not None else "—" for it in chart_items]
        avg_ratio = chart_summary["avg_ratio"]
        avg_lbl = _fmt_pct_vi(chart_summary["avg_pct"])
        max_y = max([it["ratio"] for it in chart_items if it["ratio"] is not None] + [avg_ratio])
        y_top = min(1.12, max(0.88, max_y + 0.18))
        target_fig = go.Figure(
            data=[
                go.Bar(
                    x=bar_x,
                    y=bar_y,
                    width=0.50,
                    marker={"color": accent_hex, "cornerradius": 6},
                    text=bar_labels,
                    textposition="outside",
                    textfont={"size": 12, "color": text_hex},
                    hovertemplate="%{x}: %{text}<extra></extra>",
                    cliponaxis=False,
                )
            ]
        )
        target_fig.add_hline(
            y=avg_ratio,
            line_dash="dash",
            line_color=muted_hex,
            line_width=1.5,
        )
        target_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            separators=",.",
            margin={"l": 46, "r": 16, "t": 24, "b": 36},
            showlegend=False,
            xaxis={"showgrid": False, "zeroline": False, "tickfont": {"color": text_hex, "size": 11}, "fixedrange": True},
            yaxis={"range": [0, y_top], "tickvals": [0, 0.2, 0.4, 0.6, 0.8, 1.0], "tickformat": ".0%", "gridcolor": grid_hex, "zeroline": False, "tickfont": {"color": muted_hex, "size": 11}, "fixedrange": True},
        )
        bar_panel = html.Div([
            html.Div([
                html.Div([
                    html.H3("Tổng hợp chỉ số cao nhất", className="asm-section-title"),
                    html.P(f"Đường nét đứt: Trung bình ({chart_summary['valid_count']} chỉ số) = {avg_lbl}", className="asm-meta-label mb-0"),
                ]),
                html.Span(f"TB: {avg_lbl}", className="asm-status-pill"),
            ], className="asm-panel-head mb-2"),
            dcc.Graph(id="mc-summary-bar-graph", figure=target_fig, config=_GRAPH_CONFIG, responsive=True, style={"height": "260px", "width": "100%"}),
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
    Input("mc-model-select", "value"), Input("mc-horizon-select", "value"), Input("theme-store", "data"),
)
def _update_model_details(active_tab: str | None, ticker: str | None, model_name: str, horizon: str | None, theme: str | None):
    if active_tab != "tab-eval":
        return (dash.no_update,) * 5
    code, selected, hz, cur_theme = (ticker or "HPG").upper(), model_name or MODEL_NAMES[0], str(horizon or "1d").lower(), theme or "light"
    service, _ = get_market_service()
    try:
        try:
            data = service.get_metrics(ticker=code, horizon=hz)
        except TypeError:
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
    rows = []
    for idx, item in enumerate(sessions, start=1):
        t_date = item.get("trading_date") or item.get("date")
        rows.append({
            "session_no": item.get("session_no", idx),
            "trading_date": t_date,
            "date_display": format_date_vi(t_date),
            "ticker": item.get("ticker", code),
            "probability_up": item.get("probability_up"),
            "prob_display": format_prob_vi(item.get("probability_up")),
            "predicted": prediction_label_text(item.get("predicted_label")),
            "actual": prediction_label_text(item.get("actual_label")),
            "match": "Chưa đối chiếu" if item.get("actual_label") is None else ("Khớp" if item.get("predicted_label") == item.get("actual_label") else "Lệch"),
        })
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
