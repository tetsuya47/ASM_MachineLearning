"""Compact, theme-aware financial charts for ASM Stock Insight."""

from __future__ import annotations

from math import isfinite
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from frontend.utils.formatters import (
    format_date_vi,
    format_prob_vi,
    format_ratio_vi,
    format_vnd,
    format_volume,
)


def _theme_layout(theme: str = "light") -> dict[str, Any]:
    light = theme == "light"
    return {
        "template": "plotly_white" if light else "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#FFFFFF" if light else "#161E2B",
        "font": {
            "color": "#263345" if light else "#E7EDF5",
            "size": 13,
            "family": "Segoe UI, Inter, sans-serif",
        },
        "gridcolor": "#EDF0F4" if light else "#283244",
        "muted": "#7B8798" if light else "#9AA8BB",
        "accent": "#00A86B" if light else "#36CF96",
        "accent_fill": "rgba(0,168,107,0.055)" if light else "rgba(54,207,150,0.08)",
        "up": "#00A86B" if light else "#36CF96",
        "down": "#E5484D" if light else "#FF7479",
        "heat_low": "#F0EEFD" if light else "#25233E",
        "heat_high": "#7367F0" if light else "#9E91FF",
        "series": ["#7367F0", "#00A86B", "#3898EC", "#E8A845", "#0EA5A4", "#EC4899"]
        if light
        else ["#A395FF", "#36CF96", "#78B7F1", "#F1C16E", "#2DD4BF", "#F472B6"],
    }


def _base_layout(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "template": cfg["template"],
        "paper_bgcolor": cfg["paper_bgcolor"],
        "plot_bgcolor": cfg["plot_bgcolor"],
        "font": cfg["font"],
        "separators": ",.",
        "autosize": True,
        "hoverlabel": {
            "bgcolor": cfg["plot_bgcolor"],
            "bordercolor": cfg["gridcolor"],
            "font": cfg["font"],
        },
    }


def _short_model_name(name: str) -> str:
    return {
        "Logistic Regression": "LR",
        "K-Nearest Neighbors": "KNN",
        "K-Nearest Neighbors (KNN)": "KNN",
        "Decision Tree": "DT",
        "Random Forest": "RF",
        "Gradient Boosting": "GB",
        "OOF Stacking (Meta-Model)": "OOF",
    }.get(name, name)


def build_stock_analysis_chart(
    df: pd.DataFrame,
    ticker: str,
    chart_type: str = "line",
    theme: str = "light",
    *,
    intraday: bool = False,
    visible_sessions: int | None = None,
) -> go.Figure:
    """Build daily or intraday price and volume without changing the supplied OHLCV data."""
    cfg = _theme_layout(theme)
    dates = pd.to_datetime(df["trading_date"])
    if intraday:
        date_labels = [dt.strftime("%H:%M · %d/%m/%Y") for dt in dates]
    else:
        date_labels = [format_date_vi(str(value)) for value in df["trading_date"]]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.78, 0.22],
    )

    if chart_type == "candlestick":
        up_col = "#089981"
        down_col = "#f23645"
        candle_hover = [
            f"<b>{date}</b><br>Mở cửa: {format_vnd(open_price)}"
            f"<br>Cao nhất: {format_vnd(high)}<br>Thấp nhất: {format_vnd(low)}"
            f"<br>Đóng cửa: <b>{format_vnd(close)}</b>"
            for date, open_price, high, low, close in zip(
                date_labels, df["open"], df["high"], df["low"], df["close"]
            )
        ]
        candle_width = 0.85 if len(df) > 300 else (1.05 if len(df) > 120 else 1.3)
        fig.add_trace(
            go.Candlestick(
                x=dates,
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                increasing={"line": {"color": up_col, "width": candle_width}, "fillcolor": up_col},
                decreasing={"line": {"color": down_col, "width": candle_width}, "fillcolor": down_col},
                whiskerwidth=0.25,
                text=candle_hover,
                hoverinfo="text",
                name=ticker,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        if len(df) >= 9:
            ema9 = df["close"].ewm(span=9, adjust=False).mean()
            ema20 = df["close"].ewm(span=20, adjust=False).mean()
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=ema9,
                    mode="lines",
                    name="EMA 9",
                    line={"color": "#f59e0b", "width": 1.3},
                    hovertemplate="EMA 9: %{y:,.0f} đ<extra></extra>",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=ema20,
                    mode="lines",
                    name="EMA 20",
                    line={"color": "#38bdf8", "width": 1.3},
                    hovertemplate="EMA 20: %{y:,.0f} đ<extra></extra>",
                ),
                row=1,
                col=1,
            )
        if len(df) > 0:
            last_close = float(df["close"].iloc[-1])
            first_open = float(df["open"].iloc[0])
            live_col = up_col if last_close >= first_open else down_col
            fig.add_hline(y=last_close, line_dash="dash", line_color=live_col, line_width=1.0, opacity=0.75, row=1, col=1)
            fig.add_annotation(
                x=1.005,
                xref="paper",
                y=last_close,
                yref="y",
                text=f"<b>{last_close:,.0f}</b>",
                showarrow=False,
                xanchor="left",
                font={"color": "#ffffff", "size": 10.5},
                bgcolor=live_col,
                borderpad=3,
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df["close"],
                mode="lines",
                name="Đóng cửa",
                line={"color": cfg["accent"], "width": 2.2},
                fill="tozeroy",
                fillcolor=cfg["accent_fill"],
                customdata=list(zip(date_labels, [format_vnd(value) for value in df["close"]])),
                hovertemplate="%{customdata[0]}<br>Đóng cửa: %{customdata[1]}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    volume_colors = ["#089981" if close >= open_price else "#f23645" for open_price, close in zip(df["open"], df["close"])]
    fig.add_trace(
        go.Bar(
            x=dates,
            y=df["volume"],
            marker={"color": volume_colors, "line": {"width": 0}},
            opacity=0.42,
            name="Khối lượng",
            showlegend=False,
            customdata=list(zip(date_labels, [format_volume(value) for value in df["volume"]])),
            hovertemplate="%{customdata[0]}<br>Khối lượng: %{customdata[1]}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    spike_col = "rgba(71,85,105,0.42)" if theme == "light" else "rgba(148,163,184,0.48)"
    fig.update_layout(
        **_base_layout(cfg),
        xaxis_rangeslider_visible=False,
        dragmode="pan",
        uirevision=f"{ticker}-{chart_type}-{intraday}-{theme}-{visible_sessions}",
        hovermode="x",
        showlegend=chart_type == "candlestick",
        legend={
            "orientation": "h",
            "x": 0.01,
            "y": 0.99,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": cfg["muted"]},
        },
        bargap=0.25,
        margin={"l": 4, "r": 72, "t": 14, "b": 34},
        height=475,
    )
    fig.update_xaxes(
        type="date",
        rangebreaks=(
            [{"bounds": [11.5, 13.0], "pattern": "hour"}]
            if intraday
            else [{"bounds": ["sat", "mon"]}]
        ),
        showgrid=False,
        showline=False,
        zeroline=False,
        fixedrange=False,
        tickformat="%H:%M" if intraday else ("%m/%Y" if visible_sessions is None else "%d/%m"),
        hoverformat="%d/%m/%Y %H:%M" if intraday else "%d/%m/%Y",
        tickfont={"color": cfg["muted"], "size": 12},
        nticks=7,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=spike_col,
        spikethickness=1,
        spikedash="dash",
    )
    fig.update_yaxes(
        side="right",
        gridcolor=cfg["gridcolor"],
        gridwidth=1,
        zeroline=False,
        showline=False,
        tickfont={"color": cfg["muted"], "size": 12},
    )
    fig.update_yaxes(
        tickformat=",.0f",
        nticks=5,
        fixedrange=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=spike_col,
        spikethickness=1,
        spikedash="dash",
        row=1,
        col=1,
    )
    fig.update_yaxes(tickformat="~s", nticks=3, rangemode="tozero", showgrid=False, fixedrange=True, row=2, col=1)
    if not intraday and visible_sessions is not None and len(df) > 10:
        slider_bg = "rgba(15, 23, 42, 0.04)" if theme == "light" else "rgba(15, 23, 42, 0.35)"
        slider_bd = "rgba(15, 23, 42, 0.12)" if theme == "light" else "rgba(148, 163, 184, 0.22)"
        fig.update_xaxes(
            rangeslider={"visible": True, "thickness": 0.07, "bgcolor": slider_bg, "bordercolor": slider_bd, "borderwidth": 1},
            row=2,
            col=1,
        )

    if not df.empty:
        view_df = df.tail(visible_sessions) if (not intraday and visible_sessions and 0 < visible_sessions < len(df)) else df
        if not intraday and visible_sessions and 0 < visible_sessions < len(df):
            x_start = dates.iloc[-visible_sessions]
            x_end = dates.iloc[-1] + pd.Timedelta(days=1)
            fig.update_xaxes(range=[x_start, x_end])
        low = float(view_df["low"].min() if chart_type == "candlestick" else view_df["close"].min())
        high = float(view_df["high"].max() if chart_type == "candlestick" else view_df["close"].max())
        if isfinite(low) and isfinite(high):
            pad = max((high - low) * 0.12, abs(low) * 0.012, 1.0)
            fig.update_yaxes(range=[max(0.0, low - pad), high + pad], row=1, col=1)
        last_close = float(df["close"].iloc[-1])
        if isfinite(last_close):
            fig.add_hline(
                y=last_close,
                line={"color": cfg["accent"], "width": 1, "dash": "dot"},
                opacity=0.55,
                row=1,
                col=1,
            )
            fig.add_annotation(
                x=1.006,
                xref="paper",
                y=last_close,
                yref="y",
                text=format_vnd(last_close).replace(" ₫", ""),
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                bgcolor=cfg["accent"],
                borderpad=5,
                font={"color": "#FFFFFF" if theme == "light" else "#09251B", "size": 12},
            )
    return fig


def build_metrics_bar_chart(df_metrics: pd.DataFrame, metric_key: str = "f1_score", theme: str = "light") -> go.Figure:
    """Compare supplied model metrics on a shared zero-based horizontal scale."""
    cfg = _theme_layout(theme)
    metric_labels = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Acc",
        "macro_f1": "Macro-F1",
        "selective_accuracy": "Acc chọn lọc",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
        "roc_auc": "ROC-AUC",
    }
    model_names = df_metrics["model"].tolist()
    short_names = [_short_model_name(name) for name in model_names]
    pct_keys = {"accuracy", "balanced_accuracy", "selective_accuracy", "precision", "recall"}
    fig = go.Figure()
    keys = list(metric_labels) if metric_key == "all" else [metric_key]
    for index, key in enumerate(keys):
        if key not in df_metrics.columns:
            continue
        values = df_metrics[key]
        labels = [format_prob_vi(value) if key in pct_keys else format_ratio_vi(value, 3) for value in values]
        fig.add_trace(
            go.Bar(
                x=values,
                y=short_names,
                orientation="h",
                name=metric_labels.get(key, key),
                marker={
                    "color": cfg["series"][index % len(cfg["series"])],
                    "line": {"width": 0},
                    "cornerradius": 5,
                },
                width=0.48 if metric_key != "all" else None,
                text=labels,
                textposition="outside" if metric_key != "all" else "none",
                textfont={"size": 12, "color": cfg["font"]["color"]},
                customdata=list(zip(model_names, labels)),
                hovertemplate="%{customdata[0]}<br>" + metric_labels.get(key, key) + ": %{customdata[1]}<extra></extra>",
                cliponaxis=False,
            )
        )
    fig.update_layout(
        **_base_layout(cfg),
        barmode="group",
        bargap=0.45,
        showlegend=metric_key == "all",
        xaxis={
            "range": [0, 1.12],
            "tickvals": [0, 0.25, 0.5, 0.75, 1],
            "tickformat": ".0%" if metric_key in pct_keys else ".2f",
            "gridcolor": cfg["gridcolor"],
            "zeroline": False,
            "tickfont": {"color": cfg["muted"], "size": 12},
            "fixedrange": True,
        },
        yaxis={
            "categoryorder": "array",
            "categoryarray": short_names,
            "autorange": "reversed",
            "showgrid": False,
            "zeroline": False,
            "fixedrange": True,
            "tickfont": {"color": cfg["font"]["color"], "size": 12},
        },
        legend={"orientation": "h", "y": -0.15, "font": {"size": 12}},
        margin={"l": 44, "r": 36, "t": 8, "b": 34 if metric_key != "all" else 60},
        height=260 if metric_key != "all" else 360,
    )
    return fig


def build_confusion_matrix_chart(cm: list[list[int]], model_name: str, theme: str = "light") -> go.Figure:
    """Display actual versus predicted classes with readable count annotations."""
    cfg = _theme_layout(theme)
    labels = ["Giảm/đứng giá", "Tăng"]
    largest = max((value for row in cm for value in row), default=0)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            zmin=0,
            zmax=max(largest, 1),
            colorscale=[[0, cfg["heat_low"]], [1, cfg["heat_high"]]],
            showscale=False,
            xgap=5,
            ygap=5,
            hovertemplate="Thực tế: %{y}<br>Dự báo: %{x}<br>Số phiên: %{z}<extra>" + model_name + "</extra>",
        )
    )
    for row_index, row in enumerate(cm):
        for column_index, value in enumerate(row):
            fig.add_annotation(
                x=labels[column_index],
                y=labels[row_index],
                text=f"<b>{value}</b>",
                showarrow=False,
                font={"size": 24, "color": "#FFFFFF" if largest and value / largest > 0.65 else cfg["font"]["color"]},
            )
    fig.update_layout(
        **_base_layout(cfg),
        xaxis={
            "title": {"text": "Dự báo", "font": {"size": 12, "color": cfg["muted"]}, "standoff": 12},
            "showgrid": False,
            "zeroline": False,
            "fixedrange": True,
            "tickfont": {"size": 12},
        },
        yaxis={
            "title": {"text": "Thực tế", "font": {"size": 12, "color": cfg["muted"]}, "standoff": 8},
            "autorange": "reversed",
            "showgrid": False,
            "zeroline": False,
            "fixedrange": True,
            "tickfont": {"size": 12},
        },
        margin={"l": 116, "r": 8, "t": 8, "b": 58},
        height=320,
    )
    return fig


def build_roc_curve_chart(roc_curves: dict[str, dict[str, Any]], theme: str = "light") -> go.Figure:
    """Show supplied ROC points and AUC values, plus the chance reference."""
    cfg = _theme_layout(theme)
    fig = go.Figure()
    for index, (model_name, curve) in enumerate(roc_curves.items()):
        auc_value = curve.get("roc_auc") if curve.get("roc_auc") is not None else curve.get("auc")
        short_name = _short_model_name(model_name)
        label = f"{short_name} · {format_ratio_vi(auc_value, 3)}" if auc_value is not None else short_name
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=label,
                line={"width": 2, "color": cfg["series"][index % len(cfg["series"])]},
                hovertemplate=model_name + "<br>FPR: %{x:.2f}<br>TPR: %{y:.2f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Ngẫu nhiên · 0,500",
            line={"dash": "dot", "color": cfg["muted"], "width": 1},
            hoverinfo="skip",
        )
    )
    axis_style = {
        "range": [0, 1.01],
        "tickvals": [0, 0.25, 0.5, 0.75, 1],
        "tickformat": ".0%",
        "gridcolor": cfg["gridcolor"],
        "zeroline": False,
        "fixedrange": True,
        "tickfont": {"color": cfg["muted"], "size": 12},
    }
    fig.update_layout(
        **_base_layout(cfg),
        xaxis={**axis_style, "title": {"text": "Tỷ lệ dương giả (FPR)", "font": {"size": 12}, "standoff": 8}},
        yaxis={**axis_style, "title": {"text": "Tỷ lệ dương thật (TPR)", "font": {"size": 12}, "standoff": 8}},
        legend={
            "orientation": "h",
            "y": -0.24,
            "x": 0,
            "font": {"size": 11, "color": cfg["muted"]},
            "tracegroupgap": 3,
        },
        margin={"l": 58, "r": 12, "t": 8, "b": 88},
        height=320,
    )
    return fig
