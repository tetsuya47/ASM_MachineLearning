"""Vietnamese formatting, AG Grid localization/styling, and CSV export helpers."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

AG_GRID_LOCALE_VI: dict[str, str] = {
    "page": "Trang",
    "more": "Thêm",
    "to": "đến",
    "of": "của",
    "next": "Sau",
    "last": "Cuối",
    "first": "Đầu",
    "previous": "Trước",
    "loadingOoo": "Đang tải...",
    "noRowsToShow": "Không có dữ liệu",
    "pageSizeSelectorLabel": "Số dòng/trang:",
    "searchOoo": "Tìm kiếm...",
    "filterOoo": "Lọc...",
}

TREND_CELL_STYLE: dict[str, Any] = {
    "styleConditions": [
        {
            "condition": "params.value && (params.value.includes('Tăng') || params.value.startsWith('+'))",
            "style": {"color": "var(--asm-up)", "fontWeight": "600"},
        },
        {
            "condition": "params.value && (params.value.includes('Giảm') || params.value.startsWith('-'))",
            "style": {"color": "var(--asm-down)", "fontWeight": "600"},
        },
        {
            "condition": "params.value && params.value.includes('Đứng giá')",
            "style": {"color": "var(--asm-muted)", "fontWeight": "500"},
        },
    ]
}

MATCH_CELL_STYLE: dict[str, Any] = {
    "styleConditions": [
        {"condition": "params.value === 'Khớp'", "style": {"color": "var(--asm-up)", "fontWeight": "600"}},
        {"condition": "params.value === 'Lệch'", "style": {"color": "var(--asm-down)", "fontWeight": "600"}},
    ]
}


def ag_grid_theme_class(theme: str | None) -> str:
    """Return consistent AG Grid class; colors are driven by theme CSS tokens on #app-root."""
    return "asm-ag-grid"


def ag_grid_options(
    pagination: bool = True,
    page_size: int = 10,
    row_selection: str | None = None,
    auto_height: bool = False,
) -> dict[str, Any]:
    """Return consistent AG Grid v33 options using native Theming API and Vietnamese locale."""
    opts: dict[str, Any] = {
        "localeText": AG_GRID_LOCALE_VI,
        "rowHeight": 48,
        "headerHeight": 46,
        "theme": {
            "function": "themeQuartz.withParams({backgroundColor:'var(--asm-surface)',"
            "foregroundColor:'var(--asm-text)',headerBackgroundColor:'var(--asm-surface-alt)',"
            "headerTextColor:'var(--asm-muted)',borderColor:'var(--asm-border)',"
            "accentColor:'var(--asm-accent)',fontFamily:'Segoe UI, sans-serif',fontSize:13,"
            "rowHeight:48,headerHeight:46,wrapperBorder:false,columnBorder:false,rowBorder:true})"
        },
        "animateRows": False,
    }
    if auto_height:
        opts["domLayout"] = "autoHeight"
    if pagination:
        opts["pagination"] = True
        opts["paginationPageSize"] = page_size
        opts["paginationPageSizeSelector"] = [10, 15, 20, 50]
    if row_selection:
        opts["rowSelection"] = {
            "mode": "multiRow" if row_selection in {"multiple", "multiRow"} else "singleRow",
            "checkboxes": False,
            "enableClickSelection": True,
        }
    return opts


def grid_value_formatter(kind: str) -> dict[str, str]:
    """Static display expressions; keep raw grid values numeric for sorting/filtering."""
    expressions = {
        "vnd": "params.value == null ? '—' : Number(params.value).toLocaleString('vi-VN', {maximumFractionDigits:0}) + ' ₫'",
        "date": "params.value ? String(params.value).slice(0,10).split('-').reverse().join('/') : '—'",
        "volume": "params.value == null ? '—' : (params.value >= 1000000 ? (params.value/1000000).toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:2})+' tr cp' : params.value >= 1000 ? (params.value/1000).toLocaleString('vi-VN',{maximumFractionDigits:1})+' nghìn cp' : Number(params.value).toLocaleString('vi-VN')+' cp')",
        "change": "params.value == null ? '—' : (params.value > 0 ? '+' : '')+Number(params.value).toLocaleString('vi-VN',{maximumFractionDigits:0})+' ('+(params.data.change_pct > 0 ? '+' : '')+Number(params.data.change_pct).toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:2})+'%)'",
        "percent": "params.value == null ? '—' : (params.value > 0 ? '+' : '')+Number(params.value).toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:2})+'%'",
    }
    return {"function": expressions[kind]}


def _vi_num(value: float, decimals: int = 0) -> str:
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def format_date_vi(value: str | None) -> str:
    """Format ISO date YYYY-MM-DD (or timestamp prefix) to DD/MM/YYYY."""
    if not value or value == "—":
        return "—"
    raw = str(value).strip()
    date_part = raw[:10]
    try:
        dt = datetime.strptime(date_part, "%Y-%m-%d")
        suffix = raw[10:]
        return f"{dt.strftime('%d/%m/%Y')}{suffix}"
    except ValueError:
        return raw


def format_datetime_vi(value: str | None) -> str:
    """Format timestamp to 'dd/mm/yyyy HH:mm' in Asia/Ho_Chi_Minh display style."""
    if not value or value == "—":
        return "—"
    raw = str(value).strip()
    date_part = raw[:10]
    time_part = raw[11:16] if len(raw) >= 16 and raw[10] in {" ", "T"} else ""
    try:
        dt = datetime.strptime(date_part, "%Y-%m-%d")
        base = dt.strftime("%d/%m/%Y")
        return f"{base} {time_part}" if time_part else base
    except ValueError:
        return raw


def format_prob_vi(prob: float | None) -> str:
    """Format probability in [0, 1] as Vietnamese percentage with 2 decimals (e.g. 59,35%)."""
    if prob is None:
        return "—"
    return f"{_vi_num(float(prob) * 100.0, 2)}%"


def format_ratio_vi(value: float | None, decimals: int = 3) -> str:
    """Format metric ratio with comma decimal separator (e.g. 0,650)."""
    if value is None:
        return "—"
    return _vi_num(float(value), decimals)


def format_vnd(value: float | int | None) -> str:
    """Format VND price with Vietnamese dot thousands separator (e.g. 33.150 ₫)."""
    if value is None:
        return "—"
    return f"{_vi_num(float(value), 0)} ₫"


def format_index(value: float | int | None) -> str:
    """Format market index points in Vietnamese format (e.g. 1.460,16)."""
    if value is None:
        return "—"
    return _vi_num(float(value), 2)


def format_volume(value: float | int | None) -> str:
    """Format trading volume in Vietnamese units (triệu cp / nghìn cp / cp)."""
    if value is None:
        return "—"
    val = float(value)
    if val >= 1_000_000:
        return f"{_vi_num(val / 1_000_000, 2)} triệu cp"
    if val >= 1_000:
        return f"{_vi_num(val / 1_000, 1)} nghìn cp"
    return f"{_vi_num(val, 0)} cp"


def format_change(change: float | None, change_pct: float | None, is_index: bool = False) -> str:
    """Format signed price/index change and percentage in Vietnamese format."""
    if change is None or change_pct is None:
        return "—"
    sign = "+" if change > 0 else ""
    val_str = f"{sign}{_vi_num(float(change), 2 if is_index else 0)}"
    pct_str = f"{sign}{_vi_num(float(change_pct), 2)}%"
    return f"{val_str} ({pct_str})"


def trend_label_and_color(change: float | None) -> tuple[str, str]:
    """Return Vietnamese status text and hex color for a numeric change."""
    if change is None:
        return "Thiếu dữ liệu", "var(--asm-muted)"
    if change > 0:
        return "Tăng", "var(--asm-up)"
    if change < 0:
        return "Giảm", "var(--asm-down)"
    return "Đứng giá", "var(--asm-flat)"


def prediction_label_text(label: int | None) -> str:
    """Map binary target label (1 or 0) to Vietnamese label."""
    if label == 1:
        return "Tăng"
    if label == 0:
        return "Giảm/đứng giá"
    return "Chưa đối chiếu"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Encode DataFrame to UTF-8-SIG CSV bytes for Excel-friendly download."""
    return df.to_csv(index=False).encode("utf-8-sig")
