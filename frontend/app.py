"""ASM Stock Insight — daily equities analysis workspace."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, dcc, html
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from frontend.services import get_market_service
from frontend.services.base import TARGET_TICKERS
from frontend.utils.formatters import format_date_vi, format_index
from frontend.components.accounts import icon as account_icon
from frontend.services.account_service import current_user

# All styles are local assets, including the existing Bootstrap dependency.
app = dash.Dash(__name__, use_pages=True, pages_folder="pages",
                suppress_callback_exceptions=True, title="ASM Stock Insight · Phân tích cổ phiếu", update_title=None)
server = app.server
app.index_string = app.index_string.replace("<html>", '<html lang="vi">').replace("{%favicon%}", '<link rel="icon" type="image/svg+xml" href="/assets/mark.svg">')
app.index_string = app.index_string.replace("{%metas%}", '''{%metas%}
<meta name="theme-color" content="#ffffff">
<script>try{if(localStorage.getItem('asm-appearance-version')!=='2'){localStorage.setItem('theme-store','"light"');localStorage.setItem('asm-appearance-version','2')}}catch(e){}</script>''')
_TOP_NAV = [
    ("Thị trường", "/", "market"),
    ("Bảng giá", "/bang-gia", "market"),
    ("Phân tích cổ phiếu", "/phan-tich", "chart"),
    ("Quản lý vốn", "/quan-ly-von", "layers"),
    ("Dữ liệu & dự án", "/du-lieu", "layers"),
]
_SEARCH_OPTIONS = [{"label": f"{m['ticker']} · {m['name']}", "value": m["ticker"]} for m in TARGET_TICKERS]
_INDEX_LABELS = {"VNINDEX": "VN-INDEX", "VN30": "VN30", "VN100": "VN100", "HNXINDEX": "HNX-INDEX", "HNX30": "HNX30", "HNXUPCOMINDEX": "UPCOM"}


def _icon(name):
    return html.Span(className=f"ui-icon icon-{name}", **{"aria-hidden": "true"})


def _nav_links(prefix):
    return [dcc.Link([_icon(icon), html.Span(label)], href=href,
                     id={"type": f"{prefix}-nav-link", "href": href}, className="asm-top-link")
            for label, href, icon in _TOP_NAV]


def _is_market_open_now() -> bool:
    try:
        service, _ = get_market_service()
        return bool(service.get_health().get("is_market_open", False))
    except Exception:
        return False


def _build_layout():
    _, config = get_market_service()
    if config.data_source == "dnse":
        mode_label = "Dữ liệu thực DNSE (Real-time)"
        badge_text = "DNSE Live"
    elif config.use_mock:
        mode_label = "Dữ liệu minh họa"
        badge_text = "Bản demo"
    else:
        mode_label = "Dữ liệu từ API"
        badge_text = "API"
    brand = dcc.Link([
        html.Img(src="/assets/mark.svg", alt="", className="brand-mark"),
        html.Div([html.Span(["Stock", html.Span("Insight", className="brand-light")], className="brand-name"),
                  html.Span("by ASM", className="brand-caption")]),
    ], href="/", className="asm-brand")
    drawer = dbc.Offcanvas([
        html.Div(_nav_links("drawer"), className="drawer-links"),
        dcc.Link("Tài khoản", href="/tai-khoan", className="v3-drawer-account"),
        html.Div(id="drawer-admin-link"),
        html.Div("Dữ liệu rõ ràng. Góc nhìn có cơ sở.", className="drawer-caption"),
    ], id="mobile-drawer", title="StockInsight", is_open=False, placement="start", className="asm-mobile-drawer")
    header = html.Header(html.Div([
        html.Div([
            html.Button(_icon("menu"), id="mobile-menu-toggle", className="asm-menu-toggle", title="Mở điều hướng", **{"aria-label": "Mở điều hướng"}),
            brand,
            html.Nav(_nav_links("top"), className="asm-desktop-nav", **{"aria-label": "Điều hướng chính"}),
        ], className="nav-left"),
        html.Div([
            html.Div([
                _icon("search"),
                dcc.Dropdown(id="global-ticker-jump", options=_SEARCH_OPTIONS, placeholder="Tìm mã cổ phiếu…", clearable=True),
                html.Kbd("Ctrl K", className="search-shortcut"),
            ], className="asm-global-search", role="search"),
            html.Span([html.Span(className="status-dot"), html.Span(badge_text, id="header-mode-label")], id="header-mode-badge", className="asm-mode-pill", title=mode_label),
            html.Button(_icon("moon"), id="theme-toggle-btn-desktop", className="asm-icon-button", title="Đổi giao diện sáng / tối", **{"aria-label": "Chuyển giao diện sáng tối"}),
            html.Button(_icon("moon"), id="theme-toggle-btn", className="asm-mobile-theme", title="Đổi giao diện sáng / tối", **{"aria-label": "Chuyển giao diện sáng tối"}),
            html.Div(id="header-account", className="v3-header-account"),
        ], className="nav-tools"),
    ], className="asm-navbar-inner"), className="asm-navbar")
    return html.Div(id="app-root", className="asm-shell asm-theme-light", children=[
        dcc.Location(id="url", refresh="callback-nav"),
        dcc.Store(id="theme-store", storage_type="local", data="light"),
        dcc.Store(id="watchlist-store", storage_type="local", data=["HPG", "VCB", "VIC"]),
        dcc.Store(id="selected-ticker-store", storage_type="session", data="HPG"),
        dcc.Store(id="analysis-tab-store", storage_type="session", data="tab-overview"),
        dcc.Store(id="prediction-history-store", storage_type="local", data=[]),
        dcc.Store(id="auth-refresh-store", storage_type="memory", data=0),
        dcc.Store(id="live-data-tick-store", storage_type="memory", data=0),
        dcc.Interval(id="realtime-refresh-interval", interval=10_000, n_intervals=0, disabled=not _is_market_open_now()),
        html.A("Chuyển đến nội dung", href="#main-content", className="skip-link"),
        drawer, header,
        html.Div(id="account-global-feedback", role="status", **{"aria-live": "polite"}),
        html.Div([html.Div([
        html.Section([
            html.Div([html.Span(className="tiny-dot"), html.Span("Thị trường", className="tape-caption")], className="tape-label"),
            html.Div(id="global-market-tape", className="market-tape-items"),
        ], className="market-tape", **{"aria-label": "Chỉ số thị trường minh họa" if config.use_mock else "Chỉ số thị trường"}),
        html.Main(dash.page_container, id="main-content", className="asm-container"),
        html.Footer([
            html.Div([html.Span(className="footer-dot"), html.Span(mode_label), html.Span("·", className="footer-separator"), html.Span(id="topbar-session-info")], className="footer-status"),
            html.Span("StockInsight · Nghiên cứu cổ phiếu với Machine Learning", className="footer-wordmark"),
        ], className="asm-footer"),
        ], className="v2-main-frame")], className="v2-app-frame"),
    ])


@callback(
    Output("global-market-tape", "children"),
    Output("realtime-refresh-interval", "disabled"),
    Input("url", "pathname"),
    Input("realtime-refresh-interval", "n_intervals"),
    Input("live-data-tick-store", "data"),
)
def _market_tape(_pathname, _n_intervals, _live_tick=0):
    service, _ = get_market_service()
    try:
        market = service.get_market_latest()
        items = market.get("items", [])
        is_open = bool(market.get("is_market_open", False))
    except Exception:
        return html.Span("Chưa tải được chỉ số thị trường", className="asm-meta-label"), True
    tape = []
    for item in items:
        change = item.get("change_pct")
        trend = "positive" if (change or 0) > 0 else "negative" if (change or 0) < 0 else "neutral"
        percent = "—" if change is None else f"{change:+.2f}%".replace(".", ",")
        tape.append(html.Div([
            html.Span(_INDEX_LABELS.get(item["index_code"], item["index_code"]), className="tape-code"),
            html.Span(format_index(item.get("close")), className="tape-value"),
            html.Span(["↗ " if (change or 0) > 0 else "↘ " if (change or 0) < 0 else "— ", percent], className=f"tape-change {trend}"),
        ], className="tape-item"))
    return tape, (not is_open)


app.layout = _build_layout


@callback(
    Output("url", "pathname", allow_duplicate=True),
    Output("analysis-tab-store", "data", allow_duplicate=True),
    Input("url", "pathname"),
    prevent_initial_call="initial_duplicate",
)
def _map_legacy_routes(pathname: str | None):
    if pathname == "/thi-truong":
        return "/", dash.no_update
    if pathname == "/stock-detail":
        return "/phan-tich", "tab-history"
    if pathname == "/prediction":
        return "/phan-tich", "tab-ml"
    if pathname == "/model-comparison":
        return "/phan-tich", "tab-eval"
    if pathname == "/project-info":
        return "/du-lieu", dash.no_update
    known_paths = {p.get("path") for p in dash.page_registry.values() if p.get("path")}
    if pathname and pathname not in known_paths:
        return "/", dash.no_update
    return dash.no_update, dash.no_update


@callback(
    Output("mobile-drawer", "is_open"),
    Input("mobile-menu-toggle", "n_clicks"),
    Input("url", "pathname"),
    State("mobile-drawer", "is_open"),
    prevent_initial_call=True,
)
def _toggle_mobile_drawer(n_clicks: int | None, _pathname: str, is_open: bool):
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update
    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
    if trigger_id == "mobile-menu-toggle" and n_clicks:
        return not is_open
    if trigger_id == "url" and is_open:
        return False
    return dash.no_update


@callback(
    Output({"type": "top-nav-link", "href": ALL}, "className"),
    Output({"type": "drawer-nav-link", "href": ALL}, "className"),
    Input("url", "pathname"),
    State({"type": "top-nav-link", "href": ALL}, "id"),
    State({"type": "drawer-nav-link", "href": ALL}, "id"),
)
def _highlight_active_nav(pathname: str | None, top_ids: list[dict], drawer_ids: list[dict]):
    current = pathname or "/"
    if current == "/thi-truong":
        current = "/"
    elif current in {"/stock-detail", "/prediction", "/model-comparison"}:
        current = "/phan-tich"
    elif current == "/project-info":
        current = "/du-lieu"
    top_cls = ["asm-top-link active" if item["href"] == current else "asm-top-link" for item in top_ids]
    drawer_cls = ["asm-top-link active" if item["href"] == current else "asm-top-link" for item in drawer_ids]
    return top_cls, drawer_cls


@callback(
    Output("selected-ticker-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Output("global-ticker-jump", "value"),
    Input("global-ticker-jump", "value"),
    prevent_initial_call=True,
)
def _jump_to_stock_analysis(ticker: str | None):
    if not ticker:
        return dash.no_update, dash.no_update, dash.no_update
    return ticker, "/phan-tich", None


@callback(
    Output("theme-store", "data"),
    Input("theme-toggle-btn", "n_clicks"),
    Input("theme-toggle-btn-desktop", "n_clicks"),
    State("theme-store", "data"),
    prevent_initial_call=True,
)
def _toggle_theme(m_clicks: int | None, d_clicks: int | None, current_theme: str | None):
    if not m_clicks and not d_clicks:
        return dash.no_update
    return "dark" if (current_theme or "light") == "light" else "light"


@callback(
    Output("app-root", "className"),
    Output("theme-toggle-btn", "children"),
    Output("theme-toggle-btn-desktop", "children"),
    Input("theme-store", "data"),
)
def _apply_theme_class(theme: str | None):
    if theme == "dark":
        return "asm-shell asm-theme-dark", _icon("sun"), _icon("sun")
    return "asm-shell asm-theme-light", _icon("moon"), _icon("moon")


@callback(
    Output("topbar-session-info", "children"),
    Input("url", "pathname"),
    Input("realtime-refresh-interval", "n_intervals"),
)
def _update_topbar_session(_pathname: str, _n_intervals: int):
    service, _ = get_market_service()
    try:
        stocks = service.get_stocks()
        updated = stocks.get("updated_at")
        if updated and not stocks.get("is_mock"):
            return updated
        return f"Phiên: {format_date_vi(stocks.get('session_date'))}"
    except Exception:
        return "Phiên: Chưa tải được"


@callback(Output("header-account", "children"), Output("drawer-admin-link", "children"), Input("auth-refresh-store", "data"), Input("url", "pathname"))
def _account_menu(_refresh, _path):
    user = current_user()
    if not user:
        return dcc.Link([account_icon("user"), html.Span("Đăng nhập")], href="/dang-nhap", className="v3-login-link", title="Đăng nhập tài khoản"), None
    name = user["display_name"]
    admin_link = dcc.Link([account_icon("shield"), "Quản trị"], href="/quan-tri") if user["role"] == "admin" else None
    return html.Details([
        html.Summary([html.Span(name[:1].upper(), className="v3-avatar"), html.Span("Quản trị viên" if user["role"] == "admin" else "Tài khoản", className="v3-account-label"), html.Span("⌄", className="v3-account-chevron")], title=f"Mở menu tài khoản: {name}"),
        html.Div([
            html.Div([html.Strong(name), html.Small(user["email"])], className="v3-menu-identity"),
            dcc.Link([account_icon("user"), "Hồ sơ & theo dõi"], href="/tai-khoan"),
            admin_link,
            html.Button("Đăng xuất", type="button", **{"data-account-logout": "true"}),
        ], className="v3-account-menu"),
    ], className="v3-account-details"), dcc.Link("Quản trị", href="/quan-tri", className="v3-drawer-account") if user["role"] == "admin" else None


if __name__ == "__main__":
    import uvicorn
    from frontend.server.app import create_app
    uvicorn.run(create_app(dashboard=app), host="127.0.0.1", port=int(os.getenv("PORT", "8050")), access_log=False)
