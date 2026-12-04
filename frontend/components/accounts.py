"""Presentation helpers only: no identity, credentials or authorization logic."""
from dash import html, dcc
import dash_bootstrap_components as dbc


def icon(name):
    return html.Span(className=f"ui-icon icon-{name}", **{"aria-hidden": "true"})


def demo_notice(text=None):
    return html.Div([icon("info"), html.Div([
        html.Strong("Bản trải nghiệm giao diện"),
        html.P(text or "Chưa kết nối hệ thống tài khoản. Biểu mẫu không tạo tài khoản, gửi email hay xác thực mật khẩu.")
    ])], className="v3-demo-notice", role="note")


def field(label, field_id, *, password=False, hint=None, **kwargs):
    input_props = dict(id=field_id, type="password" if password else "text", value="",
                       className="v3-input", autoComplete="off", maxLength=128)
    input_props.update(kwargs)
    input_el = dbc.Input(**input_props)
    return html.Div([
        html.Label(label, htmlFor=field_id, className="v3-field-label"),
        html.Div([input_el, html.Button("Hiện", id={"type": "password-toggle", "field": field_id},
            type="button", className="v3-password-toggle", title=f"Hiện hoặc ẩn {label.lower()}",
            **{"aria-label": f"Hiện hoặc ẩn {label.lower()}", "aria-pressed": "false", "data-password-for": field_id})]
            if password else [input_el], className="v3-input-wrap"),
        html.Small(hint, id=f"{field_id}-hint", className="v3-field-hint") if hint else None,
    ], className="v3-field")


def feedback(field_id):
    return html.Div(id=field_id, className="v3-feedback", role="status", **{"aria-live": "polite", "aria-atomic": "true"})


def action(text, action_id, secondary=False):
    return html.Button(text, id=action_id, type="button", className="v3-button secondary" if secondary else "v3-button primary")


def empty_state(title, text, symbol="layers"):
    return html.Div([icon(symbol), html.H3(title), html.P(text)], className="v3-empty")


def demo_start(location):
    return html.Button("Trải nghiệm tài khoản demo →", type="button",
        id={"type": "demo-action", "action": "start", "location": location},
        className="v3-button secondary")


def heading(kicker, title, description):
    return html.Div([html.Span(kicker, className="v3-kicker"), html.H1(title, className="asm-page-title"),
                     html.P(description, className="asm-page-description")], className="v3-page-heading")


def access_denied():
    return html.Section([html.Span("403", className="v3-error-code"), icon("shield"),
        html.H1("Bạn chưa có quyền truy cập"), html.P("Khu vực này chỉ dành cho tài khoản được cấp quyền quản trị."),
        dcc.Link("Về trang thị trường", href="/thi-truong", className="v3-button primary"),
        dcc.Link("Đăng nhập bằng tài khoản khác", href="/dang-nhap", className="v3-back-link")], className="asm-panel v3-denied")


def table(headers, rows, empty="Chưa có dữ liệu", label="Bảng dữ liệu"):
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th(h, scope="col") for h in headers])),
        html.Tbody([html.Tr([html.Td(cell) for cell in row]) for row in rows] if rows else
                   [html.Tr(html.Td(empty, colSpan=len(headers), className="v3-table-empty"))]),
    ], className="v3-table", **{"aria-label": label}), className="v3-table-scroll", tabIndex=0)
