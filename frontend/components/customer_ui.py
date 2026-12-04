"""Customer presentation labels; sample fields never represent an investment recommendation."""
from dash import dcc, html
import dash_bootstrap_components as dbc
from frontend.components.accounts import field

EXPERIENCE = {"beginner": "Mới tìm hiểu", "intermediate": "Đã có kinh nghiệm", "experienced": "Nhiều kinh nghiệm"}
GOALS = {"learning": "Học và nghiên cứu", "long_term": "Theo dõi dài hạn", "growth": "Tìm hiểu tăng trưởng", "preservation": "Ưu tiên bảo toàn vốn"}
RISK = {"low": "Thấp", "medium": "Trung bình", "high": "Cao"}
SECTORS = ["Ngân hàng", "Bất động sản", "Thép", "Dầu khí"]


def _select(label, field_id, options, value):
    return html.Div([html.Label(label, htmlFor=field_id, className="v3-field-label"),
        dbc.Select(id=field_id, options=[{"label": text, "value": code} for code, text in options.items()], value=value)], className="v3-field")


def customer_form(customer):
    return html.Div([
        html.Div([html.Div([html.Span(customer["customer_code"], className="v3-kicker"), html.H3(customer["full_name"]),
                           html.P(f"{customer['username']} · {customer['email']}", className="asm-meta-label")]),
                  html.Span("Hồ sơ mẫu" if customer["is_sample"] else "Hồ sơ khách hàng", className="asm-status-pill")], className="asm-panel-head"),
        html.P("Thông tin mô phỏng phục vụ đồ án. Mức rủi ro và mục tiêu chỉ là trường hồ sơ mẫu, không phải đánh giá hay khuyến nghị đầu tư.", className="v5-sample-note"),
        html.Div([
            field("Họ và tên", "customer-name", value=customer["full_name"], maxLength=80),
            field("Tỉnh / thành phố", "customer-city", value=customer["city"], maxLength=80),
            field("Nghề nghiệp", "customer-occupation", value=customer["occupation"], maxLength=100),
            _select("Kinh nghiệm", "customer-experience", EXPERIENCE, customer["experience_level"]),
            _select("Mục tiêu tìm hiểu", "customer-goal", GOALS, customer["investment_goal"]),
            _select("Khẩu vị rủi ro khai báo", "customer-risk", RISK, customer["risk_tolerance"]),
        ], className="v5-form-grid"),
        html.Div([html.Label("Nhóm ngành quan tâm", htmlFor="customer-sectors", className="v3-field-label"),
            dcc.Dropdown(id="customer-sectors", options=[{"label": s, "value": s} for s in SECTORS], value=customer["interested_sectors"], multi=True)], className="v3-field"),
        html.Div([html.Label("Ghi chú quản trị", htmlFor="customer-notes", className="v3-field-label"),
            dbc.Textarea(id="customer-notes", value=customer["notes"], maxLength=500, rows=3),
            html.Small("Tối đa 500 ký tự; không hiển thị ghi chú quản trị trong hồ sơ người dùng.", className="v3-field-hint")], className="v3-field"),
        html.Div([
            html.Div([html.Span("Theo dõi hiện tại"), html.Strong(" · ".join(customer["watchlist"]) or "Chưa chọn mã")]),
            html.Div([html.Span("Dự báo đã lưu"), html.Strong(str(customer["prediction_count"]))]),
            html.Div([html.Span("Phiên đang hiệu lực"), html.Strong(str(customer["active_sessions"]))]),
        ], className="v3-data-facts v5-customer-facts"),
        html.P("Số phiên và dự báo lấy từ hoạt động thật của ứng dụng; không thêm giao dịch hay số dư giả.", className="asm-inline-note mt-3 mb-0"),
    ])


def personal_customer_card(customer):
    if not customer:
        return None
    pairs = [("Mã khách hàng", customer["customer_code"]), ("Họ và tên", customer["full_name"]), ("Địa phương", customer["city"]),
             ("Nghề nghiệp", customer["occupation"]), ("Kinh nghiệm", EXPERIENCE[customer["experience_level"]]),
             ("Mục tiêu tìm hiểu", GOALS[customer["investment_goal"]]), ("Khẩu vị rủi ro", RISK[customer["risk_tolerance"]]),
             ("Ngành quan tâm", " · ".join(customer["interested_sectors"]))]
    return html.Section([
        html.Div([html.H2("Hồ sơ khách hàng"), html.Span("Dữ liệu mẫu" if customer["is_sample"] else "Thông tin đã lưu", className="asm-status-pill")], className="asm-panel-head"),
        html.P("Hồ sơ hư cấu gắn với tài khoản này để trình diễn đồ án. Liên hệ admin để cập nhật.", className="v5-sample-note") if customer["is_sample"] else None,
        html.Dl([html.Div([html.Dt(label), html.Dd(value)]) for label, value in pairs], className="v5-profile-fields"),
    ], className="asm-panel v5-personal-customer")
