"""Account screens backed by a server-owned identity and personal records."""
import dash
from dash import Input, Output, State, callback, clientside_callback, ClientsideFunction, dcc, html
from frontend.components.accounts import action, empty_state, feedback, field, heading, icon, table
from frontend.services.account_service import accounts, current_user, session_token
from frontend.services.base import TARGET_TICKERS
from frontend.components.customer_ui import personal_customer_card
from frontend.utils.formatters import format_date_vi, format_prob_vi


def _auth_frame(title, subtitle, content, mode):
    return html.Div([
        html.Aside([
            html.Span([icon("chart"), "STOCKINSIGHT / TÀI KHOẢN"], className="v3-auth-eyebrow"),
            html.H2(["Hiểu thị trường.", html.Br(), "Vững góc nhìn."]),
            html.P("Không gian riêng cho những cổ phiếu bạn quan tâm và hành trình nghiên cứu của bạn."),
            html.Div([html.Div([icon(symbol), html.Div([html.Strong(title), html.Span(text)])]) for symbol, title, text in [
                ("market", "Theo dõi có trọng tâm", "Danh sách riêng, đồng bộ theo tài khoản."),
                ("chart", "Phân tích trực quan", "Giá, khối lượng và lịch sử theo phiên."),
                ("layers", "Lưu lại hành trình", "Xem lại dự báo đã tạo trên các thiết bị.")]], className="v3-auth-benefits"),
            html.Div([html.Span(className="tiny-dot"), "Thị trường và biểu đồ luôn mở cho khách."], className="v3-auth-foot"),
        ], className="v3-auth-story"),
        html.Section([
            dcc.Link("← Trở về thị trường", href="/thi-truong", className="v3-back-link"),
            html.Div([html.Span("CHÀO MỪNG ĐẾN STOCKINSIGHT", className="v3-kicker"), html.H1(title), html.P(subtitle)], className="v3-auth-heading"),
            html.Div(content, className="v3-account-form", **{"data-form-action": f"{mode}-submit"}),
        ], className="v3-auth-card"),
    ], className="v3-auth-layout")


def login_layout(**_kwargs):
    return _auth_frame("Đăng nhập", "Tiếp tục hành trình nghiên cứu cổ phiếu của bạn.", [
        field("Email hoặc tên đăng nhập", "login-email", autoComplete="username", placeholder="admin hoặc email của bạn", maxLength=254),
        field("Mật khẩu", "login-password", password=True, autoComplete="current-password", placeholder="Nhập mật khẩu"),
        dcc.Link("Quên mật khẩu?", href="/quen-mat-khau", className="v3-form-link"),
        feedback("login-feedback"), action("Đăng nhập", "login-submit"),
        html.P(["Chưa có tài khoản? ", dcc.Link("Đăng ký", href="/dang-ky")], className="v3-form-bottom"),
        html.P("Đăng nhập thật · Dữ liệu thị trường thực DNSE (Real-time).", className="v3-field-hint mt-4"),
    ], "login")


def register_layout():
    return _auth_frame("Tạo tài khoản", "Bắt đầu với danh sách cổ phiếu của riêng bạn.", [
        field("Tên hiển thị", "register-name", autoComplete="nickname", placeholder="Tên của bạn", maxLength=60),
        field("Email", "register-email", type="email", autoComplete="email", placeholder="ban@example.com", maxLength=254),
        field("Mật khẩu", "register-password", password=True, autoComplete="new-password", hint="Từ 12 đến 128 ký tự. Có thể dùng một cụm từ dài, dễ nhớ."),
        field("Nhập lại mật khẩu", "register-confirm", password=True, autoComplete="new-password"),
        feedback("register-feedback"), action("Tạo tài khoản", "register-submit"),
        html.P("Tài khoản mới có quyền người dùng. Email chưa được xác minh vì dịch vụ gửi email chưa được cấu hình.", className="v3-field-hint mt-3"),
        html.P(["Đã có tài khoản? ", dcc.Link("Đăng nhập", href="/dang-nhap")], className="v3-form-bottom"),
    ], "register")


def forgot_layout():
    return _auth_frame("Quên mật khẩu?", "Dịch vụ gửi email khôi phục chưa được cấu hình.", [
        html.P("Nếu bạn quên mật khẩu, hãy liên hệ người quản trị dự án. Biểu mẫu bên dưới chưa gửi được email và không thay đổi mật khẩu.", className="asm-inline-note"),
        field("Email", "forgot-email", type="email", autoComplete="email", placeholder="ban@example.com", maxLength=254),
        feedback("forgot-feedback"), action("Yêu cầu khôi phục", "forgot-submit"),
        html.P(dcc.Link("← Quay lại đăng nhập", href="/dang-nhap"), className="v3-form-bottom"),
    ], "forgot")


def reset_layout(**_kwargs):
    return html.Section([icon("lock"), html.H1("Chưa thể đặt lại mật khẩu"),
        html.P("Dịch vụ khôi phục qua email chưa được cấu hình. Nếu còn đăng nhập, bạn có thể đổi mật khẩu trong hồ sơ."),
        dcc.Link("Về trang tài khoản", href="/tai-khoan", className="v3-button primary")], className="asm-panel v3-denied")


def profile_layout():
    return html.Div(id="account-body", className="v3-profile-page")


def denied_layout():
    return html.Section([html.Span("403", className="v3-error-code"), icon("shield"),
        html.H1("Bạn chưa có quyền truy cập"), html.P("Khu vực này chỉ dành cho tài khoản được cấp quyền quản trị."),
        dcc.Link("Về trang thị trường", href="/thi-truong", className="v3-button primary"),
        dcc.Link("Đăng nhập bằng tài khoản khác", href="/dang-nhap", className="v3-back-link")], className="asm-panel v3-denied")


dash.register_page(__name__, path="/dang-nhap", name="Đăng nhập", layout=login_layout)
for suffix, path, name, layout_fn in [
    ("register", "/dang-ky", "Đăng ký", register_layout), ("forgot", "/quen-mat-khau", "Quên mật khẩu", forgot_layout),
    ("reset", "/dat-lai-mat-khau", "Đặt lại mật khẩu", reset_layout), ("profile", "/tai-khoan", "Tài khoản", profile_layout),
    ("denied", "/khong-co-quyen", "Chưa có quyền truy cập", denied_layout),
]:
    dash.register_page(f"{__name__}_{suffix}", path=path, name=name, layout=layout_fn)


@callback(Output("account-body", "children"), Input("auth-refresh-store", "data"), Input("url", "pathname"))
def _profile(_refresh, path):
    if path != "/tai-khoan":
        return dash.no_update
    user = current_user()
    if not user:
        return html.Div([heading("KHÔNG GIAN CÁ NHÂN", "Góc nghiên cứu của bạn", "Đăng nhập để lưu danh sách và lịch sử dự báo theo tài khoản."),
            html.Section([icon("user"), html.H2("Đăng nhập để tiếp tục"), html.P("Bạn vẫn có thể xem thị trường và tạo dự báo với tư cách khách."),
                dcc.Link("Đăng nhập", href="/dang-nhap", className="v3-button primary")], className="asm-panel v3-guest-card")])
    service, token = accounts(), session_token()
    watched, history = service.watchlist(token), service.history(token, limit=50)
    rows = [[r.get("ticker", "—"), format_date_vi(r.get("input_session")), r.get("model_name", "—"),
             "Tăng" if r.get("predicted_label") == 1 else "Giảm/đứng giá", format_prob_vi(r.get("probability_up")),
             "Minh họa" if r.get("is_mock") else "DNSE"] for r in history["items"]]
    return html.Div([
        html.Div([heading("KHÔNG GIAN CÁ NHÂN", f"Xin chào, {user['display_name']}", "Danh sách và dự báo được lưu riêng theo tài khoản."),
                  html.Button("Đăng xuất", type="button", className="v3-button secondary", **{"data-account-logout": "true"})], className="v3-profile-heading"),
        html.Div([
            html.Section([
                html.Div([html.Span(user["display_name"][:1].upper(), className="v3-avatar large"), html.Div([html.H2("Thông tin cá nhân"),
                    html.Span(user["email"], className="asm-meta-label"), html.Small("Quản trị viên" if user["role"] == "admin" else "Người dùng", className="v3-field-hint")])], className="v3-profile-identity"),
                field("Tên hiển thị", "profile-name", value=user["display_name"], maxLength=60), feedback("profile-feedback"), action("Lưu thông tin", "profile-save"),
            ], className="asm-panel"),
            html.Section([html.Div([icon("lock"), html.H2("Mật khẩu & bảo mật")], className="v3-card-title"),
                html.P("Đổi mật khẩu sẽ kết thúc tất cả phiên đăng nhập của tài khoản.", className="asm-meta-label"),
                html.Details([html.Summary("Đổi mật khẩu"), html.Div([
                    field("Mật khẩu hiện tại", "change-current", password=True, autoComplete="current-password"),
                    field("Mật khẩu mới", "change-password", password=True, autoComplete="new-password", hint="Từ 12 đến 128 ký tự."),
                    field("Nhập lại mật khẩu mới", "change-confirm", password=True, autoComplete="new-password"),
                    feedback("change-feedback"), action("Đổi mật khẩu", "change-submit"),
                ], className="v3-account-form mt-3", **{"data-form-action": "change-submit"})], className="v3-security-details"),
            ], className="asm-panel"),
        ], className="v3-profile-grid"),
        personal_customer_card(service.my_customer(token)),
        html.Div([
            html.Section([html.Div([html.H2("Danh sách theo dõi"), html.Span(f"{len(watched)} mã", id="profile-watch-count", className="asm-status-pill")], className="asm-panel-head"),
                html.P("Được lưu tại máy chủ và dùng chung trên các thiết bị khi đăng nhập tài khoản này.", className="asm-meta-label"),
                html.Label("Chọn cổ phiếu quan tâm", htmlFor="profile-watchlist", className="v3-field-label"),
                dcc.Dropdown(id="profile-watchlist", options=[{"label": f"{m['ticker']} · {m['name']}", "value": m["ticker"]} for m in TARGET_TICKERS], value=watched, multi=True),
                action("Lưu danh sách", "profile-watch-save"), feedback("profile-watch-feedback"), dcc.Link("Mở bảng giá →", href="/thi-truong", className="v3-back-link"),
            ], className="asm-panel"),
            html.Section([html.Div([html.H2("Lịch sử dự báo của bạn"), html.Span(f"{history['total']} lần tạo", className="asm-status-pill")], className="asm-panel-head"),
                html.P("50 kết quả gần nhất. Kết quả từ dữ liệu minh họa được gắn nhãn riêng.", className="asm-meta-label"),
                table(["Mã", "Phiên cơ sở", "Mô hình", "Xu hướng", "P(Tăng)", "Nguồn"], rows, label="Lịch sử dự báo cá nhân") if rows else empty_state("Chưa có dự báo", "Dự báo tạo sau khi đăng nhập sẽ được lưu ở đây.", "chart"),
                dcc.Link("Đến trang phân tích →", href="/phan-tich", className="v3-back-link"),
            ], className="asm-panel"),
        ], className="v3-profile-data"),
    ])


for function, trigger, states, fields in [
    ("login", "login-submit", ["login-email", "login-password"], ["login-email", "login-password"]),
    ("register", "register-submit", ["register-name", "register-email", "register-password", "register-confirm"], ["register-name", "register-email", "register-password", "register-confirm"]),
    ("forgot", "forgot-submit", ["forgot-email"], ["forgot-email"]),
    ("change", "change-submit", ["change-current", "change-password", "change-confirm"], ["change-current", "change-password", "change-confirm"]),
]:
    password_fields = [f for f in fields if any(word in f for word in ("password", "confirm", "current"))]
    clientside_callback(ClientsideFunction(namespace="asmAccount", function_name=function),
        [Output(f"{function}-feedback", "children"), Output(f"{function}-feedback", "className"), *[Output(f, "invalid") for f in fields], *[Output(f, "value") for f in password_fields]],
        Input(trigger, "n_clicks"), *[State(f, "value") for f in states], prevent_initial_call=True)

clientside_callback(ClientsideFunction(namespace="asmAccount", function_name="saveProfile"),
    Output("auth-refresh-store", "data", allow_duplicate=True), Output("profile-feedback", "children"), Output("profile-feedback", "className"), Output("profile-name", "invalid"),
    Input("profile-save", "n_clicks"), State("profile-name", "value"), prevent_initial_call=True)

clientside_callback(ClientsideFunction(namespace="asmAccount", function_name="saveWatchlist"),
    Output("watchlist-store", "data", allow_duplicate=True), Output("profile-watch-feedback", "children"), Output("profile-watch-count", "children"),
    Input("profile-watch-save", "n_clicks"), State("profile-watchlist", "value"), prevent_initial_call=True)
