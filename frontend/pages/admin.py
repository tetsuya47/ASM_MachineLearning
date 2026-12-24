"""Protected admin screens. Every read is authorized by the account service."""
import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, clientside_callback, ClientsideFunction, dcc, html
from frontend.components.accounts import empty_state, heading, icon, table, access_denied as denied_layout
from frontend.services.account_service import accounts, current_user, session_token
from frontend.services import get_market_service
from frontend.services.base import TARGET_TICKERS, ServiceError
from frontend.utils.formatters import format_date_vi, format_datetime_vi
from frontend.components.accounts import field, feedback
from frontend.components.customer_ui import customer_form, RISK, EXPERIENCE
from urllib.parse import urlencode

dash.register_page(__name__, path="/quan-tri", name="Quản trị")


def _allowed():
    service=accounts()
    if not service:
        return False
    from frontend.server.service import AccountError
    try:
        service.require_admin(session_token())
        return True
    except AccountError:
        return False


def layout():
    return html.Div([
        heading("KHÔNG GIAN QUẢN TRỊ", "Trung tâm quản trị", "Quản lý tài khoản, dữ liệu và hoạt động của hệ thống."),
        html.Div(id="admin-access-content"),
    ],className="v3-admin-page")


@callback(Output("admin-access-content","children"),Input("url","pathname"))
def _access(path):
    if path!="/quan-tri":
        return dash.no_update
    if not _allowed():
        return denied_layout() if current_user() else html.Section([
            empty_state("Cần đăng nhập quản trị", "Đăng nhập bằng tài khoản admin để truy cập chức năng này.", "shield"),
            dcc.Link("Đăng nhập",href="/dang-nhap",className="v3-button primary")],className="asm-panel")
    return html.Div([
        html.Div([
            dbc.RadioItems(id="admin-tab",value="overview",options=[{"label":label,"value":value} for value,label in [("overview","Tổng quan"),("customers","Khách hàng"),("users","Tài khoản"),("models","Dữ liệu & mô hình"),("audit","Nhật ký thao tác")]],className="v3-admin-tabs btn-group",inputClassName="btn-check",labelClassName="btn",labelCheckedClassName="active"),
            html.Span([icon("shield"),"Đã xác thực quản trị"],className="v3-admin-connectivity"),
        ],className="v3-admin-toolbar"),
        html.Div(id="admin-content"),html.Div(id="admin-feedback",role="status",**{"aria-live":"polite"}),
        dcc.Store(id="admin-pending-action",storage_type="memory"),
        dbc.Modal([
            dbc.ModalHeader(dbc.ModalTitle("Xác nhận thay đổi tài khoản")),
            dbc.ModalBody(id="admin-confirm-copy"),
            dbc.ModalFooter([html.Button("Hủy",id="admin-cancel",type="button",className="v3-button secondary"),html.Button("Xác nhận",id="admin-confirm",type="button",className="v3-button primary")]),
        ],id="admin-confirm-modal",is_open=False,centered=True,className="v3-admin-modal"),
        dcc.Store(id="customer-edit-context",storage_type="memory"),
        dbc.Modal([
            dbc.ModalHeader(dbc.ModalTitle("Chi tiết khách hàng")),
            dbc.ModalBody([html.Div(id="customer-edit-body"),feedback("customer-edit-feedback")]),
            dbc.ModalFooter([html.Button("Hủy",id="customer-edit-cancel",type="button",className="v3-button secondary"),html.Button("Lưu hồ sơ",id="customer-edit-save",type="button",className="v3-button primary")]),
        ],id="admin-customer-modal",is_open=False,centered=True,size="lg",className="v3-admin-modal"),
        dcc.Store(id="admin-security-pending",storage_type="memory"),
        dbc.Modal([
            dbc.ModalHeader(dbc.ModalTitle(id="admin-security-title")),
            dbc.ModalBody([
                html.P(id="admin-security-copy"),
                html.Div([field("Mật khẩu mới", "admin-reset-password", password=True, autoComplete="new-password", hint="Từ 12 đến 128 ký tự. Mật khẩu mới không được gửi qua email."),
                          field("Nhập lại mật khẩu mới", "admin-reset-confirm", password=True, autoComplete="new-password")],id="admin-reset-fields"),
                feedback("admin-security-feedback"),
            ]),
            dbc.ModalFooter([html.Button("Hủy",id="admin-security-cancel",type="button",className="v3-button secondary"),html.Button("Xác nhận",id="admin-security-save",type="button",className="v3-button primary")]),
        ],id="admin-security-modal",is_open=False,centered=True,className="v3-admin-modal"),
    ])


def _overview():
    result=accounts().admin_summary(session_token())
    labels=[("Tổng tài khoản",str(result['total_users']),"Đã lưu tại máy chủ"),("Tài khoản hoạt động",str(result['active_users']),"Trạng thái đang mở"),("Dự báo đã lưu",str(result['predictions']),"Bao gồm kết quả minh họa được gắn nhãn"),("Hồ sơ khách hàng",str(result['total_customers']),f"{result['sample_customers']} hồ sơ dữ liệu mẫu")]
    return html.Div([
        html.Div([html.Div([html.Span(label),html.Strong(value),html.Small(note)],className="asm-panel v3-admin-stat") for label,value,note in labels],className="v3-admin-stats"),
        html.Section([
            html.H2("Trạng thái triển khai"),
            html.Div([html.Div([html.Strong("Tài khoản & phân quyền"),html.Small("Phiên do máy chủ quản lý, quyền được kiểm tra lại khi truy cập")]),html.Span("Đã kết nối",className="v3-status")],className="v3-connection-row"),
            html.Div([html.Div([html.Strong("Danh sách theo dõi & lịch sử cá nhân"),html.Small("Lưu riêng theo tài khoản trong cơ sở dữ liệu")]),html.Span("Đã kết nối",className="v3-status")],className="v3-connection-row"),
            html.Div([html.Div([html.Strong("Nguồn giá thực DNSE & dự báo ML"),html.Small("Giá thị trường dùng dữ liệu thực DNSE OpenAPI; dự báo ML chỉ mở khi có artifact phê duyệt")]),html.Span("DNSE Real-time",className="v3-status")],className="v3-connection-row"),
            html.P("Thống kê tài khoản là dữ liệu local. Giá cổ phiếu và chỉ số sử dụng dữ liệu thực từ DNSE OpenAPI.",className="asm-inline-note mt-3 mb-0"),
        ],className="asm-panel"),
    ])


def _users():
    return html.Section([
        html.Div([html.Div([html.H2("Quản lý người dùng"),html.P("Dữ liệu tài khoản đã lưu; mật khẩu không được hiển thị.",className="asm-meta-label mb-0")])],className="asm-panel-head"),
        html.Div([
            html.Div([html.Label("Tìm tài khoản",htmlFor="admin-user-search",className="visually-hidden"),dbc.Input(id="admin-user-search",type="search",placeholder="Tìm theo tên, email hoặc tài khoản…",maxLength=100,debounce=True)]),
            html.Div([html.Label("Trạng thái",htmlFor="admin-user-filter",className="visually-hidden"),dbc.Select(id="admin-user-filter",value="all",options=[{"label":"Tất cả trạng thái","value":"all"},{"label":"Đang hoạt động","value":"active"},{"label":"Đang khóa","value":"locked"}])]),
        ],className="v3-user-filters"),
        html.Div(id="admin-users-table"),
    ],className="asm-panel")


def _customers():
    return html.Section([
        html.Div([html.Div([html.H2("Quản lý khách hàng"),html.P("Hồ sơ được lưu trong cơ sở dữ liệu và gắn với tài khoản người dùng.",className="asm-meta-label mb-0")]),
                  html.A("Xuất CSV",id="customer-export-link",href="/api/v1/admin/customers/export",className="v3-button secondary")],className="asm-panel-head"),
        html.P("20 hồ sơ hư cấu phục vụ đồ án. Nội dung mẫu được đóng gói trong dự án; các chỉnh sửa của admin được lưu riêng trong cơ sở dữ liệu.",className="v5-sample-note"),
        html.Div([
            html.Div([html.Label("Tìm khách hàng",htmlFor="customer-search",className="visually-hidden"),dbc.Input(id="customer-search",type="search",placeholder="Tìm mã khách hàng, họ tên, tài khoản hoặc địa phương…",maxLength=100,debounce=True)]),
            html.Div([html.Label("Khẩu vị rủi ro",htmlFor="customer-risk-filter",className="visually-hidden"),dbc.Select(id="customer-risk-filter",value="all",options=[{"label":"Tất cả mức rủi ro","value":"all"}]+[{"label":label,"value":value} for value,label in RISK.items()])]),
        ],className="v3-user-filters"),
        html.Div(id="admin-customers-table"),
    ],className="asm-panel")


def _models():
    service, config = get_market_service()
    try:
        stocks = service.get_stocks()
        models = service.get_models()
    except ServiceError:
        return html.Section(empty_state("Không tải được dữ liệu", "Dịch vụ dữ liệu chưa phản hồi. Chuyển tab và thử lại sau.", "info"), className="asm-panel")
    expected = {m["ticker"] for m in TARGET_TICKERS}
    available = {r.get("ticker") for r in stocks.get("items", [])}
    missing = sorted(expected - available)
    is_mock = config.use_mock or stocks.get("is_mock")
    source_badge = "Dữ liệu minh họa" if is_mock else ("DNSE Real-time" if config.data_source == "dnse" else "Dữ liệu API")
    return html.Div([
        html.Section([
            html.Div([html.H2("Tình trạng dữ liệu thị trường"), html.Span(source_badge, className="asm-status-pill")], className="asm-panel-head"),
            html.Div([
                html.Div([html.Span("Phiên dữ liệu gần nhất"), html.Strong(format_date_vi(stocks.get("session_date")))]),
                html.Div([html.Span("Số mã có trong phản hồi"), html.Strong(f"{len(available & expected)} / {len(expected)}")]),
                html.Div([html.Span("Mã thiếu trong phản hồi"), html.Strong(", ".join(missing) or "Không có")]),
                html.Div([html.Span("Luồng real-time DNSE"), html.Strong(stocks.get("realtime_status") or "—")]),
            ], className="v3-data-facts"),
            html.P("Phạm vi phản hồi minh họa; chưa kiểm định độ mới hoặc chất lượng dữ liệu thật." if is_mock else
                   f"Nguồn: {stocks.get('data_source', 'DNSE OpenAPI')} · {stocks.get('market_session_label', '')}. {stocks.get('stale_reason') or ''}", className="asm-inline-note mt-3 mb-0"),
        ], className="asm-panel mb-4"),
        html.Section([
            html.Div([html.H2("Danh mục mô hình"), html.Span("Chỉ xem", className="asm-status-pill")], className="asm-panel-head"),
            table(["Mô hình", "Vai trò", "Phiên bản", "Trạng thái"],
                  [[r.get("name", "—"), r.get("role", "—"), r.get("version") or "Chưa có dữ liệu", r.get("status") or "Chưa có dữ liệu"]
                   for r in models.get("models", [])], label="Danh mục mô hình"),
            html.P("Giao diện không huấn luyện, phát hành hay thay đổi trạng thái mô hình.", className="asm-inline-note mt-3 mb-0"),
        ], className="asm-panel"),
    ])


def _audit():
    events=accounts().admin_audit(session_token(),limit=100)
    labels={"login":"Đăng nhập","login_failed":"Đăng nhập thất bại","logout":"Đăng xuất","register":"Đăng ký","profile_updated":"Cập nhật hồ sơ","password_changed":"Đổi mật khẩu","watchlist_updated":"Lưu danh sách","prediction_created":"Tạo dự báo","user_locked":"Khóa tài khoản","user_unlocked":"Mở khóa tài khoản","accounts_seeded":"Khởi tạo tài khoản","customer_profiles_seeded":"Nạp hồ sơ khách hàng mẫu","customer_updated":"Sửa hồ sơ khách hàng","customers_exported":"Xuất danh sách khách hàng","sessions_revoked":"Thu hồi phiên đăng nhập","admin_password_reset":"Admin đặt lại mật khẩu"}
    return html.Section([
        html.Div([html.H2("Nhật ký thao tác"),html.Span("100 sự kiện gần nhất",className="asm-status-pill")],className="asm-panel-head"),
        table(["Người thao tác","Hành động","Đối tượng","Thời gian · UTC+7","Kết quả"],[[e['actor'],labels.get(e['action'],e['action']),e['target_id'] or '—',format_datetime_vi(e['occurred_at']),e['result']] for e in events['items']],empty="Chưa có sự kiện.",label="Nhật ký hệ thống"),
        html.P(f"Tổng cộng {events['total']} sự kiện. Nhật ký được lưu tại máy chủ, không chứa mật khẩu hay cookie.",className="asm-inline-note mt-3 mb-0"),
    ],className="asm-panel")


@callback(Output("admin-content","children"),Input("admin-tab","value"),Input("auth-refresh-store","data"))
def _content(tab,_refresh):
    if not _allowed():
        return denied_layout()
    return {"overview":_overview,"customers":_customers,"users":_users,"models":_models,"audit":_audit}.get(tab,_overview)()


@callback(Output("admin-users-table","children"),Input("admin-user-search","value"),Input("admin-user-filter","value"))
def _user_table(query,status):
    if not _allowed():
        return denied_layout()
    result=accounts().admin_users(session_token(),query=query or "",status=status or "all",limit=100)
    actor=current_user()
    customer_map={c['user_id']:c['customer_code'] for c in accounts().admin_customers(session_token(),limit=1000)['items']}
    rows=[]
    for user in result['items']:
        target="active" if user['status']=='locked' else "locked"
        rows.append([html.Div([html.Strong(user['display_name']),html.Small(user['username']),html.Small(user['email'])],className="v3-user-name"),
            "Quản trị viên" if user['role']=='admin' else "Người dùng",
            html.Span("Đang khóa" if user['status']=='locked' else "Đang hoạt động",className="v3-status warning" if user['status']=='locked' else "v3-status"),
            html.Span("Tài khoản của bạn",className="asm-meta-label") if user['id']==actor['id'] else html.Div([
                html.Button("Hồ sơ",type="button",n_clicks=0,id={"type":"admin-customer-open","code":customer_map[user['id']]},className="v3-table-action") if user['id'] in customer_map else None,
                html.Button("Mở khóa" if target=='active' else "Khóa",type="button",n_clicks=0,id={"type":"admin-user-action","user":user['id'],"status":target},className="v3-table-action"),
                html.Button("Thu hồi phiên",type="button",n_clicks=0,id={"type":"admin-security-action","user":user['id'],"action":"revoke"},className="v3-table-action"),
                html.Button("Đặt lại mật khẩu",type="button",n_clicks=0,id={"type":"admin-security-action","user":user['id'],"action":"reset"},className="v3-table-action"),
            ],className="v5-account-actions")])
    return html.Div([html.P(f"Hiển thị {len(rows)} / {result['total']} tài khoản phù hợp (tối đa 100).",className="v3-sample-label"),table(["Tài khoản","Vai trò","Trạng thái","Thao tác"],rows,empty="Không có tài khoản phù hợp.",label="Quản lý tài khoản")])


@callback(Output("admin-customers-table","children"),Output("customer-export-link","href"),Input("customer-search","value"),Input("customer-risk-filter","value"))
def _customer_table(query,risk):
    if not _allowed():
        return denied_layout(),"#"
    result=accounts().admin_customers(session_token(),query=query or "",risk=risk or "all",limit=100)
    rows=[]
    for c in result['items']:
        rows.append([html.Div([html.Strong(c['customer_code']),html.Small(c['username'])],className="v3-user-name"),
            html.Div([html.Strong(c['full_name']),html.Small(c['occupation'])],className="v3-user-name"),
            c['city'],EXPERIENCE[c['experience_level']],RISK[c['risk_tolerance']],
            html.Span("Dữ liệu mẫu" if c['is_sample'] else "Đã nhập",className="asm-status-pill"),
            html.Button("Xem / sửa",type="button",n_clicks=0,id={"type":"admin-customer-open","code":c['customer_code']},className="v3-table-action")])
    return html.Div([html.P(f"{len(rows)} / {result['total']} hồ sơ phù hợp",className="v3-sample-label"),table(["Mã KH","Khách hàng","Địa phương","Kinh nghiệm","Rủi ro","Nguồn","Thao tác"],rows,empty="Không có hồ sơ phù hợp.",label="Hồ sơ khách hàng")]),"/api/v1/admin/customers/export?"+urlencode({'q':query or '', 'risk':risk or 'all'})


@callback(Output("admin-customer-modal","is_open"),Output("customer-edit-body","children"),Output("customer-edit-context","data"),Output("customer-edit-feedback","children"),
    Input({"type":"admin-customer-open","code":ALL},"n_clicks"),prevent_initial_call=True)
def _open_customer(clicks):
    trigger=dash.ctx.triggered_id
    if not any(clicks or []) or not isinstance(trigger,dict) or not _allowed():
        return (dash.no_update,)*4
    customer=accounts().admin_customer(session_token(),trigger['code'])
    return True,customer_form(customer),{'code':customer['customer_code'],'version':customer['version']},''


@callback(Output("admin-security-modal","is_open"),Output("admin-security-title","children"),Output("admin-security-copy","children"),Output("admin-reset-fields","style"),
    Output("admin-security-pending","data"),Output("admin-reset-password","value"),Output("admin-reset-confirm","value"),Output("admin-security-feedback","children"),
    Input({"type":"admin-security-action","user":ALL,"action":ALL},"n_clicks"),prevent_initial_call=True)
def _open_security(clicks):
    trigger=dash.ctx.triggered_id
    if not any(clicks or []) or not isinstance(trigger,dict) or not _allowed():
        return (dash.no_update,)*8
    user=accounts().admin_user_details(session_token(),trigger['user'])
    is_reset=trigger['action']=='reset'
    return True,('Đặt lại mật khẩu người dùng' if is_reset else 'Thu hồi phiên đăng nhập'),f"Tài khoản: {user['username']} · {user['email']}. Thao tác sẽ kết thúc mọi phiên đăng nhập của người dùng.",({} if is_reset else {'display':'none'}),dict(trigger),'','',''


clientside_callback(ClientsideFunction(namespace="asmAccount",function_name="saveCustomer"),
    Output("admin-customer-modal","is_open",allow_duplicate=True),Output("auth-refresh-store","data",allow_duplicate=True),Output("customer-edit-feedback","children",allow_duplicate=True),
    Input("customer-edit-save","n_clicks"),Input("customer-edit-cancel","n_clicks"),
    State("customer-edit-context","data"),State("customer-name","value"),State("customer-city","value"),State("customer-occupation","value"),
    State("customer-experience","value"),State("customer-goal","value"),State("customer-risk","value"),State("customer-sectors","value"),State("customer-notes","value"),prevent_initial_call=True)

clientside_callback(ClientsideFunction(namespace="asmAccount",function_name="adminSecurity"),
    Output("admin-security-modal","is_open",allow_duplicate=True),Output("auth-refresh-store","data",allow_duplicate=True),Output("admin-security-feedback","children",allow_duplicate=True),
    Output("admin-reset-password","value",allow_duplicate=True),Output("admin-reset-confirm","value",allow_duplicate=True),
    Input("admin-security-save","n_clicks"),Input("admin-security-cancel","n_clicks"),State("admin-security-pending","data"),State("admin-reset-password","value"),State("admin-reset-confirm","value"),prevent_initial_call=True)


@callback(Output("admin-confirm-modal","is_open"),Output("admin-confirm-copy","children"),Output("admin-pending-action","data"),
    Input({"type":"admin-user-action","user":ALL,"status":ALL},"n_clicks"),prevent_initial_call=True)
def _open_confirm(clicks):
    trigger=dash.ctx.triggered_id
    if not any(clicks or []) or not isinstance(trigger,dict) or not _allowed():
        return dash.no_update,dash.no_update,dash.no_update
    verb="mở khóa" if trigger['status']=='active' else "khóa"
    return True,f"Bạn muốn {verb} tài khoản này? Khóa sẽ kết thúc mọi phiên đăng nhập của tài khoản.",dict(trigger)


clientside_callback(ClientsideFunction(namespace="asmAccount",function_name="adminConfirm"),
    Output("admin-confirm-modal","is_open",allow_duplicate=True),Output("auth-refresh-store","data",allow_duplicate=True),Output("admin-feedback","children"),Output("admin-pending-action","data",allow_duplicate=True),
    Input("admin-confirm","n_clicks"),Input("admin-cancel","n_clicks"),State("admin-pending-action","data"),prevent_initial_call=True)


@callback(Output("admin-confirm-modal","className"),Output("admin-customer-modal","className"),Output("admin-security-modal","className"),Input("theme-store","data"))
def _modal_theme(theme):
    name="v3-admin-modal asm-theme-dark" if theme=="dark" else "v3-admin-modal asm-theme-light"
    return name,name,name
