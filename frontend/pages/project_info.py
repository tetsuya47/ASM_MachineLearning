"""Readable project methodology and transparent data-readiness information."""
from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, callback, dcc, html

from frontend.components.ui import api_error_box
from frontend.services import get_market_service
from frontend.services.base import MARKET_INDICES, MODEL_NAMES, TARGET_TICKERS, ServiceError

dash.register_page(__name__, path="/du-lieu", name="Dữ liệu & Dự án")


def _heading(title: str, description: str = "") -> html.Div:
    return html.Div([
        html.H3(title, className="asm-section-title"),
        html.P(description, className="asm-meta-label mt-1 mb-0") if description else None,
    ], className="asm-panel-heading")


def layout() -> html.Div:
    steps = [
        ("01", "Theo dõi thị trường", "Xem bảng giá, chọn cổ phiếu và đọc diễn biến giá cùng khối lượng."),
        ("02", "Khám phá dự báo", "Tạo dự báo cho phiên giao dịch kế tiếp và tìm hiểu xác suất hai lớp."),
        ("03", "Kiểm chứng kết quả", "Đối chiếu các mô hình trên cùng bộ đánh giá để hiểu rõ hơn các chỉ số."),
    ]
    model_short = ["LR", "KNN", "DT", "RF"]
    model_desc = ["Mô hình tuyến tính", "Láng giềng gần nhất", "Cây quyết định", "Tổ hợp cây quyết định"]
    return html.Div(className="asm-project-page", children=[
        html.Div([
            html.Div([
                html.H1("Dữ liệu & phương pháp", className="asm-page-title"),
                html.P("Hiểu nguồn dữ liệu, cách đọc dự báo và phạm vi của dự án.", className="asm-page-description"),
            ]),
            dcc.Link(["Quay lại phân tích", html.Span("→")], href="/", className="v2-secondary-link"),
        ], className="v2-page-heading"),
        html.Div([
            html.Section([
                html.Span("Về ASM Stock Insight", className="v2-project-tag"),
                html.H2("Hiểu dữ liệu.\nĐọc đúng kết quả.", className="v2-project-hero-title"),
                html.P("Không gian phân tích cổ phiếu Việt Nam và tìm hiểu Machine Learning qua dữ liệu giá, dự báo xu hướng và đánh giá mô hình.", className="v2-project-hero-description"),
                dcc.Link(["Khám phá cổ phiếu", html.Span("→")], href="/", className="btn btn-primary v2-project-cta"),
                html.Div([
                    html.Div([html.Strong(str(len(TARGET_TICKERS))), html.Span("cổ phiếu nghiên cứu")]),
                    html.Div([html.Strong(str(len(MARKET_INDICES))), html.Span("chỉ số thị trường")]),
                    html.Div([html.Strong(str(len(MODEL_NAMES))), html.Span("mô hình so sánh")]),
                ], className="v2-project-facts"),
            ], className="asm-panel v2-project-story"),
            html.Div(id="pi-health-box", className="v2-project-health"),
        ], className="v2-project-hero-grid"),
        html.Section([
            _heading("Bắt đầu từ ba bước đơn giản", "Một quy trình thống nhất từ quan sát đến kiểm chứng."),
            html.Div([
                html.Div([
                    html.Span(number, className="v2-step-number"),
                    html.Div([html.H3(title), html.P(body)]),
                ], className="v2-project-step")
                for number, title, body in steps
            ], className="v2-project-steps"),
        ], className="v2-project-workflow-section"),
        html.Div([
            html.Section([
                _heading("Dự báo điều gì?", "Phân loại xu hướng giá đóng cửa của một phiên giao dịch kế tiếp."),
                html.Div([
                    html.Div([
                        html.Span("↗", className="v2-class-icon is-up", **{"aria-hidden": "true"}),
                        html.Div([html.Strong("Tăng"), html.P("Giá đóng cửa phiên kế tiếp cao hơn phiên làm cơ sở.")]),
                        html.Span("Nhãn 1", className="v2-subtle-badge"),
                    ], className="v2-project-class"),
                    html.Div([
                        html.Span("↘", className="v2-class-icon is-down", **{"aria-hidden": "true"}),
                        html.Div([html.Strong("Giảm hoặc đứng giá"), html.P("Giá đóng cửa phiên kế tiếp thấp hơn hoặc bằng phiên làm cơ sở.")]),
                        html.Span("Nhãn 0", className="v2-subtle-badge"),
                    ], className="v2-project-class"),
                ]),
                html.Div("Xác suất là ước tính cho từng lớp, không phải độ chính xác hay mức giá dự kiến. Phiên kế tiếp được tính theo lịch giao dịch.", className="v2-information-note"),
            ], className="asm-panel"),
            html.Section([
                _heading("Bốn cách tiếp cận", "Các mô hình cùng giải quyết một bài toán phân loại."),
                html.Div([
                    html.Div([
                        html.Span(short, className="v2-model-initial"),
                        html.Div([html.Strong(name), html.Small(desc)]),
                    ], className="v2-project-model-row")
                    for short, name, desc in zip(model_short, MODEL_NAMES, model_desc)
                ], className="v2-project-model-list"),
                html.P("So sánh chỉ có ý nghĩa khi dùng cùng tập dữ liệu, thời gian và điều kiện đánh giá.", className="asm-panel-footnote"),
            ], className="asm-panel"),
        ], className="asm-project-grid"),
        html.Div([
            html.Section([
                _heading("Danh mục nghiên cứu", "Tập trung vào 10 cổ phiếu trong cấu hình dự án."),
                html.Div([
                    html.Span(item["ticker"], title=item["name"], className="asm-universe-chip")
                    for item in TARGET_TICKERS
                ], className="asm-universe-chips"),
                html.Div("Chỉ số bổ trợ", className="v2-field-label"),
                html.P(" · ".join(MARKET_INDICES), className="asm-index-list"),
                html.Div("Mục tiêu lịch sử là 5 năm. Độ phủ và quyền sử dụng nguồn dữ liệu chính thức cần được xác minh khi triển khai.", className="v2-information-note"),
            ], className="asm-panel"),
            html.Section([
                _heading("Trạng thái triển khai", "Phân biệt tính năng giao diện và hệ thống dữ liệu phía sau."),
                html.Div([
                    html.Div([
                        html.Span(className="asm-progress-dot is-up"),
                        html.Div([html.Strong("Cấu hình danh mục"), html.P("Bản giao diện độc lập đã có cấu hình danh mục; pipeline dữ liệu được phát triển riêng.")]),
                        html.Span("Đã có", className="asm-progress-status is-up"),
                    ], className="asm-project-progress-row"),
                    html.Div([
                        html.Span(className="asm-progress-dot is-warning"),
                        html.Div([html.Strong("Dữ liệu lịch sử chính thức"), html.P("Cần xác minh nguồn cung cấp và độ phủ 5 năm.")]),
                        html.Span("Cần xác minh", className="asm-progress-status is-warning"),
                    ], className="asm-project-progress-row"),
                    html.Div([
                        html.Span(className="asm-progress-dot is-up"),
                        html.Div([html.Strong("Tài khoản & quản trị"), html.P("Đăng nhập, phân quyền và lưu dữ liệu cá nhân đã có trong ứng dụng local.")]),
                        html.Span("Đã triển khai", className="asm-progress-status is-up"),
                    ], className="asm-project-progress-row"),
                    html.Div([
                        html.Span(className="asm-progress-dot"),
                        html.Div([html.Strong("Mô hình & API dự báo"), html.P("Chưa triển khai pipeline huấn luyện và máy chủ dự báo trong bản source này.")]),
                        html.Span("Chưa triển khai", className="asm-progress-status"),
                    ], className="asm-project-progress-row"),
                ]),
            ], className="asm-panel"),
        ], className="asm-project-grid"),
        dbc.Accordion([
            dbc.AccordionItem([
                html.P("Cấu hình frontend: USE_MOCK (mặc định true) và API_BASE_URL. Chế độ API không tự chuyển sang dữ liệu giả lập khi có lỗi."),
                html.P("Danh mục lấy từ frontend/configs/universe.json. Bài toán: phân loại xu hướng giá đóng cửa phiên kế tiếp."),
                html.P("Hợp đồng dự kiến: GET /api/v1/stocks, /stocks/{ticker}, /market/latest; POST /api/v1/predictions; GET /predictions/history, /models, /metrics, /health."),
                html.P("Đơn vị giá: VND. Khối lượng: cổ phiếu. Múi giờ: Asia/Ho_Chi_Minh. Intraday, tin tức NLP và stacking thuộc phạm vi mở rộng.", className="mb-0"),
            ], title="Thông tin kỹ thuật & tích hợp"),
        ], start_collapsed=True, className="asm-technical-accordion"),
    ])


@callback(Output("pi-health-box", "children"), Input("url", "pathname"), Input({"type": "retry-btn", "page": ALL}, "n_clicks"))
def _render_health(pathname, _retry):
    if pathname not in {"/du-lieu", "/project-info"}:
        return dash.no_update
    service, config = get_market_service()
    if config.use_mock:
        return html.Section([
            html.Div([html.Span(className="asm-status-dot"), "Dữ liệu minh họa"], className="v2-demo-status"),
            html.H3("Tự do khám phá giao diện", className="v2-health-title"),
            html.P("Bạn đang xem dữ liệu giả lập để trải nghiệm biểu đồ, dự báo và các công cụ phân tích.", className="v2-health-description"),
            html.Div([
                html.Div([html.Span("Giá & khối lượng"), html.Strong("Minh họa theo phiên")]),
                html.Div([html.Span("Dự báo xu hướng"), html.Strong("Chưa chạy mô hình thực")]),
                html.Div([html.Span("Đánh giá mô hình"), html.Strong("Bộ minh họa HPG")]),
            ], className="asm-data-provenance"),
            html.P("Dữ liệu và kết quả ở chế độ này không đại diện thị trường thực.", className="asm-panel-footnote"),
        ], className="asm-panel v2-health-panel")
    try:
        health = service.get_health()
    except ServiceError as exc:
        return html.Section([
            _heading("Đang chờ kết nối", "Chưa nhận được phản hồi từ hệ thống dữ liệu."),
            api_error_box(str(exc), "project_info"),
        ], className="asm-panel v2-health-panel")
    return html.Section([
        html.Div([html.Span(className="asm-status-dot"), "Đã nhận phản hồi API"], className="v2-demo-status is-up"),
        html.H3("Kết nối hệ thống dữ liệu", className="v2-health-title"),
        html.P(health.get("message", "Endpoint sức khỏe hệ thống đã phản hồi."), className="v2-health-description"),
        html.P("Trạng thái kết nối không tự xác nhận chất lượng dữ liệu hoặc mô hình. Kiểm tra nguồn và thời gian ở từng màn hình.", className="asm-panel-footnote"),
    ], className="asm-panel v2-health-panel")
