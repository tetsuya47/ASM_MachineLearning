# Kiến trúc bản frontend độc lập

Trình duyệt → FastAPI cùng origin → API tài khoản hoặc Dash → MarketService.
AccountService → SQLite. MarketService → mock hoặc API thị trường riêng.
Không có đường gọi training/model hoặc pipeline dữ liệu trong gói này.

## Mapping bàn giao

| Bản trước | Bản gọn |
| --- | --- |
| frontend/pages, components, services, utils | Giữ trong frontend/ |
| src/asm_ml/web/*.py | frontend/server/*.py |
| src/asm_ml/web/sample_customers.json | frontend/server/sample_customers.json |
| configs/universe.yaml (nội dung JSON) | frontend/configs/universe.json |
| tests/web | frontend/tests |
| styles.css + zz-account.css + zzz-customers.css + zzzz-analysis-nav.css | frontend/assets/styles.css, nối theo đúng thứ tự cascade |
| .local/accounts.sqlite3 của bản cũ | Dùng lại qua ASM_AUTH_DB; không tự di chuyển |
| Mặc định DB mới | frontend/.local/accounts.sqlite3 |

Đã cập nhật import thành frontend.server và mọi đường dẫn cấu hình/runtime theo
vị trí file, không phụ thuộc src hoặc configs ở thư mục cha. Dotenv chỉ đọc
frontend/.env và không ghi đè biến môi trường được đặt sẵn.
Backend ML/dữ liệu của dự án gốc không bị sửa. Không mang module pipeline, model,
dữ liệu, logs, cache, môi trường ảo hoặc credentials vào bản bàn giao.

## Hợp đồng giữ nguyên

API tài khoản vẫn dưới /api/v1/auth, /users/me và /admin. Router validate input,
service kiểm tra session/role và adapter lưu SQLite. Không có endpoint seed CSV.
Seed tài khoản/hồ sơ chỉ chạy qua CLI offline. Browser không giữ password/session
token trong localStorage. Không nhúng tài khoản admin mặc định vào mã nguồn.

Khách đọc dashboard công khai; user chỉ đọc/ghi dữ liệu của mình; admin quản lý
tài khoản/hồ sơ và có audit. Customer notes chỉ dành cho admin. Sửa hồ sơ kiểm tra
expected_version để tránh ghi đè. Lệnh seed-customers không ghi đè hồ sơ đã sửa.

Market adapter và mock payload giữ nguyên hành vi; chỉ đổi vị trí cấu hình danh
mục. USE_MOCK=false không fallback âm thầm sang mock khi API lỗi.
