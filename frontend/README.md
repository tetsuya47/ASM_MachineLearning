# StockInsight — bản gọn trong một thư mục frontend

Python Dash + Plotly. Toàn bộ mã cần để chạy web nằm trong `frontend/`; không cần
`src/asm_ml`, configs ở thư mục cha, dữ liệu huấn luyện hay model của dự án gốc.
Đây là bản đóng gói độc lập, không tự chuyển hoặc xóa file trong dự án đang dùng.

## Chạy trên Windows

Giải nén ZIP. Mở PowerShell ở thư mục chứa `frontend`, dùng Python 3.12:

```powershell
# Chỉ cài nếu môi trường của bạn chưa có thư viện:
python -m pip install -r frontend/requirements.txt
python frontend/app.py
```

Mở http://127.0.0.1:8050. Cũng có thể vào trực tiếp thư mục `frontend` rồi chạy
`python app.py`. Không cần thiết lập PYTHONPATH hoặc cài package asm-ml.
Muốn cấu hình, sao chép `frontend/.env.example` thành `frontend/.env`.
PORT và ASM_PUBLIC_ORIGIN phải khớp nhau và khớp địa chỉ trình duyệt.

## Giữ tài khoản và hồ sơ đang có

ZIP chỉ chứa mã nguồn và 20 hồ sơ hư cấu, không chứa DB hay CSV mật khẩu.
DB mặc định của bản gọn là `frontend/.local/accounts.sqlite3`; không thay đổi theo
thư mục PowerShell hiện tại. Khởi động lần đầu tạo DB rỗng, không tự tạo admin.

Để dùng lại 1 admin, 20 người dùng, mật khẩu và hồ sơ đã sửa của bản cũ, dừng bản
chạy cũ rồi đặt đường dẫn tuyệt đối tới DB cũ trước khi mở bản gọn:

```powershell
$env:ASM_AUTH_DB = 'C:\duong-dan\ASM_MachineLearning\.local\accounts.sqlite3'
python frontend/app.py
```

Có thể đặt ASM_AUTH_DB trong `frontend/.env`. Giữ nguyên DB, không seed lại tài
khoản vào DB đã có người dùng. Bản gọn dùng schema hiện có và không đổi mật khẩu.

## Máy mới chưa có tài khoản

Tại thư mục chứa `frontend`, dùng CSV mật khẩu đã cấp riêng:

```powershell
python -m frontend.server seed --credentials-csv 'C:\duong-dan\account-roster-with-passwords.csv'
```

Lệnh offline chỉ nhập tài khoản khi DB trống và tự nạp 20 hồ sơ mẫu liên kết với
user01–user20. Nếu DB đã có đủ các tài khoản nhưng chưa có hồ sơ mẫu:

```powershell
python -m frontend.server seed-customers
```

Lệnh nạp hồ sơ giữ các chỉnh sửa đã có. Có thể khởi động bằng
`python -m frontend.server serve` thay cho `python frontend/app.py`.

## Cấu trúc

```text
frontend/
  app.py                   # Entry point web
  pages/                   # Thị trường, phân tích, tài khoản, quản trị
  components/              # Biểu đồ và UI dùng chung
  assets/                  # Bootstrap, styles.css, JS, biểu tượng
  services/                # Market/API adapters và bridge tài khoản
  utils/                   # Định dạng và metrics
  configs/universe.json    # 10 cổ phiếu, 6 chỉ số
  server/                  # FastAPI, SQLite, phân quyền và CLI
    sample_customers.json  # 20 hồ sơ hư cấu, không chứa mật khẩu
  tests/                   # 61 kiểm tra API với dữ liệu tổng hợp
  requirements.txt
  requirements-dev.txt
  .env.example
  .local/                  # Runtime tự tạo, không nằm trong ZIP
```

`server/` vẫn là phần máy chủ: cần cho đăng nhập/quản trị thật, được đặt bên trong
frontend để thuận tiện bàn giao; không đưa xác thực vào JavaScript hoặc localStorage.
Chi tiết ranh giới và mapping từ bản cũ nằm trong ARCHITECTURE.md.

## Chức năng giữ lại

- Thanh Tổng quan / Lịch sử giá / Dự báo ML / Đánh giá mô hình nằm trên khối giá;
  bỏ breadcrumb Thị trường / Cổ phiếu / HPG; chọn mã nằm cạnh thanh tab.
- Biểu đồ đường/nến, bảng giá, lọc khoảng thời gian, sáng/tối và mobile.
- Đăng nhập, đăng ký, sửa tên, đổi mật khẩu, theo dõi và lịch sử riêng từng user.
- Admin quản lý tài khoản, khóa/mở khóa, thu hồi phiên, đặt lại mật khẩu user,
  xem/sửa/lọc/xuất CSV 20 hồ sơ mẫu và xem nhật ký.
- Quyền/phiên/CSRF được kiểm tra tại server; giữ băm Argon2id và cookie HttpOnly.

## Kiểm thử độc lập

Thư viện kiểm thử được khai báo riêng trong requirements-dev.txt. Tại thư mục
chứa frontend, chạy đúng bộ kiểm tra tổng hợp này:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -c frontend/tests/pytest.ini --confcutdir=frontend/tests frontend/tests
```

Các kiểm tra dùng DB/CSV tạm riêng, không dùng DB tài khoản của bạn, không đọc
dữ liệu thị trường hoặc dữ liệu ML của dự án gốc.

## Phạm vi còn lại

Giá, dự báo và đánh giá ML mặc định vẫn minh họa (USE_MOCK=true). Pipeline dữ liệu,
huấn luyện, inference thật và API giá vẫn do nhóm phát triển riêng qua services/.
Chưa có SMTP khôi phục qua email hoặc cấu hình deploy công khai.
Python mục tiêu 3.12; kiểm chứng bản đóng gói ở môi trường hiện tại là Python 3.14.
