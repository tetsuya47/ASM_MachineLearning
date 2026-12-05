# Hướng dẫn tích hợp offline API, MCP và Dashboard

**Ngày:** 2026-12-05  
**Trạng thái:** tích hợp metadata/offline có giới hạn; không phải hướng dẫn kết nối market-data hoặc forecast production.

## Thành phần và trách nhiệm

| Thành phần | Trách nhiệm hiện có | Không cung cấp |
| --- | --- | --- |
| Core REST `src/asm_ml/api/` | Health, readiness, universe/config metadata, synthetic candidate/evaluation metadata, blocked Daily request metadata. | Market latest/history, news, auth, successful inference, WebSocket. |
| Shared app services `src/asm_ml/application/` | Một boundary use-case được REST, MCP dispatcher và Streamlit projections sử dụng. | Persistence/multi-process state hoặc real provider transport. |
| MCP `src/asm_ml/mcp/` | 12 bounded tools over same application-service boundary; stdio cho trusted host. | Auth/role system, independent inference, filesystem/shell. |
| Core Streamlit `src/asm_ml/dashboard/` | Local offline console cho governance, readiness, candidates/evaluation và blocked requests. | REST-backed frontend integration, prices/charts/news collector status. |
| Standalone Dash `frontend/` | Demo UI + account/session application; `MockMarketService` là deterministic synthetic demo. | Tương thích với Core REST market/prediction contract hiện tại. |

## Local offline startup (đã có môi trường interface)

Chỉ chạy trong host/local development sau khi xác nhận `.venv-interfaces` là environment đã được chuẩn bị cho repo. Không cài package/provider trong quy trình này.

PowerShell terminal 1 — REST, localhost only:

```powershell
Set-Location E:\ASM_MachineLearning
.\.venv-interfaces\Scripts\python.exe -m asm_ml.api.runner
```

Health liveness:

```powershell
Invoke-RestMethod -Method Get -Uri 'http://127.0.0.1:8000/api/v1/health'
```

Core offline console, terminal 2:

```powershell
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = 'none'
Set-Location E:\ASM_MachineLearning
.\.venv-interfaces\Scripts\python.exe -m streamlit run src\asm_ml\dashboard\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

MCP được host quản lý qua stdio, không phải HTTP service:

```powershell
Set-Location E:\ASM_MachineLearning
.\.venv-interfaces\Scripts\python.exe -m asm_ml.mcp.server
```

Dừng local API/Streamlit bằng `Ctrl+C`. MCP shutdown do host quản lý stdio process. Health success chỉ chứng minh process trả lời; project/data readiness vẫn NOT_READY/BLOCKED.

## Dash frontend và API mode

`frontend/services/base.py` mặc định `USE_MOCK=true`; giữ nguyên cho demo. Synthetic values phải luôn mang nhãn demo. `USE_MOCK=false` chọn `ApiMarketService`, nhưng hiện adapter không tương thích với Core:

- Core không có `/api/v1/market/latest` hoặc OHLCV/history.
- `POST /predictions` hiện yêu cầu model/version/run/as-of và trả blocked; frontend gửi ticker+horizon.
- Stocks/models/metrics/history có response khác; metrics query `ticker` bị reject.

Vì vậy không bật Dash API mode nhằm nối nó với Core REST hiện tại. Core Streamlit console là metadata-only interface riêng, không proxy qua REST. Account auth/session routes trong `frontend/server/` cũng là API riêng.

## Auth, CORS, request IDs và timeout

- Core API hiện không xác thực account cookie, bearer token, role hay frontend CSRF. Không forward `asm_session`, `asm_csrf` hoặc password.
- MCP authorize hook optional chỉ hợp lệ khi trusted embedding host inject; không thay external identity provider.
- Market adapter gọi Python `requests` từ Dash callback, nên luồng hiện tại là server-to-server/local HTTP và không cần browser CORS. Nếu frontend chuyển sang direct browser fetch/cross-origin, cần Owner-approved auth/origin/CORS design.
- REST tự sinh `X-Request-ID` response và có `request_id` trong error envelope/blocked output. Consumer nên hiển thị mã support an toàn và giữ stable `error.code`.
- Core default deadline 2 s (bounded tối đa 30 s); frontend requests timeout 8 s. Không có retry/fallback contract cho lỗi. API failure không được tự biến thành mock success.

## API behavior for consumers

Xem [`API_CONTRACT.md`](API_CONTRACT.md) và [`MCP_CONTRACT.md`](MCP_CONTRACT.md). Chỉ dùng metadata endpoint đúng schema. Với POST prediction, một request hợp lệ không hàm ý dự đoán đã thực hiện; status/runtime gate vẫn blocked và xác suất null.

## Runtime packages

Core optional extras khai báo trong `pyproject.toml`. `frontend/requirements.txt` khai báo bộ standalone khác; FastAPI/Starlette/Uvicorn constraints giữa hai manifest không tương thích nếu cài chung một environment. Hiện dùng virtualenv/entrypoints độc lập cho services cho tới khi Owner duyệt package resolution/deployment topology. Không cài/update dependency dựa trên hướng dẫn này.

## Integration contract test pattern

Contract changes phải dùng `create_app(fake_services)` + ASGI transport in-process. Frontend client tests nên inject/fake `requests.Session.request`; không cần localhost listener. Fixtures synthetic độc lập, không lấy từ historical data. Cover 200 metadata, 404, 405, 422, 409, blocked 503, safe error envelope, timeouts, malformed response, permission denial, audit và schema/OpenAPI parity.

Các tests phải được chọn tường minh dưới `tests/unit`, `tests/contract`, `tests/framework` hoặc `frontend/tests`; giữ `tests/conftest.py` isolation guard. Không gọi provider thật, không đọc credentials, không scan root/recurse, không vào `data/processed/`.
