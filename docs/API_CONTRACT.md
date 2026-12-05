# Core API contract — trạng thái triển khai hiện tại

**Ngày ghi nhận:** 2026-12-05  
**Nguồn contract:** `src/asm_ml/api/app.py`, `src/asm_ml/api/schemas.py`, `src/asm_ml/application/errors.py` và OpenAPI runtime tests.  
**Phân loại:** contract thực tế của offline metadata API; không phải market-data hoặc production-inference contract.

Contract này mô tả API đang có trong source và đã được kiểm tra bằng ASGI trong process. Các endpoint market/news/intraday production không được ngụ ý từ roadmap.

## Endpoint

| Method | Path | Response / semantics |
| --- | --- | --- |
| `GET` | `/api/v1/health` | `HealthResponse`: `status="ok"`, `service="asm-ml"`, `schema_version="1.0.0"`. Chỉ là liveness. |
| `GET` | `/api/v1/project/status` | Governance/status hiện tại, gồm Phase/Data Readiness, provider và runtime gate. |
| `GET` | `/api/v1/data-readiness` | Readiness và blockers; hiện `NOT_READY`, runtime `BLOCKED`. |
| `GET` | `/api/v1/providers` | Provider configuration/status; không xác nhận provider được phép hoặc đã chọn. |
| `GET` | `/api/v1/stocks` | Universe cấu hình: target stocks, context indices, instrument roles và evidence class. Không trả giá. |
| `GET` | `/api/v1/stocks/{ticker}` | Metadata cấu hình của Daily target stock; không trả OHLCV/history. |
| `GET` | `/api/v1/models?limit=&offset=` | Page synthetic candidate metadata; không phải deployed/approved models. |
| `GET` | `/api/v1/models/{registration_id}` | Candidate metadata theo opaque registration ID; không đọc artifact. |
| `GET` | `/api/v1/evaluations?limit=&offset=` | Page evaluation report metadata; output hiện chỉ synthetic/offline. |
| `GET` | `/api/v1/metrics?limit=&offset=` | Alias cùng operation/schema với `/evaluations`; không nhận `ticker`/`symbol` filter. |
| `GET` | `/api/v1/predictions/history?limit=&offset=` | Page process-local request metadata, có thể chứa blocked requests; không phải lịch sử forecast bền vững/user-specific. |
| `GET` | `/api/v1/predictions/{prediction_id}` | Metadata của request ID còn trong process. |
| `POST` | `/api/v1/predictions` | Strict Daily request; runtime hiện trả blocked `503`, không inference. |
| `POST` | `/api/v1/predictions/batch` | 1–10 strict Daily requests; hiện tất cả đều qua cùng runtime gate `BLOCKED`. |

Không có route `/api/v1/market/latest`, OHLCV/history, news, monitoring, authentication hoặc WebSocket trong Core `API_ROUTES` hiện tại.

## Request, validation và pagination

`PredictionRequest` dùng Pydantic v2 strict model, `extra="forbid"`:

| Field | Yêu cầu |
| --- | --- |
| `ticker` | Required; thuộc 10 Daily target symbols đã duyệt trong cấu hình/validator. |
| `model_id` | Required; một trong bốn ID `asm_daily_{logistic_regression,knn,decision_tree,random_forest}`. Đây là identity đầu vào của boundary hiện hành, không cho phép tùy ý chọn artifact. |
| `model_version` | Required; dạng `major.minor.patch`, mỗi phần tối đa 4 chữ số. |
| `run_id` | Required; opaque bounded identifier, không phải path. |
| `prediction_as_of` | Required; RFC 3339 timestamp có offset/UTC marker và giây. Không tự suy ra timezone hoặc cutoff. |
| `horizon` | Optional, mặc định `1d`; giá trị khác bị từ chối. |
| `dataset_ref`, `snapshot_ref`, `lineage_ref` | Optional bounded opaque references; chưa xác minh không đồng nghĩa đã thực thi lineage. |

Batch có `requests` từ 1 đến 10. Prediction body tối đa 16 KiB. Request/service deadline mặc định là 2 giây; cấu hình được giới hạn không quá 30 giây. Các page endpoint chấp nhận `limit` 1–100, `offset` 0–1,000,000. Query lạ hoặc lặp lại bị từ chối; page APIs chỉ nhận `limit` và `offset`.

## Prediction và blocked outcome

Request hợp lệ hiện không sinh forecast. Service trả HTTP `503` với `status="blocked"`, `runtime_gate="BLOCKED"`, `prediction=null`, `probability_up=null`, `evidence_class="metadata_only"`, `real_readiness_eligible=false`, `record_kind="blocked_prediction_request"` và error code `RUNTIME_GATE_BLOCKED`. Không có probability mặc định và không có Daily-to-Intraday fallback.

Validation fail trả `422` error envelope. Một provider/model/service exception cũng có thể trả `503` envelope thay vì body blocked-response; OpenAPI mô tả hai nhánh. Consumer phải phân biệt `status=blocked` với lỗi envelope và không biểu diễn blocked request như forecast thành công.

## Errors, request ID và HTTP status

Error body có dạng `{ "error": { "code": "...", "message": "...", "request_id": "..." } }`; `request_id` nullable/optional trong Pydantic contract. Response có header `X-Request-ID`. Message được lấy từ safe error vocabulary; exception text/traceback không được trả.

| HTTP | Ví dụ code |
| --- | --- |
| `404` | `ROUTE_NOT_FOUND`, `STOCK_NOT_FOUND`, `MODEL_NOT_REGISTERED`, `PREDICTION_NOT_FOUND` |
| `405` | `METHOD_NOT_ALLOWED` |
| `409` | `MODEL_FEATURE_VERSION_MISMATCH` |
| `413` | `PAYLOAD_TOO_LARGE` |
| `422` | `INVALID_REQUEST`, `INVALID_PREDICTION_STOCK`, `INVALID_PREDICTION_AS_OF`, `INVALID_PAGINATION` |
| `500` | `INTERNAL_ERROR` |
| `503` | `RUNTIME_GATE_BLOCKED`, `MODEL_UNAVAILABLE`, `MODEL_NOT_APPROVED`, `SOURCE_UNAVAILABLE`, `DEPENDENCY_UNAVAILABLE`, `AUDIT_UNAVAILABLE` |
| `504` | `REQUEST_TIMEOUT`, `PROVIDER_TIMEOUT`, `MODEL_TIMEOUT` |

Route/method framework errors được chuyển thành safe envelope. Request ID do server tạo cho từng HTTP request; hiện chưa có client-supplied correlation/idempotency header contract.

## Schema và OpenAPI

- OpenAPI JSON: `/api/v1/openapi.json`; UI docs bị tắt trong factory hiện tại.
- Response models được gắn vào các route; request body/identifier/query bounds được validate trước service dispatch.
- Endpoint route inventory là `API_ROUTES` trong `src/asm_ml/api/app.py`; schemas là các model từ `build_schemas()` trong `src/asm_ml/api/schemas.py`.
- Runtime contract/OpenAPI được kiểm tra trong `tests/framework/test_fastapi_runtime.py`; source surface được kiểm tra trong `tests/contract/test_api_contracts.py`.

## Chưa được cung cấp

Market latest/price history, market-backed metrics, news API, monitoring endpoint, authentication/roles, persistent prediction history, intraday prediction route, realtime transport, production model loading/promotion và successful prediction response chưa được triển khai trong Core API. Không map metadata response thành những chức năng này.

Mọi thay đổi public contract/endpoint hoặc bỏ các field prediction hiện hành cần version/migration policy được Owner phê duyệt. Contract candidate cho frontend market data được ghi riêng trong [`API_FRONTEND_FIX_PLAN.md`](API_FRONTEND_FIX_PLAN.md); đó chưa phải endpoint đã triển khai.
