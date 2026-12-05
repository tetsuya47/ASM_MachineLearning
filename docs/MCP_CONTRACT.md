# MCP contract — trạng thái triển khai hiện tại

**Ngày ghi nhận:** 2026-12-05  
**Runtime:** một low-level MCP SDK server, trusted-host stdio; tool dispatch nằm ngoài core inference path.  
**Nguồn:** `src/asm_ml/mcp/tools.py` và `src/asm_ml/mcp/server.py`.

MCP cung cấp lớp truy cập AI-client vào cùng application-service boundary với REST. Hiện đây là một process với 12 tool cố định, không phải năm MCP server riêng. Tool groups dưới đây là cách phân loại trách nhiệm, không phải các server độc lập.

## Tool inventory

| Group | Tool | Input | Permission label | Kết quả hiện hành |
| --- | --- | --- | --- | --- |
| Data | `universe` | Không có arguments | `READ_METADATA` | Universe cấu hình; không lấy giá. |
| Data | `stock_metadata` | `ticker` allowlisted | `READ_METADATA` | Stock configuration metadata. |
| Data | `provider_status` | Không có arguments | `READ_METADATA` | Provider status/selection metadata. |
| Research / reporting | `evaluation_reports` | `limit`, `offset` | `READ_METADATA` | Synthetic evaluation metadata. |
| Registry | `model_registry` | `limit`, `offset` | `READ_METADATA` | Candidate metadata, không tải hoặc promote artifact. |
| Registry | `model_metadata` | `registration_id` | `READ_METADATA` | Một candidate metadata projection. |
| Prediction | `predict_daily` | Strict Daily request | `REQUEST_BLOCKED_PREDICTION` | Request hợp lệ vẫn bị chặn. |
| Prediction | `predict_batch` | 1–10 strict Daily requests | `REQUEST_BLOCKED_PREDICTION` | Cùng gate blocked cho mọi item. |
| Prediction | `prediction_history` | `limit`, `offset` | `READ_METADATA` | Process-local request metadata. |
| Prediction | `prediction_metadata` | `prediction_id` | `READ_METADATA` | Metadata request ID được giữ trong process. |
| System | `project_status` | Không có arguments | `READ_METADATA` | Governance/readiness status. |
| System | `data_readiness` | Không có arguments | `READ_METADATA` | Readiness và blocker metadata. |

Chưa có tool lấy market bars, news, live data, arbitrary files, shell, Python execution hoặc model artifact path. Không có riêng Research MCP hoặc Reporting MCP process; các tool hiện hữu chỉ trả các metadata/report projection đã có.

## Input, result và safety limits

- Input schemas dùng JSON Schema, `additionalProperties=false`, required fields, bounded identifiers, enum/horizon và batch size.
- Daily input yêu cầu `ticker`, `model_id`, `model_version`, `run_id`, timezone-aware `prediction_as_of`; `horizon` chỉ là `1d`. Optional lineage refs là opaque IDs, không phải filesystem refs.
- Paginated calls dùng `limit` 1–100 và `offset` 0–10,000. Đây là khác biệt hiện hữu so với REST page offset cap 1,000,000; không nên giả định các adapter có cùng pagination contract.
- `MCPPolicy` mặc định: timeout 3 giây (max 30), input 16 KiB, output 128 KiB, concurrent calls 8. Dispatcher validate, giới hạn output/depth, xử lý cancellation/timeout và ghi audit event.
- Tool result có `status` (`success`, `blocked`, `error`), `data`, `error` và `request_id`. Error chỉ gồm stable code và safe message; transport adapter dùng structured output.
- Inference output được kiểm tra fail-closed: forecast/probability hoặc gate promotion không đúng contract bị từ chối.

## Authorization và transport boundary

`authorize(tool_name, permission)` là hook được embedding host inject. Chỉ giá trị literal `True` cho phép service invocation; denial/failure trả permission error và audit. Hook vắng mặt không có nghĩa external auth được bật: server chỉ được xem là dành cho trusted local host. Không có issuer/role/identity policy chung với `frontend/server/`.

`asm-ml-mcp` chạy SDK stdio transport. Process không tự tạo HTTP listener. Host phải quản lý trust boundary và lifecycle. Không chuyển cookie/CSRF frontend account sang MCP; không cung cấp credentials hoặc arbitrary paths qua tool args.

## Error codes và audit

Tool-level errors gồm `UNKNOWN_TOOL`, `INVALID_TOOL_ARGUMENTS`, `TOOL_INPUT_TOO_LARGE`, `TOOL_OUTPUT_TOO_LARGE`, `TOOL_TIMEOUT`, `TOOL_BUSY`, `TOOL_PERMISSION_DENIED`, `INTERNAL_ERROR`. Application failures giữ public stable code như `RUNTIME_GATE_BLOCKED` trong data/error projection. Audit event giữ request ID, tool name, outcome, error code và elapsed time; payload nhạy cảm không thuộc output.

## Test evidence và giới hạn

Unit/contract tests kiểm tra argument schemas, limits, permission, audit, failure mapping và service dispatch. Framework tests dùng MCP SDK memory streams/protocol fake, không gọi provider. Hiện đây không phải external-auth, public transport, production permission service hoặc live market-data verification.

Canonical implementation remains `src/asm_ml/mcp/tools.py` and `server.py`; thay đổi tool name/schema/permission phải được kiểm thử contract và rà soát tương thích. MCP không được tự gọi Base Models, train, mở runtime gate hoặc bypass service/provider policy.
