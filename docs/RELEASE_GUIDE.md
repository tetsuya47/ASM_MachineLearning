# Release guide — offline software handoff

**Trạng thái:** quy trình local/offline kiểm thử được; chưa có production release/deployment approval.  
**Không bao gồm:** live market/news, data collection, public deployment, production inference, provider selection hoặc gate promotion.

## Hiện vật release hiện có

- Project metadata: `pyproject.toml`, package version `0.1.0`, Python `>=3.12,<3.13`.
- Runtime interfaces: optional extras API, Dashboard, MCP. Các khai báo extras không tự cài dependency.
- Environment verification: `docs/runtime_verification/` lưu resolver/installed inventory/evidence. `resolved-requirements.txt` mô tả resolver snapshot; không tự nó là production lock hoặc authorization.
- `Dockerfile` + `compose.yaml` chỉ chạy one-shot offline config check. Compose tắt network, container read-only; không phải image triển khai API/Streamlit/MCP.
- Không có production artifact/model release trong manifest này. Offline artifact store/evaluator có tests riêng nhưng không được dùng để promote model.

## Pre-release checklist (offline)

1. Rà soát source/status trong `docs/PHASE_7_REPORT.md`, `docs/PHASE_8_REPORT.md` và JSON manifest; xác nhận revision/dirty changes thuộc người phụ trách release. Manifest hiện chưa pin commit.
2. Dùng Python 3.12 environment đã được chuẩn bị/duyệt; xác nhận package inventory và runtime version từ môi trường, không tự cập nhật dependencies.
3. Chạy chỉ các test file được duyệt tường minh với `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `-B -W error`, `--rootdir=tests --confcutdir=tests`, `--capture=sys`, plugin cache/logging tắt, fixtures/temp evidence ngoài repo.
4. Kiểm tra API OpenAPI/ASGI, MCP protocol, Streamlit AppTest và offline evaluation contracts. Test pass không đồng nghĩa data/model acceptance.
5. Chạy manifest JSON parse/required-field validation; kiểm tra release gate fields vẫn `BLOCKED`/`NOT_READY`.
6. Xác nhận không có credential, provider extra, market payload, artifact production, protected data hoặc log chứa payload nhạy cảm trong delivery.
7. Không publish/deploy. Local demo/test build phải được gắn “offline/synthetic” và dùng loopback.

## Local startup and shutdown

Dùng các lệnh localhost từ [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md). API runner bind `127.0.0.1:8000`; Streamlit console bind `127.0.0.1:8501`; MCP là stdio do trusted host quản lý. Chỉ dùng dữ liệu/config hiện có. API liveness không phải readiness.

Docker config-only check (nếu Owner yêu cầu kiểm tra packaging hiện có):

```powershell
docker compose config
docker compose build config-check
docker compose run --rm config-check
```

Các lệnh Docker không khởi chạy long-running application server.

## Release manifest and versioning

[`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json) là inventory/evidence manifest cho offline software checkpoint, không phải signed release artifact, model manifest, provider approval hay deployment descriptor. Phiên bản source/package theo `pyproject.toml`; API version đang `/api/v1`; schema/model versions là metadata của contracts hiện có. Không tự đổi model/API migration policy.

## Rollback/stop

- Nếu local smoke/test thất bại, dừng process local và không trỏ client sang API mode; để `USE_MOCK=true` nếu cần dùng Dash demo.
- Không ghi đè DB account, data, model artifact hoặc snapshot khi rollback. Chỉ trở về một revision/environment đã được tổ chức phê duyệt và lưu riêng.
- Với deployment production, chưa có deployment target/traffic switch/rollback automation được duyệt; dừng trước khi publish và yêu cầu Owner xác nhận deployment/auth/shared-state/secret policy.

## Production exit criteria — hiện chưa đạt

- Data Readiness `READY`, provider permission + B7/B9–B12 evidence, accepted coverage/quality và provenance.
- Production-eligible model, versioned artifact integrity/registry/promotion approval, inference policy và gate transition approval.
- Owner-approved API/auth identity, frontend contract, persistent history/shared state, security and operational monitoring design.
- Resolved/approved dependency lock and deployment topology, actual startup/readiness/shutdown/rollback verification.
- Real evaluation/20 eligible sessions authorized and accepted; never substitute synthetic test outcomes.

Cho đến khi tất cả điều kiện liên quan được đáp ứng: release status `NOT_A_PRODUCTION_RELEASE`; không deploy.
