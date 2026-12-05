# PHASE 1.3 — DNSE Provider Integration & Controlled API Ingestion

**Ngày:** 2026-12-01  
**Trạng thái:** `CODE_IMPLEMENTED` và `UNIT_TESTED`; chưa xác thực API, chưa chạy API smoke test, chưa xác minh coverage hoặc permission. Phase 2 chưa bắt đầu.

## 1. Files created/modified

**Modified:**

- `PROJECT_ARCHITECTURE.md` — thay policy nguồn cũ, ghi scope Phase 1.3 và các ranh giới.
- `configs/data_sources.yaml` — registry provider schema 2.0.0, bổ sung DNSE candidate `integration_in_progress`; không chọn provider.
- `src/asm_ml/config/loader.py` — loader provider-neutral v2, giữ tương thích cấu hình v1.
- `src/asm_ml/data/contracts/__init__.py` — thêm `NormalizedDailySecurityRecord` schema 2.0.0; record v1 giữ nguyên.
- `src/asm_ml/data/providers/__init__.py` — export DNSE provider.
- `docs/DATA_SOURCE_POLICY.md`, `docs/DATA_CONTRACT.md`, `docs/ASM_REQUIREMENTS.md`, `README.md`, `docs/PHASE_1_REPORT.md` — đồng bộ trạng thái, contract và blocker.

**Created:**

- `src/asm_ml/data/providers/dnse_auth.py` — credential loading từ environment và signer.
- `src/asm_ml/data/providers/dnse_http.py` — HTTPS client bounded.
- `src/asm_ml/data/providers/dnse_adapter.py` — daily OHLCV raw adapter.
- `tests/unit/test_dnse_provider.py` — synthetic auth/parser/client/pagination/error tests.
- `tests/integration/test_dnse_api.py` — opt-in HPG smoke test, không thuộc pytest mặc định.
- `tests/unit/test_config.py`, `tests/contract/test_contracts.py` — schema/config migration coverage.
- `docs/PHASE_1_3_REPORT.md` — báo cáo này.

## 2. Config loader migration

`load_config` nhận registry v2 provider-neutral, không hard-code Vietstock/Vietcap; config v1 vẫn được parse. Registry có DNSE với `integration_status=integration_in_progress`, category STOCK/INDEX và interval 1D theo tài liệu chính thức. `selected_provider_id=null`; permission, access, actual symbols, exchange, coverage và adjustment vẫn chưa xác minh. Code adapter không nâng provider thành VERIFIED.

## 3. Runtime schema migration

`NormalizedDailySecurityRecord` schema 2.0.0 được thêm theo kiểu additive. `NormalizedDailyMarketRecord` v1 không bị đổi âm thầm. Contract v2 cần `exchange_evidence`; STOCK yêu cầu currency ISO 4217 alpha-3; INDEX phải để currency `None` vì chưa có unit contract được xác minh. DNSE response hiện không cung cấp đủ exchange/currency/adjustment evidence, nên adapter chỉ xuất `RawMarketRecord` v1 và không tuyên bố normalized acceptance.

## 4. DNSE authentication và adapter

Signer theo endpoint OHLC hiện hành: `X-Aux-Date`, signing headers `(request-target) x-aux-date`, HMAC-SHA256 bằng API Secret UTF-8, nonce UUID4 hex mới mỗi request, RFC1123 UTC timestamp, Base64 rồi chỉ percent-encode `+`, `/`, `=`. API version pin `2026-07-23`. Credential chỉ đọc từ `DNSE_API_KEY` và `DNSE_API_SECRET`; không log secret/signature/signing string.

Client giới hạn HTTPS host, URL-signed-target equality, timeout, response bytes, retries/backoff, 429 handling và local request pacing. Adapter yêu cầu mapping symbol → STOCK/INDEX rõ ràng, OHLC arrays cùng độ dài, timestamp/range hợp lệ, OHLC consistency, volume không âm, `nextTime` bắt buộc và pagination bounds. Không hard-code universe hoặc gọi trading endpoints.

## 5. Unit tests

Đã chạy lệnh an toàn trên hai nhóm test synthetic đã review; `tests/integration` không được thu thập:

```powershell
py -3.12 -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging -q tests/unit tests/contract
```

Kết quả thực tế: **213 passed, 0 failed, 0 skipped**. Không gọi network hoặc dùng credentials thật.

## 6. Smoke test và dữ liệu thật

`DNSE_API_KEY` và `DNSE_API_SECRET` không hiện diện trong process environment lúc kiểm tra. Ngoài ra, quyền/điều khoản data access chưa được xác minh. Vì vậy không chạy authentication/API smoke test; không có record thật được lấy (**0 records**). `tests/integration/test_dnse_api.py` chỉ chạy khi opt-in và yêu cầu cờ permission; không chạy trong lệnh trên.

Official docs xác nhận endpoint `/price/ohlc`, các category STOCK/INDEX và interval 1D ở mức API documentation. Chúng không chứng minh các ASM symbols được hỗ trợ hay có đủ 2–3 năm. Index enum DNSE nêu `HNX`/`UPCOM`, còn ASM config dùng `HNXINDEX`/`HNXUPCOMINDEX`; alias chưa xác minh nên không tự map. Không có coverage theo mã/sàn/calendar được kiểm tra qua dữ liệu thật.

## 7. Provider permission, adjustment, calendar và rate limits

- Permission/access và điều khoản account: **chưa xác minh**.
- Symbol support, exchange mapping và 2–3 năm history theo từng mã: **chưa xác minh**.
- Adjustment policy/raw-vs-adjusted và vintage: **unknown**; không dùng để nghiệm thu.
- Authoritative trading calendar và temporal alignment trên record thật: **chưa kiểm tra**.
- Official rate-limit documentation nêu 50,000 requests/giờ và 100,000/ngày cho Get OHLC theo API key/endpoint; account-specific limits vẫn cần xác minh. Client xử lý 429 và pacing cục bộ.
- DNSE integration status vẫn `integration_in_progress`; permission/capability verification status vẫn `unverified`.

## 8. Protected data and dependencies

Không truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép, sửa hoặc xóa `data/processed/`. Không đụng `data/raw/`, `data/forecast/`, `data/news/`, `results/`, `logs/`, `artifacts/`; không ghi output staging do không có smoke response. Không chạy EDA, pipeline, training, inference hoặc evaluation. Không cài dependency; implementation dùng standard library. Không thay Git history, không stage/commit.

## 9. Git status và diff summary

Thay đổi của Phase 1.3 nằm trong các file liệt kê ở §1. `PROJECT_ARCHITECTURE.md` có tracked modification; cấu hình, source foundation, tài liệu và test paths hiện đang được Git hiển thị untracked trong workspace này. Workspace cũng có các thay đổi có sẵn ngoài phạm vi Phase 1.3 (`.gitignore`, `README_SKILLS.md`); không chỉnh chúng trong tác vụ này. Không stage hoặc commit bất kỳ thay đổi nào.

## Trạng thái độc lập

| Gate | Trạng thái |
|---|---|
| `CODE_IMPLEMENTED` | Có: loader/config v2, contract v2 additive, DNSE signer/client/raw adapter và opt-in test code |
| `UNIT_TESTED` | Có: 213 passed cho `tests/unit` và `tests/contract` |
| `API_AUTHENTICATED` | Chưa; không có credentials và không có API call |
| `API_SMOKE_TESTED` | Chưa chạy |
| `DATA_COVERAGE_VERIFIED` | Chưa; chỉ xác nhận API docs, không có coverage thực theo mã |
| `PROVIDER_PERMISSION_VERIFIED` | Chưa; cần Project Owner xác minh access/terms |

Chờ Project Owner nghiệm thu Phase 1.3. Không tự chuyển Phase 2.