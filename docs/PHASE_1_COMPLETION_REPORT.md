# Phase 1 Completion Report — ASM_MachineLearning

**Ngày cập nhật tài liệu:** 2026-12-03 — hiệu chỉnh báo cáo, không phải ngày chạy test mới.
**Phạm vi:** Phase 1 foundation, Phase 1.3 DNSE integration, Fix A+B, bounded
live smoke test và Docker environment. Phase 2 chưa bắt đầu.

## 1. Executive Summary

**Foundation implementation: `COMPLETE`. Overall/data acceptance: `PARTIAL`.**
Phase 1 foundation code, Fix A+B, synthetic test được chỉ định, bounded DNSE
live smoke và Docker one-shot config-check đều đạt theo bằng chứng có sẵn.
DNSE API authentication được xác nhận cho request smoke, nhưng provider
permission, universe coverage và dữ liệu lịch sử 5 năm chưa được xác minh.
Acceptance gate provider-neutral yêu cầu nguồn permitted/verified và coverage
đủ trước khi chọn/nhận dataset ASM; vì vậy giữ `PHASE_1_FINAL_STATUS=PARTIAL`.
Phase 2 chưa bắt đầu. Đây không phải hệ thống prediction/API server.

Docker Compose config, image build và one-shot runtime đã được Owner xác nhận
thành công: image `asm_machinelearning-config-check`, container
`asm_machinelearning-config-check-1`, `Status=exited`, `ExitCode=0`, error rỗng.

## Bằng chứng theo hạng mục

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Fix A — canonical signing | PASS | Client vẫn kiểm tra đầy đủ URL/request target và giữ query trong request; signer dùng `urlsplit(url).path or "/"`. Synthetic test kiểm tra path-only signing và query preservation. |
| Fix B — safe diagnostics | PASS | Error parser giới hạn 8 KiB, fail-closed và chỉ cho phép status/code đã duyệt; raw body, credential, signature và exception details không đi vào summary. PowerShell kiểm tra schema và allowlist. |
| Synthetic tests | PASS | `test_dnse_provider.py`: **41 passed, 0 failed, 0 skipped** với Python 3.12.10; không chạy full suite. |
| PowerShell launcher syntax | PASS | `Parser.ParseFile` trả `PARSER_OK`; không execute launcher ngoài lần smoke được mô tả dưới đây. |
| DNSE credential configuration | YES | Launcher chỉ báo `credential_configured=YES`; giá trị không được đọc hiển thị hoặc ghi vào báo cáo. |
| DNSE API authentication | YES | Một bounded request thành công với HTTP 200; worker đánh dấu `api_authenticated=YES`. |
| DNSE live smoke | PASS | `api_smoke_test=PASS`; 5 bản ghi HPG/STOCK/1D trong bounds 2026-11-21–2026-11-30, giới hạn 10 records. |
| Data validation | PASS for returned records | HTTP, adapter, schema, timestamps/bounds, OHLC, volume, duplicate timestamps/dates, provenance, record/page limits và unknown metadata đều `PASS`. Đây không phải coverage acceptance. |
| Data coverage verified | NO | Một symbol và tối đa 10 records không chứng minh toàn universe, 5 năm coverage, điều chỉnh giá hoặc lịch sử liên tục. |
| Provider permission verified | NO | `configs/data_sources.yaml` tiếp tục ghi DNSE access/permission/verification là `unverified`; API success không chứng minh điều khoản sử dụng. |
| Docker Compose config | PASS | Owner xác nhận `docker compose config` PASS cho service `config-check`, không có database hoặc mount dữ liệu. |
| Docker build | PASS | Owner xác nhận `docker compose build` PASS; image `asm_machinelearning-config-check` đã tạo. |
| Docker runtime | PASS | Owner xác nhận container `asm_machinelearning-config-check-1`: `Status=exited`, `ExitCode=0`, `Error=`. Đây là one-shot config-check. |
| Documentation | PASS | README, architecture, Phase 1 report, Fix A+B report và báo cáo này phản ánh trạng thái quan sát được. |
| Test Firewall | PASS | Không truy cập/list/search/hash/copy/modify `data/processed/`; `.dockerignore` loại `/data/`, Compose không mount thư mục dữ liệu, smoke không lưu records. |
| Scope / Phase 2 | PASS | Không training, inference, EDA, feature/label generation, data backfill, DB/API/MCP; Phase 2 chưa bắt đầu. |

### Lệnh và kết quả thực tế

Test chỉ định chạy từ thư mục `tests/`, không dùng root discovery:

```powershell
py -3.12 -X utf8 -B -m pytest -c ..\pyproject.toml --rootdir=. --confcutdir=. --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging --tb=short -q .\unit\test_dnse_provider.py
```

Kết quả: `41 passed in 0.19s`; 0 failed, 0 skipped. PowerShell parser check
thành công. Smoke test sử dụng:

```powershell
& 'E:\ASM_MachineLearning\scripts\dnse_phase_1_4_smoke.ps1' -LoadDotEnv
```

Summary an toàn ghi `credential_configured=YES`, `api_authenticated=YES`,
`api_smoke_test=PASS`, HTTP `[200]`, `records_received=5`; tất cả trường
validation là `PASS`. Không lưu raw response hoặc dữ liệu smoke.

Owner xác nhận `docker compose config` và `docker compose build` thành công.
Image `asm_machinelearning-config-check` được tạo; container
`asm_machinelearning-config-check-1` chạy tác vụ config-check và kết thúc với
`Status=exited`, `ExitCode=0`, `Error=`. Không chạy lại Docker trong tác vụ audit
này; các chi tiết runtime trên được sử dụng theo bằng chứng Owner cung cấp.

## Docker runtime đã thêm

`Dockerfile` dùng `python:3.12.10-slim-bookworm`, chỉ copy `src/asm_ml` và
`configs`, rồi gọi loader cấu hình. Runtime không có dependency dự án cần cài.
`compose.yaml` định nghĩa một one-shot `config-check` không network, root
filesystem read-only, không capabilities và không mount dữ liệu. `.dockerignore`
loại `/data/` (bao gồm Test Firewall), results, logs, artifacts, `.env`, tests
và môi trường cục bộ khỏi Docker context. Không có API server, health endpoint,
database, Node.js, WebSocket hoặc Redis.

## 6. Implementation

- **Project foundation/configuration:** Python 3.12, bốn config có version,
  stdlib loader tường minh và không có runtime dependency bắt buộc.
- **Data contracts/provenance:** raw/normalized/quality/quarantine contracts
  trong bộ nhớ, versioned provenance và timestamp semantics.
- **Provider abstraction/validation:** daily request, provider batch/status,
  stable errors và validator thuần bộ nhớ; không có lịch sử được load.
- **DNSE adapter:** HMAC client và daily OHLCV raw adapter, explicit
  STOCK/INDEX mapping, bounded timeout/response/retry/pagination.
- **Safe diagnostics (Fix B):** bounded error parser và allowlisted safe
  summary; raw body, credentials, signature và exception details không relay.
- **Docker integration:** pinned Python 3.12 image, Compose one-shot config
  check; không API server, database, persistent background process hoặc data
  volume.

## 7. Security and Test Firewall

- `data/processed/` không được truy cập, list, search, hash, copy hoặc modify.
- Không lưu smoke data vào dataset chính thức hoặc repository.
- Credentials/signature/raw response không được ghi vào source, image hoặc
  báo cáo; `.env` không được copy vào Docker image.
- Không thay đổi dữ liệu lịch sử; không stage/commit/push.
- Docker build context loại `/data/`, results, logs, artifacts, credentials,
  tests và môi trường cục bộ; container không có network và không mount data.

## 8. Outstanding Limitations and Phase 2 Gate

- DNSE provider permission/terms chưa xác minh; HTTP 200 không chứng minh quyền
  sử dụng.
- Chưa xác minh supported instruments đầy đủ, exchange mapping hoặc coverage
  của 10 cổ phiếu và 6 chỉ số.
- Chưa chứng minh historical data 5 năm, adjustment/vintage hoặc series-wide
  quality; 5 HPG rows không phải coverage test.
- Các giới hạn này là data-readiness blockers, không phải lỗi Docker hay smoke
  test. Trước pipeline/dataset chính thức cần xác minh quyền nguồn, universe
  coverage, history, và Owner duyệt provider cùng kế hoạch thu thập.
- **Phase 2 chưa bắt đầu.** `PHASE_2_READY: NO`.

## 9. File inventory

- Runtime files `Dockerfile`, `.dockerignore`, `compose.yaml` được tạo trong
  lượt triển khai Phase 1 trước audit cuối; completion report lần đầu cũng được
  tạo ở lượt đó.
- Đồng bộ trong lượt audit cuối: `README.md`, `PROJECT_ARCHITECTURE.md`,
  `docs/ASM_REQUIREMENTS.md`, `docs/DATA_CONTRACT.md`,
  `docs/DATA_SOURCE_POLICY.md`, `docs/PHASE_1_REPORT.md`,
  `docs/PHASE_1_4_1_REPORT.md` và báo cáo này.
- Không sửa DNSE source, tests, configs, credentials hoặc data files.
- `PROJECT_ARCHITECTURE.md`, `.gitignore`, `README_SKILLS.md` đã có thay đổi
  chưa commit trước tác vụ này; nội dung đó được giữ nguyên. Tác vụ này chỉ
  thêm phần Docker vào architecture. Không stage, commit, push hay thay đổi
  Git history.

`PHASE_1_FOUNDATION_STATUS: COMPLETE`
`PHASE_1_DATA_READINESS: NOT_READY`
`PHASE_1_FINAL_STATUS: PHASE_1_PARTIAL`
`LIVE_API_STATUS: API_AUTHENTICATED=YES; API_SMOKE_TESTED=YES; DATA_COVERAGE_VERIFIED=NO; PROVIDER_PERMISSION_VERIFIED=NO`
`DOCKER_STATUS: ENGINE=PASS; COMPOSE_CONFIG=PASS; BUILD=PASS; RUNTIME=PASS; EXIT_CODE=0; ONE_SHOT=YES`
`TEST_RESULTS: 41 passed, 0 failed, 0 skipped; PowerShell syntax PASS`
`FILES_CHANGED: README.md, PROJECT_ARCHITECTURE.md, docs/ASM_REQUIREMENTS.md, docs/DATA_CONTRACT.md, docs/DATA_SOURCE_POLICY.md, docs/PHASE_1_REPORT.md, docs/PHASE_1_4_1_REPORT.md, docs/PHASE_1_COMPLETION_REPORT.md`
`UNRESOLVED_ISSUES: Provider permission, symbol/exchange support, full-universe coverage, history 5 years, adjustment and data acceptance unverified`
`PHASE_2_READY: NO`

## 10. Owner-directed vn-market-data integration — 2026-12-02

`vn-market-data` v0.4.1 is declared as an optional VCS dependency pinned to
commit `89c8d55054613509b1fd9db7226bcea0b7817c03`. No package installation or
live provider request was made. A new `MarketDataProvider` adapter calls the
package's direct DNSE or Vietcap daily source with explicit dates; it does not
use the package SQLite cache or source fallback. The ASM adapter preserves
provider-specific provenance and leaves exchange, currency, availability and
adjustment unresolved.

The registry now includes candidates for DNSE, Vietcap, VNDirect, CafeF and KBS.
Only the package DNSE/Vietcap sources expose daily OHLCV in the reviewed
v0.4.1 code; VNDirect, CafeF and KBS are configured for their other package
capabilities and have no ASM daily OHLCV adapter. All providers remain
unselected, unverified and not permitted. The current history target is five
years. No coverage was collected or established, so
`PHASE_1_DATA_READINESS=NOT_READY`, `PHASE_1_FINAL_STATUS=PHASE_1_PARTIAL`, and
`PHASE_2_READY=NO` remain unchanged.

Historical integration-stage result for this dated section: focused synthetic
checks passed: **63 passed, 0 failed, 0 skipped** across
`test_vn_market_data_adapter.py`, `test_config.py`, and
`test_providers.py`. The tests used the repository's isolation guard and an
external temporary directory. The MIT license notice is preserved in
`licenses/vn-market-data-LICENSE.txt`; no package source, virtual environment,
cache or SQLite database was copied into this repository.

Files updated for this integration: `pyproject.toml`, `README.md`,
`PROJECT_ARCHITECTURE.md`, `configs/project.yaml`,
`configs/data_sources.yaml`, `src/asm_ml/config/loader.py`,
`src/asm_ml/data/providers/__init__.py`,
`src/asm_ml/data/providers/vn_market_data_adapter.py`,
`tests/unit/test_config.py`,
`tests/unit/test_vn_market_data_adapter.py`,
`docs/ASM_REQUIREMENTS.md`, `docs/DATA_CONTRACT.md`,
`docs/DATA_SOURCE_POLICY.md`, `docs/PHASE_1_DATA_READINESS_AUDIT.md`,
`docs/VN_MARKET_DATA_INTEGRATION.md`, this report, and the MIT license copy.

## 11. Later focused provider-gate validation evidence

The following recorded results cover separate later focused checks. No tests
were rerun for this documentation correction.

| Selected test scope | Observed result | Exit code |
|---|---|---|
| `tests/unit/test_vn_market_data_adapter.py`, `tests/unit/test_config.py`, `tests/contract/test_providers.py` | **157 passed in 0.74s** | **0** |
| `tests/integration/test_dnse_api.py::TestDNSELiveGateOffline` only | **21 passed in 0.04s** | **0** |

These counts describe different selected scopes; they are not cumulative
totals or a full-suite result. The second selection includes only the offline
gate-test class. Live integration tests were excluded and were not executed.
The checks used fake sources/data and synthetic credentials only; no live
provider request was made.

These results do not prove live-environment readiness, data-access or
ML-research permission, provider coverage, or data acceptance. Provider
selection remains `null`, providers remain unapproved/unverified, and the
five-year policy and all 16 universe symbols remain unchanged. No new provider
approval is recorded. `PHASE_1_DATA_READINESS=NOT_READY`,
`PHASE_1_FINAL_STATUS=PHASE_1_PARTIAL`, and `PHASE_2_READY=NO` remain unchanged.
