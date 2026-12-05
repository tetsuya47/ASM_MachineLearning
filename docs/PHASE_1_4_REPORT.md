# PHASE 1.4 — DNSE Credential Configuration & API Smoke Test

> **BÁO CÁO LỊCH SỬ — KHÔNG PHẢI HƯỚNG DẪN THỰC THI HIỆN HÀNH.**
>
> Nội dung gốc bên dưới được giữ nguyên như snapshot Phase 1.4. Các trạng thái, hướng dẫn thực thi và chỉ dẫn chờ Owner chạy lệnh chỉ phản ánh thời điểm của báo cáo; chúng đã được thay thế bởi các quyết định Owner mới hơn và các báo cáo/chính sách sau đó, gồm `PHASE_1_COMPLETION_REPORT.md`, `PHASE_1_DATA_READINESS_AUDIT.md` và `DATA_SOURCE_POLICY.md`.
>
> Tài liệu này không cấp quyền gọi live API, truy cập `.env` hoặc credentials, hay phê duyệt provider hoặc quyền sử dụng dữ liệu. Trạng thái hiện hành vẫn là **Phase 1 PARTIAL**, **Data Readiness NOT_READY**, **Phase 2 NO**. Development freeze và các điều kiện tiếp tục công việc theo quyết định hiện hành của Owner vẫn có hiệu lực; các lệnh lịch sử dưới đây không phải chỉ dẫn được phép thực thi hiện tại.

**Ngày:** 2026-12-01 (Asia/Bangkok)  
**Trạng thái:** LIVE_RUNNER_READY / AWAITING_OWNER_POWERSHELL_EXECUTION. Chưa hoàn tất smoke test; không bắt đầu Phase 2.

## 1. Kết quả hiện tại

| Hạng mục | Kết quả |
|---|---|
| Credential configured | **NO** trong process Codex; **YES theo xác nhận Owner** đối với `.env`, chưa đọc/kiểm chứng nội dung |
| API authenticated | **NO** |
| API smoke test | **NOT_RUN** |
| HTTP status | NOT_RUN — chưa gửi request |
| Response validation | NOT_RUN — chưa có response thật |
| Số bản ghi nhận được | **0** — chưa gọi API |
| Owner xác nhận đã cấu hình credential | **YES** — Owner xác nhận credential mới đã lưu trong `.env` |
| Live HPG request | Đã được Owner yêu cầu; điều khoản tài khoản chưa được audit độc lập |
| `.env` tồn tại / ignored / không tracked | **YES / YES / YES** — chỉ kiểm tra metadata và Git index |
| Lưu dữ liệu smoke test | Không thực hiện; chưa có quyền ghi staging |

Credential runtime status phản ánh hai biến trong process environment mà lệnh kiểm tra của agent kế thừa: cả hai chưa có giá trị. `.env` tồn tại nhưng agent không đọc nội dung; cấu hình trong file là thông tin Owner xác nhận. Không kết luận về environment của PowerShell Owner hoặc User/Machine environment. `API authenticated: NO` ở đây nghĩa là chưa xác minh, không phải đã nhận lỗi 401/403.

Không truy tìm, giải mã, sao chép hoặc tái sử dụng chuỗi credential từ hội thoại trước. Không ghi giá trị, độ dài, prefix, suffix, signature hoặc giá trị đã mã hóa của credential vào output hay file.

## 2. Kiểm tra cấu hình

- `.gitignore` đã có `.env`, `.env.*` và ngoại lệ `!.env.example`; giữ nguyên file này và các thay đổi local có sẵn.
- `git check-ignore -v --no-index -- .env` trả exit code **0**, áp dụng rule `.env` tại dòng 8.
- Ở lần tiếp tục, `.env` có tồn tại, được Git ignore và không nằm trong Git index. Chỉ kiểm tra đường dẫn tường minh; không đọc nội dung.
- `.env.example` chưa tồn tại trước tác vụ; đã tạo với đúng hai tên `DNSE_API_KEY` và `DNSE_API_SECRET`, giá trị để trống.
- Adapter đọc hai biến từ environment qua `DNSECredentials.from_environment()`; không tự load `.env`.
- Lệnh kiểm tra chỉ trả boolean: `DNSE_API_KEY` hiện diện và không rỗng = **False**; `DNSE_API_SECRET` hiện diện và không rỗng = **False**.
- Runtime kiểm tra: Python **3.12.10**. Không cài hoặc thay đổi dependency.

## 3. Owner chạy từ PowerShell local đã nạp credential

Không yêu cầu Owner nhập lại hoặc gửi credential. Owner đã lưu `.env`; đây là file plaintext local do Owner lựa chọn. Adapter không tự load file này.

Chạy lệnh sau **trong cửa sổ PowerShell local của Owner**:

```powershell
Set-Location -LiteralPath 'E:\ASM_MachineLearning'
& '.\scripts\dnse_phase_1_4_smoke.ps1' -LoadDotEnv
```

`-LoadDotEnv` là lựa chọn nạp file rõ ràng của Owner. Launcher kiểm tra file tồn tại, Git ignore và không tracked trước khi đọc. Nó chỉ lấy `DNSE_API_KEY` và `DNSE_API_SECRET` như dữ liệu, kiểm tra đủ cả cặp rồi đặt vào **process environment của chính PowerShell đó**; Python con kế thừa environment này. Không eval/dot-source `.env`, không expansion/giải mã hoặc ghi lại credential. Key khác bị bỏ qua; key allowlist trùng, rỗng, multiline hoặc quote không hợp lệ bị từ chối bằng error code cố định. Chỉ hỗ trợ giá trị một dòng không quote hoặc bọc một cặp quote; không diễn giải inline comment/escape trong giá trị.

Nếu PowerShell Owner đã có sẵn cả hai biến đúng, bỏ `-LoadDotEnv` để giữ nguyên environment và chỉ chạy:

```powershell
& 'E:\ASM_MachineLearning\scripts\dnse_phase_1_4_smoke.ps1'
```

Chọn **một** cách, không chạy hai lệnh live liên tiếp. Agent chưa chạy cả hai cách vì process Codex không có credential và không phải PowerShell Owner. Không tự nạp `.env` vào một process khác để gọi API.

Launcher chỉ in một JSON summary đã kiểm tra schema: trạng thái credential/xác thực, numeric HTTP status, số records, validation và error code cố định. Không relay headers, signature, response body, stderr hoặc exception repr. Nếu chuyển kết quả cho Codex để cập nhật báo cáo, chỉ chuyển JSON summary này; không gửi `.env` hoặc nội dung terminal khác. Chưa có summary live trong tác vụ hiện tại.

Sau khi chạy xong, Owner có thể xóa hai biến khỏi process environment:

```powershell
Remove-Item Env:\DNSE_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:\DNSE_API_SECRET -ErrorAction SilentlyContinue
```

Agent không tạo, sửa hoặc đọc nội dung `.env`. Git ignore không mã hóa file. `.env.example` luôn chỉ là mẫu; không điền credential thật vào đó.

## 4. Adapter Phase 1.3 và cách chạy sau xác nhận

Tái sử dụng `DNSECredentials`, `DNSEHttpClient` và `DNSEDailyMarketProvider` hiện có. Không triển khai signer, HTTP authentication hoặc cơ chế đọc secret thứ hai.

Phạm vi smoke dự kiến cho lần kiểm tra này:

- Symbol **HPG**, mapping **STOCK**, resolution **1D**.
- Khoảng ngày **2026-11-21 đến 2026-11-30**, tính cả hai đầu: 10 ngày lịch, kết thúc trước ngày hiện tại của tác vụ. Đây không phải cam kết có đủ 10 phiên giao dịch.
- `DailyMarketRequest(..., max_records=10)`; không cắt response vượt giới hạn để biến thành PASS.
- Client hiện có được cấu hình `timeout_seconds=10`, `max_retries=0`, `max_response_bytes=65536`.
- Adapter hiện có được cấu hình `max_pages=2`: tối đa hai HTTP requests và không có automatic retry.
- Launcher chạy trực tiếp `python.exe` với `-I -S -X utf8 -B`, giữ stdout/stderr trong bộ nhớ và áp deadline **35 giây** cho worker; quá hạn thì kill worker, chờ tối đa 5 giây cleanup. Bước resolve interpreter nằm trước deadline worker. Socket timeout 10 giây không phải wall-clock deadline; chạy worker trực tiếp sẽ thiếu deadline tổng thể này.
- Chỉ báo PASS khi có **1–10 bản ghi** và mọi kiểm tra bắt buộc đều đạt. Zero records phải được báo rõ, không xem là smoke dữ liệu thành công.
- Chỉ giữ response trong bộ nhớ. Không ghi staging hay dữ liệu ở nơi khác khi chưa được phép rõ ràng.

Các kiểm tra bắt buộc trên response thật, hiện đều **NOT_RUN**:

| Kiểm tra | Trách nhiệm/cách kiểm tra đã rà soát |
|---|---|
| HTTP status | HTTP client hiện có từ chối non-2xx; chỉ quan sát numeric status tại transport hiện có, không log headers/body/signature |
| Response schema | Adapter yêu cầu JSON object; `t`, `o`, `h`, `l`, `c`, `v` là list, cùng độ dài và có `nextTime` |
| Timestamp | Timestamp Unix nguyên dương, đổi được sang datetime, nằm trong requested bounds; kiểm tra không tương lai |
| OHLC | Giá hữu hạn, dương; `low <= open <= high` và `low <= close <= high` |
| Volume | Hữu hạn và không âm |
| Duplicates | Adapter từ chối trùng timestamp trong/giữa trang; bổ sung kiểm tra unique `(ticker, trading_date)` khi chạy daily smoke |
| Provenance | Provider `dnse`, provider name `DNSE`, `source_record_id` nhất quán với STOCK/HPG/timestamp, retrieval timestamp có timezone, schema version đúng |
| Metadata chưa có bằng chứng | Giữ `exchange=None`, `currency=None`, `adjustment_policy=unknown`; không suy đoán `available_at` |
| Record/page bounds | Không quá 10 records hoặc 2 trang; lỗi pagination/response quá lớn phải được báo FAIL |

Kết quả preflight không xác nhận authentication, HPG support, quyền sử dụng, coverage, lịch giao dịch, exchange, currency hay adjustment policy. Raw record vẫn giữ trạng thái `unvalidated`; kiểm tra smoke không tương đương normalized dataset acceptance.

## 5. Findings từ audit cách chạy

- `tests/conftest.py` cấm network/socket cho toàn bộ pytest bên dưới `tests/`. Vì vậy không dùng lệnh pytest integration hiện tại để gọi API thật và không nới guard này.
- `tests/integration/test_dnse_api.py` dùng adapter defaults (`max_pages=100`, HTTP retry=2) và assertion chỉ `<=10`; response rỗng vẫn có thể qua các assertion của test. Không dùng test này làm bằng chứng PASS cho Phase 1.4.
- Cách chạy sau xác nhận là đoạn Python local có phạm vi hẹp gọi trực tiếp adapter/client hiện có, với giới hạn nêu ở mục 4. Không chạy training, inference hoặc pipeline.
- `DNSECredentials` hiện là dataclass có `repr` mặc định. Không in object này hoặc dùng traceback có locals; khi chạy live chỉ xuất error code nằm trong allowlist, status và số records, không xuất exception repr hoặc provider body. Chưa sửa source authentication trong Phase 1.4.

## 6. Kiểm thử preflight trước đó và lệnh đã chạy

Đã rà soát `pyproject.toml`, `tests/conftest.py`, DNSE source và synthetic test trước khi chạy. Plugin autoload bị tắt, chỉ chọn một file test synthetic; network/data guard được giữ nguyên.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTEST_ADDOPTS = ''
$env:PYTEST_PLUGINS = ''
py -3.12 -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging --tb=short -q tests/unit/test_dnse_provider.py
```

**Kết quả preflight trước đó, không chạy lại trong lần tiếp tục:** **20 passed, 0 failed, 0 skipped** (0.07 giây). Chỉ injected fake transport và dữ liệu synthetic; không có request DNSE thật, không dùng credential thật. Kết quả này không được ghi thành API smoke PASS.

Các kiểm tra cấu hình đã thực hiện: đọc `.gitignore`; `git check-ignore -v --no-index -- .env`; kiểm tra tên `.env` trong Git index; kiểm tra hai process environment variables chỉ bằng boolean; kiểm tra Python version. Chỉ khảo sát source/config/docs/tests tường minh ngoài firewall.

Chưa chạy live API integration/smoke vì environment của Codex không có credential; Owner đã xác nhận file `.env`, không yêu cầu xác nhận/nhập lại credential. Chờ chạy từ đúng PowerShell như mục 3. Không chạy backfill, full test suite, training, inference, EDA hoặc evaluation.

## 7. Files và bảo toàn phạm vi

**Đã tạo ở preflight trước:**
- `.env.example` — chỉ hai biến đúng tên và giá trị trống.
- `docs/PHASE_1_4_REPORT.md` — báo cáo này và hướng dẫn nhập local.

**Lần tiếp tục tạo:** `scripts/dnse_phase_1_4_smoke.py` và `scripts/dnse_phase_1_4_smoke.ps1`; **cập nhật:** báo cáo này. Không xóa file.

**Không sửa/xóa:** backend/source, adapter, authentication, tests, config, architecture hoặc `.gitignore`. Không ghi credential hoặc dữ liệu smoke. Không ghi đè dữ liệu cũ; không tạo `.env`/file secret tạm. Không cài dependency; không stage, commit hoặc thay đổi Git history.

Không truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép hoặc thay đổi `data/processed/`; không khảo sát bất kỳ thư mục dữ liệu nào. Không tải universe 10 mã, không backfill và không ghi `data/staging/dnse/`.

## 8. Bước còn lại trong đúng PowerShell Owner

1. Chạy launcher ở mục 3 để nạp `.env` và gọi live từ cùng phiên; không nhập lại credential.
2. Chỉ trả JSON summary an toàn để cập nhật HTTP status, records, validation và lỗi thực tế. Hiện chưa có bằng chứng live, không tuyên bố PASS hoặc authentication thành công.
3. Nếu cần lưu response thành công ở `data/staging/dnse/`, phải cấp quyền riêng; hiện vẫn không ghi.

Dừng tại bước chạy trong PowerShell Owner. Sau khi có kết quả live, cập nhật báo cáo và chờ Owner duyệt Phase 1.4. Chưa hoàn thành smoke test, chưa chuyển sang Phase 2.

## 9. Lần tiếp tục — runner và kiểm tra offline

- Worker tái sử dụng nguyên `DNSECredentials`, `DNSEHttpClient` và `DNSEDailyMarketProvider`; không sửa source authentication/adapter.
- HPG/STOCK/1D, ngày 2026-11-21 đến 2026-11-30, max_records=10, timeout=10 giây, max_retries=0, max_pages=2, max_response_bytes=65536. Transport observer chỉ giữ numeric status; request scope bị giới hạn đúng endpoint/symbol/type/resolution/date bounds. Không có request thứ ba.
- Chỉ `--live` qua launcher mới dùng network thật. Zero records trả `NOT_PASS` với `ZERO_RECORDS`; chỉ 1–10 records hợp lệ mới PASS. Response chỉ trong memory, không ghi file.
- `records_received` trong summary là tổng số phần tử `t` quan sát được trong JSON pages đã parse, kể cả khi validation sau đó thất bại; không phải số records được chấp nhận nếu khác PASS. `null` nghĩa là không xác định được (ví dụ shape sai hoặc worker bị dừng). Khi PASS, số này bằng số typed records, trong 1–10.
- Kết quả live chưa có: HTTP status/response validation NOT_RUN; 0 records thật được nhận; chưa có API error 401/403 hay lỗi provider thực tế nào được quan sát.

**Kiểm tra runner đã thực hiện trong lần tiếp tục:**

- Python `compile(...)`: PASS, không thực thi live code.
- PowerShell AST parser: 0 syntax errors.
- Chạy `& '.\scripts\dnse_phase_1_4_smoke.ps1' -CheckOnly`: `credential_configured=NO`, `api_smoke_test=NOT_RUN`, `error_code=CHECK_ONLY`. Chế độ này không đọc `.env`, không start worker và không có network.
- Harness Python qua stdin với `py -3.12 -I -S -X utf8 -B -`, injected fake transport và audit hook chặn socket/subprocess, vùng dữ liệu và mọi file write: **19 checks passed, 0 failed**. Các case: valid một/hai trang; thiếu credential không request; zero NOT_PASS; arrays lệch; volume âm; OHLC sai; 401; 403; 429 không retry; timeout không retry; JSON hỏng; duplicate timestamp; duplicate ngày daily; timestamp ngoài bounds; vượt record cap; vượt page cap; response quá lớn; stdout/exception canary không rò rỉ.
- PowerShell summary validator được kiểm tra riêng trong bộ nhớ: **3 passed, 0 failed** — relay summary PASS, giữ NOT_PASS/ZERO_RECORDS và từ chối unparsed output. Không start live worker hoặc đọc `.env` trong các checks này.
- Không lưu harness hoặc fake credential ra file; đây là checks synthetic trong bộ nhớ, không phải live API test. Không chạy full pytest suite hoặc test integration.

Review runner đã sửa native Git error path cho Windows PowerShell 5, bổ sung allowlist `ZERO_RECORDS` và cleanup process không phát exception khi chưa start. Không nới network guard của `tests/conftest.py`.

Không truy cập bất kỳ thư mục dữ liệu nào; không đọc `.env` bằng công cụ Codex. Không cài dependency, không ghi staging, không stage/commit hoặc thay đổi Git history.
