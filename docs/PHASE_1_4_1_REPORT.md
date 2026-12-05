# PHASE 1.4.1 — Investigate DNSE HTTP 400

**Ngày điều tra:** 2026-12-01 (Asia/Bangkok)  
**Phạm vi:** source audit, đối chiếu tài liệu chính thức, kiểm tra synthetic trong bộ nhớ và báo cáo. Không sửa source hoặc gọi lại DNSE market API.  
**Kết luận:** **ROOT_CAUSE_NOT_CONFIRMED**; đã xác nhận sai khác canonical signing target với SDK chính thức và điểm mất diagnostic HTTP 400. Chờ Owner duyệt bản sửa tối thiểu; không bắt đầu Phase 2.

## 1. Kết quả live do Owner cung cấp

| Trường | Bằng chứng hiện có |
|---|---|
| Credential configured | **YES**, theo kết quả live Owner cung cấp; không đọc lại credential hoặc `.env` |
| API authenticated | **NO** trong summary; nghĩa là chưa có positive authentication evidence |
| API smoke test | Không đạt — HTTP 400, `REQUEST_REJECTED` |
| HTTP status | **400**, theo Owner |
| Records received | **0 parsed OHLC records**, không đồng nghĩa error response body rỗng |
| DNSE error code / message thật | **UNKNOWN / UNKNOWN** — summary không giữ hai trường này |
| Request timestamp / server clock skew | Chưa có bằng chứng của lần gọi thực tế |
| Live requests trong Phase 1.4.1 | **0** |

Snapshot Phase 1.4 trước khi Owner cung cấp kết quả HTTP 400 được giữ làm lịch sử. Trạng thái NOT_RUN tại thời điểm đó không phủ nhận lần chạy live Owner vừa báo. Báo cáo hiện hành là tài liệu riêng, không sửa snapshot cũ.

**Không đủ bằng chứng để kết luận credential sai, thiếu quyền, query sai hoặc signature bị DNSE từ chối.** HTTP status 400 riêng lẻ không phân biệt được các trường hợp. Mã `OA-003` và `OA-400` dưới đây là ví dụ tài liệu, không phải mã đã quan sát được từ response thật.

## 2. Nguồn chính thức và cách thu thập

Truy cập ngày 2026-12-01; chỉ đọc public documentation/source. Không gọi `openapi.dnse.com.vn/price/ohlc` hoặc endpoint market/trading nào.

- **D1 — OHLC endpoint:** `https://developers.dnse.com.vn/docs/dnse/get-ohlc-history/`
- **D1a — dữ liệu Request/Response của chính trang D1:** `https://developers.dnse.com.vn/assets/js/3f1b4e7c.c1b2e3fa.js`. HTML tĩnh chỉ có khung Request/Response; schema tham số nằm trong public Docusaurus chunk. Đọc chunk như text, không execute JavaScript.
- **D2 — Authentication:** `https://developers.dnse.com.vn/docs/guide/intro/authentication/`
- **D3 — API versioning:** `https://developers.dnse.com.vn/docs/guide/versioning/api/`
- **D4 — SDK chính thức**, được D2 liên kết đến repository `dnse-tech/openapi-sdk`; đã pin commit **8ae244f199ae9c82f342e8d409a8762d73af644a**:
  `https://github.com/dnse-tech/openapi-sdk/blob/8ae244f199ae9c82f342e8d409a8762d73af644a/python/dnse/api/common.py`
- **D5 — Error Codes:** `https://developers.dnse.com.vn/docs/guide/error_codes/`
- **D6 — HTTP field names:** RFC 9110 §5.1, `https://www.rfc-editor.org/rfc/rfc9110.html#section-5.1`.

Source SDK chỉ làm evidence tham chiếu, không tải đè repository local, không cài/import/chạy SDK. Không dùng DEBUG của SDK: ví dụ SDK có nhánh in headers/body, không phù hợp yêu cầu bảo mật của dự án.

## 3. Đối chiếu request và authentication

Các đường dẫn source dưới đây tính từ `E:\ASM_MachineLearning`; số dòng là source hiện tại khi điều tra.

| Hạng mục | Tài liệu/evidence | Source local và kết luận |
|---|---|---|
| Method / endpoint | D1: `GET /price/ohlc` | `dnse_http.py:44`, `dnse_adapter.py:29,177–186`: khớp method/path; host tại `dnse_http.py:23–24` |
| Symbol | D1: query `symbol` | Worker `:120,151,157`: chỉ `HPG`; việc HPG có dữ liệu/quyền account vẫn chưa chứng minh |
| Type | D1: có `STOCK` | Worker `:120,151`: `STOCK`, không tự đổi loại |
| Resolution | D1: có `1D` | `dnse_adapter.py:30,181`, worker `:121,153`: `1D` |
| from / to | D1: integer; ví dụ tương thích Unix seconds, response `t` ghi rõ seconds | `dnse_adapter.py:35–44`: `int(datetime.timestamp())`, không nhân 1000; kết quả tính offline ở mục 4 |
| API key header | D1: `X-API-Key` | `dnse_auth.py:156`: `X-Api-Key`. Khác casing tên field không phải lỗi theo D6; không kiểm tra/in giá trị |
| Date header | D1 yêu cầu `X-Aux-Date`; D2 cho phép tên Date được cấu hình riêng | `dnse_auth.py:95,103–104,133,158`: dùng `X-Aux-Date`, không có evidence cần đổi sang `Date` |
| Signature header | D2: HTTP Signature | `dnse_auth.py:147–158`: có cấu trúc Signature và `headers="(request-target) x-aux-date"`; không in header thực tế |
| HMAC và encoding | D2: HMAC-SHA256/UTF-8, Base64, percent-encode ba ký tự `+ / =` | `dnse_auth.py:114–122`: khớp các bước; chưa chứng minh secret pair thực tế hợp lệ |
| Nonce / newline / method | D2: nonce UUID4 hex; LF giữa dòng, không LF cuối; method lower-case | `dnse_auth.py:76–78,107–110,141`: quy tắc tương ứng |
| Date ký = Date gửi | D2 yêu cầu cùng giá trị | `dnse_auth.py:140,143,158`: một biến `date_header` dùng cả hai chỗ; client tạo headers mỗi request tại `dnse_http.py:145–152` |
| API version | D3 liệt kê **2026-07-23**, chưa áp sunset tự động; D1 dùng bản này làm ví dụ | `dnse_auth.py:132,162`, `dnse_http.py:85`: pin `2026-07-23`; không có bằng chứng version này không được hỗ trợ |
| Canonical target | D4 dùng URL **path-only** | Local ký **path + query**; sai khác đã xác nhận, xem mục 4 |

D2 nêu cửa sổ lệch giờ cho phép là ±1 phút. Date nhất quán trong code không chứng minh Windows clock của lần gọi thật nằm trong cửa sổ đó. Chưa đo clock skew và không tự tạo bằng chứng timestamp cho request cũ.

D3 có một số ngày/version dùng để minh họa mapping; không coi chúng là release thực. Kết luận hỗ trợ `2026-07-23` dựa vào phần API Versions thực tế và D1, không dựa vào ví dụ minh họa.

## 4. Sai khác đã xác nhận: signing path có thêm query

### 4.1. Query và đơn vị thời gian

`dnse_adapter.py:42–44` chuyển ngày inclusive theo UTC+7. Với range Owner chỉ định, phép tính offline cho:

```text
from = 1795194000
to   = 1796057999
```

Tương ứng 2026-11-21 00:00:00 +07:00 đến 2026-11-30 23:59:59 +07:00. Đây là **seconds**, không phải milliseconds; 10 ngày lịch không đồng nghĩa 10 phiên có dữ liệu.

### 4.2. Local so với SDK

- Local: `dnse_adapter.py:177–186` ghép `path + ? + query`; `dnse_http.py:132–139` đối chiếu full target với URL; `dnse_auth.py:107–110` đưa nguyên target vào dòng canonical đầu tiên.
- SDK D4, dòng **61–75**: lấy `parsed.path` rồi truyền path vào `build_signature`; dòng **26–30** ghép canonical. URL gửi tại dòng **88** vẫn giữ query. Số dòng D4 theo raw file có 111 dòng tại commit đã pin.

Do đó **query đang được local đưa vào nội dung ký trong khi D4 không làm vậy**. Kiểm tra synthetic xác nhận hai canonical inputs và hai HMAC khác nhau, không in chuỗi ký hoặc digest.

Đây là sai khác có evidence để đề xuất chỉnh. **Chưa xác lập quan hệ nhân quả với HTTP 400 vừa nhận:** không có provider code/message thật hoặc xác nhận backend về lần request đó. Không gọi lại API để thử đoán trong Phase 1.4.1.

`tests/unit/test_dnse_provider.py:58–78` hiện kỳ vọng query trong canonical. Synthetic tests cũ chứng minh quy ước nội bộ, không phải interoperability vector độc lập từ DNSE.

## 5. Vì sao hiện chỉ thấy REQUEST_REJECTED

1. `_stdlib_transport` đã nhận bounded HTTP error body tại `dnse_http.py:48–50`.
2. `DNSEHttpClient.get_json()` gặp HTTP 400 thì raise `DNSE_REQUEST_REJECTED` tại `:222–226`, trước JSON parsing ở `:227–233`. Provider code/message không được phân loại.
3. Worker `ObservedClient` chỉ append payload khi `super().get_json()` thành công (`scripts/dnse_phase_1_4_smoke.py:139–143`). HTTP 400 không tạo parsed payload.
4. Worker map mã chung sang `REQUEST_REJECTED` tại `:45,229`. `records_received=0` tại `:239–242` là tổng trên danh sách payloads rỗng.
5. `api_authenticated` chỉ chuyển YES sau `fetch_daily()` thành công (`:159–161`), nên NO hiện tại không phải kết luận riêng rằng key/secret sai.

D1 minh họa HTTP 400 với `OA-003`; D2 minh họa lỗi authorization với `OA-400`; D5 yêu cầu xem cả status và provider code. Không gán mã ví dụ làm mã mặc định cho request thực tế. Ngay cả `OA-400` cũng không đủ để xác định mọi lỗi là signature: tài liệu lỗi dùng mã này cho bad request chung.

## 6. Đề xuất diagnostic an toàn — chưa triển khai

Cách thay đổi nhỏ: tại `bounded_transport` trong worker (`:110–137`), sau khi nhận tuple status/body, phân loại bounded non-2xx error JSON trong memory trước khi client hiện hữu bỏ body. Giữ nguyên error contract `REQUEST_REJECTED` của client; không đưa raw body vào `ProviderError`.

Chỉ xuất thêm các trường schema đã duyệt:

| Trường đề xuất | Quy tắc |
|---|---|
| `http_status` | Numeric status thực tế, không lấy từ text tùy ý trong body |
| `dnse_error_code` | Chỉ token exact-match allowlist đã đối chiếu tài liệu, ví dụ `OA-003`, `OA-400`, `OA-401`; ngoài allowlist trả `UNRECOGNIZED`, không đọc được trả `UNAVAILABLE` |
| `diagnostic_message` | Message cố định do ứng dụng định nghĩa, được chọn sau khi kiểm tra exact code/message; không relay text provider |
| `diagnostic_state` | Enum nhỏ: `ALLOWLISTED`, `SUPPRESSED`, `UNAVAILABLE` |

Quy tắc đề xuất:

- Giới hạn riêng error JSON, ví dụ tối đa 8 KiB trong response cap hiện có 65,536 bytes. Vượt giới hạn thì suppress; không cắt body rồi cố parse/in.
- UTF-8/JSON object hợp lệ, code/message đúng kiểu; payload bất thường, key trùng, HTML, nested/malformed hoặc không nhận diện được đều fail closed. Không gọi endpoint phụ.
- Message chỉ cho qua bằng **exact documented allowlist → constant local message**. Không dùng regex loại vài ký tự, truncate, encode hoặc Base64 để đưa text còn lại ra ngoài.
- Code chung không được tự phân loại thành lỗi cụ thể. Ví dụ `OA-401` trong tài liệu versioning và error catalogue có ngữ cảnh khác nhau; cần đối chiếu cả message/endpoint, không chỉ token.
- Mã/message không nhận diện được: giữ HTTP status, trả thông báo cố định rằng chi tiết đã bị suppress. Không log raw message để “debug sau”.
- Cập nhật worker và PowerShell cùng lúc: launcher `scripts/dnse_phase_1_4_smoke.ps1:135–160` đang chỉ cho đúng bảy top-level fields và allowlist hiện có. Không đơn giản cho phép mọi field/code mới.
- Tuyệt đối không xuất credential, signature, request headers, credential object, signing string thật, raw response body hoặc exception repr. Không bật DEBUG/verbose để thu lại các phần này.

Không thể khôi phục provider code/message từ summary hiện có. Không tìm log/raw body và không yêu cầu Owner gửi response nguyên bản hoặc credential.

## 7. Bản sửa tối thiểu đề xuất — chờ Owner duyệt

### A. Đồng bộ signing path với SDK D4

- Giữ `_validate_url(url, request_target)` đối chiếu **full path + query** và các giới hạn HTTPS/host hiện có.
- Sau validation, lấy `urlsplit(url).path or '/'` làm đầu vào cho signer hiện hữu tại `dnse_http.py:149–152`. Không bỏ query khỏi request gửi đi, không nới guard URL và không tạo signer/authentication thứ hai.
- Giữ `X-Aux-Date`, Date dùng chung một lần, nonce mới, encoding và version `2026-07-23`.
- Điều chỉnh docstring/contract và synthetic expectations để phân biệt outgoing target với signing path. Không cần sửa data adapter để thay symbol/date/schema.

### B. Diagnostic HTTP 400

- Phân loại an toàn ở transport observer của worker như mục 6; cập nhật JSON schema/allowlists của PowerShell đồng bộ.
- Thêm/điều chỉnh synthetic cases trong `tests/unit/test_dnse_provider.py` và checks của runner: outgoing URL vẫn giữ query; signature dùng literal path; mismatch full target vẫn bị chặn; cùng Date/header; error body known/unknown/malformed/canary không rò thông tin.

**Các file có thể cần sửa sau phê duyệt:** `src/asm_ml/data/providers/dnse_http.py`, docstring/contract liên quan trong `dnse_auth.py`, `scripts/dnse_phase_1_4_smoke.py`, `scripts/dnse_phase_1_4_smoke.ps1`, test synthetic liên quan và báo cáo kết quả sau sửa. Đây là đề xuất, **chưa sửa file nào trong danh sách này**.

Không đề xuất đổi credential, thay version thử nghiệm, đổi sang `Date` hoặc nới validation. Chỉ sau kết quả live được Owner cho phép mới có thể xác nhận hiệu quả đối với API thật.

## 8. Kiểm tra đã chạy và lệnh sau phê duyệt

### Đã thực hiện trong Phase 1.4.1

- Đọc các source được yêu cầu, runner/worker, synthetic auth expectations và báo cáo Phase 1.4 bằng đường dẫn tường minh ngoài firewall.
- Đọc public docs, public documentation asset và pinned SDK như text; không execute SDK/JavaScript, không cài dependency.
- Harness Python qua stdin: `py -3.12 -I -S -X utf8 -B -`; audit hook chặn socket/subprocess, vùng dữ liệu và file writes. Chỉ dùng synthetic credentials được tạo trong memory, không đọc process credentials/`.env`.
- **8 checks passed, 0 failed:** seconds/bounds; query scope; Date dùng chung; version pin; canonical discrepancy; HMAC discrepancy; hai provider error codes synthetic cùng bị gộp; nonempty error body vẫn báo 0 parsed OHLC records. Các chữ PASS này xác nhận quan sát audit, không xác nhận implementation tương thích DNSE.
- Không chạy pytest suite, full suite hoặc live integration. Không tái sử dụng kết quả synthetic để tuyên bố API authenticated.

### Lệnh kiểm tra synthetic sau khi Owner duyệt và triển khai bản sửa

**Chưa chạy các lệnh này trong Phase 1.4.1.** Test expectations/vector cần cập nhật theo phạm vi được duyệt trước; không giữ nguyên test kỳ vọng sai rồi xem PASS là bằng chứng tương thích.

```powershell
Set-Location -LiteralPath 'E:\ASM_MachineLearning'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTEST_ADDOPTS = ''
$env:PYTEST_PLUGINS = ''
py -3.12 -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging --tb=short -q tests/unit/test_dnse_provider.py
```

Chỉ chạy nếu đã rà soát test/import/fixtures ngoài firewall và xác nhận guard vẫn hoạt động. Thêm synthetic diagnostic tests được duyệt trước khi xem runner sẵn sàng.

### Lệnh live chỉ sau Owner cho phép riêng lần thử lại

**Không chạy trong tác vụ điều tra này.** Sau phê duyệt sửa, synthetic checks đạt và Owner cho phép retry live, chạy một lần từ PowerShell local của Owner:

```powershell
& 'E:\ASM_MachineLearning\scripts\dnse_phase_1_4_smoke.ps1' -LoadDotEnv
```

Giữ nguyên HPG/STOCK/1D, date range 2026-11-21–2026-11-30, max_records=10, timeout=10 giây, max_retries=0, max_pages=2 và worker deadline 35 giây. Không bật DEBUG, không ghi response/staging. Khi lỗi, chỉ dùng summary có provider code/message đã allowlist; không gửi raw response hoặc credential.

## 9. Giới hạn, file thay đổi và điểm dừng

**Chưa xác minh:** provider error code/message thật; clock skew lúc gọi; secret pair/permission/account policy; server canonical verification thực tế cho request cũ; có intermediary nào thay request hay không; HPG coverage và OHLC data quality. Không suy đoán exchange, currency hoặc adjustment policy.

**File duy nhất được tạo:** `docs/PHASE_1_4_1_REPORT.md`. Không sửa/xóa backend source, adapter/authentication, runner, tests, config, credentials hoặc báo cáo cũ. Không cài dependency, stage/commit hoặc đổi Git history.

Không truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép hoặc thay đổi `data/processed/`; không khảo sát bất kỳ thư mục dữ liệu nào. Không ghi staging; không chạy backfill, training, inference hoặc Phase 2.

**Dừng điều tra tại đây.** Owner cần duyệt phạm vi A/B ở mục 7; việc duyệt sửa source không tự động cho phép thêm live request. Root cause cụ thể của HTTP 400 vẫn chưa được xác nhận; sai khác canonical và thiếu diagnostic đã có evidence để review.

## 10. Owner-approved implementation addendum — 2026-12-01

Phần 1–9 là snapshot điều tra trước khi Owner duyệt triển khai. Phần này ghi trạng thái hiện hành sau khi thực hiện Fix A + B theo phạm vi được duyệt.

### Trạng thái

- `CODE_IMPLEMENTED`: **YES** — đã triển khai path-only canonical signing và bounded safe diagnostics.
- `SYNTHETIC_TESTED`: **YES** — test được chọn rõ ràng đạt **41 passed, 0 failed, 0 skipped**.
- `LIVE_API_VERIFIED`: **NO** — chưa và không gọi DNSE API thật trong tác vụ này.

### Files đã sửa

- `src/asm_ml/data/providers/dnse_http.py`
- `src/asm_ml/data/providers/dnse_auth.py`
- `scripts/dnse_phase_1_4_smoke.py`
- `scripts/dnse_phase_1_4_smoke.ps1`
- `tests/unit/test_dnse_provider.py`
- `docs/PHASE_1_4_1_REPORT.md`

Không sửa adapter, provider registry, config, credential hoặc file khác. Không stage/commit và không thay đổi Git history.

### Canonical signing trước và sau

- **Trước:** client kiểm tra URL/request target đầy đủ, rồi ký cả path và query.
- **Sau:** validation hiện có tiếp tục so khớp chính xác full outgoing path + query với request target, cùng HTTPS và DNSE host allowlist. URL gửi đi vẫn giữ query. Client truyền `urlsplit(url).path or "/"` cho signer hiện tại; signer từ chối canonical input có query/fragment.
- Giữ HMAC-SHA256, UTF-8, Base64/percent-encoding, UUID4 nonce, LF separator không newline cuối, `X-API-Key`, `X-Aux-Date`, một Date dùng cho cả ký và request, và API version `2026-07-23`. Không tạo signer thứ hai.

### Diagnostic schema và mapping

Worker và PowerShell dùng cùng 10 top-level fields; ba field mới là:

- `dnse_error_code`: `OA-003`, `OA-400`, `OA-401`, `UNRECOGNIZED`, hoặc `UNAVAILABLE`.
- `diagnostic_message`: chỉ một trong các constant do ứng dụng định nghĩa; message provider không được relay.
- `diagnostic_state`: `ALLOWLISTED`, `SUPPRESSED`, hoặc `UNAVAILABLE`.

Allowlist theo status và ngữ cảnh endpoint OHLC cố định: `(400, OA-003)`, `(400, OA-400)`, `(401, OA-401)`. Mapping chỉ nêu DNSE đã trả một mã lỗi request/authentication được tài liệu hóa; không kết luận credential sai, signature sai hoặc thiếu quyền. Code không đúng ngữ cảnh trả `UNRECOGNIZED`/`SUPPRESSED`. Body không thể đọc/parse an toàn trả `UNAVAILABLE`.

Parser chỉ xử lý error body trong memory, tối đa 8 KiB và trong tổng cap response hiện tại 65,536 bytes. Chỉ nhận UTF-8 JSON object có cấu trúc top-level được hỗ trợ; từ chối malformed JSON, HTML, duplicate keys, trường code/message thiếu hoặc sai kiểu, nested/extra structure, status context không khớp và body vượt giới hạn. Không cắt body để cố parse. `DNSEHttpClient` vẫn giữ nguyên error contract; raw body không được thêm vào `ProviderError`.

PowerShell kiểm tra đúng schema, enum, code-message-state tuple và từ chối field lạ hoặc giá trị không hợp lệ trước khi in. Credential, signature/header, signing string, response body và exception repr không được ghi vào summary/log. Diagnostic message luôn là constant trung tính.

### Synthetic tests và lệnh đã chạy

Đã chạy duy nhất test file được chỉ định, với plugin autoload tắt, import/fixture đã rà soát và `tests/conftest.py` giữ network/filesystem guard:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTEST_ADDOPTS = ''
$env:PYTEST_PLUGINS = ''
py -3.12 -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging --tb=short -q tests/unit/test_dnse_provider.py
```

Kết quả thực tế: **41 passed in 0.21s; 0 failed; 0 skipped**. Coverage bao gồm path-only HMAC/signature, query outgoing được giữ nguyên, URL guard, status/code diagnostics, unknown/missing/malformed/nested/duplicate/oversized response bodies, canary suppression, total response cap, zero-record `NOT_PASS` và schema đồng bộ worker/PowerShell. PowerShell `Parser.ParseFile` syntax check cũng đạt; launcher không được execute.

Không gọi DNSE OHLC/API hoặc endpoint phụ; synthetic tests chỉ dùng transport injected, credential giả và không dùng network. Public developer documentation được đọc riêng để xác nhận mapping; không tải/cài/chạy SDK. `data/processed/` không được truy cập, liệt kê, tìm kiếm hoặc dùng làm fixture/input. Không chạy pytest root discovery, full suite, live smoke, training, inference, staging hay Phase 2.

### Giới hạn còn lại và điểm dừng

Không có bằng chứng mới về request HTTP 400 thật, tính hợp lệ của credential, quyền tài khoản, clock skew, coverage hoặc OHLC data quality. Kết quả synthetic chỉ xác nhận hành vi code và không phải xác thực DNSE. Dừng tại đây; cần Owner duyệt riêng trước mọi live smoke test tiếp theo.

## 11. Owner-authorized Phase 1 completion follow-up — 2026-12-02

Phần 1–10 là snapshot của lần điều tra/sửa trước. Trong tác vụ hoàn tất Phase 1,
test được chỉ định đã chạy lại từ thư mục `tests/` với plugin autoload tắt và
`tests/conftest.py` giữ guard hoạt động:

```powershell
py -3.12 -X utf8 -B -m pytest -c ..\pyproject.toml --rootdir=. --confcutdir=. --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging --tb=short -q .\unit\test_dnse_provider.py
```

Kết quả: **41 passed, 0 failed, 0 skipped**. PowerShell AST parser check trên
`scripts/dnse_phase_1_4_smoke.ps1` trả `PARSER_OK`. Không thay đổi Fix A/B source.

Theo yêu cầu smoke test được Owner cho phép, launcher chạy một lần với
`-LoadDotEnv`. Summary đã kiểm tra schema/allowlist ghi credential configured,
authentication `YES`, HTTP 200, smoke `PASS` và 5 records. Tất cả validation
trong summary đều `PASS`: HTTP status, adapter, response schema, timestamp và
bounds, OHLC, volume, duplicate timestamps/trading dates, provenance, record/page
limits và metadata chưa biết. Request chỉ giới hạn HPG/STOCK/1D, tối đa 10 bản
ghi trong bounds 2026-11-21 đến 2026-11-30. Không retry liên tục, gọi endpoint
phụ, hiển thị credential/signature/raw body hoặc lưu record vào repository.

Kết quả này chỉ xác nhận authentication và smoke request của symbol/bounds đã
thử; `DATA_COVERAGE_VERIFIED` và `PROVIDER_PERMISSION_VERIFIED` vẫn `NO` theo
registry hiện tại. Xem `docs/PHASE_1_COMPLETION_REPORT.md` để biết Docker và
trạng thái Phase 1 tổng thể.

Điểm dừng và yêu cầu xin phép ở mục 9–10 mô tả snapshot trước follow-up này;
chúng không phủ nhận smoke đã chạy trong mục 11 và không cho phép live request
mới ngoài phê duyệt tương ứng.
