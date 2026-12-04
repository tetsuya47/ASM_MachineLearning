# Data Provider Permission Assessment — B9

**Project:** ASM_MachineLearning
**Assessment date / ngày truy cập các nguồn công khai:** 2026-12-03, Asia/Bangkok
**Version:** 0.2.0 — B9.2_OWNER_PURPOSE_CONFIRMED; B9_CLOSURE_OPEN; EXECUTION_BLOCKED
**Owner purpose update:** 2026-12-03, theo yêu cầu B9.2; không thực hiện research web hoặc xác minh provider mới ở lần cập nhật này.
**Scope:** DNSE và Vietcap qua các route đã có trong source local; chỉ nghiên cứu tài liệu và đối chiếu source, không gọi API thị trường.
**Authority:** [AGENTS.md](../AGENTS.md), [Data Readiness Specification v0.1.0](DATA_READINESS_SPECIFICATION.md), [Data Source Policy](DATA_SOURCE_POLICY.md).
**Review:** Codex; Owner purpose đã CONFIRMED. Chưa có provider permission grant phù hợp trong bằng chứng được xem xét; xác nhận mục đích của Owner không cấp quyền dữ liệu hoặc quyền chạy live.

## 1. Executive summary

**Chưa có provider nào APPROVED cho việc thu thập, lưu trữ và sử dụng dữ liệu Daily của ASM để nghiên cứu/huấn luyện ML. Không đề xuất kích hoạt provider hoặc chạy live test lúc này.**

| Provider được đánh giá | Owner purpose | Provider permission | Bằng chứng quyền exact route | Runtime gate |
|---|---|---|---|---|
| `dnse_vn_market_data` | **CONFIRMED** | **NEEDS_PROVIDER_CONFIRMATION** | **NOT_VERIFIABLE** | **BLOCKED** |
| `vietcap_vn_market_data` | **CONFIRMED** | **NEEDS_PROVIDER_CONFIRMATION** | **NOT_VERIFIABLE** | **BLOCKED** |

Owner đã xác nhận dự án **Academic research / student project**, dùng historical Daily OHLCV cho nghiên cứu ML và huấn luyện mô hình. **Commercial use không được phê duyệt hoặc mặc định.** Hai provider tiếp tục được đánh giá song song; chỉ xem xét sử dụng nguồn có permission đầy đủ và vượt qua technical/data verification. Không mặc định cả hai được phép, không tự chọn hoặc fallback.

`NEEDS_PROVIDER_CONFIRMATION` nghĩa là vẫn cần văn bản từ bên có quyền cấp phép cho đúng route, chủ thể và use case. Owner purpose confirmation không thay thế quyền của nhà cung cấp/sở giao dịch, không phải authorization cho live retrieval hoặc Phase 2. `BLOCKED` giữ runtime gate đóng khi thiếu evidence.

Phân loại trong báo cáo này:

- `APPROVED`: evidence đủ, đúng route/chủ thể/use case/phạm vi và được review.
- `BLOCKED`: có hạn chế rõ không phù hợp với cách sử dụng đang xét, hoặc gate thực thi chưa đáp ứng điều kiện bắt buộc.
- `CONFIRMED` ở Owner purpose: mục đích do Owner xác nhận trong yêu cầu B9.2 ngày 2026-12-03; không phải data license.
- `NEEDS_PROVIDER_CONFIRMATION`: chờ permission phù hợp của nhà cung cấp; thay phân loại mục đích còn chờ Owner ở snapshot B9 trước B9.2.
- `NOT_VERIFIABLE`: chưa đủ evidence để kết luận fact/quyền/capability cụ thể.

Đây là vocabulary đánh giá tài liệu, không sửa enum runtime hoặc registry. Không biến khả năng gửi request, code MIT, tham số lookback hay HTTP 200 thành quyền sử dụng dữ liệu.

## 2. DNSE assessment

### 2.1. Route thực tế và phạm vi tài liệu

Source hiện có là [vendored dnse.py](../src/asm_ml/data/providers/vn_market_data/dnse.py), được load bởi [adapter](../src/asm_ml/data/providers/vn_market_data_adapter.py). Đối chiếu static cho thấy:

```text
Provider ID: dnse_vn_market_data
GET https://services.entrade.com.vn/chart-api/v2/ohlcs/{stock|index}
Query: from, to, symbol, resolution=1D
```

Code khai báo User-Agent/Accept, không gửi key/token ở source này. Đây là mô tả implementation, **không xác minh anonymous access hoặc quyền automation hiện hành**. Host/path trên chưa có tài liệu API/giấy phép exact-route được tìm thấy trong tập nguồn chính thức đã xem.

DNSE OpenAPI được tài liệu hóa ở route khác: `GET /price/ohlc` [D05]. Vì vậy không chuyển auth, quota hoặc permission của LightSpeed/OpenAPI sang Entrade chart API. [Audit cũ](PHASE_1_DATA_READINESS_AUDIT.md) và bounded HPG smoke trong [completion report](PHASE_1_COMPLETION_REPORT.md) thuộc legacy OpenAPI; không chứng minh hai route vn-market-data.

### 2.2. Kết luận theo quyền/điều kiện

| Hạng mục | Kết quả B9 cho route đang dùng | Cơ sở / phần còn thiếu |
|---|---|---|
| API access, automation, account entitlement | NOT_VERIFIABLE | Chưa có exact-route access agreement; hành vi không-auth của code không đủ. |
| Account/key/auth | NEEDS_PROVIDER_CONFIRMATION | OpenAPI có account ACTIVE/đăng ký và key/signature [D03], [D04]; chưa chứng minh cùng policy với chart API. Không kiểm tra tài khoản hoặc secrets. |
| Historical OHLCV / STOCK và INDEX | NOT_VERIFIABLE | [D05], [D07] mô tả OpenAPI, không bảo đảm chart-route coverage. |
| Internal storage, backups, thời hạn giữ, xóa/revoke | NOT_VERIFIABLE | Chưa có market-data retention grant đúng route; cache advice [D06] không thay data license. |
| ML research, features, model training/evaluation, model artifacts | NOT_VERIFIABLE | Chưa có grant cho ASM. Hạn chế mục đích tại [D01] là lý do phải xin xác nhận rõ, không tự mượn quyền từ route khác. |
| Raw/derived sharing, công bố báo cáo/model | NEEDS_PROVIDER_CONFIRMATION | Cần điều kiện riêng theo phạm vi chia sẻ và bên cấp quyền. |
| Rate, quota, burst/concurrency, lookback/page caps | NOT_VERIFIABLE | Không có quota chart-route đã xác minh. Không dùng số của [D06] làm ngân sách cho route này. |

**Hạn chế đã biết, có giới hạn applicability:** LightSpeed terms mục 2đ giới hạn dữ liệu cho giao dịch của khách hàng và hạn chế chuyển raw/processed information cho bên thứ ba; distribution cần chấp thuận theo điều khoản [D01]. Nếu muốn dùng LightSpeed cho mục đích ASM research ngoài grant công khai, gate vẫn BLOCKED đến khi có quyền bổ sung. Đây không phải kết luận áp nguyên điều khoản đó cho Entrade chart route.

Điều khoản Entrade/Encapital bảo lưu quyền chưa cấp và hạn chế sao chép thành phần Hệ thống [D02]. Phải xác định bên có quyền cấp data license và applicability tới chart host/path; quan hệ thương hiệu không tự chứng minh chuỗi quyền.

## 3. Vietcap assessment

### 3.1. Route thực tế

[Vendored vietcap.py](../src/asm_ml/data/providers/vn_market_data/vietcap.py) khai báo:

```text
Provider ID: vietcap_vn_market_data
POST https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart
Body: timeFrame=ONE_DAY, symbols=[wire_symbol], to, countBack
```

Source gửi browser-style headers, không khai báo API key/token. Không request nào được gửi trong B9. Không kết luận rằng API public, anonymous, ổn định hoặc được phép sử dụng bằng chương trình.

### 3.2. Kết luận theo quyền/điều kiện

| Hạng mục | Kết quả B9 | Cơ sở / phần còn thiếu |
|---|---|---|
| API access, automation, entitlement | NOT_VERIFIABLE | Chưa tìm thấy public official API contract/access grant cho exact chart route trong phạm vi review. |
| Account/auth | NEEDS_PROVIDER_CONFIRMATION | IQ UI có hướng dẫn đăng nhập [V02]; không suy requirement của chart route từ IQ hoặc headers của code. |
| Historical data capability | Có mô tả ở cấp sản phẩm; exact-route NOT_VERIFIABLE | IQ nói có lịch sử giá từ niêm yết [V03]; Web Trading có chart [V04]. Không thay OHLCV/API coverage guarantee. |
| Internal retention/backups/retrieval | NOT_VERIFIABLE | Chưa có grant quy định dataset, thời hạn lưu và xóa. |
| ML research/training/evaluation/model artifacts | NOT_VERIFIABLE | Chưa có quyền explicit cho ASM trong các nguồn đã review. |
| Rate/quota/countBack maximum/lookback | NOT_VERIFIABLE | Tham số/default của source local không phải giới hạn được provider phê duyệt. |
| Raw/derived distribution, publication | NEEDS_PROVIDER_CONFIRMATION | Cần grant và restrictions phù hợp [V01]. |

Website terms bảo lưu quyền và nêu ngoại lệ tải/in cho cá nhân [V01]. Ngoại lệ đó **không tự xác lập** quyền xây dataset nghiên cứu giữ dài hạn hoặc huấn luyện ML bằng API. Applicability cụ thể và giấy phép bổ sung phải được Vietcap xác nhận; không khẳng định mọi ML cá nhân bị cấm tuyệt đối.

## 4. Bảng so sánh hai provider

| Tiêu chí cho ASM qua exact route | DNSE / Entrade chart | Vietcap / Trading chart |
|---|---|---|
| Source đã có | Có, kiểm tra static | Có, kiểm tra static |
| Official exact-route access contract trong evidence review | Chưa có | Chưa có |
| Current account/anonymous entitlement | NOT_VERIFIABLE | NOT_VERIFIABLE |
| Internal market-data storage/retention grant | NOT_VERIFIABLE | NOT_VERIFIABLE |
| Explicit ASM ML usage grant | NOT_VERIFIABLE | NOT_VERIFIABLE |
| Conditions cần review | LightSpeed khác route [D01]; Entrade rights [D02] | Website IP/personal-use boundary [V01] |
| Quota/rate của exact route | NOT_VERIFIABLE | NOT_VERIFIABLE |
| Daily mapping và OHLCV semantics | Chưa verified theo từng instrument | Chưa verified theo từng instrument |
| 16 instruments / 5-year completeness | NOT_VERIFIABLE | NOT_VERIFIABLE |
| Owner purpose | CONFIRMED | CONFIRMED |
| Provider permission | NEEDS_PROVIDER_CONFIRMATION | NEEDS_PROVIDER_CONFIRMATION |
| Activation / live verification gate | BLOCKED | BLOCKED |

Không xếp hạng nguồn tốt hơn chỉ từ việc có nhiều trang hướng dẫn hơn. Route được tài liệu hóa tốt hơn không tự có quyền ML rộng hơn.

## 5. Bằng chứng và nguồn trích dẫn

Tất cả nguồn công khai dưới đây được đọc ngày **2026-12-03 (Asia/Bangkok)**. Các excerpt ngắn là bằng chứng cho nội dung hẹp đã ghi, không phải toàn bộ hợp đồng. Ngày truy cập khác ngày hiệu lực; nơi không hiển thị ngày/version được ghi rõ. Không đăng nhập, không mở API giá, không tải source/dataset hoặc lưu toàn văn các trang.

### D01 — Điều khoản Sản phẩm Lightspeed API

- **Issuer / document:** DNSE, Điều khoản Sản phẩm Lightspeed API.
- **URL:** <https://hdsd.dnse.com.vn/die-u-khoa-n-di-ch-vu-dnse/dieu-khoan-san-pham-dich-vu/dieu-khoan-san-pham-lightspeed-api.md>
- **Location:** mục 1, 2đ và 3. Ngày hiệu lực/version không thấy hiển thị trong nội dung đọc được.
- **Excerpt:** “chỉ được phục vụ cho mục đích giao dịch chứng khoán”.
- **Supports / limit:** purpose/sharing restrictions của LightSpeed; không phải grant ASM hoặc xác nhận applicability cho Entrade chart route.

### D02 — Sử dụng Hệ thống ứng dụng và Website điện tử

- **Issuer / document:** Encapital/Entrade, Điều kiện và Điều khoản.
- **URL:** <https://hdsd2.entrade.com.vn/dieu-khoan-va-dieu-kien-entrade/su-dung-he-thong-ung-dung-va-website-dien-tu>
- **Location:** 1.1, 3, 4.1–4.3, 5.2, 9.3. Mục 9.3 ghi hiệu lực **01/07/2024**; không xác nhận đây là mọi thỏa thuận hiện hành của Owner.
- **Excerpt:** “sự đồng ý bằng văn bản của Encapital”.
- **Supports / limit:** đăng ký/rights reservation ở Hệ thống được định nghĩa; chưa xác lập market-data grant exact host/path. Không coi quyền sử dụng phần mềm là quyền dữ liệu.

### D03 — Xác thực | DNSE OpenAPI

- **Issuer:** DNSE.
- **URL:** <https://developers.dnse.com.vn/docs/guide/intro/authentication/>
- **Location:** Xác thực ứng dụng; ngày hiệu lực/version tài liệu không xác định.
- **Excerpt:** “X-Api-Key, X-Signature và Date”.
- **Supports / limit:** OpenAPI yêu cầu identity/signature headers; không xác nhận account của project, entitlement hoặc cơ chế chart API. OTP/trading-token cho đặt lệnh không được suy thành yêu cầu OHLC.

### D04 — Câu hỏi thường gặp (FAQ) | DNSE OpenAPI

- **Issuer:** DNSE.
- **URL:** <https://developers.dnse.com.vn/docs/guide/faq/>
- **Location:** Đăng ký & Quản lý dịch vụ, câu 1–2; ngày hiệu lực/version không xác định.
- **Excerpt:** “trạng thái đang hoạt động (ACTIVE)”.
- **Supports / limit:** điều kiện đăng ký LightSpeed có tài khoản ACTIVE và quy trình xác nhận; không chứng minh Owner đã hoàn tất hoặc quy định đó áp cho Entrade chart.

### D05 — Lịch sử OHLC | DNSE OpenAPI

- **Issuer:** DNSE.
- **URL:** <https://developers.dnse.com.vn/docs/dnse/get-ohlc-history/>
- **Location:** endpoint summary; ngày hiệu lực/version không xác định.
- **Excerpt:** `GET /price/ohlc`.
- **Supports / limit:** mô tả historical OHLCV cho cổ phiếu, phái sinh, chỉ số; không chỉ định grant retention/ML hoặc bảo đảm 5 năm cho từng mã qua chart route.

### D06 — Rate Limits | DNSE OpenAPI

- **Issuer:** DNSE.
- **URL:** <https://developers.dnse.com.vn/docs/guide/ratelimits/>
- **Location:** Normal Rate Limits / Dữ liệu thị trường; Khuyến nghị; ngày hiệu lực/version không xác định.
- **Evidence value:** OHLC **50.000 request/giờ, 100.000/ngày**, theo APIKey và endpoint OpenAPI; tài liệu có khuyến nghị cache.
- **Supports / limit:** chỉ áp phạm vi OpenAPI công bố. Không chuyển quota sang Entrade; cache advice không xác lập thời hạn lưu hay quyền ML.

### D07 — Enums Dữ liệu thị trường | DNSE OpenAPI

- **Issuer:** DNSE.
- **URL:** <https://developers.dnse.com.vn/docs/guide/enum/market_data/>
- **Location:** marketIndex / resolution; ngày hiệu lực/version không xác định.
- **Evidence values:** `VNINDEX, VN30, VN100, HNX, HNX30, UPCOM`; `1D` được mô tả là 1 ngày.
- **Supports / limit:** vocabulary của OpenAPI. Không tự map HNXINDEX hoặc HNXUPCOMINDEX sang aliases của route khác, không chứng minh available history.

### V01 — Điều khoản sử dụng & Chính sách bảo mật

- **Issuer:** Vietcap.
- **URL:** <https://www.vietcap.com.vn/dieu-khoan-su-dung-chinh-sach-bao-mat>
- **Location:** Điều khoản sử dụng / Quyền sở hữu trí tuệ; ngày hiệu lực riêng của phần IP không thấy hiển thị.
- **Excerpt:** “để sử dụng cho mục đích cá nhân”.
- **Supports / limit:** giới hạn sao chép/phân phối/kinh doanh/xuất bản và ngoại lệ cá nhân. Chưa là permission grant theo project/route. Phần privacy nói Vietcap xử lý dữ liệu cá nhân khách hàng, không cấp ASM quyền giữ OHLCV.

### V02 — Hướng Dẫn Sử Dụng Vietcap IQ

- **Issuer:** Vietcap.
- **URL:** <https://www.vietcap.com.vn/huong-dan-chung/huong-dan-su-dung-vietcap-iq>
- **Location:** Hướng dẫn truy cập sử dụng; trang có ví dụ năm 2024, không coi là ngày hiệu lực hoặc cam kết hiện tại của API.
- **Excerpt:** “đăng nhập bằng tài khoản chứng khoán đã tạo ở Vietcap”.
- **Supports / limit:** hướng dẫn account cho IQ UI; chưa xác định chart-route auth/automation entitlement.

### V03 — Vietcap IQ là gì?

- **Issuer:** Vietcap.
- **URL:** <https://www.vietcap.com.vn/huong-dan-chung/vietcap-iq-la-gi>
- **Location:** mục 7, Biểu đồ giá; ngày hiệu lực/version không xác định.
- **Excerpt:** “cung cấp dữ liệu giá từ khi cổ phiếu niêm yết”.
- **Supports / limit:** claim ở sản phẩm IQ, không phải per-instrument exact-route Daily OHLCV coverage hoặc data license.

### V04 — [Website] Bảng giá Web Trading

- **Issuer:** Vietcap.
- **URL:** <https://www.vietcap.com.vn/huong-dan-chung/website-bang-gia-web-trading>
- **Location:** mục 4, Xem chi tiết mã chứng khoán; ngày hiệu lực/version không xác định.
- **Excerpt:** “Biểu đồ kỹ thuật”.
- **Supports / limit:** có chức năng chart ở UI; không đặc tả API, quota, ML hoặc bulk-download grant.

### L01–L05 — Bằng chứng local, chỉ đọc static

| ID | Tệp | Ý nghĩa và giới hạn |
|---|---|---|
| L01 | [dnse.py](../src/asm_ml/data/providers/vn_market_data/dnse.py), [vietcap.py](../src/asm_ml/data/providers/vn_market_data/vietcap.py), [vendored attribution](../src/asm_ml/data/providers/vn_market_data/__init__.py) | Route/request semantics của code hiện có; attribution v0.4.1 / commit 89c8d55054613509b1fd9db7226bcea0b7817c03. Không tải lại upstream hay chứng minh tương đương upstream. |
| L02 | [adapter](../src/asm_ml/data/providers/vn_market_data_adapter.py), [provider registry](../configs/data_sources.yaml) | Hai ID, authorization assertions và trạng thái unverified; không tự xác minh hợp đồng. |
| L03 | [project config](../configs/project.yaml), [universe config](../configs/universe.yaml), [specification](DATA_READINESS_SPECIFICATION.md) | Yêu cầu ASM 16 instruments, Daily, 5 năm, timezones; không phải provider capability. |
| L04 | [previous audit](PHASE_1_DATA_READINESS_AUDIT.md), [completion report](PHASE_1_COMPLETION_REPORT.md) | Evidence lịch sử OpenAPI, không phải permission/coverage của hai route đang xét. |
| L05 | [MIT notice](../licenses/vn-market-data-LICENSE.txt) | License phần mềm; không có provider market-data grant trong notice đã xem. |

## 6. Quyền API access

Hai route đã tồn tại trong local implementation; B9 không clone, tải hoặc viết lại source/client. Chưa có bằng chứng tài liệu đầy đủ xác nhận automated use, account/organization entitlement, phí, IP/region restrictions và scope của đúng route.

Cần văn bản ghi rõ service/host/path, bên vận hành và bên cấp quyền, chủ thể được cấp, account/project reference không chứa secrets, authorization mode và các giới hạn. Không yêu cầu Owner đưa API secret, token, cookie hoặc mật khẩu vào báo cáo. Nếu nhà cung cấp chỉ cho route có auth khác, đó là thay đổi phạm vi cần duyệt riêng; không tự chuyển route.

## 7. Quyền lưu trữ nội bộ

**Cả hai: NOT_VERIFIABLE cho mục đích ASM.** Chưa có hợp đồng cho raw OHLCV, normalized snapshots, backups, derived features, nơi lưu và thời hạn giữ.

Phải xác nhận riêng: retention duration; bản sao nội bộ và người được truy cập; re-retrieval/revision/vintage; retention sau khi chấm dứt; deletion và backup purge; auditability khi không được giữ raw. Không suy quyền giữ 5 năm từ độ dài dữ liệu lịch sử. Quy định provider giữ dữ liệu cá nhân hoặc cache kỹ thuật không thay quyền của project giữ market data [D06], [V01].

## 8. Quyền sử dụng dữ liệu cho ML

**Cả hai exact route: NOT_VERIFIABLE.** Chưa có grant cho preprocessing, feature engineering, training/tuning/calibration/evaluation, ensemble và giữ model/metrics. Không tự suy academic, noncommercial, personal hay internal use được miễn điều kiện.

LightSpeed restriction [D01] và Vietcap personal-use boundary [V01] cần được giải quyết bằng xác nhận đúng phạm vi. Cần nêu ai được xem dữ liệu, báo cáo, features, predictions hoặc model artifacts; việc nộp đồ án/chia sẻ với giảng viên, thành viên nhóm hoặc public repository cũng phải có scope phù hợp, không tự coi mọi derived output được miễn hạn chế.

## 9. Coverage 16 instruments, Daily và 5 năm

Bảng dưới là **coverage theo tài liệu cho đúng route đang dùng**, không phải kết quả API. `NV` = `NOT_VERIFIABLE`: chưa chứng minh đồng thời hỗ trợ instrument, Daily OHLCV và đủ phạm vi 5 năm. Không có rows/first date/last date được thu thập. Không kết luận provider không có dữ liệu.

| Instrument | Type / role ASM | DNSE chart 5Y Daily | Vietcap chart 5Y Daily |
|---|---|---|---|
| VIC | STOCK / prediction_target | NV | NV |
| VHM | STOCK / prediction_target | NV | NV |
| VCB | STOCK / prediction_target | NV | NV |
| BID | STOCK / prediction_target | NV | NV |
| CTG | STOCK / prediction_target | NV | NV |
| TCB | STOCK / prediction_target | NV | NV |
| VPB | STOCK / prediction_target | NV | NV |
| MBB | STOCK / prediction_target | NV | NV |
| HPG | STOCK / prediction_target | NV | NV |
| GAS | STOCK / prediction_target | NV | NV |
| VNINDEX | INDEX / market_context | NV | NV |
| VN30 | INDEX / market_context | NV | NV |
| VN100 | INDEX / market_context | NV | NV |
| HNXINDEX | INDEX / market_context | NV | NV |
| HNX30 | INDEX / market_context | NV | NV |
| HNXUPCOMINDEX | INDEX / market_context | NV | NV |

Daily labels trong source (`1D`, `ONE_DAY`) là implementation facts L01; chưa xác minh source candle/session semantics. Enum/category [D05], [D07] và product history [V03] không thay coverage report exact-route.

Vietcap source có wire aliases `HNXINDEX→HNXIndex`, `HNXUPCOMINDEX→HNXUpcomIndex`; đây là mapping code chưa được official evidence xác nhận. Không áp OpenAPI `HNX/UPCOM` sang DNSE chart route. Không đổi canonical universe.

| Yêu cầu ASM | Tình trạng evidence |
|---|---|
| History target 5 năm | Giữ nguyên; chưa ấn định mới S/E hoặc dùng lookback/countBack làm bằng chứng đủ 5 năm. |
| Market timezone Asia/Ho_Chi_Minh | Yêu cầu project; local converter dùng UTC+7 không tự chứng minh timestamp convention của provider. |
| Storage timezone UTC | Yêu cầu project cho instants; không tự tạo available_at hoặc giờ công bố từ ngày Daily. |
| Coverage denominator/calendar/completed-session | Chưa được xác minh trong B9; không dùng weekdays/response tail thay authority. |
| Units/volume/adjustment/vintage | Chưa đóng bằng B9; source có transformations cần evidence ở phạm vi riêng. |

## 10. Giới hạn và điều kiện chưa xác minh

- Public-document review có phạm vi hữu hạn; không chứng minh không tồn tại hợp đồng riêng hoặc tài liệu không công khai.
- Owner purpose đã CONFIRMED; chưa có exact-route provider data-use grant hoặc Owner authorization riêng cho live verification. Chưa độc lập xác minh applicability, effective/revocation status hoặc downstream exchange rights.
- Chưa xác minh route authentication, request/rate/burst/concurrency limits, retention, pricing, max lookback/page size hoặc future access.
- Chưa có official mapping/semantics/5-year guarantee cho từng instrument; không gọi API để bổ sung.
- Không dùng defaults của source, MIT hoặc smoke cũ thay quyền/capability.
- Source local hiện đã vendored/adapted. Những mô tả lịch sử trong integration guide về optional package hoặc chưa copy source không được dùng làm authority cho cây source hiện tại. B9 chỉ ghi nhận khác biệt; không sửa implementation hay mở lại B7.
- B10–B12 về mapping/calendar/metadata/coverage/acceptance là công việc riêng; research B9 không đóng các blocker đó hoặc tự xác nhận B7.

## 11. Owner decisions và xác nhận cần từ nhà cung cấp

### 11.1. Owner purpose đã xác nhận và hành động còn lại

**Nguồn quyết định:** yêu cầu B9.2 của Owner trong phiên làm việc ngày 2026-12-03. Project ASM_MachineLearning; purpose Academic research / student project; historical Daily OHLCV cho ML research và model training; commercial use không được authorized hoặc assumed. DNSE và Vietcap được đánh giá song song; chỉ dùng nguồn được cấp quyền đầy đủ và vượt technical/data verification.

Owner cần thực hiện tiếp:

1. Rà soát, điền thông tin người gửi/trường hoặc đơn vị nếu phù hợp và tự gửi [DNSE request](provider_permission_requests/DNSE_ACADEMIC_PERMISSION_REQUEST.md) tới `hello@dnse.com.vn`; tự gửi [Vietcap request](provider_permission_requests/VIETCAP_ACADEMIC_PERMISSION_REQUEST.md) tới `info@vietcap.com.vn`, Cc `customerservice@vietcap.com.vn`. Đây là destinations Owner cung cấp; không gửi credentials.
2. Giữ phản hồi bằng văn bản có issuer, ngày, exact route/service, chủ thể/use case, quyền và restrictions, hiệu lực cùng attachments/terms liên quan để review. Hai request hiện **DRAFT / NOT_SENT**; chưa có provider response hoặc permission grant được ghi nhận.
3. Làm rõ chủ thể được cấp phép, ai được xem dữ liệu/outputs, nơi lưu và retention/deletion policy theo câu trả lời của provider; không cần xác nhận lại mục đích academic đã chốt.
4. Nếu provider yêu cầu service/route hoặc hợp đồng khác, đưa phương án đó ra quyết định riêng; không tự chuyển route hoặc kích hoạt provider.
5. Sau khi evidence đủ: review permission và duyệt riêng bounded verification plan. Purpose confirmation và việc soạn/gửi email không tự mở runtime gate hoặc cấp quyền training execution.

### 11.2. Nhà cung cấp/bên cấp quyền cần xác nhận bằng văn bản

| Câu hỏi phải có câu trả lời | Evidence tối thiểu |
|---|---|
| Có cho phép automation trên exact route không? Ai có quyền cấp? | Service/host/path, issuer có thẩm quyền, project/account scope và access mode. |
| Có được dùng cho ML research/training/evaluation không? | Explicit use-case grant, phạm vi derived features/model artifacts, exclusions. |
| Được giữ raw/normalized/backup bao lâu, ở đâu? | Retention, access/sharing, re-retrieval, termination/deletion rules. |
| Được chia sẻ dữ liệu/outputs với ai? | Raw/derived/model/report/publication permissions và exchange obligations. |
| Request budget hợp lệ là gì? | Rate/quota/burst/concurrency, payload/record/page/lookback, retry policy. |
| Có đủ 16 instruments Daily trong 5 năm không? | Official symbol/role/exchange/resolution mapping và scope/limitations theo từng instrument; sau đó mới kiểm chứng thực tế nếu được duyệt. |
| Permission có hiệu lực tới khi nào, thu hồi thế nào? | Document/agreement version, effective/expiry/revocation dates, reviewer và decision reference. |

Báo cáo không gửi email, liên hệ nhà cung cấp hoặc yêu cầu secrets. Hai bản request B9.2 đã được chuẩn bị để Owner tự gửi; các câu hỏi trên vẫn chờ nhà cung cấp trả lời.

## 12. Đề xuất, cập nhật B9 và trạng thái giữ nguyên

**B9_DOCUMENTATION_REVIEW=COMPLETE; OWNER_PURPOSE=CONFIRMED; PROVIDER_PERMISSION=NEEDS_PROVIDER_CONFIRMATION; PERMISSION_EVIDENCE=NOT_VERIFIABLE; RUNTIME_GATE=BLOCKED; B9_CLOSURE=OPEN.** Không provider nào được APPROVED bởi B9.2.

Hiện **không nguồn nào đủ điều kiện đi thẳng sang kiểm thử thực tế**. Cả hai có thể tiếp tục bước làm rõ permission bằng tài liệu/văn bản. Chỉ xem xét đề xuất provider sau khi evidence đúng route/chủ thể/use case/rights được review, các điều kiện liên quan được đáp ứng và Owner duyệt một phạm vi tiếp theo cụ thể. Không auto fallback, không tự select/activate.

| Trạng thái project | Giữ nguyên |
|---|---|
| Data Readiness | NOT_READY |
| Phase 1 | PARTIAL |
| Phase 2 | NO |
| selected_provider_id | null |
| real_readiness_eligible | false |
| Real dataset acceptance | NOT_VERIFIABLE |

B9 ban đầu nghiên cứu tài liệu công khai; B9.2 chỉ ghi nhận Owner purpose, cập nhật status/cross-reference trong báo cáo, specification, source policy và dòng B9 của completion report, đồng thời tạo hai request Markdown. B9.2 không research web mới, không gửi email, sửa backend/provider implementation/tests/configs, tải market data, đọc credentials/.env hoặc protected data, cài dependency/Docker, chạy tests/pipeline/training/inference hoặc stage/commit/push. Không gọi live market API. Document read-back không phải test hoặc data acceptance.

[D01]: https://hdsd.dnse.com.vn/die-u-khoa-n-di-ch-vu-dnse/dieu-khoan-san-pham-dich-vu/dieu-khoan-san-pham-lightspeed-api.md
[D02]: https://hdsd2.entrade.com.vn/dieu-khoan-va-dieu-kien-entrade/su-dung-he-thong-ung-dung-va-website-dien-tu
[D03]: https://developers.dnse.com.vn/docs/guide/intro/authentication/
[D04]: https://developers.dnse.com.vn/docs/guide/faq/
[D05]: https://developers.dnse.com.vn/docs/dnse/get-ohlc-history/
[D06]: https://developers.dnse.com.vn/docs/guide/ratelimits/
[D07]: https://developers.dnse.com.vn/docs/guide/enum/market_data/
[V01]: https://www.vietcap.com.vn/dieu-khoan-su-dung-chinh-sach-bao-mat
[V02]: https://www.vietcap.com.vn/huong-dan-chung/huong-dan-su-dung-vietcap-iq
[V03]: https://www.vietcap.com.vn/huong-dan-chung/vietcap-iq-la-gi
[V04]: https://www.vietcap.com.vn/huong-dan-chung/website-bang-gia-web-trading
