# Chính sách nguồn và provenance — ASM Core Phase 1.3

## Quyết định hiện hành của Project Owner — 01/12/2026

ASM là **Daily Stock Classification**: `1` nếu `next_close > current_close`, `0` nếu giảm/đứng giá; horizon **một phiên giao dịch kế tiếp**. Giữ 10 mã hiện tại trong `configs/universe.yaml` và mục tiêu lịch sử **5 năm**. Sáu chỉ số vẫn chỉ là market context. Nguồn phải là historical securities market data thực, phù hợp bài toán; không bắt buộc Vietstock hoặc một sàn giao dịch cụ thể. Không đổi universe chỉ để phù hợp provider. Mục tiêu 5 năm supersedes mục tiêu 2–3 năm ghi trong tài liệu Phase 1 trước đây.

Quyết định Phase 1.2 thay thế điều kiện Vietstock primary/required và Vietcap chỉ supplementary trong tài liệu Phase 1 trước đây. `PROJECT_ARCHITECTURE.md` đã được đồng bộ trong Phase 1.3; các ranh giới kiến trúc khác vẫn giữ hiệu lực.

Điều kiện nghiệm thu nguồn ASM hiện hành:

> Historical securities market data from a verified and permitted provider, with sufficient coverage and provenance for the approved stock classification task.

Provenance và data quality là bắt buộc. Reproducibility là bắt buộc trong khả năng và quyền sử dụng provider cho phép; giới hạn tái tải, revision lịch sử hoặc hạn chế lưu trữ phải được ghi nhận, không hứa tái lập bit-for-bit khi chưa có bằng chứng.

## Provider Adapter và trạng thái cấu hình

Thiết kế theo **Provider Adapter**: adapter được duyệt ánh xạ payload từng nguồn về contract tương ứng; không tự fallback hoặc trộn dữ liệu. Phạm vi tích hợp hiện hành chỉ gồm provider/capability đã thống nhất trong `vn-market-data` v0.4.1; không tự điều tra SSI, thêm nguồn/thư viện thay thế hoặc mở lại công việc đã bị hoãn nếu Owner chưa cho phép.

**Candidate registry:** `configs/data_sources.yaml` dùng schema `2.0.0`, revision `phase_1.4.2_vn_market_data`. Danh sách candidate không đóng ở mức schema; một bản ghi chỉ ghi nhận ứng viên, không cấp quyền điều tra, tích hợp hoặc sử dụng nguồn đó. Registry giữ `selected_provider_id=null`, không có mandatory provider/exchange. Các bản ghi legacy không tự mở rộng phạm vi Owner đã duyệt.

**Runtime selector hiện tại:** chỉ cho phép hai ID `dnse_vn_market_data` và `vietcap_vn_market_data`. Một ID legacy không trở thành selectable chỉ bằng thay đổi metadata approval. Hai ID được hỗ trợ vẫn phải qua gate xác minh capability, access và permission có phạm vi `ml_research` cùng evidence; cấu hình hiện hành chưa chọn hoặc phê duyệt provider nào.

**Adapter đã triển khai:** public entry point là `asm_ml.data.providers.create_vn_market_data_provider(config)`. Factory ánh xạ `dnse_vn_market_data` sang source DNSE và `vietcap_vn_market_data` sang source Vietcap; `_VnMarketDataDailyProvider` là implementation class private. Có code adapter không chứng minh live availability, lịch sử, chất lượng hoặc quyền ML research; capability thiếu/chưa xác minh tiếp tục bị chặn hoặc bỏ qua tại gate hiện hành.

| Provider | Vai trò hiện hành | Trạng thái |
|---|---|---|
| `vietstock` — Vietstock | Candidate legacy, không được runtime selector hiện tại hỗ trợ | Availability `blocked`, access `needs_owner_input`; permission/capability chưa xác minh |
| `vietcap` — Vietcap | Candidate legacy, không được runtime selector hiện tại hỗ trợ | Access, permission, availability và capability chưa xác minh |
| `ssi_fastconnect` — SSI FastConnect | Candidate legacy, ngoài phạm vi tích hợp hiện hành và không được runtime selector hỗ trợ | Access, permission, availability và capability chưa xác minh; không điều tra/tích hợp khi Owner chưa mở lại |
| `dnse` — DNSE OpenAPI | Candidate legacy, `integration_in_progress`; không được runtime selector hiện tại hỗ trợ | Adapter code được triển khai; account access, permission và symbol/coverage chưa xác minh; chưa selected |
| `dnse_vn_market_data` — DNSE qua vn-market-data | Candidate, code integrated | Daily adapter dùng source trực tiếp; permission, symbol/coverage, adjustment và 5-year history chưa xác minh |
| `vietcap_vn_market_data` — Vietcap qua vn-market-data | Candidate, code integrated | Daily adapter dùng source trực tiếp; permission, symbol/coverage, adjustment và 5-year history chưa xác minh |
| `vndirect`, `cafef`, `kbs` — qua vn-market-data | Candidate, configured only | Package source exposes market turnover/foreign archive/trade tape, not daily OHLCV in v0.4.1; ASM daily adapters chưa triển khai |

Tên trong registry không chứng minh đã được cấp quyền, có credentials, endpoint phù hợp hoặc dữ liệu được phép sử dụng. DNSE được khai báo `provider_type=securities_market_data_api`, `verification_status=unverified`, `permission_status=unverified`, `capabilities_verified=false`; adapter code không đổi các trạng thái này. Không provider nào được đánh dấu VERIFIED/permitted/selected.

Loader v2 kiểm tra candidate registry theo schema provider-neutral và vẫn nhận cấu hình legacy `1.0.0`; khả năng parse candidate/legacy không cấp quyền sử dụng hoặc bỏ qua giới hạn hai ID của runtime selector nêu trên. Registry version không tự thay version của data records. `NormalizedDailyMarketRecord` v1 vẫn được hỗ trợ; normalized record v2 là additive và không âm thầm nâng cấp row v1.

## Phase 1.3 — hợp đồng DNSE được kiểm chứng từ tài liệu

Tài liệu DNSE mô tả `GET https://openapi.dnse.com.vn/price/ohlc`, query `symbol`, `type`, `resolution`, `from`, `to`; `type` có `STOCK`, `DERIVATIVE`, `INDEX`, và interval có `1D`. Response schema mô tả các mảng `t/o/h/l/c/v` và `nextTime`. Điều này chỉ chứng minh API contract/documentation ở mức endpoint/category; không xác minh từng mã ASM, exchange mapping, lịch sử 5 năm, quyền account, adjustment/vintage hoặc dữ liệu thực. Tham khảo [OHLC history](https://developers.dnse.com.vn/docs/dnse/get-ohlc-history/) và [market data enums](https://developers.dnse.com.vn/docs/guide/enum/market_data/).

Operation OHLC yêu cầu header `X-Aux-Date`; signer dùng đúng header đó trong signature headers `(request-target) x-aux-date`. Signing string hiện hành dùng HTTP method viết thường và canonical URL path duy nhất (`urlsplit(url).path or "/"`), không gồm query parameters; query vẫn được giữ nguyên trong URL của HTTP request. Các thành phần còn lại gồm `x-aux-date` theo RFC1123 UTC và UUID4 hex nonce; HMAC-SHA256 dùng API Secret UTF-8, Base64 và chỉ percent-encode `+`, `/`, `=`. API version được pin theo spec hiện hành `2026-07-23`. Đây là mô tả implementation sau Fix A, thay thế mô tả `path+query` trước đây; bằng chứng kiểm thử và smoke lịch sử được ghi riêng trong `PHASE_1_COMPLETION_REPORT.md`, không chứng minh quyền sử dụng dữ liệu. Xem [authentication guide](https://developers.dnse.com.vn/docs/guide/intro/authentication/) và [FAQ](https://developers.dnse.com.vn/docs/guide/faq/).

Tài liệu rate-limit ghi OHLC tối đa 50,000 request/giờ và 100,000/ngày theo API key/endpoint; client có delay cục bộ, retry hữu hạn, xử lý 429 và timeout. Giới hạn account thực tế có thể thấp hơn; xem [DNSE rate limits](https://developers.dnse.com.vn/docs/guide/ratelimits/).

Official index enum dùng `HNX` và `UPCOM`, trong khi ASM universe có `HNXINDEX`, `HNXUPCOMINDEX`. Registry lưu chúng chỉ như candidate aliases/evidence; chưa có remapping tự động, không được đổi mã hoặc bỏ mã. Phải xác minh từng symbol bằng quyền truy cập được duyệt trước khi chọn nguồn.

Adapter hiện trả **raw v1 records** với `exchange=null`, `currency=null`, `adjustment_policy="unknown"`; không đánh dấu normalized/accepted. Schema `NormalizedDailySecurityRecord` v2 yêu cầu exchange và evidence; stock cần currency ISO-4217, index currency để unset. Không thể tạo v2 accepted record từ OHLC response đơn độc khi metadata còn thiếu.

## Metadata bắt buộc cho mỗi provider

| Metadata | Nội dung cần xác minh |
|---|---|
| `provider_id`, `provider_name` | Identity ổn định, tên nguồn thật; không đổi nhãn Vietcap thành Vietstock |
| `provider_type` | Loại nguồn/dịch vụ; category candidate hiện tại phải được làm rõ khi xác minh |
| `access_status` | Phương thức và trạng thái truy cập thực tế |
| `permission_status` | Quyền truy cập, sử dụng, lưu trữ, tái tải và điều khoản liên quan |
| `supported_instruments` | Mã và loại công cụ thực sự có dữ liệu, mapping với universe |
| `supported_exchanges` | Sàn/venue có bằng chứng; không suy từ tên mã hoặc áp một sàn bắt buộc |
| `supported_intervals` | Khung dữ liệu được chứng minh, đặc biệt `1d`; không suy daily/intraday cho nhau |
| `historical_coverage` | Ngày đầu/cuối, độ đầy đủ từng mã, interval và phạm vi được cấp quyền |
| `adjustment_policy` | Raw/adjusted, corporate actions, đơn vị và revision/vintage có căn cứ |
| `retrieval_timestamp` | Thời điểm lấy dữ liệu/bằng chứng từ provider thực tế, timezone-aware |
| `data_availability_evidence` | Tham chiếu bằng chứng về khả năng cung cấp, coverage và thời điểm khả dụng; phạm vi và ngày kiểm chứng |
| `rate_limit_information` | Giới hạn request/quota khi có; chưa biết không có nghĩa unlimited |

Registry chỉ khai báo loại instrument/interval và giới hạn endpoint DNSE mà tài liệu chính thức mô tả; `supported_exchanges` và `historical_coverage` còn `null`. `data_availability_evidence` của DNSE là tham chiếu tài liệu, không phải bằng chứng coverage được cấp cho account/project. `retrieval_timestamp=null` trong registry vì chưa ghi nhận retrieval/capability evidence ở cấp provider; một bounded smoke retrieval riêng được báo cáo trong `PHASE_1_COMPLETION_REPORT.md`, nhưng không điền coverage hoặc permission evidence. Record-level `retrieved_at` phải là timestamp thực tế mỗi lần lấy.

Chỉ nâng trạng thái VERIFIED khi có bằng chứng kiểm chứng được về capability đúng phạm vi yêu cầu. Permission phải được xác minh riêng; không suy quyền từ HTTP 200, website công khai, tên thư viện hoặc dấu vết dữ liệu lịch sử. Denied/blocked/unverified hoặc thiếu coverage không đủ acceptance.

## Gate nghiệm thu dữ liệu thật

Trước khi chọn nguồn/dataset cho ASM ở phase được duyệt, cần đồng thời chứng minh:

1. Là dữ liệu chứng khoán thật, đúng instrument và 10 mã đã duyệt; nguồn xác định và quyền sử dụng phù hợp, không vi phạm access controls/terms.
2. Historical coverage đáp ứng mục tiêu 5 năm và phạm vi ngày được Owner duyệt cho từng mã; đủ OHLCV/metadata phục vụ feature engineering. Không giả định mọi mã có cùng lịch sử.
3. Trading-date alignment theo authoritative calendar và sàn/venue có bằng chứng; báo gaps, duplicates, ordering, OHLC inconsistencies, currency và đơn vị giá/volume.
4. Adjustment policy được ghi nhận, tách raw/adjusted; `unknown` chưa giải quyết không đủ nghiệm thu series phục vụ feature/label.
5. Provenance theo record, metadata nguồn, schema/version, quality outcome và bằng chứng availability khi biết; không tạo timestamp hoặc quy đổi ngữ nghĩa không có căn cứ.
6. Có thể truy vết và tái kiểm: ghi tham số truy vấn, khoảng ngày, mapping/normalization version, run ID, điều khoản và giới hạn revision/tái tải; lưu payload/reference chỉ trong quyền provider cho phép, không ghi đè raw/run cũ.
7. Có quality report và quyết định chấp nhận trong phạm vi được duyệt. Pass structural validator hoặc status AVAILABLE không tự chứng minh toàn bộ gate.

**Không chấp nhận synthetic data làm dữ liệu huấn luyện hoặc dữ liệu nghiệm thu ASM.** Synthetic fixtures chỉ dùng unit/contract/isolation tests, không chứng minh dữ liệu thị trường, coverage hoặc model readiness.

## Normalized contract và timestamps

Mọi provider được duyệt phải ánh xạ về bộ trường policy thống nhất:

```text
trading_date, symbol, instrument_type, exchange,
open, high, low, close, volume, currency, source,
retrieved_at, available_at, adjustment_policy, schema_version
```

`docs/DATA_CONTRACT.md` mô tả mapping và khoảng cách với runtime: v1 dùng `ticker`; contract v2 mới có `symbol`, `instrument_type`, `exchange` và `exchange_evidence`. `NormalizedDailySecurityRecord` v2 đã được thêm nhưng chưa có DNSE record nào đạt normalization vì response OHLC không tự cung cấp đủ exchange/currency/adjustment evidence. `exchange` bắt buộc trong normalized record; `required_exchange=null` chỉ nghĩa ASM không áp một sàn duy nhất. Nếu universe trải trên nhiều sàn/venue, phải giữ exchange theo instrument và dùng calendar tương ứng.

`trading_date` là ngày phiên mà OHLCV đại diện. `retrieved_at` là thời điểm lấy payload có timezone. `available_at` là thời điểm có bằng chứng record đủ điều kiện khả dụng, có thể chưa biết (`None`). Không gán availability từ retrieval. Khi có `available_at`, bắt buộc cả `availability_basis` và `availability_evidence`, kể cả khi bằng retrieval. Kiểm tra evidence có tồn tại không chứng minh evidence đúng.

Không tạo publication/availability timestamp giả, không hiểu ngày daily là một giờ công bố chính xác. Market timezone cấu hình `Asia/Ho_Chi_Minh`, storage policy `UTC`; foundation không tự chuyển đổi hoặc tạo timestamp provider.

## Điều chỉnh giá, đơn vị và nhiều nguồn

Phân biệt raw/unadjusted và adjusted prices nếu provider cung cấp cả hai. Mỗi series dùng một basis nhất quán cho toàn bộ OHLC và feature/label liên quan, có identity theo provider, symbol, exchange, interval, adjustment policy và vintage/schema phù hợp. **Không trộn raw và adjusted trong cùng series nếu chưa có quy tắc rõ ràng được phê duyệt.** Giữ phiên bản/series riêng; không sửa raw. Giá điều chỉnh hồi tố không tự thành point-in-time vintage; corporate-action revisions cần policy temporal riêng.

Validator v1 chỉ kiểm tra adjustment mức record, giữ `unknown` với warning; chưa enforce consistency toàn series hoặc final ASM acceptance. Contract v2 giữ `unknown`, yêu cầu stock currency đã xác minh và không gán currency cho index. DNSE adapter hiện giữ adjustment/exchange/currency chưa biết ở raw records, không tạo normalized v2. Sáu chỉ số dùng điểm, không phải stock targets.

Validator không chọn provider hoặc merge ticker/date: khác nguồn có `MULTIPLE_SOURCES`, cùng provider trùng ngày có `DUPLICATE_TICKER_DATE`. Không tự override/fallback theo thứ tự candidate hoặc đổi nhãn nguồn. Không rescale, nội suy, forward-fill, điền OHLC bằng Close, chế volume hoặc xóa record lỗi. Raw bất biến; quarantine chỉ là metadata bộ nhớ giữ original reference và issue codes.

## Provider boundary, validation và thu thập tương lai

Đã có `MarketDataProvider` ABC, `DailyMarketRequest`, `ProviderBatch`, `ProviderStatus` và explicit errors. DNSE OpenAPI adapter/client/auth implementation có raw retrieval path. Public entry point cho optional adapter `vn-market-data` v0.4.1 là `create_vn_market_data_provider(config)`; implementation `_VnMarketDataDailyProvider` là private. Factory chỉ tạo adapter cho một trong hai ID được runtime selector hỗ trợ sau khi qua authorization gate, chọn riêng DNSE hoặc Vietcap và gọi source trực tiếp theo ngày; adapter không gọi SQLite cache/fallback facade. Các adapter package mới chỉ được kiểm thử synthetic, chưa gọi API thật. Bounded HPG/STOCK/1D smoke trước đây trả 5 record và validation trên các record đó đạt; không tạo historical dataset ASM được nghiệm thu. Interface/candidate registry vẫn provider-neutral; runtime selection giữ giới hạn hai ID đã triển khai.

`ProviderStatus` gồm `AVAILABLE`, `UNAVAILABLE`, `UNVERIFIED`, `BLOCKED`. Empty AVAILABLE khác provider lỗi. Allowlist `ValidationPolicy` chỉ kiểm tra identity, không cấp quyền; caller phải cung cấp status trung thực. Warnings `AVAILABILITY_UNKNOWN`, `ADJUSTMENT_UNKNOWN`, `CALENDAR_NOT_SUPPLIED` không chứng minh dữ liệu đạt gate.

Nếu caller đặt cutoff, policy hiện tại yêu cầu market date được caller quy đổi đúng timezone, retrieval không sau cutoff và availability không sau cutoff nếu đã biết. Đây là observed-data policy bảo thủ; payload thu thập muộn không tự thành backtest point-in-time chỉ bằng availability cũ.

Adapter phải kiểm tra permission/terms, timeout, rate limits và request/response bounds. Không vượt login, CAPTCHA, OTP, paywall hoặc access controls. Không giả định DNSE hoặc provider khác đã cấp credentials. Phase 1.3 ban đầu triển khai adapter nhưng chưa gọi API; một bounded smoke run sau đó được ghi ở completion report. Không có backfill, dependency installation hoặc thay đổi dữ liệu lịch sử.

## Bảo toàn dữ liệu và Test Firewall

`data/processed/` bị khóa tuyệt đối: không truy cập, đọc, list, scan, tìm, hash, copy, move, rename, sửa hoặc xóa trực tiếp/gián tiếp. Không pipeline, EDA, training, inference hoặc evaluation. Không thử truy cập dữ liệu để chứng minh Firewall.

Không ghi đè, xóa, đổi tên, di chuyển hoặc tạo bản sao lịch sử tại `data/raw/`, `data/forecast/`, `data/news/`, `results/`, `logs/`, `artifacts/`. Những tên này chỉ mô tả chính sách, không xác nhận đã mở/kiểm kê. Không thay đổi Git history.

## Blockers và quyết định tiếp theo

1. Chưa có provider được xác minh/permitted/selected. DNSE/Vietcap symbol support, quyền/terms của project/account, actual exchange mapping, 5 năm coverage theo từng mã, adjustment/vintage và account-specific limits chưa được xác minh. Một HTTP 200/smoke request không thay thế các bằng chứng này.
2. Snapshot kiểm tra Phase 1.3 ban đầu ghi credentials không hiện diện trong process environment và không chạy smoke test tại thời điểm đó. Completion follow-up sau đó chạy một smoke test bounded; credential values không được ghi trong policy/report. Tiếp tục giữ credentials ngoài Git và rà soát quyền trước khi dùng nguồn để thu thập chính thức.
3. Contract v2 có field/validation nhưng DNSE raw response chưa mang đủ currency/exchange/adjustment metadata để normalized acceptance. Chưa có policy series-wide adjustment, authoritative calendars hoặc coverage report.
4. Index aliases `HNXINDEX`/`HNXUPCOMINDEX` không được map tự động sang DNSE `HNX`/`UPCOM`; cần xác minh symbol semantics/permissions trước.
5. Rubric gốc và xác nhận đa ngành còn pending; không còn điều kiện bắt buộc riêng Vietstock. Owner review/duyệt Phase 1.3 trước phase khác. **Không tự chuyển Phase 2.**

Xem `PHASE_1_COMPLETION_REPORT.md` cho implementation và smoke evidence hiện hành, và `PHASE_1_REPORT.md` cho nền tảng Phase 1. Smoke test là request tối thiểu, không phải thu thập/kiểm định lịch sử; provider permission, universe coverage và data acceptance vẫn chưa xác minh.

## Bằng chứng smoke tại thời điểm đóng Phase 1 — 2026-12-02

Một request live bounded với HPG/STOCK/1D thành công: HTTP 200, API
authentication `YES`, 5 record nhận được và validation của các record trả về
đều đạt. Đây là evidence cho đúng endpoint/request bounds đã thử. Không chứng
minh DNSE được phép làm nguồn ASM, toàn bộ 10 stocks/6 indices được hỗ trợ,
coverage lịch sử 5 năm, exchange mapping hoặc adjustment policy. Các trạng
thái registry `access_status`, `permission_status`, `verification_status`,
`selected_provider_id`, `supported_exchanges` và `historical_coverage` không
được nâng từ smoke outcome. Không lưu records này thành dataset chính thức.
