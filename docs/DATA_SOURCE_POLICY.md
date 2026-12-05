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

**Adapter đã triển khai:** legacy public entry point `asm_ml.data.providers.create_vn_market_data_provider(config)` giữ compatibility nhưng mặc định fail closed `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED` sau authorization; private `_source_loader` chỉ dùng cho synthetic tests, không mở lại unbounded retrieval. `_VnMarketDataDailyProvider` là implementation class private. Đường controlled `create_controlled_daily_provider` dùng explicit deadline-aware transport và hai source DNSE/Vietcap vendored đã harden từ package v0.4.1; không dùng upstream parser có scale/fill/sort cũ, cache facade hoặc fallback chain. Có code không chứng minh live availability, lịch sử, chất lượng hoặc quyền ML research; capability thiếu/chưa xác minh vẫn fail closed.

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

Validator v1 (`daily.py`) chỉ kiểm tra adjustment mức record, giữ `unknown` với warning; chưa enforce consistency toàn series hoặc final ASM acceptance. Contract v2 (`NormalizedDailySecurityRecord`) yêu cầu stock currency đã xác minh và không gán currency cho index, còn đường strict v2 bổ sung (`strict_daily.py`, `validate_security_records`) thực thi cố định 10 stocks / 6 indices (B1), daily `1d` / `source_resolution` / 17-part `series_identity` (B2), từ chối sentinel/placeholder ở availability evidence (B3), `VolumeState` (B4), và chặn `unknown` adjustment / `MIXED_OHLC_BASIS` bằng các kiểm tra offline. DNSE adapter hiện vẫn giữ adjustment/exchange/currency chưa biết ở raw v1 records, không tạo normalized v2. Sáu chỉ số dùng điểm, không phải stock targets.

Validator không chọn provider hoặc merge ticker/date: khác nguồn có `MULTIPLE_SOURCES`, cùng provider trùng ngày có `DUPLICATE_TICKER_DATE` (v1) / `DUPLICATE_SYMBOL_DATE` (v2). Không tự override/fallback theo thứ tự candidate hoặc đổi nhãn nguồn. Không âm thầm rescale, nội suy, forward-fill, điền OHLC bằng Close, chế volume hoặc xóa record lỗi. Chỉ strict `PriceScaleConversionPolicy` có source/output units/scales, factor, evidence và Owner decision mới tạo normalized output dẫn xuất với conversion trace/lineage; không sửa raw, không chứng minh units hoặc adjustment thật. Quarantine giữ original reference và issue codes trong bộ nhớ.

### Raw fidelity và conversion evidence — 2026-12-04

Hai parser vendored giữ exact response bytes dưới base64/digest, original series/bar positions, source values/presence/state và parse issues trong `_raw_evidence`. Không nhân giá DNSE với 1000, normalize units Vietcap, sort, fill missing/invalid volume bằng zero hoặc bỏ invalid bars trước raw evidence. Zero quan sát được giữ zero; missing, null và invalid có trạng thái riêng. Malformed body/shape/duplicate keys và bars ngoài request scope phải còn diagnostic/rejection evidence. Wire symbol/date projection được ghi riêng, không tự xác nhận mapping/calendar.

Adapter giữ raw cells/`source_row` trước normalization. Validators v1/v2 quarantine `SOURCE_PARSE_REJECTED` hoặc `SOURCE_SCOPE_REJECTED` với raw reference; normalized accepted output không được thay raw evidence. Synthetic source hook không có body evidence giữ `UNKNOWN`/`UNAVAILABLE`, không được coi là byte-faithful provider record. Evidence này chỉ trong bộ nhớ; retention/export dữ liệu thật vẫn cần permission và Owner approval. `DATA_CONTRACT.md` mô tả fields và separation giữa original, missing/invalid, normalized output và rejected record.

## Provider boundary, validation và thu thập tương lai

Đã có `MarketDataProvider` ABC, request/batch/status/errors và controlled workflow (`create_controlled_daily_provider`, `ControlledDailyProvider`, `RetrievalLimits`, `DailyRequestScope`, `DailySourcePage`) với numeric bounds (B6). Vendored controlled DNSE/Vietcap source dùng explicit transport injection đã triển khai; câu cũ `_source_loader=None` đồng nghĩa không có supported controlled source là snapshot trước hardening. Không chọn provider hoặc ngầm mở network khi thiếu transport/authorization. DNSE OpenAPI adapter/client/auth legacy và smoke lịch sử là đường riêng, không chứng minh chart routes đang dùng đủ permission hoặc readiness.

Absolute monotonic deadline được truyền từ outer workflow qua opening và từng `read_chunk`, cùng remaining timeout, cancellation và byte cap. Transport phải có `open_with_deadline`, response phải có deadline-aware reader; thiếu capability bị `TransportDeadlineUnsupportedError`, ánh xạ `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`. Outer workflow không retry khi total deadline đã hết; timeout/cancel không trở thành success/partial data. Response được cleanup trên các outcome đã kiểm chứng offline.

Stdlib urllib idle timeout và plain callable/iterator không bảo đảm total wall-clock deadline khi blocking read/slow trickle; controlled deadline path từ chối fail closed trước dispatch. Legacy factory mặc định cũng chặn bằng `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED` sau authorization, không fallback về `get_ohlcv` không có total-deadline guarantee. Deadline-aware protocol và synthetic doubles không chứng minh DNS/socket/TLS/read/cleanup thật có hard bound. **B7 vẫn PARTIAL; real transport/live verification BLOCKED.** Không đánh dấu B7 hoặc raw fidelity toàn hệ thống COMPLETE khi chưa có implementation/evidence phù hợp trên transport thật được phép.

Interface/candidate registry tiếp tục provider-neutral với hai runtime IDs hiện hành. Offline readiness reports và parser/transport tests dùng synthetic inputs; **957 passed** là checkpoint B1–B6 lịch sử. Kết quả unique của hardening hiện hành được ghi tại `PHASE_1_COMPLETION_REPORT.md` checkpoint 2026-12-04, không cộng các lượt focused/full/history. Trạng thái giữ nguyên `Data Readiness: NOT_READY`, `Phase 1: PARTIAL`, `Phase 2: NO`, `selected_provider_id = null`, `real_readiness_eligible = false`, `Real dataset acceptance: NOT_VERIFIABLE`, production gate `BLOCKED`; B7 và B9–B12 chưa đóng.

`ProviderStatus` gồm `AVAILABLE`, `UNAVAILABLE`, `UNVERIFIED`, `BLOCKED`. Empty AVAILABLE khác provider lỗi. Allowlist `ValidationPolicy` chỉ kiểm tra identity, không cấp quyền; caller phải cung cấp status trung thực. Warnings `AVAILABILITY_UNKNOWN`, `ADJUSTMENT_UNKNOWN`, `CALENDAR_NOT_SUPPLIED` không chứng minh dữ liệu đạt gate.

Nếu caller đặt cutoff, policy hiện tại yêu cầu market date được caller quy đổi đúng timezone, retrieval không sau cutoff và availability không sau cutoff nếu đã biết. Đây là observed-data policy bảo thủ; payload thu thập muộn không tự thành backtest point-in-time chỉ bằng availability cũ.

Adapter phải kiểm tra permission/terms, timeout, rate limits và request/response bounds. Không vượt login, CAPTCHA, OTP, paywall hoặc access controls. Không giả định DNSE hoặc provider khác đã cấp credentials. Phase 1.3 ban đầu triển khai adapter nhưng chưa gọi API; một bounded smoke run sau đó được ghi ở completion report. Không có backfill, dependency installation hoặc thay đổi dữ liệu lịch sử.

## Bảo toàn dữ liệu và Test Firewall

`data/processed/` bị khóa tuyệt đối: không truy cập, đọc, list, scan, tìm, hash, copy, move, rename, sửa hoặc xóa trực tiếp/gián tiếp. Không pipeline, EDA, training, inference hoặc evaluation. Không thử truy cập dữ liệu để chứng minh Firewall.

Không ghi đè, xóa, đổi tên, di chuyển hoặc tạo bản sao lịch sử tại `data/raw/`, `data/forecast/`, `data/news/`, `results/`, `logs/`, `artifacts/`. Những tên này chỉ mô tả chính sách, không xác nhận đã mở/kiểm kê. Không thay đổi Git history.

## Blockers và quyết định tiếp theo

### B9 documentation assessment — 2026-12-03

[Data Provider Permission Assessment](DATA_PROVIDER_PERMISSION_ASSESSMENT.md) đã đối chiếu tài liệu chính thức và exact routes của source local cho `dnse_vn_market_data` và `vietcap_vn_market_data`. **B9.2, 2026-12-03:** Owner purpose CONFIRMED — ASM_MachineLearning là academic research/student project, historical Daily OHLCV cho ML research/model training; commercial use không được authorized hoặc assumed. Cả hai có Provider permission NEEDS_PROVIDER_CONFIRMATION, evidence NOT_VERIFIABLE, Runtime gate BLOCKED; B9 closure OPEN. Hai [DNSE request](provider_permission_requests/DNSE_ACADEMIC_PERMISSION_REQUEST.md) và [Vietcap request](provider_permission_requests/VIETCAP_ACADEMIC_PERMISSION_REQUEST.md) đã được chuẩn bị, chưa gửi. Chỉ xem xét nguồn có permission đủ và vượt technical/data verification. Owner purpose không thay provider license; không dùng điều khoản/quota LightSpeed OpenAPI thay permission Entrade chart, hoặc code MIT/chart UI thay quyền dữ liệu/ML. Chưa có nguồn đủ điều kiện kích hoạt hoặc chạy live verification; provider selection, permission flags và Data Readiness/Phase giữ nguyên.

1. Chưa có provider được xác minh/permitted/selected. DNSE/Vietcap symbol support, quyền/terms của project/account, actual exchange mapping, 5 năm coverage theo từng mã, adjustment/vintage và account-specific limits chưa được xác minh. Một HTTP 200/smoke request không thay thế các bằng chứng này.
2. Snapshot kiểm tra Phase 1.3 ban đầu ghi credentials không hiện diện trong process environment và không chạy smoke test tại thời điểm đó. Completion follow-up sau đó chạy một smoke test bounded; credential values không được ghi trong policy/report. Tiếp tục giữ credentials ngoài Git và rà soát quyền trước khi dùng nguồn để thu thập chính thức.
3. Contract/strict validator v2 đã có series-wide identity/adjustment policy và conversion lineage trong bộ nhớ; raw response chưa cung cấp đủ verified currency/exchange/units/adjustment facts. Authoritative calendars, actual five-year coverage/quality và Owner real-dataset acceptance vẫn chưa có bằng chứng. Offline coverage/quality reports không tự giải quyết các facts này.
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
