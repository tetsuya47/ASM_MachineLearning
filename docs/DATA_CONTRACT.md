# Daily market data contracts — runtime v1/v2 và lineage

Foundation cung cấp frozen dataclasses và validator thuần bộ nhớ cho ASM Daily. Sau continuation offline đã duyệt, source còn có lineage, feature schema, labels, causal market-context join, temporal datasets, synthetic model fitting/evaluation, candidate/acceptance review và API/Dashboard/MCP projections. Không có accepted real dataset, production ingestion/storage hoặc production model execution. Raw record, normalized Daily v1, quality issue, quarantine, provenance và provider batch giữ schema `1.0.0`; `NormalizedDailySecurityRecord` dùng `2.0.0`, lineage sidecar dùng `1.0.0`, các contracts khác có version riêng theo source. Không suy version của record từ registry hoặc HTTP API version. DNSE smoke lịch sử không lưu dataset; vendored DNSE/Vietcap adapter hardening chỉ được kiểm chứng offline, không gọi API thật.

## Phase 1.2/1.3 — normalized contract mục tiêu và runtime v2

**Trạng thái: POLICY TARGET / PARTIAL; runtime v2 additive đã triển khai, nhưng chưa có provider sinh normalized accepted rows.** Quyết định Phase 1.2 thay điều kiện nguồn Vietstock bắt buộc bằng historical securities market data từ provider đã xác minh và được phép, đủ coverage và provenance cho bài toán stock classification đã duyệt. Không bắt buộc provider hoặc exchange cụ thể. Universe giữ nguyên 10 cổ phiếu trong `configs/universe.yaml`; target là `1` nếu `next_close > current_close`, `0` nếu giảm/đứng giá, horizon một phiên giao dịch. Mục tiêu lịch sử hiện hành là **5 năm**; các tài liệu Phase 1 trước đây có ghi mục tiêu 2–3 năm là lịch sử.

Mọi Provider Adapter phải giữ raw evidence trước khi ánh xạ về tập trường normalized sau. Các trường runtime v1/v2 đã triển khai được phân biệt trong bảng tương thích bên dưới; có contract không chứng minh provider đã cung cấp đủ facts hoặc dữ liệu thật đã được nghiệm thu:

| Trường | Ngữ nghĩa và quy tắc policy |
|---|---|
| `trading_date` | Ngày phiên thực tế theo lịch giao dịch của instrument/exchange; không dùng ngày retrieval thay ngày phiên, không tự tạo ngày nghỉ hoặc observation thiếu |
| `symbol` | Mã canonical ánh xạ có bằng chứng về đúng instrument trong universe đã duyệt; giữ mapping từ mã nguồn để truy vết |
| `instrument_type` | `STOCK` cho 10 mục tiêu Classification, `INDEX` cho market-context; không coi index, crypto, forex hoặc dữ liệu mô phỏng là cổ phiếu |
| `exchange` | Sàn giao dịch của instrument được chứng minh bằng metadata nguồn; không suy sàn từ tên provider và không cố định mọi series vào một sàn |
| `open` | Giá mở cửa hữu hạn, dương; cùng currency và adjustment basis với các giá khác trong observation/series |
| `high` | Giá cao nhất hữu hạn, dương; không nhỏ hơn `open`, `close` hoặc `low` |
| `low` | Giá thấp nhất hữu hạn, dương; không lớn hơn `open`, `close` hoặc `high` |
| `close` | Giá đóng cửa của phiên hoàn tất, hữu hạn, dương; không thay bằng giá intraday hoặc giá dự đoán |
| `volume` | Khối lượng giao dịch hữu hạn, không âm, đơn vị được provider xác nhận; số `0` không đồng nghĩa thiếu dữ liệu |
| `currency` | Mã tiền tệ ba chữ cái có bằng chứng phù hợp instrument và đơn vị giá; không tự đổi tiền hoặc dùng đơn vị điểm của chỉ số làm tiền tệ cổ phiếu |
| `source` | `provider_id` ổn định của nguồn thực tế; khớp provenance, không gắn nhãn Vietstock cho dữ liệu Vietcap hoặc nguồn khác |
| `retrieved_at` | Timestamp có timezone của lần lấy payload thực tế, truy vết được tới retrieval/run; không dùng làm bằng chứng mặc định cho `available_at` |
| `available_at` | Timestamp có timezone khi dữ liệu đủ điều kiện khả dụng theo cơ sở và bằng chứng đã ghi nhận; chưa biết thì giữ `null`/`None`, không tự tạo giờ từ ngày phiên hoặc suy ra từ retrieval |
| `adjustment_policy` | Ghi rõ raw/unadjusted hay adjusted và cơ sở điều chỉnh của provider, gồm phạm vi corporate actions nếu có; `unknown` biểu thị chưa xác minh, không mặc nhiên đủ điều kiện nghiệm thu |
| `schema_version` | Version của đúng contract: raw/normalized Daily v1 `1.0.0`, normalized security v2 `2.0.0`; validator không âm thầm nâng cấp version |

`trading_date` phải được đối chiếu với calendar có thẩm quyền của instrument/exchange. Alignment giữa các cổ phiếu và market context phải chỉ rõ phiên nào có dữ liệu và phiên nào thiếu; không ghép theo vị trí hàng, không giả mọi sàn dùng cùng lịch. Horizon một trading session là phiên hợp lệ tiếp theo của cổ phiếu, không phải ngày lịch kế tiếp. Không forward-fill hoặc thêm hàng synthetic để chứng minh coverage.

Provider metadata `retrieval_timestamp` mô tả lần retrieval ở mức nguồn/batch và phải truy vết được tới `retrieved_at` của record tương ứng; registry chưa có retrieval thì giữ `null`. `data_availability_evidence` ghi bằng chứng khả năng có dữ liệu của provider, không tự xác lập availability của mọi record. Khi có `available_at`, phải có `availability_basis` và `availability_evidence` tương ứng trong provenance. Dữ liệu dùng tại cutoff phải chứng minh `available_at <= prediction_as_of`; availability chưa biết vẫn là blocker cho acceptance theo thời gian, kể cả khi validator cấu trúc chỉ cảnh báo.

### Raw price, adjusted price và tính đồng nhất của series

Nếu nguồn cung cấp cả raw price và adjusted price, phải nhận diện và giữ riêng từng loại cùng provenance, adjustment basis/version và phạm vi lịch sử tương ứng. Mặc định mỗi series đồng nhất về provider, instrument, exchange, interval daily, currency và adjustment policy; không âm thầm nối các đoạn khác basis hoặc trộn raw OHLC với adjusted close. Mọi chuyển đổi/hợp nhất chỉ được xem xét theo quy tắc rõ ràng đã duyệt, có mapping và bằng chứng tái kiểm, giữ raw bất biến và tạo series dẫn xuất riêng. Provider revision hoặc corporate-action restatement phải truy vết được tới vintage/run, không ghi đè dữ liệu lịch sử.

`adjustment_policy="unknown"` vẫn được validator v1 (`daily.py`) giữ lại và cảnh báo. Ở đường kiểm định strict v2 bổ sung (`src/asm_ml/data/validation/strict_daily.py`, `validate_security_records`), `adjustment_policy="unknown"`, `MIXED_OHLC_BASIS` và tính nhất quán `series_identity` theo symbol (`SERIES_INCONSISTENT`) bị chặn ở mức error/missing-evidence trong bộ nhớ, đồng thời `readiness/` (`coverage.py`, `quality.py`, `evidence.py`) tổng hợp báo cáo offline với `real_readiness_eligible=false`. Tuy nhiên, các kiểm tra strict này mới chạy trên dữ liệu synthetic; việc chấp nhận series thật cho ASM vẫn **chưa được giải quyết** (blockers B7, B9–B12).

### Tương thích với foundation hiện tại và migration Phase 1.3

| Contract mục tiêu / metadata | Runtime schema `1.0.0` | Runtime schema `2.0.0` |
|---|---|---|
| Daily OHLCV, currency, adjustment | `NormalizedDailyMarketRecord`; currency luôn là default `VND` | `NormalizedDailySecurityRecord`; currency bắt buộc có ISO 4217 alpha-3 cho `STOCK`, phải `None` cho `INDEX`; không tự định nghĩa unit của index |
| `symbol` | Chỉ có `ticker` | Field `symbol` tường minh; adapter vẫn phải giữ raw source symbol/mapping evidence |
| `instrument_type` | Không có | Enum `STOCK` hoặc `INDEX` |
| `exchange` | Không có | Bắt buộc kèm `exchange_evidence` non-empty; evidence presence chưa chứng minh nội dung đúng |
| `source`, `retrieved_at`, `available_at` | Properties từ `ProviderProvenance` | Tiếp tục properties từ `ProviderProvenance`; strict validator v2 từ chối sentinel/placeholder ở `availability_basis`/`availability_evidence` |
| Adjustment series consistency | Không enforced toàn series trong `daily.py` | Enforced trong strict validator v2 (`strict_daily.py`: `series_identity`, `MIXED_OHLC_BASIS`); không tự xác nhận dữ liệu thật |
| Metadata selection của provider | Loader v1 hard-coded Vietstock/Vietcap | Loader đọc registry v2 provider-neutral và vẫn giữ v1 compatibility |

`configs/data_sources.yaml` dùng provider-registry schema `2.0.0`. `asm_ml.config.load_config` đọc registry provider-neutral v2 và vẫn nhận cấu hình legacy v1; loader chỉ nhận bốn file tên rõ ràng, không discovery dataset. Schema registry độc lập với schema record/provenance/provider batch. `NormalizedDailyMarketRecord` và `NormalizedDailySecurityRecord` cùng tồn tại; không âm thầm chuyển record v1 sang v2.

DNSE adapters hiện chỉ tạo raw records v1 vì payload chưa cung cấp metadata đã xác minh cho exchange, stock currency/index units hoặc adjustment. Constructor `NormalizedDailySecurityRecord` v2 yêu cầu exchange/evidence, currency hợp lệ cho stock và adjustment text; việc chặn adjustment unknown/thiếu facts tại acceptance do strict validator, không phải sự hiện diện của một dataclass. Bounded HPG/STOCK/1D smoke trước đây đã xác thực API và kiểm tra thành công 5 record nhận được; kết quả đó không tạo normalized accepted record, không xác minh provider permission, và không chứng minh universe/coverage 5 năm.

Các phần dưới phân biệt từng contract runtime để tránh đồng nhất implementation với real-data acceptance. Synthetic fixtures có thể chạy model fitting/evaluation để kiểm thử phần mềm độc lập; không thay dữ liệu huấn luyện thật, market-performance evidence hoặc dữ liệu nghiệm thu ASM.

## Raw và normalized record — runtime `1.0.0`

`asm_ml.data.contracts.RawMarketRecord(record_id, fields, provenance, schema_version="1.0.0")` giữ payload theo mapping. `record_id` phải có giá trị, provenance phải là `ProviderProvenance`. Mapping/container được sao chép thành cấu trúc bất biến; giá trị primitive lỗi hoặc thiếu được giữ cho validator giải thích, không tự sửa.

### Provider raw fidelity — hardening 2026-12-04

Parser vendored DNSE/Vietcap giữ response gốc trong `_raw_evidence.original_body_base64` và `response_body_sha256`, cùng `parser_version`, `record_kind`, source series/bar index, source symbol/timestamp, `source_values`, `field_presence`, `field_states`, array lengths và `parse_issues`. Base64/digest bảo toàn bytes nhận được trong bộ nhớ; không xác thực provider hoặc tự cho phép lưu/export payload thật. Parse JSON dùng `Decimal` cho numeric projection; original bytes vẫn phân biệt lexical representation. Missing key, explicit null, invalid value và observed zero không bị đồng nhất.

Parser không sort, scale OHLC, fill volume hoặc bỏ bar lỗi/out-of-window. Malformed JSON, duplicate keys, invalid payload/array shape và bar lỗi có diagnostic evidence thay vì biến thành successful empty dataset. `record_kind="BAR_OBSERVATION"` phân biệt observation với `RESPONSE_DIAGNOSTIC`; response/series rỗng vẫn giữ original-body evidence, không chế OHLCV hoặc coi diagnostic là một phiên quan sát. Empty response không chứng minh coverage đầy đủ. Vietcap wire alias và date projection là metadata chưa xác minh; không dùng để tự chứng minh mapping/calendar.

Adapter tạo raw record trước numeric normalization, giữ `source_row`, `_raw_evidence`, `raw_issues` và original record ordering; `date_projection` ghi source/output date và rule. Raw OHLCV không được đổi sang `Decimal`/scaled output tại adapter. `data_status="unvalidated"`, exchange/currency/adjustment/availability chưa có bằng chứng vẫn unknown. Source hook synthetic không cung cấp original body giữ `parser_version="UNKNOWN"`, `original_body_status="UNAVAILABLE"`; không được mô tả là byte-faithful provider evidence.

`validation/daily.py` và `validation/strict_daily.py` phát sinh `SOURCE_PARSE_REJECTED` khi raw evidence có parse issues, và `SOURCE_SCOPE_REJECTED` khi `raw_issues` chứa lỗi request scope. Quarantine giữ raw record cùng rejection reasons, không xóa hoặc sửa payload. Source row/bar indices giữ original ordering ngay cả khi record bị rejected; normalized output không thay thế original evidence.

Không tự nhân giá DNSE với 1000 hoặc giả định Vietcap unit/adjustment. Strict `PriceScaleConversionPolicy` phải khai báo source/output units/scales, factor, evidence và Owner decision; `PriceScaleConversionTrace` cùng `RecordLineage.transformation` giữ conversion binding. Raw identity/values vẫn nguyên bản, normalized values là output dẫn xuất riêng. Policy conversion không tự xác minh units thật hoặc đóng B11. Phạm vi phần mềm đã kiểm chứng không phải raw fidelity/real-data acceptance toàn hệ thống; limitations và kết quả test hiện hành nằm tại checkpoint 2026-12-04 của `PHASE_1_COMPLETION_REPORT.md`.

Các key chuẩn bắt buộc trong `fields`:

| Key | Quy tắc daily |
|---|---|
| `trading_date` | `date` hoặc chuỗi chính xác `YYYY-MM-DD`; không nhận `datetime` làm ngày daily |
| `ticker` | Thuộc allowlist do caller lấy từ cấu hình |
| `open`, `high`, `low`, `close` | Số hữu hạn và dương; không boolean; không điền giá thiếu bằng Close |
| `volume` | Số hữu hạn, không âm; `0` hợp lệ, không đồng nghĩa missing |
| `adjustment_policy` | Chuỗi mô tả rõ chính sách; `unknown` được giữ và cảnh báo |
| `currency` | Khớp policy; cấu hình stock mặc định `VND` |
| `data_status` | Chỉ `unvalidated` hoặc `valid` được xét để chuẩn hóa |

`source`, `retrieved_at`, `available_at` có nguồn chuẩn trong provenance. Nếu raw lặp lại các key này, validator yêu cầu chúng khớp provenance; timestamp lặp lại phải là giá trị tương đương, không được dùng chuỗi tùy ý để che mâu thuẫn.

`NormalizedDailyMarketRecord` có các trường:

```text
trading_date: date
ticker: str
open, high, low, close, volume: Decimal
provenance: ProviderProvenance
adjustment_policy: str = "unknown"
currency: str = "VND"
data_status: DataStatus = DataStatus.VALID
schema_version: str = "1.0.0"
```

Constructor yêu cầu các số đã là `Decimal`, hữu hạn; giá dương, volume không âm; `low <= open/close <= high`; ticker canonical chữ hoa; currency mã ba chữ cái. Property `.source`, `.retrieved_at`, `.available_at` trả lại metadata từ provenance. Validator có thể chuyển số hoặc numeric string sang `Decimal`; đây là chuyển kiểu minh bạch, không nội suy hoặc sửa giá trị gốc.

## Normalized security record — runtime schema `2.0.0`

`NormalizedDailySecurityRecord` là contract bổ sung, không thay `NormalizedDailyMarketRecord`. Record có `trading_date`, `symbol`, `instrument_type` (`STOCK`/`INDEX`), `exchange`, `exchange_evidence`, OHLCV dạng `Decimal`, `currency`, `provenance`, `adjustment_policy`, `schema_version="2.0.0"`. Properties `.source`, `.retrieved_at`, `.available_at` lấy từ provenance v1. Constructor kiểm tra ngày/mã, type, exchange/evidence không rỗng, hữu hạn OHLCV, quan hệ OHLC và adjustment metadata.

`STOCK` cần currency ISO 4217 alpha-3; mặc định không suy ra VND trong v2. `INDEX` bắt buộc `currency=None` vì index point không phải tiền tệ. Record yêu cầu `exchange_evidence` để giữ trace về nguồn exchange; presence của evidence không tự xác minh nội dung. Strict validator có series-wide identity/adjustment checks trong bộ nhớ; facts provider và acceptance thực tế vẫn chưa được xác minh. Optional `lineage` sidecar giữ 17-field source identity, raw binding, clocks, validation và conversion evidence; legacy thiếu sidecar giữ `None`/`UNKNOWN`, không chế lineage.

Danh sách 10 stocks và sáu indices tiếp tục đến từ `configs/universe.yaml`; không hard-code ở adapter. Đường strict v2 bổ sung (`src/asm_ml/data/validation/strict_daily.py`, `validate_security_records`) xử lý chuẩn hóa cho cả 10 `STOCK` và 6 `INDEX` (B1–B4) với `expected_sessions` và `unit_evidence` do caller cung cấp (chưa có authoritative calendar/mapping thật của thị trường). Không áp chính sách currency stock lên index.

## Provenance và trạng thái

`asm_ml.data.provenance.ProviderProvenance` gồm:

| Trường | Yêu cầu |
|---|---|
| `provider_id`, `provider_name`, `source_record_id` | Chuỗi không rỗng; identity do adapter/caller cung cấp |
| `retrieved_at` | `datetime` có timezone; thời điểm lấy payload |
| `available_at` | Có thể `None`; không được suy ra từ retrieval |
| `availability_basis`, `availability_evidence` | Khi có `available_at`, cả hai phải là chuỗi không rỗng |
| `schema_version` | `1.0.0` |

Presence của evidence mới chỉ vượt kiểm tra cấu trúc, không chứng minh bằng chứng là đúng, provider đã được cấp quyền hoặc dữ liệu đủ điều kiện chạy thật. `available_at` có thể trước hoặc sau retrieval nếu có cơ sở được kiểm chứng; contract không tự tạo hoặc đổi timezone cho timestamp.

`DataStatus`: `unvalidated`, `valid`, `missing`, `invalid`, `unavailable`, `quarantined`. Các trạng thái này không đồng nhất. Raw giữ trạng thái gốc; normalized chỉ có `valid`; quarantine metadata có `quarantined`.

`Severity`: `info`, `warning`, `error`. `DataQualityIssue` chứa `record_index`, `record_id`, `code`, `severity`, `message`, cùng context tùy chọn `field`, `ticker`, `trading_date`. `record_index` là vị trí input bắt đầu từ 0; `None` dành cho issue mức batch hoặc phiên không có record.

`QuarantineMetadata(raw_record, issues, reason_codes, data_status=QUARANTINED, schema_version="1.0.0")` giữ tham chiếu raw và lý do có trong issues. Đây là đối tượng trong bộ nhớ, không ghi file quarantine, không xóa raw. Validator đưa các error code vào `reason_codes`, giữ cả cảnh báo liên quan trong `issues`.

## API validation

```python
from asm_ml.data.validation import ValidationPolicy, validate_records

policy = ValidationPolicy(
    allowed_tickers=frozenset(config.universe.stock_tickers),
    allowed_provider_ids=frozenset(p.provider_id for p in config.sources),
    required_currency=config.validation.required_currency,
    as_of=None,
)
```

Đoạn trên chỉ minh họa cách nối đối tượng cấu hình runtime đã được caller nạp, không đọc dataset hoặc gọi provider. Loader đọc provider registry v2 và legacy v1. Việc có provider trong allowlist không xác nhận provider available hoặc đã được phép; caller phải truyền status đúng thực tế và kiểm chứng quyền/acceptance riêng.

```text
validate_records(records, *, policy,
                 provider_status=ProviderStatus.AVAILABLE,
                 expected_sessions=None) -> ValidationResult
```

`ValidationResult.records` giữ toàn bộ raw theo thứ tự và identity. `.accepted` chứa normalized rows không có error; `.quarantine` chứa raw có error; `.issues` giữ mọi issue; `.provider_status` giữ status được cung cấp. `.is_valid` chỉ đúng khi không có `Severity.ERROR` ở bất kỳ cấp nào.

Missing session là lỗi batch: `.is_valid=False` dù những record hiện diện và hợp lệ vẫn nằm trong `.accepted`. Record hiện diện nhưng giá lỗi là invalid/quarantined, không tự biến thành “không có phiên”. Warnings không quarantine record, nhưng cũng không chứng minh batch đủ điều kiện dùng cho ML/production. Empty AVAILABLE khác với provider UNAVAILABLE; không có dữ liệu và không có calendar chưa chứng minh coverage đầy đủ.

## Mã kiểm tra của validator

| Nhóm | Code | Mức mặc định |
|---|---|---|
| Thiếu key bắt buộc | `MISSING_REQUIRED_FIELD` | error |
| Mã không thuộc universe | `INVALID_TICKER` | error |
| Ngày không hợp lệ | `INVALID_DATE` | error |
| Trùng ticker/date cùng nguồn | `DUPLICATE_TICKER_DATE` | error, quarantine mọi bản trùng |
| Ticker/date từ nhiều nguồn | `MULTIPLE_SOURCES` | error, giữ riêng, không merge/chọn nguồn |
| Volume âm | `NEGATIVE_VOLUME` | error |
| Quan hệ OHLC sai | `INVALID_OHLC_RELATIONSHIP` | error |
| Thiếu OHLC / volume | `MISSING_OHLC`, `MISSING_VOLUME` | error |
| Không phải số hữu hạn hoặc boolean | `NON_NUMERIC_PRICE`, `NON_NUMERIC_VOLUME` | error |
| Giá bằng 0 hoặc âm | `NON_POSITIVE_PRICE` | error |
| Provider không có trong allowlist hoặc provenance sai | `INVALID_PROVENANCE` | error |
| Raw metadata mâu thuẫn provenance | `SOURCE_PROVENANCE_MISMATCH`, `TIMESTAMP_PROVENANCE_MISMATCH` | error |
| Thứ tự giảm trong `(provider, ticker)` | `OUT_OF_ORDER` | error; không tự sort |
| Phiên kỳ vọng không có observation | `MISSING_TRADING_SESSION` | error mức batch |
| Provider không sẵn sàng | `PROVIDER_UNAVAILABLE`, `PROVIDER_UNVERIFIED`, `PROVIDER_BLOCKED` | error mức batch và từng row |
| Metadata không hợp lệ | `INVALID_ADJUSTMENT_POLICY`, `INVALID_CURRENCY`, `INVALID_DATA_STATUS` | error |
| Không vượt normalized contract | `NORMALIZATION_CONTRACT_INVALID` | error |
| Cutoff bị vi phạm | `FUTURE_TRADING_DATE`, `RETRIEVAL_AFTER_CUTOFF`, `AVAILABILITY_AFTER_CUTOFF` | error |
| Chưa rõ adjustment / availability | `ADJUSTMENT_UNKNOWN`, `AVAILABILITY_UNKNOWN` | warning |
| Không có calendar cho scope cần kiểm tra | `CALENDAR_NOT_SUPPLIED` | warning |

Issue code do constructor contracts sinh ra được nêu trong exception `ContractError`; đây là boundary riêng với structured issues của validator. Policy/calendar không hợp lệ ném `ValueError`; đối tượng input sai kiểu ném `TypeError` thay vì giả thành dữ liệu thị trường.

## Calendar và cutoff

`expected_sessions` là mapping ticker → danh sách `date` duy nhất, tăng nghiêm ngặt, được caller cung cấp từ nguồn lịch có thẩm quyền cho scope đã chọn. Không có calendar thì chỉ báo chưa kiểm tra; không đoán ngày nghỉ/ngày giao dịch từ thứ trong tuần, không forward-fill, không thêm hàng giả. Không có lịch được nhúng hoặc tải tự động trong Phase 1.

`ValidationPolicy.as_of` là cutoff timestamp tùy chọn, bắt buộc timezone-aware. Vì `trading_date` là ngày phiên không chứa giờ/múi giờ, khi có `as_of` caller **phải** truyền thêm `as_of_market_date`: ngày của cutoff sau khi quy đổi trong timezone thị trường đã cấu hình (`Asia/Ho_Chi_Minh`). Validator không tự lấy `.date()` từ UTC timestamp, không tự suy timezone hoặc đọc đồng hồ. Khi có cutoff, validator áp **chính sách observed-data bảo thủ**: `trading_date <= as_of_market_date`, `retrieved_at <= as_of`, và `available_at <= as_of` nếu availability đã biết. Vì vậy payload chỉ lấy sau cutoff vẫn bị từ chối dù khai báo historical availability trước cutoff; đây không phải cơ chế khôi phục point-in-time vintage.

Caller chịu trách nhiệm quy đổi cutoff aware sang market date bằng cấu hình timezone; chính sách này cần được giữ khi tích hợp config và validator. `available_at=None` vẫn là cảnh báo, không tự trở thành bằng chứng đủ điều kiện temporal. Kiểm soát freshness theo phiên, quyền truy cập, độ tin cậy evidence và acceptance của dữ liệu thật thuộc phạm vi sau được phê duyệt.

## Provider boundary và errors

`MarketDataProvider` là ABC có `.provider_id`, `.status`, `fetch_daily(request) -> ProviderBatch`. Boundary này không hard-code tên provider. Controlled workflow (`create_controlled_daily_provider`, `ControlledDailyProvider`, `DailyRequestScope`, `RetrievalLimits`, `DailySourcePage`) kiểm soát timeout/byte/page/request/retry/cursor và numeric bounds (B6). Vendored DNSE/Vietcap controlled source đã triển khai với explicit transport injection; mô tả cũ `_source_loader=None` đồng nghĩa chưa có controlled source thuộc snapshot trước hardening. Không transport được chứng minh đáp ứng total deadline thì fail closed `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`; không tự mở network. **B7 vẫn PARTIAL, real transport verification BLOCKED.** Các adapters giữ raw v1 records; candidates/code không chứng minh access, permission, coverage, quality hoặc VERIFIED.

Controlled workflow truyền một absolute monotonic deadline xuyên request opening và streaming. `http.request_capped` yêu cầu transport có `open_with_deadline` và response có `read_chunk` deadline-aware; kiểm cancellation/deadline trước/sau opening và mỗi lần đọc, kiểm byte cap trước buffering, đóng response trên success/failure và giữ error nguyên nhân. Retry/pacing dùng remaining total budget, không được retry sau deadline. `TransportDeadlineUnsupportedError` ánh xạ sang `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`; timeout/cancel/oversize không được trả success hoặc dữ liệu thiếu.

Stdlib urllib và plain callable/iterator transport chỉ có idle timeout/cooperative checks, không bảo đảm chặn một blocking read theo total wall-clock deadline; bị từ chối trước controlled dispatch khi yêu cầu absolute deadline. Legacy `create_vn_market_data_provider` mặc định fail closed `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED` sau authorization; private `_source_loader` giữ compatibility cho synthetic tests, không được dùng để mở real collection hoặc né controlled gate. Offline deadline-aware doubles kiểm chứng orchestration, không chứng minh implementation DNS/socket/TLS/cleanup thật. Direct source `get_ohlcv` không có total-deadline guarantee và không phải controlled-collection evidence. Không công bố hard deadline hoặc raw-fidelity COMPLETE cho transport/provider chưa được kiểm chứng.

`DailyMarketRequest(tickers, start_date, end_date, max_records=10000)` yêu cầu ticker subset rõ ràng, không trùng, tối đa 100 mã; date range hữu hạn, start không sau end; `max_records` từ 1 đến 100000. DNSE adapter cần caller-provided `symbol -> STOCK/INDEX` mapping; request không chứa type và adapter không suy type từ tên mã. Transport có timeout/response-byte bound, retry hữu hạn, local interval và per-request fresh signature. Không tự tăng request window hoặc backfill universe.

`ProviderBatch(provider_id, status, records=(), schema_version="1.0.0")` kiểm tra mỗi raw record cùng provider. `AVAILABLE` có thể trả 0 record; các status `UNAVAILABLE`, `UNVERIFIED`, `BLOCKED` không được chứa successful records. `.provenance` trả tuple provenance của từng record.

Errors từ `asm_ml.core.errors`: `AsmMlError` (`code`, `message`, `field`), `ContractError`, `ProviderError` (thêm `provider_id`), `ProviderUnavailableError` (`PROVIDER_UNAVAILABLE`), `ProviderTimeoutError` (`PROVIDER_TIMEOUT`). Không đưa raw payload, credentials hoặc đường dẫn nội bộ vào thông báo lỗi.

## Kiểm thử và giới hạn

Synthetic tests kiểm tra contract/config/signature, raw fidelity/rejection/conversion lineage, pagination, deadline/cancellation/cleanup/byte bounds, strict v2 validation và readiness reports; không dùng lịch sử, internet hoặc credentials thật. Kết quả **957 passed** là checkpoint B1–B6 lịch sử, không phải tổng current tree. Xem `PHASE_1_COMPLETION_REPORT.md` checkpoint 2026-12-04 cho unique regression hiện hành; `RUNTIME_VERIFICATION.md` lưu các checkpoint offline framework trước đó. Một test API live opt-in riêng bị loại khỏi regression an toàn. Synthetic model fitting chỉ kiểm phần mềm, không chứng minh real training performance hoặc acceptance. Trạng thái giữ nguyên `Data Readiness: NOT_READY`, `Phase 1: PARTIAL`, `Phase 2: NO`, `selected_provider_id = null`, `real_readiness_eligible = false`, `Real dataset acceptance: NOT_VERIFIABLE`, production gate `BLOCKED`; B7 và B9–B12 chưa đóng. Feature/model/interface modules đã có offline implementation theo phạm vi Owner duyệt, còn Phase 2 governance chưa bắt đầu.
