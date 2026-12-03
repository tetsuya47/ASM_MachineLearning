# Daily market data contract — schema 1.0.0

Phase 1 cung cấp frozen dataclasses và validator thuần bộ nhớ cho ASM Daily. Không có production ingestion, storage adapter, feature schema, label generation, training hoặc inference. DNSE adapters và bounded raw retrieval smoke có trong source; smoke không lưu dataset. Raw record, normalized record, quality issue, quarantine metadata, provider provenance và provider batch có `schema_version="1.0.0"`; version khác bị từ chối tại các boundary này. Request, policy và result không có trường schema version riêng trong API hiện tại. `vn-market-data` v0.4.1 được khai báo dependency tùy chọn; adapter mới chưa gọi API thật.

## Phase 1.2/1.3 — normalized contract mục tiêu và runtime v2

**Trạng thái: POLICY TARGET / PARTIAL; runtime v2 additive đã triển khai, nhưng chưa có provider sinh normalized accepted rows.** Quyết định Phase 1.2 thay điều kiện nguồn Vietstock bắt buộc bằng historical securities market data từ provider đã xác minh và được phép, đủ coverage và provenance cho bài toán stock classification đã duyệt. Không bắt buộc provider hoặc exchange cụ thể. Universe giữ nguyên 10 cổ phiếu trong `configs/universe.yaml`; target là `1` nếu `next_close > current_close`, `0` nếu giảm/đứng giá, horizon một phiên giao dịch. Mục tiêu lịch sử hiện hành là **5 năm**; các tài liệu Phase 1 trước đây có ghi mục tiêu 2–3 năm là lịch sử.

Mọi Provider Adapter tương lai phải ánh xạ về cùng tập trường normalized sau; tên trường là contract mục tiêu, không phải khẳng định các field đã có trong dataclass hiện tại:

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
| `schema_version` | Version của contract record thực sự được triển khai/kiểm tra; runtime hiện tại chỉ chấp nhận `1.0.0`, version của contract mở rộng còn chờ migration được duyệt |

`trading_date` phải được đối chiếu với calendar có thẩm quyền của instrument/exchange. Alignment giữa các cổ phiếu và market context phải chỉ rõ phiên nào có dữ liệu và phiên nào thiếu; không ghép theo vị trí hàng, không giả mọi sàn dùng cùng lịch. Horizon một trading session là phiên hợp lệ tiếp theo của cổ phiếu, không phải ngày lịch kế tiếp. Không forward-fill hoặc thêm hàng synthetic để chứng minh coverage.

Provider metadata `retrieval_timestamp` mô tả lần retrieval ở mức nguồn/batch và phải truy vết được tới `retrieved_at` của record tương ứng; registry chưa có retrieval thì giữ `null`. `data_availability_evidence` ghi bằng chứng khả năng có dữ liệu của provider, không tự xác lập availability của mọi record. Khi có `available_at`, phải có `availability_basis` và `availability_evidence` tương ứng trong provenance. Dữ liệu dùng tại cutoff phải chứng minh `available_at <= prediction_as_of`; availability chưa biết vẫn là blocker cho acceptance theo thời gian, kể cả khi validator cấu trúc chỉ cảnh báo.

### Raw price, adjusted price và tính đồng nhất của series

Nếu nguồn cung cấp cả raw price và adjusted price, phải nhận diện và giữ riêng từng loại cùng provenance, adjustment basis/version và phạm vi lịch sử tương ứng. Mặc định mỗi series đồng nhất về provider, instrument, exchange, interval daily, currency và adjustment policy; không âm thầm nối các đoạn khác basis hoặc trộn raw OHLC với adjusted close. Mọi chuyển đổi/hợp nhất chỉ được xem xét theo quy tắc rõ ràng đã duyệt, có mapping và bằng chứng tái kiểm, giữ raw bất biến và tạo series dẫn xuất riêng. Provider revision hoặc corporate-action restatement phải truy vết được tới vintage/run, không ghi đè dữ liệu lịch sử.

`adjustment_policy="unknown"` vẫn được runtime hiện tại giữ lại và cảnh báo. Việc chấp nhận series chưa rõ adjustment cho ASM **chưa được giải quyết**; không diễn giải cảnh báo thành phép nghiệm thu. Validator hiện tại kiểm tra adjustment theo từng row, chưa thực thi kiểm tra series đồng nhất về adjustment hoặc chính sách acceptance này.

### Tương thích với foundation hiện tại và migration Phase 1.3

| Contract mục tiêu / metadata | Runtime schema `1.0.0` | Runtime schema `2.0.0` |
|---|---|---|
| Daily OHLCV, currency, adjustment | `NormalizedDailyMarketRecord`; currency luôn là default `VND` | `NormalizedDailySecurityRecord`; currency bắt buộc có ISO 4217 alpha-3 cho `STOCK`, phải `None` cho `INDEX`; không tự định nghĩa unit của index |
| `symbol` | Chỉ có `ticker` | Field `symbol` tường minh; adapter vẫn phải giữ raw source symbol/mapping evidence |
| `instrument_type` | Không có | Enum `STOCK` hoặc `INDEX` |
| `exchange` | Không có | Bắt buộc kèm `exchange_evidence` non-empty; evidence presence chưa chứng minh nội dung đúng |
| `source`, `retrieved_at`, `available_at` | Properties từ `ProviderProvenance` | Tiếp tục properties từ `ProviderProvenance`; availability đã biết cần basis/evidence |
| Adjustment series consistency | Không enforced toàn series | Vẫn chưa enforced; schema v2 không tự quyết định adjustment acceptance |
| Metadata selection của provider | Loader v1 hard-coded Vietstock/Vietcap | Loader đọc registry v2 provider-neutral và vẫn giữ v1 compatibility |

`configs/data_sources.yaml` dùng provider-registry schema `2.0.0`. `asm_ml.config.load_config` đọc registry provider-neutral v2 và vẫn nhận cấu hình legacy v1; loader chỉ nhận bốn file tên rõ ràng, không discovery dataset. Schema registry độc lập với schema record/provenance/provider batch. `NormalizedDailyMarketRecord` và `NormalizedDailySecurityRecord` cùng tồn tại; không âm thầm chuyển record v1 sang v2.

DNSE adapters hiện chỉ tạo raw records v1 vì payload chưa cung cấp metadata đã xác minh cho exchange, stock currency/index units hoặc adjustment. `NormalizedDailySecurityRecord` v2 không được dựng khi thiếu exchange/evidence, currency hợp lệ cho stock hoặc adjustment facts. Bounded HPG/STOCK/1D smoke trước đây đã xác thực API và kiểm tra thành công 5 record nhận được; kết quả đó không tạo normalized accepted record, không xác minh provider permission, và không chứng minh universe/coverage 5 năm.

Các phần dưới mô tả **hành vi runtime `1.0.0` hiện có** để tránh đồng nhất mục tiêu policy với code đã triển khai. Synthetic fixtures chỉ dành cho unit/contract tests độc lập; không được dùng làm dữ liệu huấn luyện hoặc dữ liệu nghiệm thu ASM.

## Raw và normalized record — runtime `1.0.0`

`asm_ml.data.contracts.RawMarketRecord(record_id, fields, provenance, schema_version="1.0.0")` giữ payload theo mapping. `record_id` phải có giá trị, provenance phải là `ProviderProvenance`. Mapping/container được sao chép thành cấu trúc bất biến; giá trị primitive lỗi hoặc thiếu được giữ cho validator giải thích, không tự sửa.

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

`STOCK` cần currency ISO 4217 alpha-3; mặc định không suy ra VND trong v2. `INDEX` bắt buộc `currency=None` vì index point không phải tiền tệ. Record yêu cầu `exchange_evidence` để giữ trace về nguồn exchange; presence của evidence không tự xác minh nội dung. Contract chưa có series-wide adjustment validator và chưa xác nhận acceptance thực tế.

Danh sách 10 stocks và sáu indices tiếp tục đến từ `configs/universe.yaml`; không hard-code ở adapter. Index-specific normalizer/calendars/units chưa được cung cấp. Không áp chính sách currency stock lên index.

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

`MarketDataProvider` là ABC có `.provider_id`, `.status`, `fetch_daily(request) -> ProviderBatch`. Boundary này không hard-code tên provider. DNSE adapter/client/auth implementation nằm trong `src/asm_ml/data/providers/`; code hiện chỉ tạo raw v1 records. Danh sách ứng viên hoặc adapter code không phải bằng chứng account access, permission, symbol coverage, data quality hoặc VERIFIED.

`DailyMarketRequest(tickers, start_date, end_date, max_records=10000)` yêu cầu ticker subset rõ ràng, không trùng, tối đa 100 mã; date range hữu hạn, start không sau end; `max_records` từ 1 đến 100000. DNSE adapter cần caller-provided `symbol -> STOCK/INDEX` mapping; request không chứa type và adapter không suy type từ tên mã. Transport có timeout/response-byte bound, retry hữu hạn, local interval và per-request fresh signature. Không tự tăng request window hoặc backfill universe.

`ProviderBatch(provider_id, status, records=(), schema_version="1.0.0")` kiểm tra mỗi raw record cùng provider. `AVAILABLE` có thể trả 0 record; các status `UNAVAILABLE`, `UNVERIFIED`, `BLOCKED` không được chứa successful records. `.provenance` trả tuple provenance của từng record.

Errors từ `asm_ml.core.errors`: `AsmMlError` (`code`, `message`, `field`), `ContractError`, `ProviderError` (thêm `provider_id`), `ProviderUnavailableError` (`PROVIDER_UNAVAILABLE`), `ProviderTimeoutError` (`PROVIDER_TIMEOUT`). Không đưa raw payload, credentials hoặc đường dẫn nội bộ vào thông báo lỗi.

## Kiểm thử và giới hạn

Synthetic tests kiểm tra contract, config, signature, parser, pagination và error handling; không dùng lịch sử, internet hoặc credentials thật. Một test API opt-in riêng không thuộc pytest mặc định. Synthetic chỉ kiểm thử phần mềm; không thể dùng làm dữ liệu training hoặc acceptance. Trạng thái DNSE và giới hạn hiện hành được ghi tại `PHASE_1_COMPLETION_REPORT.md`. Không có feature schema hoặc Phase 2 module nào được triển khai.
