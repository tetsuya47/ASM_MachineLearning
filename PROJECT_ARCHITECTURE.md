# TÀI LIỆU TỔNG HỢP KIẾN TRÚC & LỘ TRÌNH DỰ ÁN

## ASM_MachineLearning --- Multi-Model Ensemble, Intraday Market Data & News Intelligence

**Phiên bản tài liệu:** 1.0\
**Ngày tổng hợp:** 01/12/2026\
**Thư mục dự án:** `E:\ASM_MachineLearning`\
**Môi trường mục tiêu:** Windows, Python 3.12\
**Trạng thái:** Tài liệu kiến trúc và kế hoạch đề xuất; không phải xác
nhận toàn bộ module đã được triển khai.

------------------------------------------------------------------------

# 1. Tóm tắt điều hành

Mục tiêu là phát triển `ASM_MachineLearning` thành hệ thống phân tích và
dự báo xu hướng chứng khoán Việt Nam theo kiến trúc **Multi-Model
Ensemble**. Hệ thống thu thập và kiểm định dữ liệu, xây dựng nhiều mô
hình độc lập, tổng hợp dự đoán bằng một Meta-model, áp dụng Decision
Engine và cung cấp kết quả qua API, dashboard và MCP.

Định hướng cốt lõi:

> Nhiều thuật toán đảm nhiệm các góc nhìn phân tích riêng. Mỗi model nhỏ
> tạo dự đoán độc lập theo một hợp đồng đầu ra thống nhất. Một model
> chính học cách kết hợp các dự đoán này, đánh giá chất lượng và trả kết
> quả cuối cùng cho người dùng.

Dự án có hai lớp mục tiêu cần giữ tách biệt:

1.  **Phạm vi ASM cốt lõi:** phân loại xu hướng phiên kế tiếp (daily,
    horizon `1d`) cho 10 mã cổ phiếu; Logistic Regression là baseline,
    KNN, Decision Tree và Random Forest là các mô hình đối chiếu bắt
    buộc; thực hiện EDA, preprocessing, data split, Accuracy, Confusion
    Matrix, F1, ROC-AUC và kiểm thử 20 phiên mới theo README được cung
    cấp.
2.  **Phạm vi mở rộng sản phẩm:** Multi-Model Stacking, Market Regime,
    News Intelligence, cập nhật dữ liệu intraday, API, dashboard và MCP.
    Các phần mở rộng không được thay thế hoặc làm sai lệch yêu cầu ASM
    cốt lõi.

**Quyết định cập nhật đã chốt:** chế độ cập nhật dữ liệu thị trường là
**intraday**. Thiết kế mục tiêu là polling mỗi 1--5 phút, với nến 1 phút
hoặc 5 phút tùy khả năng thực tế của nhà cung cấp. Intraday là một
pipeline/horizon riêng; không được tự động biến mô hình daily hiện tại
thành mô hình intraday nếu chưa có dữ liệu, nhãn, huấn luyện và đánh giá
intraday tương ứng.

## 1.1. Nguyên tắc thiết kế

-   Python là nền tảng chính.
-   Mỗi base model độc lập, có version, config, metrics và manifest.
-   Meta-model là mô hình ML có thể kiểm chứng, không phải LLM tùy ý đọc
    kết quả rồi chọn.
-   LLM, nếu bổ sung, chỉ nên hỗ trợ giải thích hoặc hỏi đáp; không thay
    thế đường dự báo định lượng chính.
-   Meta-model chỉ học trên dự đoán out-of-fold (OOF).
-   Tách training, evaluation, model acceptance và production inference.
-   Dữ liệu phải có provenance, timestamp, schema và quality status.
-   Không sử dụng thông tin tương lai hoặc dữ liệu chưa khả dụng tại
    thời điểm dự báo.
-   Không ghi đè kết quả/run cũ; mọi lần chạy phải truy xuất được.
-   Không tuyên bố module hoạt động nếu chưa có bằng chứng kiểm thử.

------------------------------------------------------------------------

# 2. Phạm vi dữ liệu và bài toán

## 2.1. Danh sách cổ phiếu

10 mã cổ phiếu mục tiêu:

`VIC, VHM, VCB, BID, CTG, TCB, VPB, MBB, HPG, GAS`

Sáu chỉ số thị trường được dùng làm bối cảnh theo project
configuration/README. Danh sách cụ thể cần được đọc từ cấu hình dự án và
xác minh trước khi hard-code; các ví dụ đã nêu gồm VNINDEX, VN30, VN100,
HNXINDEX, HNX30 và HNXUPCOMINDEX.

## 2.2. Hai horizon độc lập

  -----------------------------------------------------------------------
  Hạng mục                Daily ASM               Intraday mở rộng
  ----------------------- ----------------------- -----------------------
  Mục tiêu                Xu hướng phiên kế tiếp  Xu hướng trong một
                                                  horizon intraday đã
                                                  định nghĩa

  Dữ liệu                 OHLCV theo ngày         Nến 1m/5m hoặc khung
                                                  được xác minh

  Target                  Daily direction, ví dụ  Phải định nghĩa riêng,
                          `1d`                    ví dụ hướng sau
                                                  5m/15m/30m

  Huấn luyện              Pipeline daily hiện     Pipeline intraday riêng
                          hữu/được kiểm định      

  Đánh giá                Walk-forward theo phiên Walk-forward theo thời
                                                  gian intraday, có xử lý
                                                  phiên giao dịch

  Trạng thái              Phạm vi ASM cốt lõi     Mở rộng sản phẩm
  -----------------------------------------------------------------------

Không trộn nhãn daily và intraday trong cùng một target. Mỗi horizon cần
cấu hình, feature schema, model version và metric riêng.

## 2.3. Nguồn dữ liệu

-   ASM Daily chấp nhận historical securities market data từ provider đã
    xác minh và được phép, đủ coverage và provenance cho bài toán đã duyệt.
    Không bắt buộc Vietstock hay một exchange cụ thể; không hard-code một
    provider làm điều kiện duy nhất.
-   Thiết kế provider-neutral dùng Provider Adapter và normalized contract.
    Provider được liệt kê là candidate không đồng nghĩa đã được cấp quyền,
    xác minh, hỗ trợ toàn universe hoặc tích hợp.
-   Mỗi provider cần bằng chứng access/permission, supported instruments,
    exchanges, intervals, historical coverage, adjustment policy,
    retrieval/availability evidence và rate limits nếu có.
-   Nguồn giá intraday cần có quyền truy cập phù hợp và phải xác minh
    endpoint, khung nến, độ trễ, giới hạn request, tính ổn định và điều
    khoản sử dụng. Daily và intraday vẫn là pipeline/horizon độc lập.
-   Nguồn tin ưu tiên RSS/API chính thức và trang tin Việt Nam cho phép
    truy cập công khai.
-   Không vượt CAPTCHA, OTP, đăng nhập, paywall hoặc cơ chế xác minh;
    không thu thập trái điều khoản nguồn.

Phase 1.3 đã phê duyệt tích hợp DNSE OpenAPI ở chế độ controlled. DNSE là
candidate/integration-in-progress; chưa được đánh dấu VERIFIED, permitted
hoặc selected nếu chưa có bằng chứng quyền truy cập và coverage. Xem
`docs/DATA_SOURCE_POLICY.md` và `docs/PHASE_1_COMPLETION_REPORT.md` cho trạng
thái hiện hành.

## 2.4. Hiện trạng dữ liệu được nhắc đến trong tài liệu

Các tài liệu đầu vào đề cập: - CSV lịch sử 2 năm cho 10 mã. - Dataset 5
năm và raw API JSON. - `data/forecast/prices.csv`, `market.csv`,
`quarantine.csv`, manifest. - Raw news archive, source payloads,
archive/collection manifests. - Tài liệu tổng hợp nêu 132 RSS unique raw
records. - Lượt kiểm tra ZIP trước đó ghi nhận nhiều file archive cache
và manifest news; một lượt collection cụ thể được mô tả có 19 bài được
chấp nhận từ SSI và ACBS.

Các con số có thể thuộc những phạm vi hoặc thời điểm khác nhau. Không
cộng gộp thành một thống kê duy nhất nếu chưa đối chiếu manifest. Cần
tạo báo cáo kiểm kê read-only và xác nhận số liệu thực tế trước khi
migration.

------------------------------------------------------------------------

# 3. Kiến trúc tổng thể

``` text
                         USER / CLIENT
                               |
                               v
                     FastAPI Prediction API
                               |
                               v
                     Prediction Service
                               |
                 Data / Model / Feature Checks
                               |
             +-----------------+-----------------+
             |                                   |
             v                                   v
     MARKET DATA PIPELINE                 NEWS INTELLIGENCE
     Intraday + Daily                     RSS / API / Public HTML
             |                                   |
     Collector / Scheduler                Collector / Scheduler
             |                                   |
     Validation / QC                      Dedup / Revision / QC
             |                                   |
     Normalization                        NLP / Entity / Topic
             |                                   |
     Market Feature Engine                News Feature Engine
             |                                   |
             +-----------------+-----------------+
                               |
                               v
                    Temporal Feature Alignment
                               |
                               v
                    BASE MODEL POOL / MODEL GROUPS
           +-------------------+--------------------+
           |                   |                    |
       Stock Models        Market Models        News Models
           |                   |                    |
           +-------------------+--------------------+
                               |
                               v
                     OOF / Prediction Collector
                               |
                               v
                       FEATURE FUSION
                               |
                               v
                         META-MODEL
                               |
                               v
                 Calibration + Threshold Policy
                               |
                               v
                       DECISION ENGINE
                               |
                 +-------------+-------------+
                 |                           |
                 v                           v
           API / Dashboard              Prediction History
                 |
                 v
            MCP Tools (AI clients; not in core inference path)
```

Market Data và News Intelligence là hai nhánh độc lập. Nếu nhánh tin tức
lỗi, hệ thống có thể chạy stock/market-only nếu policy cho phép và phải
thể hiện rõ nguồn bị thiếu. Nếu giá stale hoặc không đạt quality gate,
không được dùng giá cũ để giả lập dữ liệu realtime.

------------------------------------------------------------------------

# 4. Model Architecture --- Multi-Model Ensemble

## 4.1. Base Models

  -----------------------------------------------------------------------
  Model                   Vai trò                 Trạng thái phạm vi
  ----------------------- ----------------------- -----------------------
  Logistic Regression     Baseline, quan hệ tuyến Bắt buộc ASM
                          tính                    

  K-Nearest Neighbors     So sánh các phiên có    Bắt buộc ASM
                          đặc trưng tương đồng    

  Decision Tree           Học quy tắc phân nhánh  Bắt buộc ASM

  Random Forest           Tổng hợp nhiều cây      Bắt buộc ASM

  HistGradientBoosting    Học quan hệ phi tuyến   Mở rộng

  Ridge Regression        Dự đoán return, tín     Mở rộng
                          hiệu phụ                
  -----------------------------------------------------------------------

Có thể chia các model thành nhóm sau khi nền tảng ổn định:

-   **Stock Models:** OHLCV và chỉ báo kỹ thuật.
-   **Market Models:** sáu chỉ số, market breadth và trạng thái thị
    trường.
-   **News Models:** sentiment, topic, entity, event và impact.
-   **Regime Models:** nhận diện trạng thái thị trường.
-   **Meta-model:** kết hợp các tín hiệu từ nhóm model.

## 4.2. Hợp đồng đầu ra thống nhất

Mỗi base model phải trả kết quả có schema thống nhất, ví dụ:

``` json
{
  "model_id": "random_forest_v1",
  "ticker": "VCB",
  "horizon": "1d",
  "prediction": 1,
  "probability_up": 0.68,
  "model_version": "1.0.0",
  "feature_version": "ohlcv_v2",
  "run_id": "run_example",
  "status": "success"
}
```

Các trường nên có thêm trong triển khai: - `as_of` - `trained_until` -
`data_quality` - `input_snapshot_id` - `error_code` / `error_message`
khi thất bại - `prediction_timestamp`

Model lỗi hoặc thiếu dữ liệu không được đổi thành xác suất 0.5 rồi coi
như dự đoán hợp lệ. Phải trả trạng thái lỗi/không khả dụng và để policy
quyết định có tiếp tục hay không.

## 4.3. Meta-model

Ứng viên ban đầu: Logistic Regression làm Meta-model.

Đầu vào ví dụ:

\[ X\_{meta} = \[P\_{LR}, P\_{KNN}, P\_{DT}, P\_{RF}, P\_{HGB},
R\_{Ridge}\] \]

\[ P\_{final} = MetaModel(X\_{meta}) \]

Meta-model không lấy trung bình tùy tiện. Nó học cách kết hợp dự đoán từ
dữ liệu OOF.

**Bắt buộc:** - Chỉ huấn luyện Meta-model trên OOF predictions. - Không
dùng in-sample predictions của base models làm dữ liệu huấn luyện
Meta-model. - Tất cả preprocessing, feature selection, calibration và
threshold selection phải tuân thủ thứ tự thời gian. - Không dùng Test để
chọn model, tuning hoặc threshold. - Mỗi fold phải đảm bảo dữ liệu tương
lai không lọt vào quá trình fit. - Kiểm thử riêng trường hợp base model
thiếu/lỗi hoặc không tương thích version.

## 4.4. Decision Engine

Sau Meta-model, kết quả đi qua: 1. Probability calibration. 2. Threshold
policy. 3. Model consensus / disagreement analysis. 4. Data quality
gate. 5. Risk/no-trade policy.

Đầu ra gồm: - Direction: UP / DOWN / FLAT hoặc nhãn theo target. -
Probability up/down. - Decision status: predicted / no-trade /
insufficient-data / degraded. - Model consensus. - Data quality. - Model
version, feature version, run ID. - Explanation metadata.

Không gọi xác suất mô hình là xác suất chắc chắn hoặc cam kết lợi nhuận.

------------------------------------------------------------------------

# 5. Real-time Market Data --- Intraday

## 5.1. Mục tiêu

-   Tự động thu thập dữ liệu giá trong phiên.
-   Chu kỳ polling mục tiêu: 1--5 phút.
-   Khung nến mục tiêu: 1 phút hoặc 5 phút, tùy provider xác minh được.
-   Bao phủ 10 mã cổ phiếu và sáu chỉ số thị trường theo cấu hình.
-   Chuẩn hóa timestamp theo `Asia/Ho_Chi_Minh`.
-   Lưu raw data và normalized data riêng.
-   Có kiểm tra freshness, duplicate, missing, OHLC consistency và
    volume.
-   Tạo market snapshot cho inference.

## 5.2. Luồng xử lý

1.  **Trading Calendar / Scheduler:** kiểm tra lịch giao dịch, ngày nghỉ
    và khung giờ phiên.
2.  **Market Collector:** gọi provider để lấy dữ liệu mới.
3.  **Raw Store:** lưu payload gốc cùng source, retrieved time và
    checksum.
4.  **Validator:** kiểm tra schema, timestamp, duplicate, missing,
    outlier và logic OHLC.
5.  **Normalizer:** chuẩn hóa mã, đơn vị, timezone và kiểu dữ liệu.
6.  **Feature Engine:** tính đặc trưng intraday.
7.  **Snapshot Manager:** tạo snapshot nhất quán theo ticker và thời
    điểm.
8.  **Inference Trigger:** kích hoạt dự báo khi snapshot đạt quality
    gate.

## 5.3. Feature intraday đề xuất

  Feature               Ý nghĩa
  --------------------- -----------------------------------------
  `return_1m`           Biến động trong 1 phút
  `return_5m`           Biến động trong 5 phút
  `volume_ratio`        Khối lượng so với trung bình tham chiếu
  `volatility_5m`       Biến động ngắn hạn
  `vwap_distance`       Khoảng cách với VWAP
  `rsi_intraday`        RSI intraday
  `market_return`       Biến động chỉ số thị trường
  `relative_strength`   Sức mạnh tương đối so với thị trường
  `high_low_range`      Biên độ giá trong cửa sổ
  `session_progress`    Vị trí thời gian trong phiên

Feature phải có quy tắc rõ ràng về nến đang hình thành và nến đã đóng.
Không dùng close cuối cùng của nến chưa hoàn tất như thể đó là giá đóng
cửa chính thức.

## 5.4. Freshness và lỗi dữ liệu

Mỗi snapshot cần có: - `event_time` - `retrieved_at` - `available_at` -
`provider` - `source_status` - `freshness_seconds` - `quality_status` -
`missing_fields`

Nếu quá ngưỡng freshness cấu hình, đánh dấu stale. Không tự động dùng
snapshot cũ để hiển thị trạng thái realtime. Có thể trả kết quả
degraded/no-trade theo policy.

## 5.5. Module mục tiêu

``` text
crawler/market/
    vietcap_client.py
    tcbs_client.py
    market_collector.py
    intraday_collector.py
    market_scheduler.py
    market_validator.py

forecasting/realtime/
    realtime_pipeline.py
    snapshot_manager.py
    temporal_alignment.py
    feature_engine.py
    inference_scheduler.py
```

Tên file là cấu trúc mục tiêu; phải audit source trước khi tạo để tránh
trùng chức năng.

------------------------------------------------------------------------

# 6. News Intelligence

## 6.1. Mục tiêu

Thu thập và phân tích tin tức liên quan đến doanh nghiệp, ngành và thị
trường Việt Nam; chuyển bài báo thành các đặc trưng có thể ghép với dữ
liệu giá tại đúng thời điểm dự báo.

Nguồn ưu tiên: - RSS chính thức. - API chính thức hoặc được cấp phép. -
Trang tin công khai cho phép truy cập. - Nguồn SSI, ACBS hoặc các nguồn
hiện có chỉ được tiếp tục sử dụng sau khi kiểm tra freshness,
provenance, quyền truy cập và chất lượng.

## 6.2. Pipeline

``` text
RSS / API / Public HTML
          |
          v
     News Collector
          |
          v
       Raw Store
          |
          v
 Deduplication + Revision
          |
          v
 Timestamp / Provenance Validation
          |
          v
      NLP Processing
          |
          +----------------------+
          |          |           |
          v          v           v
      Sentiment    Topic      Entity/Ticker
          |          |           |
          +----------+-----------+
                     |
                     v
              Event Detection
                     |
                     v
              Impact Assessment
                     |
                     v
              News Feature Store
                     |
                     v
                Meta-model
```

## 6.3. Các model/module chuyên trách

  -----------------------------------------------------------------------
  Module                  Nhiệm vụ                Ghi chú
  ----------------------- ----------------------- -----------------------
  News Collector          Thu thập bài mới        RSS/API/public HTML

  Deduplicator            Loại bài trùng          URL canonical,
                                                  title/content
                                                  fingerprint

  Revision Handler        Theo dõi bài được cập   Không coi bản sửa là
                          nhật                    bài hoàn toàn mới nếu
                                                  không cần

  Sentiment Analysis      Positive / Negative /   Có thể bắt đầu bằng
                          Neutral                 baseline từ
                                                  vựng/TF-IDF; đánh giá
                                                  trên dữ liệu gán nhãn

  Topic Classification    Phân loại chủ đề        Banking, Real Estate,
                                                  Macro, Policy,
                                                  Commodities...

  Entity & Ticker         Nhận diện doanh         Từ điển ticker + NLP
  Recognition             nghiệp/mã               

  Event Detection         Phát hiện sự kiện       Tin bất thường, sự kiện
                                                  doanh nghiệp/vĩ mô

  Impact Assessment       Ước lượng               Cần dữ liệu kết quả thị
                          relevance/impact        trường để kiểm chứng
  -----------------------------------------------------------------------

Không mặc định tất cả module phải là mô hình ML phức tạp. Có thể bắt đầu
bằng rule/dictionary và baseline TF-IDF, sau đó thay bằng model tốt hơn
khi có dữ liệu gán nhãn.

## 6.4. News schema

Mỗi bài viết nên lưu: - `news_id` - `source_id` - `source_name` -
`canonical_url` - `title` - `content` hoặc `content_hash` -
`published_at` - `first_seen_at` - `retrieved_at` - `available_at` -
`revision_id` - `related_tickers` - `topic` - `sentiment` -
`sentiment_score` - `relevance_score` - `novelty_score` -
`impact_score` - `impact_scope` - `source_reliability` -
`processing_status`

Không tự tạo giờ đăng nếu nguồn chỉ cung cấp ngày. Không suy diễn
`published_at` từ `retrieved_at`.

## 6.5. News features

Ví dụ feature tổng hợp theo ticker và cửa sổ: - `news_count_30m`,
`news_count_1h`, `news_count_1d` - `sentiment_mean` -
`sentiment_weighted` - `negative_news_ratio` - `news_relevance_max` -
`news_novelty_max` - `news_impact_weighted` - `sector_news_count` -
`market_event_flag`

Các điểm số minh họa phải được học/hiệu chỉnh và đánh giá; không coi
điểm relevance hoặc impact là xác suất giá sẽ tăng/giảm.

------------------------------------------------------------------------

# 7. Temporal Alignment --- Đồng bộ giá và tin tức

Đây là yêu cầu kỹ thuật trọng yếu của hệ thống intraday + news.

Ví dụ: - 10:05: market snapshot được cập nhật. - 10:06: hệ thống lần đầu
phát hiện một bài báo. - 10:07: News Intelligence hoàn thành xử lý. -
10:08: inference snapshot mới được tạo.

Tại thời điểm dự báo 10:08, bài báo chỉ được dùng nếu đã thực sự khả
dụng theo quy tắc hệ thống. Không được dùng thông tin mà hệ thống chỉ
phát hiện/xử lý sau thời điểm dự báo.

## 7.1. Timestamp bắt buộc

  -----------------------------------------------------------------------
  Timestamp                           Ý nghĩa
  ----------------------------------- -----------------------------------
  `published_at`                      Thời điểm nguồn công bố, nếu nguồn
                                      cung cấp đáng tin

  `first_seen_at`                     Lần đầu hệ thống phát hiện bài

  `retrieved_at`                      Lần tải payload

  `available_at`                      Thời điểm dữ liệu đủ điều kiện sử
                                      dụng cho inference

  `prediction_as_of`                  Thời điểm chốt snapshot dự báo

  `event_time`                        Thời điểm dữ liệu thị trường đại
                                      diện
  -----------------------------------------------------------------------

Quy tắc: - Chỉ dùng tin `available_at <= prediction_as_of`. - Không dùng
ngày đăng đơn thuần để giả định giờ xuất hiện. - Không dùng giá tương
lai hoặc nến chưa hoàn tất sai quy tắc. - Giữ timezone nhất quán. - Lưu
lineage của từng feature. - Backtest phải mô phỏng đúng độ trễ thu thập
và xử lý tin.

## 7.2. Feature fusion

Khóa logic: `StockCode + horizon + prediction_as_of + feature_version`

Ví dụ snapshot minh họa:

  Feature                 Giá trị giả lập
  --------------------- -----------------
  `VIC_return_5m`                    1.2%
  `VIC_volume_ratio`                  1.8
  `VNINDEX_return_5m`                0.4%
  `news_sentiment`                   -0.6
  `news_relevance`                   0.92
  `news_novelty`                     0.87
  `news_impact`                      0.75
  `news_count_30m`                      5

Đây chỉ là ví dụ schema, không phải dữ liệu thị trường thực.

Nếu không có tin: - phân biệt `no_news_found` với
`news_source_unavailable`; - không tự điền sentiment = 0 trong mọi
trường hợp mà không có missingness indicator; - dùng `news_data_status`
hoặc feature mask để Meta-model biết nguồn tin có sẵn hay không.

------------------------------------------------------------------------

# 8. Training, OOF, Evaluation và Model Governance

## 8.1. Quy trình training

1.  Data acquisition.
2.  Data validation và provenance.
3.  Feature engineering.
4.  Time-based split / walk-forward.
5.  Train base models theo từng fold.
6.  Tạo OOF predictions.
7.  Train Meta-model trên OOF.
8.  Calibration và threshold policy trên development đúng thứ tự thời
    gian.
9.  Evaluation độc lập.
10. Model acceptance gate.
11. Registry model đã được duyệt.
12. Production inference chỉ tải model đã đăng ký.

## 8.2. Đánh giá

Phạm vi ASM: - Accuracy. - Confusion Matrix. - Precision / Recall /
F1. - ROC-AUC. - Kiểm thử 20 phiên mới theo yêu cầu README.

Mở rộng: - Balanced Accuracy. - PR-AUC khi phù hợp. - Brier Score /
calibration curve. - Walk-forward metrics. - Backtesting có tính phí/ma
sát nếu làm mô phỏng giao dịch. - Confidence intervals. - Performance
theo ticker, horizon, regime. - Stock-only so với stock + market. -
Stock + market so với stock + market + news (ablation).

Không lựa chọn model chỉ dựa trên một metric. Cần kiểm tra tính ổn định
theo thời gian và từng ticker.

## 8.3. Model registry

Mỗi model/artifact cần: - model ID và semantic version. - model type. -
feature schema/version. - training data manifest/hash. - code
commit/hash. - training config. - trained-through timestamp. - metrics
và validation report. - calibration artifact. - threshold policy. -
acceptance status. - dependency versions.

Production inference chỉ sử dụng model được registry đánh dấu approved.
Training không tự động ghi đè model production.

------------------------------------------------------------------------

# 9. API Contract

Frontend không gọi từng base model. Frontend gọi một Prediction Service
trung tâm.

## 9.1. Endpoint chính

`POST /api/v1/predictions`

Request daily:

``` json
{
  "ticker": "VCB",
  "horizon": "1d"
}
```

Request intraday (ví dụ hợp đồng mục tiêu, horizon cần chốt trong
config):

``` json
{
  "ticker": "VCB",
  "horizon": "15m",
  "mode": "intraday"
}
```

Response đề xuất:

``` json
{
  "prediction_id": "pred_001",
  "ticker": "VCB",
  "horizon": "1d",
  "as_of": "2026-12-01T15:00:00+07:00",
  "result": {
    "direction": "UP",
    "probability_up": 0.71,
    "probability_down": 0.29,
    "decision": "PREDICTED_UP"
  },
  "ensemble": {
    "model_id": "stacking_lr_v1",
    "models_expected": 5,
    "models_successful": 5
  },
  "data_quality": {
    "status": "PASS",
    "missing_features": []
  },
  "sources": {
    "market_status": "FRESH",
    "news_status": "AVAILABLE"
  },
  "metadata": {
    "run_id": "run_001",
    "model_version": "1.0.0",
    "feature_version": "ohlcv_v2"
  }
}
```

Các endpoint bổ sung: - `GET /api/v1/stocks` -
`GET /api/v1/stocks/{ticker}` - `GET /api/v1/predictions/{id}` -
`GET /api/v1/predictions/history` - `GET /api/v1/models` -
`GET /api/v1/models/{id}` - `GET /api/v1/metrics` -
`GET /api/v1/health` - `GET /api/v1/market/latest` -
`GET /api/v1/news` - `GET /api/v1/news/{news_id}`

Schema là mục tiêu thiết kế; phải xác định rõ timezone, freshness và
trạng thái từng model khi triển khai.

------------------------------------------------------------------------

# 10. Dashboard

Dashboard đề xuất có các khu vực:

1.  **Market Overview**
    -   VNINDEX và các chỉ số cấu hình.
    -   Watchlist 10 mã.
    -   Giá, thay đổi, volume và chart daily/intraday.
    -   Freshness và trạng thái nguồn dữ liệu.
2.  **Stock Forecast**
    -   Chọn mã và horizon.
    -   UP/DOWN/FLAT, xác suất, decision status.
    -   Thời điểm dự báo và model version.
    -   Lịch sử dự báo.
3.  **Multi-Model Analysis**
    -   Kết quả từng base model.
    -   Meta-model output.
    -   Model consensus/disagreement.
    -   Metrics và trạng thái acceptance.
4.  **News Intelligence**
    -   Tin mới và nguồn.
    -   Ticker liên quan.
    -   Topic, sentiment, relevance, novelty, impact.
    -   Thời gian published/first-seen/available.
    -   Bộ lọc theo ticker, ngành, thời gian.
5.  **System Monitoring & Risk**
    -   Collector health.
    -   Data freshness.
    -   Missing/stale data.
    -   Model status/version.
    -   Pipeline errors.
    -   Cảnh báo biến động và bất đồng model.

Không hiển thị trạng thái "Realtime" nếu nguồn chỉ cập nhật daily hoặc
dữ liệu đang stale.

------------------------------------------------------------------------

# 11. MCP Architecture

MCP (Model Context Protocol) cho phép AI Client/Agent sử dụng các công
cụ nội bộ. MCP không phải model dự báo và không nằm giữa base models và
Meta-model trong đường suy luận chính.

## 11.1. Kiến trúc

``` text
AI Client / Agent
       |
MCP Gateway / Authorization
       |
       +-- Data MCP
       +-- Research MCP
       +-- Prediction MCP
       +-- Registry MCP
       +-- Reporting MCP
       |
Project Services
```

## 11.2. Server và tools

  -------------------------------------------------------------------------------
  MCP Server              Tools đề xuất                   Quyền mặc định
  ----------------------- ------------------------------- -----------------------
  Data                    `list_tickers`,                 Read
                          `get_data_summary`,             
                          `get_data_provenance`,          
                          `check_data_quality`            

  Research                `list_experiments`,             Read
                          `compare_models`,               
                          `get_metrics`, `get_run_report` 

  Prediction              `predict_stock`,                Predict
                          `predict_batch`,                
                          `get_prediction_history`        

  Registry                `list_models`,                  Read
                          `get_model_details`,            
                          `get_model_status`,             
                          `get_model_lineage`             

  Reporting               `generate_prediction_report`,   Report
                          `get_performance_summary`       
  -------------------------------------------------------------------------------

Giai đoạn đầu ưu tiên Data, Registry và Prediction. Có thể triển khai
một MCP server process với module tách biệt, chưa cần năm deployment
riêng.

## 11.3. Quy tắc an toàn MCP

-   MCP không sửa dữ liệu gốc.
-   MCP không tự huấn luyện hoặc thay model production.
-   Không cung cấp tool truy cập Test Firewall.
-   Không nạp model từ đường dẫn do người dùng truyền vào.
-   Không cho phép shell tùy ý.
-   Không đưa API key, JWT hoặc secret vào prompt/log.
-   Tách quyền read, predict, research, admin.
-   Mọi thao tác thay đổi dữ liệu, training hoặc release phải có
    approval workflow.
-   Mỗi tool có input/output schema, permission, validation, error
    handling, timeout và audit logging.

------------------------------------------------------------------------

# 12. Cấu trúc thư mục mục tiêu

Đây là **target architecture**, không phải danh sách file hiện đang tồn
tại. Phải audit source trước khi tạo, đổi tên hoặc di chuyển.

``` text
ASM_MachineLearning/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── setup_env.ps1
│
├── configs/
│   ├── project.yaml
│   ├── data.yaml
│   ├── features.yaml
│   ├── models.yaml
│   ├── ensemble.yaml
│   ├── news_sources.yaml
│   ├── horizons.yaml
│   └── logging.yaml
│
├── data/
│   ├── raw/
│   ├── forecast/
│   ├── news/
│   │   ├── raw/
│   │   │   ├── archive_cache/
│   │   │   ├── sources/
│   │   │   └── poll_cache/
│   │   ├── archive_manifest.json
│   │   └── collection_manifest.json
│   ├── reference/
│   ├── staging/
│   ├── realtime/
│   └── processed/                 # TEST FIREWALL — không truy cập
│
├── crawler/
│   ├── market/
│   │   ├── vietcap_client.py
│   │   ├── tcbs_client.py
│   │   ├── market_collector.py
│   │   ├── intraday_collector.py
│   │   ├── market_scheduler.py
│   │   └── market_validator.py
│   ├── news/
│   │   ├── rss_collector.py
│   │   ├── html_collector.py
│   │   ├── source_validator.py
│   │   └── news_collector.py
│   ├── common/
│   │   ├── http_client.py
│   │   ├── rate_limiter.py
│   │   ├── retry_policy.py
│   │   └── provenance.py
│   └── snapshot.py
│
├── ingestion/
│   ├── market_ingestion.py
│   ├── news_ingestion.py
│   ├── validation.py
│   ├── deduplication.py
│   └── manifests.py
│
├── features/
│   ├── market_features.py
│   ├── technical_features.py
│   ├── news_features.py
│   ├── regime_features.py
│   ├── feature_builder.py
│   └── feature_schema.py
│
├── models/
│   ├── base/
│   │   ├── model_interface.py
│   │   ├── model_result.py
│   │   └── model_factory.py
│   ├── classification/
│   │   ├── logistic_regression.py
│   │   ├── knn.py
│   │   ├── decision_tree.py
│   │   ├── random_forest.py
│   │   └── hist_gradient_boosting.py
│   ├── regression/
│   │   └── ridge.py
│   ├── news/
│   │   ├── sentiment_model.py
│   │   ├── topic_model.py
│   │   ├── entity_recognition.py
│   │   ├── impact_assessment.py
│   │   └── event_detector.py
│   └── registry/
│       ├── model_registry.py
│       ├── model_loader.py
│       └── version_manager.py
│
├── ensemble/
│   ├── prediction_collector.py
│   ├── prediction_validator.py
│   ├── oof_generator.py
│   ├── feature_fusion.py
│   ├── meta_model.py
│   ├── calibration.py
│   ├── threshold_policy.py
│   ├── decision_engine.py
│   └── ensemble_service.py
│
├── forecasting/
│   ├── labels.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── validation.py
│   ├── walk_forward.py
│   ├── safety.py
│   ├── tracking.py
│   ├── daily.py
│   └── realtime/
│       ├── realtime_pipeline.py
│       ├── snapshot_manager.py
│       ├── temporal_alignment.py
│       ├── feature_engine.py
│       └── inference_scheduler.py
│
├── evaluation/
│   ├── classification_metrics.py
│   ├── regression_metrics.py
│   ├── model_comparison.py
│   ├── backtesting.py
│   ├── confidence_intervals.py
│   └── reports.py
│
├── api/
│   ├── main.py
│   ├── dependencies.py
│   ├── schemas/
│   ├── routes/
│   │   ├── prediction.py
│   │   ├── stocks.py
│   │   ├── models.py
│   │   ├── news.py
│   │   └── health.py
│   └── services/
│       ├── prediction_service.py
│       └── history_service.py
│
├── app/
│   ├── dashboard.py
│   ├── forecast_dashboard.py
│   ├── realtime_dashboard.py
│   ├── news_dashboard.py
│   ├── inference.py
│   └── components/
│
├── mcp_servers/
│   ├── common/
│   │   ├── auth.py
│   │   ├── permissions.py
│   │   ├── audit.py
│   │   └── schemas.py
│   ├── data_server/
│   ├── research_server/
│   ├── prediction_server/
│   ├── registry_server/
│   └── reporting_server/
│
├── scripts/
│   ├── collect_market.py
│   ├── collect_news.py
│   ├── build_features.py
│   ├── train_base_models.py
│   ├── train_meta_model.py
│   ├── evaluate_models.py
│   ├── run_pipeline.py
│   └── verify_data.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contracts/
│   ├── synthetic/
│   └── security/
│
├── docs/
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── model_specification.md
│   ├── ensemble_specification.md
│   ├── mcp_specification.md
│   ├── api_specification.md
│   ├── test_strategy.md
│   └── roadmap.md
│
├── artifacts/
│   ├── base_models/
│   ├── meta_models/
│   ├── preprocessors/
│   ├── calibrators/
│   └── manifests/
│
├── results/
│   ├── model_registry.json
│   ├── stacking/
│   ├── evaluation/
│   ├── forecast/
│   ├── realtime/
│   ├── news/
│   ├── pipeline/
│   └── reports/
│
└── logs/
    ├── application/
    ├── crawler/
    ├── training/
    └── mcp/
```

Không di chuyển dữ liệu đang được bảo toàn chỉ để làm cây thư mục đẹp
hơn. `data/processed/` là vùng Test Firewall và không được truy cập theo
ràng buộc dự án.

------------------------------------------------------------------------

# 13. Công nghệ đề xuất

  ---------------------------------------------------------------------------
  Thành phần              Công nghệ               Vai trò
  ----------------------- ----------------------- ---------------------------
  Ngôn ngữ                Python 3.12             Nền tảng ML

  Data processing         Pandas, NumPy           Xử lý dữ liệu

  ML                      Scikit-learn            Base models và Meta-model

  HTTP                    HTTPX                   Thu thập dữ liệu

  RSS                     Feedparser              Đọc RSS

  HTML parsing            BeautifulSoup           Trích xuất nội dung công
                                                  khai được phép

  API                     FastAPI                 Prediction Service

  Dashboard               Streamlit               Giao diện

  Charts                  Plotly                  Biểu đồ tương tác

  MCP                     Python MCP SDK          Kết nối AI Client

  Storage ban đầu         CSV, JSON, Parquet      Dữ liệu và kết quả

  Model storage           Joblib + JSON manifest  Artifact và metadata

  Testing                 Pytest                  Unit/integration/contract
                                                  tests

  Version control         Git + GitHub            Source control
  ---------------------------------------------------------------------------

**Chưa cần mặc định triển khai PostgreSQL, Redis, Kafka, Docker,
Kubernetes hoặc microservices.** Có thể dùng CSV/Parquet/JSON và storage
hiện tại ở giai đoạn đầu. Khi có nhu cầu concurrency, truy vấn lịch sử,
realtime event streaming hoặc scale nhiều tiến trình, mới quyết định bổ
sung PostgreSQL/Redis/queue. Nếu polling intraday chạy ổn với scheduler
đơn giản thì không cần message broker ngay.

------------------------------------------------------------------------

# 14. Data Governance, Test Firewall và an toàn

## 14.1. Bảo toàn dữ liệu

-   Giữ nguyên dữ liệu đã được bảo toàn sau Phase 3.
-   Tài liệu nguồn nêu 574 tệp đã được kiểm kê; cần xác minh inventory
    hiện tại.
-   Không ghi đè run cũ.
-   Mỗi run mới có data hash, code hash/commit, model version, feature
    version và metadata.
-   Raw data bất biến; dữ liệu sửa/chuẩn hóa được lưu thành output mới.
-   Mọi dữ liệu có source provenance.

## 14.2. Test Firewall

Theo ràng buộc trong tài liệu nguồn:

-   Không truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép, chỉnh sửa
    hoặc xóa `data/processed/`.
-   Không sử dụng dữ liệu đã nhiễm làm Test độc lập mới.
-   Không chạy training, inference trên Test, pipeline hoặc crawler
    trong Phase 0.
-   Không dùng Test để chọn model, tuning, calibration hoặc threshold.
-   Chỉ sử dụng test set theo quy trình được phê duyệt ở phase
    evaluation tương ứng.

## 14.3. Bảo mật và vận hành

-   Secrets nằm trong environment/config an toàn, không commit.
-   Không log API key/JWT.
-   Rate limit, timeout, retry có backoff.
-   Audit log cho thao tác nhạy cảm.
-   Validate input API/MCP.
-   Không tải model tùy ý từ đường dẫn do người dùng truyền vào.
-   Không thực thi shell từ MCP.
-   Có trạng thái degraded/no-trade khi data hoặc model không đạt điều
    kiện.

------------------------------------------------------------------------

# 15. Roadmap triển khai

Roadmap được chia thành các phase có điều kiện nghiệm thu. Không triển
khai tất cả cùng lúc.

## Phase 0 --- Project Foundation & Read-only Audit

**Mục tiêu:** hiểu đúng source hiện tại trước khi thay đổi.

Công việc: 1. Kiểm kê cấu trúc thư mục ngoài Test Firewall. 2. Đọc
README và source hiện có. 3. Xác định module tồn tại, trùng chức năng,
thiếu chức năng. 4. Kiểm tra dependencies và entry points. 5. Đối chiếu
source với target architecture. 6. Lập mapping file cũ → module mục
tiêu. 7. Xác định rủi ro migration. 8. Chốt data contracts, config và
coding convention. 9. Viết architecture/roadmap docs sau khi được phép.

**Giới hạn Phase 0:** chỉ đọc/kiểm kê. Không tạo hoặc sửa file; không
cài dependencies; không training; không crawling; không chạy pipeline;
không truy cập Test Firewall. Kết thúc bằng báo cáo và chờ Project Owner
duyệt.

## Phase 1 --- Data Engineering & Daily ASM Baseline

-   Kiểm kê dữ liệu giá, chỉ số và provenance.
-   Áp dụng policy nguồn provider-neutral hiện hành; xác minh provider,
    quyền, coverage và provenance trước khi nghiệm thu dữ liệu.
-   Xây ingestion/validation cho dữ liệu được phép.
-   Chuẩn hóa daily dataset.
-   EDA, preprocessing, label definition.
-   Hoàn thành baseline Logistic Regression.
-   Kiểm tra data split theo thời gian.

**Acceptance:** dữ liệu đúng schema, provenance rõ, không leakage; có
EDA và báo cáo baseline.

## Phase 2 --- Independent Base Models

-   Logistic Regression.
-   KNN.
-   Decision Tree.
-   Random Forest.
-   HistGradientBoosting/Ridge là phần mở rộng.
-   Chuẩn hóa Model Interface và ModelResult.
-   Contract tests cho tất cả model.

**Acceptance:** model chạy độc lập, output schema thống nhất, metrics có
thể tái lập.

## Phase 3 --- Ensemble Intelligence

-   OOF generator.
-   Prediction collector/validator.
-   Feature fusion.
-   Meta-model ban đầu Logistic Regression.
-   Calibration.
-   Threshold/no-trade policy.
-   Model acceptance gate.

**Acceptance:** không leakage, Meta-model chỉ train trên OOF, có
walk-forward report.

## Phase 4 --- News Intelligence

-   Xác minh và cập nhật nguồn tin.
-   RSS/API/public HTML theo quyền truy cập.
-   Dedup/revision/provenance.
-   Timestamp và `available_at`.
-   Sentiment, Topic, Entity/Ticker.
-   TF-IDF/K-Means baseline khi phù hợp.
-   Event detection/impact assessment theo khả năng dữ liệu.
-   Ablation stock-only vs stock+news.

**Acceptance:** có dữ liệu tin đáng tin cậy, temporal alignment và bằng
chứng news features cải thiện hoặc không cải thiện dự báo.

## Phase 5 --- Intraday Market Data

-   Xác minh provider và quyền sử dụng.
-   Xác minh nến 1m/5m, latency, rate limit.
-   Intraday collector và scheduler.
-   Raw/normalized storage.
-   QC, freshness, session calendar.
-   Intraday feature engineering.
-   Intraday label/horizon.
-   Huấn luyện và đánh giá model intraday riêng.

**Acceptance:** collector có thể lấy dữ liệu intraday hợp lệ trong
phiên; không giả định endpoint daily hỗ trợ intraday; có backtest theo
thời gian và freshness monitoring.

## Phase 6 --- Unified Inference, Registry & Monitoring

-   Model registry/versioning.
-   Unified prediction service.
-   Daily/intraday horizon routing.
-   Snapshot manager và temporal alignment.
-   Reproducibility.
-   Monitoring data/model drift.
-   Prospective evaluation.

**Acceptance:** chỉ model approved được dùng production; mỗi prediction
truy vết được input snapshot và versions.

## Phase 7 --- API, MCP & Dashboard

-   FastAPI.
-   Dashboard Streamlit.
-   Market Overview.
-   Stock Forecast.
-   Multi-Model Analysis.
-   News Intelligence.
-   System Monitoring.
-   MCP tools theo permission.

**Acceptance:** API contract, dashboard và MCP hoạt động theo role,
audit và quality status.

## Phase 8 --- Evaluation & Release

-   Walk-forward evaluation.
-   Kiểm thử 20 phiên mới theo yêu cầu ASM.
-   Test Firewall compliance.
-   Prospective evaluation.
-   Báo cáo và demo.
-   Release manifest và deployment guide.

**Acceptance:** đủ evidence, tests, model lineage, report và approval.

------------------------------------------------------------------------

# 16. Bảng ưu tiên

  -----------------------------------------------------------------------
  Hạng mục                Mức ưu tiên             Ghi chú
  ----------------------- ----------------------- -----------------------
  Logistic Regression,    Bắt buộc ASM            Không thay bằng mô hình
  KNN, Decision Tree,                             khác
  Random Forest                                   

  EDA, preprocessing,     Bắt buộc ASM            Theo README
  data split                                      

  Accuracy, Confusion     Bắt buộc ASM            Báo cáo từng model
  Matrix, F1, ROC-AUC                             

  Kiểm thử 20 phiên mới   Bắt buộc ASM            Theo README

  Multi-Model Stacking    Mở rộng trọng yếu       OOF-only

  Intraday Market Data    Đã chọn mở rộng         Provider phải xác minh

  News Intelligence       Mở rộng trọng yếu       Temporal alignment bắt
                                                  buộc

  Market Regime           Mở rộng                 Sau khi có dữ liệu

  API / Dashboard         Mở rộng sản phẩm        Sau khi ổn định
                                                  inference

  MCP                     Mở rộng                 Không thay API

  RAG                     Tùy chọn                Không nằm trong core
                                                  prediction
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 17. Rủi ro và quyết định còn mở

  -----------------------------------------------------------------------
  Vấn đề                  Rủi ro                  Quyết định/việc cần làm
  ----------------------- ----------------------- -----------------------
  Provider intraday       API hiện tại có bằng    Kiểm tra endpoint,
                          chứng daily, chưa xác   quyền, latency và rate
                          nhận 1m/5m              limit

  Provider access /      Thiếu quyền, coverage  Xác minh provider,
  coverage               hoặc provenance          permission, symbols,
                                                adjustment và coverage

  Daily vs intraday       Trộn target/horizon gây Tách pipeline, labels,
                          sai mô hình             models và metrics

  News timestamps         Look-ahead leakage      Bắt buộc `available_at`
                                                  và temporal alignment

  News sentiment          Sentiment không đồng    Đánh giá bằng nhãn/sự
                          nghĩa tác động giá      kiện và ablation

  News data absence       Nhầm không có tin với   Phân biệt no-news và
                          collector lỗi           source-unavailable

  Meta-model leakage      OOF sai hoặc in-sample  Temporal OOF và tests
                          contamination           

  Stale market data       Dự báo trên giá cũ      Freshness gate và
                          nhưng hiển thị realtime degraded/no-trade

  Model failure           Một base model lỗi làm  Model status,
                          sai ensemble            expected/successful
                                                  count, fallback policy

  Scope quá rộng          Tạo nhiều module trước  Phase 0 rồi triển khai
                          khi nền tảng ổn định    tuần tự

  Hạ tầng quá phức tạp    Tăng chi phí vận hành   Chỉ thêm DB/Redis/queue
                                                  khi có bằng chứng nhu
                                                  cầu
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 18. Migration Mapping và nguyên tắc thay đổi source

Bảng mapping chi tiết chỉ được lập sau Phase 0 vì chưa có đủ source code
hiện hành trong tài liệu tổng hợp này.

Nguyên tắc: - Giữ module đang hoạt động và đã có test. - Tách module chỉ
khi có trách nhiệm chồng lấn hoặc cần contract riêng. - Không tạo file
mới nếu module hiện tại đã làm đúng nhiệm vụ. - Không di chuyển dữ liệu
chỉ để phù hợp cây thư mục. - Mọi migration phải có kế hoạch rollback và
kiểm thử. - Không ghi đè local source bằng GitHub source chưa được kiểm
tra.

Trạng thái dùng trong audit: - `EXISTING`: có bằng chứng source. -
`PARTIAL`: mới có một phần. - `PROPOSED`: đề xuất kiến trúc. -
`BLOCKED`: chưa thể thực hiện. - `NOT VERIFIED`: chưa có bằng chứng.

------------------------------------------------------------------------

# 19. Prompt tổng thể cho Codex/Agent

Prompt dưới đây dùng để bắt đầu **Phase 0 --- Read-only Audit**. Không
dùng prompt này để tự động triển khai code.

## MASTER PROJECT ARCHITECTURE --- ASM_MachineLearning

Bạn đóng vai Principal Machine Learning Architect, Senior Python
Engineer và Technical Lead.

### Project vision

Xây dựng hệ thống dự báo xu hướng chứng khoán Việt Nam theo kiến trúc
Multi-Model Ensemble: - Nhiều base models độc lập. - Mỗi model có output
contract thống nhất. - Meta-model tổng hợp OOF predictions. - Decision
Engine xử lý calibration, threshold và no-trade. - Market Data intraday
và News Intelligence là hai nhánh dữ liệu độc lập. - FastAPI là service
trung tâm. - Dashboard phục vụ người dùng. - MCP cung cấp tools cho AI
Client/Agent. - LLM không thay thế Meta-model trong đường dự báo chính.

### Project constraints

-   Python 3.12 trên Windows.
-   Project root: `E:\ASM_MachineLearning`.
-   Local repository là source of truth.
-   Không ghi đè source bằng GitHub version chưa kiểm tra.
-   Giữ nguyên dữ liệu đã được bảo toàn.
-   Không di chuyển, đổi tên hoặc xóa dữ liệu trong giai đoạn thiết kế.
-   Không truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép, chỉnh sửa
    hoặc xóa `data/processed/`.
-   Không chạy training, inference trên Test, pipeline hoặc crawler
    trong Phase 0.
-   Không tự ý cài dependencies.
-   Không tạo file trùng chức năng.
-   Không tuyên bố module hoạt động nếu chưa có bằng chứng kiểm thử.

### Data scope

10 tickers: VIC, VHM, VCB, BID, CTG, TCB, VPB, MBB, HPG, GAS.

Sáu chỉ số thị trường theo project configuration.

Phân biệt daily ASM và intraday extension: - Daily target là phiên kế
tiếp. - Intraday target/horizon phải được định nghĩa riêng. - Không trộn
daily/intraday labels.

Nguồn: - ASM dùng historical securities market data từ provider được
xác minh và cấp quyền, không hard-code Vietstock/exchange. - Không gán dữ
liệu cho sai provider. - Intraday provider phải chứng minh hỗ trợ 1m/5m,
latency, rate limits và quyền truy cập. - News ưu tiên
RSS/API/public HTML được phép. - Không vượt đăng nhập, CAPTCHA, OTP,
paywall hoặc access controls. - News phải quản lý published_at,
first_seen_at, retrieved_at, available_at, revision, dedup và
provenance.

### Model architecture

ASM required: - Logistic Regression - KNN - Decision Tree - Random
Forest

Expansion: - HistGradientBoosting - Ridge Regression - Sentiment / Topic
/ Entity / Event / Impact modules - Market Regime

Meta-model: - Candidate ban đầu Logistic Regression. - Input là OOF
predictions. - Không train trên in-sample predictions. - Không dùng Test
để chọn model. - Calibration và threshold tuân thủ temporal split.

### Intraday and News Intelligence

Market: - Polling target 1--5 phút. - Nến 1m/5m chỉ sau khi provider xác
minh. - Trading calendar, freshness, OHLC validation, snapshot, market
features. - Intraday model/horizon riêng.

News: - Collector, dedup, revision, timestamp validation. - Sentiment,
topic, ticker/entity, event và impact. - News features phải có
availability timestamp. - Chỉ dùng tin
`available_at <= prediction_as_of`. - Phân biệt không có tin và nguồn
tin lỗi.

### MCP

Thiết kế Data, Research, Prediction, Registry và Reporting MCP. MCP
không thay Prediction API và không nằm trong core model inference. Mọi
tool cần schema, permission, validation, timeout, error handling và
audit. Không shell tùy ý, không truy cập Test Firewall.

### Phase 0 --- Read-only audit

Chỉ: 1. Kiểm tra cấu trúc ngoài Test Firewall. 2. Đọc README và source
code. 3. Xác định module tồn tại/trùng/thiếu. 4. Kiểm tra dependencies
và entry points. 5. Đối chiếu source với target architecture. 6. Lập
mapping file cũ → module mục tiêu. 7. Xác định rủi ro migration. 8. Đề
xuất thứ tự triển khai.

Tuyệt đối không sửa hoặc tạo file; không cài dependencies; không
training; không crawling; không chạy pipeline; không đọc Test Firewall.

### Deliverables

Báo cáo: 1. Current Architecture. 2. Target Architecture. 3. Folder
Structure. 4. Module Responsibility. 5. Model Architecture. 6. Intraday
Market Data Design. 7. News Intelligence Design. 8. Temporal Alignment.
9. Ensemble Data Flow. 10. MCP Architecture. 11. API Contract. 12. Data
Governance. 13. Test Firewall. 14. Migration Mapping. 15. Dependencies.
16. Implementation Roadmap. 17. Risks and Open Decisions.

Mỗi nội dung phải gắn nhãn `EXISTING`, `PARTIAL`, `PROPOSED`, `BLOCKED`
hoặc `NOT VERIFIED`.

### Stop condition

Kết thúc Phase 0 bằng báo cáo. Không triển khai code, không cài
dependencies, không training, không crawling, không sửa README, không
xóa/di chuyển/đổi tên dữ liệu. Chờ Project Owner duyệt trước Phase 1.

------------------------------------------------------------------------

# 20. Kết luận và quyết định triển khai

Đích đến của dự án:

**Data Engineering → Daily & Intraday Pipelines → News Intelligence →
Independent Base Models → OOF → Meta-model → Calibration & Decision
Engine → Model Registry → FastAPI → MCP → Dashboard → Monitoring.**

Thứ tự thực tế: 1. Audit source và dữ liệu ở Phase 0. 2. Hoàn thành phạm
vi ASM daily và base models bắt buộc. 3. Hoàn thiện OOF/Stacking. 4. Xây
News Intelligence và kiểm chứng temporal alignment. 5. Xác minh provider
và xây intraday pipeline/model riêng. 6. Hợp nhất inference, registry và
monitoring. 7. Hoàn thiện API, dashboard, MCP và release.

**Quyết định đã chốt:** dữ liệu thị trường mở rộng theo chế độ
intraday.\
**Chưa được xác minh:** provider có khả năng cung cấp nến 1m/5m và điều
kiện sử dụng tương ứng.\
**Nguyên tắc không thay đổi:** bảo toàn dữ liệu, tuân thủ Test Firewall,
tránh leakage, không thay thế yêu cầu ASM bằng phần mở rộng và không
triển khai trước khi audit source hiện tại.

Tài liệu này là bản định hướng tổng hợp để Project Owner duyệt kiến trúc
và dùng làm cơ sở cho Phase 0.


---

# 21. AI Agent Operating Model & Skills

## 21.1. Mục đích

Repository sử dụng `AGENTS.md` làm lớp quy tắc vận hành bắt buộc cho AI coding agents. Các Skills trong `.agents/skills/` cung cấp quy trình chuyên môn theo từng nhóm công việc. Chúng hỗ trợ triển khai kiến trúc đã mô tả trong tài liệu này; không thay đổi kiến trúc, phạm vi ASM hoặc các ràng buộc dữ liệu.

## 21.2. Thứ tự ưu tiên tài liệu

Khi làm việc trong repository, agent phải áp dụng thứ tự sau:

1. Yêu cầu cụ thể và mới nhất của Project Owner, miễn không vi phạm ràng buộc bảo toàn dữ liệu và an toàn đã được xác lập.
2. `AGENTS.md`: quy tắc bắt buộc, phạm vi được phép, quy trình phê duyệt và Test Firewall.
3. `PROJECT_ARCHITECTURE.md`: kiến trúc mục tiêu, module boundaries, data flow, model lifecycle và roadmap.
4. Skill tương ứng trong `.agents/skills/<skill-name>/SKILL.md`: hướng dẫn thực hiện tác vụ chuyên biệt.
5. Source code, config, tests và manifests hiện có: bằng chứng về trạng thái triển khai thực tế.

Nếu có mâu thuẫn, agent phải dừng phần việc bị ảnh hưởng, nêu rõ mâu thuẫn và hỏi Project Owner; không tự chọn cách diễn giải làm nới lỏng Test Firewall.

## 21.3. Danh mục Skills

| Skill | Trách nhiệm |
|---|---|
| `fastapi-backend` | Thiết kế và phát triển backend FastAPI theo modular monolith |
| `api-contract-design` | Thiết kế REST API, Pydantic schemas, versioning và error contract |
| `ml-inference-serving` | Phục vụ inference cho Base Models, Meta-model và Decision Engine |
| `data-validation` | Kiểm định dữ liệu, provenance, freshness và temporal alignment |
| `pytest-engineering` | Unit, integration, contract, synthetic và regression testing |
| `backend-security` | Bảo mật API, secrets, validation, permissions và audit |
| `mcp-server-development` | Thiết kế MCP tools tách biệt với Prediction API và inference core |
| `backend-observability` | Logging, health, metrics, tracing và vận hành |

## 21.4. Quy tắc sử dụng Skills

- Chỉ đọc và áp dụng Skill phù hợp với tác vụ đang thực hiện; có thể kết hợp nhiều Skill khi một tác vụ đi qua nhiều lớp.
- Skill không tự cấp quyền sửa file, truy cập dữ liệu, cài dependency, chạy crawler, training hoặc thay đổi Test Firewall.
- `AGENTS.md` luôn có hiệu lực kể cả khi Skill không được kích hoạt.
- Skills là hướng dẫn quy trình, không phải package/runtime dependency.
- Không tạo backend source code trong giai đoạn thiết lập tài liệu Skills.
- Trước khi triển khai backend, phải hoàn tất Phase 0 audit và được Project Owner duyệt phạm vi tiếp theo.
- Mọi ví dụ trong Skill chỉ là minh họa; phải kiểm tra source, API contract và dependency hiện có trước khi áp dụng.

## 21.5. Ranh giới backend

Backend mục tiêu là modular monolith dựa trên Python 3.12 và FastAPI. Router chỉ tiếp nhận/định tuyến HTTP; service điều phối use case; schema định nghĩa hợp đồng; các adapter kết nối model registry, data providers và storage. Frontend gọi Prediction Service/API trung tâm, không gọi trực tiếp từng Base Model.

MCP là lớp công cụ dành cho AI clients, không thay thế REST API, Base Models, Meta-model hoặc Decision Engine và không nằm trong đường inference cốt lõi.

## 21.6. Điều kiện trước khi triển khai

Trước khi bắt đầu một thay đổi backend, agent phải:

1. Xác định phase hiện tại và phạm vi đã được Project Owner duyệt.
2. Đọc `AGENTS.md` và Skill liên quan.
3. Audit các module, entry points, schemas và tests hiện có ngoài Test Firewall.
4. Kiểm tra dependency đã tồn tại; không tự cài package.
5. Xác định input/output contract và failure modes.
6. Nêu rõ file dự kiến tạo/sửa và cách kiểm thử.
7. Không đụng đến `data/processed/` dưới bất kỳ hình thức nào.

Kết thúc tác vụ phải báo cáo file thay đổi, quyết định kỹ thuật, kiểm thử đã chạy/chưa chạy, kết quả và rủi ro còn lại. Không tuyên bố hoàn thành nếu chưa có bằng chứng.

---

# 22. Owner-approved Phase 1 scope clarification — 01/12/2026

Yêu cầu mới "PHASE 1 — ASM FOUNDATION & DATA CONTRACT" phê duyệt controlled
implementation cho ASM Core. Phase 1 hiện hành hẹp hơn roadmap lịch sử ở
mục 15: chỉ foundation, config, data contracts, provenance, provider
interfaces, pure validation và synthetic unit/contract tests.

Trong phạm vi foundation Phase 1 ban đầu, EDA, feature/label generation,
split trên dữ liệu thật, Logistic Regression và mọi model, crawler,
inference, Test evaluation, Intraday, News NLP, FastAPI, Dashboard, MCP và
Registry chưa được phép triển khai. Mục 15 giữ làm lịch sử định hướng,
không phải quyền thực thi. Phase 2 chỉ bắt đầu sau khi Owner review kết quả
và phê duyệt phạm vi cụ thể; các mở rộng Phase 1.2/1.3 chỉ trong phạm vi
được duyệt riêng.

Quyết định ASM tại thời điểm Phase 1:
- Classification nhị phân: 1 nếu next_close > current_close, 0 nếu giảm/đứng.
- Horizon một phiên giao dịch kế tiếp; phiên cuối thiếu giá kế tiếp không có nhãn.
- Giữ 10 cổ phiếu và sáu chỉ số làm market context; danh mục đa ngành
  pending lecturer confirmation.
- Quyết định Vietstock primary/required và Vietcap supplementary đã được
  Project Owner thay thế ở Phase 1.2 bằng policy provider-neutral; không còn
  ràng buộc provider/exchange đơn nhất cho ASM.
- Giữ nguyên Test Firewall và dữ liệu lịch sử; không cài dependency.

Foundation triển khai trong src/asm_ml với config, core errors và
data/contracts, provenance, providers, validation; cấu hình tại configs,
tests synthetic tại tests/unit và tests/contract. Không di chuyển source
hoặc dữ liệu cũ và không tạo toàn bộ cây mục tiêu ở mục 12.

Runtime foundation dùng stdlib Python 3.12. Cấu hình .yaml dùng JSON-compatible
YAML 1.2, loader chỉ đọc bốn tên file tường minh; không parser YAML tự viết.
Optional dependencies khai báo trong pyproject.toml, không cài trong Phase 1.
Contracts dùng schema_version 1.0.0, availability không biết giữ là None.
Tham khảo README.md, docs/DATA_CONTRACT.md và docs/PHASE_1_REPORT.md cho phạm
vi đã thực hiện và kết quả kiểm thử thực tế.

## 23. Owner-approved Phase 1.3 — DNSE Provider Integration

Phase 1.3 phê duyệt provider-neutral loader/registry migration, versioned
normalized contract migration khi cần, DNSE authentication/client/daily OHLCV
adapter và synthetic unit tests. Đây là integration work riêng, không mở
Phase 2: không EDA, features/labels, training, inference hoặc evaluation.

DNSE chỉ là candidate/integration-in-progress cho đến khi quyền, điều khoản,
symbol support, coverage 2–3 năm, adjustment policy và data quality được
chứng minh. Không tự chọn provider hoặc đánh dấu VERIFIED/permitted từ việc
có code adapter. API smoke test chỉ được chạy trong điều kiện credential,
authentication review và quyền sử dụng đã xác nhận; giới hạn ban đầu là HPG,
resolution 1D và tối đa 10 phiên. Không backfill universe hoặc ghi vào vùng dữ
liệu hiện hữu. `data/processed/` tiếp tục bị khóa tuyệt đối.

DNSE authentication theo tài liệu endpoint hiện hành dùng HMAC-SHA256,
request-specific nonce/date và header date name đúng theo operation; không suy
định nghĩa từ tài liệu chung nếu endpoint yêu cầu header khác. API version,
rate-limit behavior, query/response fields và mapping phải được pin/review.
Index symbols trong ASM universe cần mapping evidence riêng; không đổi tên
hoặc áp currency/units của stock cho index. Bằng chứng smoke và blockers hiện
hành được ghi ở `docs/PHASE_1_COMPLETION_REPORT.md`.

---

# 24. Owner-approved Phase 1 Docker runtime — 02/12/2026

Docker/Compose trong Phase 1 chỉ cung cấp one-shot configuration check bằng
`asm_ml.config.loader.load_config`. Đây không phải service API hoặc inference;
không có database, health endpoint, Node.js, WebSocket hay broker.

Image dùng Python `3.12.10-slim-bookworm`. Runtime chỉ dùng stdlib, vì vậy
không cài thêm package dự án. Compose chạy không network, filesystem read-only,
không mount dữ liệu và không đọc `.env`. `.dockerignore` loại `/data/` cùng
results, logs, artifacts, credentials, tests và môi trường cục bộ khỏi build
context. Không đưa dữ liệu lịch sử hay Test Firewall vào image.

Lệnh kiểm tra được tài liệu hóa trong `README.md`: `docker compose config`,
`docker compose build config-check` và `docker compose run --rm config-check`.
Kết quả build/runtime thực tế cùng kết luận Phase 1 được ghi trong
`docs/PHASE_1_COMPLETION_REPORT.md`; Docker không xác minh provider permission,
data coverage hoặc khả năng inference.

---

# 25. Phase 1 closure evidence — 02/12/2026

Foundation Phase 1 có bằng chứng hoàn tất cho code/config/contracts/provenance,
provider boundary, in-memory validation, DNSE adapter/Fix A+B, 41 synthetic
tests, PowerShell syntax và Docker Compose config/build/runtime. Owner xác nhận
image `asm_machinelearning-config-check` và container
`asm_machinelearning-config-check-1` chạy one-shot; `Status=exited`,
`ExitCode=0`, error rỗng. Không có API server chạy thường trực.

DNSE bounded live smoke trả HTTP 200 và 5 HPG/STOCK/1D records; các validation
trên records nhận được đạt. Đây không phải coverage toàn universe hoặc dữ liệu
được nghiệm thu. Registry vẫn để DNSE unselected/unverified: permission, symbol
support, exchange mapping, lịch sử 2–3 năm, adjustment và coverage chưa được
xác minh. Không thay acceptance gate provider-neutral.

Do data readiness chưa đạt acceptance gate nguồn/dữ liệu hiện hành, overall
`PHASE_1_FINAL_STATUS` tiếp tục là `PHASE_1_PARTIAL`, dù
`PHASE_1_FOUNDATION_STATUS=COMPLETE`. Phase 2 chưa bắt đầu; trước khi thu thập
dataset chính thức cần xác minh quyền, coverage/history và Owner duyệt nguồn
cùng kế hoạch thu thập. Chi tiết trạng thái được duy trì trong
`docs/PHASE_1_COMPLETION_REPORT.md`.

---

# 26. Owner-approved vn-market-data integration and current history target — 02/12/2026

Yêu cầu tích hợp `ternlabs/vn-market-data` v0.4.1 phê duyệt optional pinned
dependency và adapter synthetic-test cho daily OHLCV; không bao gồm live API
request, data collection, model work hoặc chuyển Data Readiness sang READY.
Target lịch sử hiện hành là **5 năm**, thay thế mục tiêu 2–3 năm ghi trong các
quyết định Phase 1 trước đó. Hai trường config `history_min_years` và
`history_max_years` cùng fixed target của registry phải là `5`.

Public entry point là `create_vn_market_data_provider(config)` trong
`asm_ml.data.providers`; factory tạo implementation class private
`_VnMarketDataDailyProvider` sau authorization gate, chọn đúng một source theo
ID `dnse_vn_market_data` hoặc `vietcap_vn_market_data` cho mỗi instance: DNSE
hoặc Vietcap. Adapter gọi `DNSESource.get_ohlcv` hoặc `VietcapSource.get_ohlcv` trực
tiếp với ngày bắt đầu/kết thúc rõ ràng; không gọi cache/fallback facade, không
tạo SQLite trong repository, và không merge provider records. Raw provenance
giữ provider-specific ID, source record ID và `retrieved_at`; exchange,
currency, availability và adjustment vẫn unknown khi không có evidence.

Package v0.4.1 cũng có source code VNDirect, CafeF và KBS, nhưng các source đó
không cung cấp daily OHLCV trong capability được rà soát. Chúng chỉ là
configured candidates cho data type package nêu ra; chưa có ASM daily adapter.
Không provider nào selected, permitted hoặc verified. Xem
`docs/VN_MARKET_DATA_INTEGRATION.md`; license MIT được giữ ở
`licenses/vn-market-data-LICENSE.txt`.

---

# 27. Offline Data Readiness & Strict Validation Sync (B1–B6) — 03/12/2026

Các module offline cho Data Readiness và kiểm định strict v2 đã được triển khai và kiểm tra đối chiếu mã nguồn (`docs/DATA_READINESS_SPECIFICATION.md`, `docs/PHASE_1_COMPLETION_REPORT.md`):

- **Strict daily validation & v2 normalization (`src/asm_ml/data/validation/strict_daily.py`):** `validate_security_records` thực thi cố định 10 cổ phiếu `prediction_target` và 6 chỉ số `market_context` (B1), daily interval `1d` / `source_resolution` / `resolution_evidence` / 17-part `series_identity` (B2), strict availability evidence từ chối sentinel/placeholder (B3), `VolumeState` (`OBSERVED`, `MISSING`, `UPSTREAM_IMPUTED_ZERO`, `UNKNOWN`) (B4), và `PriceScaleConversionPolicy`. Đường v1 (`validate_records`, `NormalizedDailyMarketRecord`, `ProviderProvenance`) giữ nguyên tương thích.
- **Controlled operational boundary (`src/asm_ml/data/providers/`):** `create_controlled_daily_provider`, `ControlledDailyProvider`, `RetrievalLimits`, `DailyRequestScope`, `DailySourcePage` kiểm soát timeout/byte/page/request/retry/cursor/re-authorization trên injected source doubles và từ chối giá trị số ngoài phạm vi (`10**10000`, `NaN`, `Inf`, `bool`, type sai) bằng `ContractError` ổn định (B6). Không có real transport đạt operational bounds (`_source_loader=None` fail-closed `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`).
- **Offline readiness reports & evidence (`src/asm_ml/data/readiness/`):** `coverage.py`, `quality.py` (`ReadinessException`, B5), và `evidence.py` (`build_evidence_package`, `canonical_digest`, `package_to_dict`, `verify_evidence_binding`) chỉ dùng synthetic/in-memory inputs; luôn giữ `real_readiness_eligible = false`, `selected_provider_id = null`.
- **Phạm vi kiểm chứng & blockers:** Các tiêu chí B1–B6, I1–I6 và D1–D3 chỉ mới được kiểm chứng bằng **offline synthetic tests** (báo cáo regression trước đó: **957 passed, 0 failed, 0 skipped, exit code 0**, không chạy lại trong lượt đồng bộ tài liệu B8). Trạng thái hiện hành giữ nguyên: **Data Readiness `NOT_READY`**, **Phase 1 `PARTIAL`**, **Phase 2 `NO`**, **`selected_provider_id = null`**, **`real_readiness_eligible = false`**, **Real dataset acceptance `NOT_VERIFIABLE`**. Các blockers **B7** (real provider transport operational bounds) và **B9–B12** (permission/Owner authorization, 16-instrument mappings/exchange/calendar, units/volume semantics/adjustments/vintage/availability, 5-year dataset coverage/quality/Owner acceptance) vẫn chưa được giải quyết.

---

# 28. Owner-authorized offline software continuation — 03/12/2026

Owner yêu cầu tiếp tục code từ workspace hiện hành, hoàn thiện Features và
roadmap offline, chỉ dùng synthetic fixtures độc lập. Phạm vi phần mềm này
không thay đổi governance phase, Data Readiness, provider selection hoặc quyền
truy cập dữ liệu. Các giới hạn ở mục 27 tiếp tục giữ nguyên.

Source thực tế hiện có thêm `asm_ml.data.panel`, `asm_ml.features.daily` và
`asm_ml.forecasting` cho Daily labels, causal features và purged temporal
datasets. Sessions do caller cung cấp; warm-up không dịch mốc chia tập.
Feature decision phải sớm hơn outcome availability; retrieval trễ không được
biến thành bằng chứng dự báo quá khứ.

`asm_ml.research.eda` thống kê normalized panel trong bộ nhớ, tách từng
instrument/source và ghép correlation theo cả hai đầu phiên. Training/evaluation
ở `asm_ml.forecasting.training` và `.evaluation` chạy bốn model ASM bằng sklearn
đã cài, với imputer/scaler chỉ fit Train. Execution chỉ nhận evidence
`SYNTHETIC`; không có real-data execution, model acceptance hoặc artifact I/O.

`asm_ml.forecasting.oof` tạo expanding walk-forward trên outer Train, purge theo
target-end và knowledge cutoff. `.stacking` fit logistic meta-model chỉ trên bốn
cột xác suất OOF và yêu cầu Base Model cuối cùng cùng schema/source/Train binding.
Metrics giữ riêng kết quả synthetic; không tuning, calibration hoặc chọn model
trên Test. Toàn bộ candidate tiếp tục là `OFFLINE_CANDIDATE`.

`asm_ml.registry` chỉ lưu metadata Base Model candidate và báo cáo Validation
khớp manifest theo append-only trong bộ nhớ; không lưu/load artifact hoặc cung
cấp promotion. `asm_ml.serving.daily` kiểm tra request rồi trả
`RUNTIME_GATE_BLOCKED` trước mọi registry/provider/model operation. Đây là
serving foundation bị chặn, chưa phải production inference hoặc HTTP API.

`asm_ml.news` cung cấp revision/availability alignment có processing-status
clock; chưa có transport hoặc NLP model. `asm_ml.intraday` cung cấp contracts
1m/5m độc lập cho closed candles/horizon/fresh snapshot trên session/expected
starts tường minh; chưa polling hoặc có model Intraday. Không suy diễn provider
capability, lịch exchange hay quyền từ các contracts này.

Inventory, kết quả test thực chạy và phần còn dang dở được duy trì ở
`docs/OFFLINE_MODULE_IMPLEMENTATION.md`. FastAPI, Streamlit và Python MCP SDK
chưa có trong môi trường được kiểm tra; không cài dependency hoặc coi domain
software đã kiểm thử là bằng chứng các framework đang chạy.

---

# 29. Owner-authorized Daily lineage and market context continuation — 03/12/2026

Owner đã duyệt tiếp tục implementation và synthetic tests cho lineage,
Daily market-context join, sửa dependency direction của provider và đề xuất
shared state đa process. Không mở quyền dữ liệu hoặc chuyển governance phase.

`asm_ml.data.lineage` cung cấp `SourceSeriesIdentity`, `RecordLineage` và
`SourceLineageCatalog`, lineage schema `1.0.0`. Normalized Daily v2 bổ sung
sidecar optional, giữ nguyên v1 và các trường cũ. Sidecar giữ đủ 17 trường
strict series identity, raw binding, provenance, validation/transformation và
clocks đã được cung cấp. Legacy không có bằng chứng giữ `None`/`UNKNOWN`;
không suy diễn event timestamp từ ngày giao dịch. Panel, feature prefix,
label successor, dataset partition, Base Models, OOF/meta, evaluation và
candidate registry giữ các catalog/binding riêng. Public interfaces chỉ xuất
summary bounded; request dataset/snapshot/lineage refs là yêu cầu chưa xác minh,
không phải executed lineage khi serving gate vẫn BLOCKED.

`asm_ml.features.context` bổ sung opt-in `MarketContextConfig`: join sáu chỉ số
vào features của mười stock theo đúng ngày giao dịch và cutoff của từng stock.
Session scopes phải tường minh; không fill hoặc fallback giữa ngày/provider.
Mỗi prefix phải có availability và retrieval không muộn hơn cutoff. Missing,
holiday, unknown, late và warm-up có trạng thái riêng, giá trị `None`; observed
zero giữ nguyên. Cutoff dùng ngày `Asia/Ho_Chi_Minh`, clocks tổng hợp lưu UTC.
Joined feature version/schema tách khỏi stock-only features. Context lineage
được giữ cùng dataset và model binding; không ghép Intraday.

Provider contracts chuyển vào dependency leaf `data/providers/contracts.py`;
facade cũ re-export cùng objects và public type identities. Adapter phụ thuộc
leaf, không import ngược facade. Không đổi permission hoặc transport behavior.

Shared state vẫn chỉ trong cùng instance/process. Đề xuất ports/persistence,
transaction, concurrency, history và durable audit nằm trong
`docs/SHARED_STATE_ARCHITECTURE.md`; chưa triển khai database hoặc Redis.
Audit 17 trường, quy tắc join, file inventory và kết quả kiểm chứng hiện hành
được ghi trong `docs/DATA_LINEAGE_MARKET_CONTEXT.md` và
`docs/RUNTIME_VERIFICATION.md`. Các ghi chú framework-pending ở mục 28 là
lịch sử; framework execution đã có bằng chứng trong venv interface hiện hữu.

Data Readiness `NOT_READY`, Phase 1 `PARTIAL`, Phase 2 `NO`, provider selection
`null`, real readiness `false` và production runtime gate `BLOCKED` giữ nguyên.
Không có live API, dữ liệu thật, artifact acceptance hoặc deployment được duyệt
bởi synthetic software work này.
