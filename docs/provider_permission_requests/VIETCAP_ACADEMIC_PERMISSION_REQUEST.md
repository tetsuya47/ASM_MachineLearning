# Vietcap Academic Data Permission Request — B9.2

**Project:** ASM_MachineLearning
**Prepared:** 2026-12-03, Asia/Bangkok
**Document status:** DRAFT / NOT_SENT
**Owner purpose:** CONFIRMED — academic research / student project
**Provider permission:** NEEDS_PROVIDER_CONFIRMATION
**Runtime gate:** BLOCKED; B9 remains OPEN
**Commercial use:** Not authorized or assumed
**To:** `info@vietcap.com.vn`
**Cc:** `customerservice@vietcap.com.vn`

Destinations được Owner cung cấp trong Task B9.2. Đây là nội dung email để Owner rà soát và tự gửi; chưa có email nào được gửi hoặc provider permission nào được ghi nhận. Bản tiếng Anh là phương án tương đương, không mở rộng phạm vi yêu cầu.

## 1. Email tiếng Việt

**Người nhận:** info@vietcap.com.vn; Cc: customerservice@vietcap.com.vn
**Tiêu đề:** Đề nghị xác nhận quyền truy cập và sử dụng Daily OHLCV cho dự án học thuật ASM_MachineLearning

Kính gửi Quý Công ty Cổ phần Chứng khoán Vietcap,

Dự án **ASM_MachineLearning** là một dự án nghiên cứu học thuật/sinh viên, dự kiến sử dụng dữ liệu lịch sử **Daily OHLCV** để nghiên cứu, huấn luyện và đánh giá mô hình Machine Learning. Mục đích học thuật này đã được Owner xác nhận; xác nhận đó không phải giấy phép của nhà cung cấp. Phạm vi sử dụng thương mại chưa được phê duyệt và không được mặc định trong yêu cầu này.

Kính đề nghị Vietcap xác nhận bằng văn bản quyền sử dụng, điều kiện và giới hạn của endpoint đang được xem xét:

```text
https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart
```

Dự án đề nghị xác nhận riêng quyền thu thập tự động, lưu bộ dữ liệu nội bộ và huấn luyện ML học thuật; không mặc định các quyền đó phát sinh từ quyền xem, tải hoặc in thông tin trên website cho mục đích cá nhân.

Phạm vi cần xác nhận là nến **Daily (1d)** trong **một khung lịch sử 5 năm**, cho đúng 16 instruments:

- **10 cổ phiếu / prediction targets:** VIC, VHM, VCB, BID, CTG, TCB, VPB, MBB, HPG, GAS.
- **6 chỉ số / market context:** VNINDEX, VN30, VN100, HNXINDEX, HNX30, HNXUPCOMINDEX.

Khoảng ngày bắt đầu/kết thúc cụ thể sẽ được xác định và duyệt trước bước thu thập riêng; không mặc định rằng việc có tham số lookback chứng minh đủ lịch sử. Quy ước dự kiến phía dự án là market timezone **Asia/Ho_Chi_Minh** và lưu các timestamp theo **UTC**; xin chỉ dẫn thêm về ý nghĩa timestamp/candle của nguồn nếu có.

Kính mong Quý Công ty trả lời riêng từng nội dung sau:

1. **Exact endpoint và truy cập tự động:** Endpoint trên có được chính thức hỗ trợ và cho phép tự động truy vấn dữ liệu lịch sử không? Xin xác định dịch vụ, bên có quyền cấp phép, điều kiện tài khoản/đăng ký/xác thực và quy trình xin quyền phù hợp. Vui lòng chỉ dẫn quy trình, không gửi thông tin xác thực qua email.
2. **Mục đích academic/student:** Dự án sinh viên có được dùng dữ liệu cho nghiên cứu học thuật nêu trên không? Phạm vi chủ thể/người dùng và các điều kiện hoặc hạn chế nào áp dụng?
3. **Lưu trữ nội bộ:** Có được lưu cục bộ raw OHLCV, dữ liệu chuẩn hóa, research snapshots và backups để tái lập nghiên cứu không? Xin nêu điều kiện truy cập của thành viên dự án/giảng viên và giới hạn đối với bản sao nội bộ.
4. **ML training và evaluation:** Có được dùng dữ liệu để tiền xử lý, tạo features/labels, huấn luyện, validation và đánh giá mô hình ML không? Có hạn chế đối với loại mô hình hoặc sản phẩm dẫn xuất không?
5. **Model weights, metrics và academic reports:** Có được giữ lại hoặc công bố từng loại kết quả này không? Xin phân biệt retention nội bộ, nộp bài/chia sẻ với giảng viên và công bố công khai; đồng thời nêu yêu cầu trích nguồn, giới hạn biểu đồ/bảng số liệu và restrictions đối với raw/derived data trong báo cáo.
6. **Đủ 16 instruments:** Dịch vụ có hỗ trợ đầy đủ danh sách 10 cổ phiếu và 6 chỉ số ở trên không? Xin xác nhận official source symbols/aliases, định nghĩa chỉ số và restrictions theo từng instrument; đặc biệt HNXINDEX và HNXUPCOMINDEX.
7. **Five-year Daily history:** Có đủ lịch sử Daily OHLCV trong khung 5 năm cho từng instrument không? Xin nêu ngày đầu có dữ liệu, giới hạn completeness/lookback, chính sách điều chỉnh giá, đơn vị giá/khối lượng và historical revisions nếu có.
8. **Rate limits, quotas, retention và deletion:** Xin cung cấp rate/burst/concurrency/quota, giới hạn số bản ghi/khoảng ngày mỗi request và re-download/retry rules. Xin xác nhận riêng thời hạn được lưu raw/normalized/backups/derived outputs và nghĩa vụ xóa khi kết thúc dự án, hết hạn hoặc thu hồi quyền; độ dài lịch sử dữ liệu không được coi là thời hạn retention.
9. **Thỏa thuận hoặc sản phẩm riêng:** Phạm vi này có cần hợp đồng, data license, academic agreement hoặc sản phẩm API khác không? Nếu endpoint hiện tại không phù hợp, xin chỉ dẫn sản phẩm/route được phép, thủ tục, đầu mối và chi phí nếu có để dự án xem xét riêng.

Kính mong phản hồi nêu rõ nội dung được phép/không được phép, route/sản phẩm, chủ thể và use case được cấp, ngày hiệu lực/hết hạn, restrictions cùng văn bản/điều khoản áp dụng. Nếu cần thêm thông tin không nhạy cảm về dự án để đánh giá, xin cho biết.

Sau khi nhận phản hồi, dự án sẽ review permission trước khi quyết định riêng một kế hoạch kiểm thử kỹ thuật có giới hạn. Việc gửi yêu cầu không tự kích hoạt nguồn; chỉ xem xét sử dụng provider có permission phù hợp và vượt qua technical/data verification.

Xin chân thành cảm ơn sự hỗ trợ của Quý Công ty.

Trân trọng,

[Họ và tên người gửi]
[Vai trò trong dự án]
[Trường/đơn vị, nếu phù hợp]
[Email liên hệ]
Dự án ASM_MachineLearning

## 2. English email — equivalent alternative

**To:** info@vietcap.com.vn
**Cc:** customerservice@vietcap.com.vn
**Subject:** Written permission request: Daily OHLCV for the ASM_MachineLearning academic project

Dear Vietcap Team,

**ASM_MachineLearning** is an academic/student project proposing to use historical **Daily OHLCV** data for machine learning research, model training and evaluation. The project Owner has confirmed this academic purpose; that confirmation is not a provider license. Commercial use has neither been authorized nor assumed in this request.

Please confirm the permissions and conditions for the exact endpoint under consideration:

```text
https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart
```

Please distinguish permission for personal website viewing, downloading or printing from permission for automated collection, internal dataset storage and academic ML training. We do not assume that the former grants the latter.

The requested scope is a **five-year historical window of Daily (1d) OHLCV**, covering these exact 16 instruments:

- **10 stocks / prediction targets:** VIC, VHM, VCB, BID, CTG, TCB, VPB, MBB, HPG, GAS.
- **6 indices / market context:** VNINDEX, VN30, VN100, HNXINDEX, HNX30, HNXUPCOMINDEX.

The precise start/end dates will be approved before any separately authorized collection. A lookback parameter is not assumed to establish complete coverage. The intended project conventions are **Asia/Ho_Chi_Minh** market time and **UTC** for stored timestamps; please clarify source candle/timestamp semantics.

Please respond separately to the following nine questions:

1. **Exact endpoint and automation:** Is automated historical retrieval through this endpoint officially supported and permitted? Please identify the service/licensing authority, account/registration/authentication requirements and approved access process. Please provide process guidance rather than credentials by email.
2. **Academic/student purpose:** Is this student research use permitted? What conditions, eligible users and use restrictions apply?
3. **Internal storage:** May we locally retain raw OHLCV, normalized data, reproducible research snapshots and backups? What access and internal-copy restrictions apply to project members and an academic supervisor?
4. **ML training and evaluation:** May the data support preprocessing, feature/label generation, training, validation and evaluation of ML models? Are any model types or derived products restricted?
5. **Weights, metrics and academic reports:** May each be retained or published? Please distinguish internal retention, academic submission/supervisor access and public publication, including attribution, chart/table display and raw/derived-data restrictions.
6. **All 16 instruments:** Are all listed stocks and indices supported? Please identify official source symbols/aliases, index definitions and instrument-specific restrictions, especially for HNXINDEX and HNXUPCOMINDEX.
7. **Five-year Daily history:** Is a five-year Daily OHLCV window available for each instrument? Please clarify earliest dates, completeness/lookback limits, price adjustments, price/volume units and historical revisions.
8. **Limits and data lifecycle:** What rate, burst, concurrency, quota, record/date-window and re-download/retry limits apply? Please separately specify retention and deletion obligations for raw/normalized data, backups and derived outputs after project completion, expiry or revocation. Historical depth is not assumed to grant an equivalent retention period.
9. **Separate agreement or API product:** Is a contract, data license, academic agreement or different API product required? If this endpoint is unsuitable, please identify an authorized alternative, procedure, contact and any fees for separate consideration.

Please identify what is permitted or prohibited, the applicable service/route, authorized party/use case, effective/expiry dates, restrictions and governing documents. We can supply additional nonsensitive project information if required.

A response will be reviewed before any separately approved bounded technical test. Sending this request does not activate a provider; use will be considered only after adequate permission and technical/data verification.

Thank you for your assistance.

Kind regards,

[Sender's full name]
[Project role]
[University/organization, if applicable]
[Contact email]
ASM_MachineLearning

## 3. Owner action and evidence handling

1. Điền các trường người gửi bằng thông tin Owner chủ động cung cấp; trường/đơn vị chỉ ghi nếu phù hợp. Không thêm API keys, secrets, mật khẩu, cookie, token hoặc personal account credentials.
2. Rà soát và tự gửi một phiên bản ngôn ngữ phù hợp tới destinations ở đầu tài liệu. Bản nháp này chưa được gửi; không có provider reply hoặc approval được tạo bởi B9.2.
3. Giữ phản hồi có issuer/người hoặc bộ phận trả lời, ngày, exact route/service, phạm vi quyền, thời hạn và điều khoản kèm theo để review. Phản hồi chung chưa rõ phạm vi cần được làm rõ trước khi đóng B9.
4. Giữ `Owner purpose=CONFIRMED`, `Provider permission=NEEDS_PROVIDER_CONFIRMATION`, `Runtime gate=BLOCKED` và B9 OPEN cho đến khi permission evidence đủ và được review. Purpose confirmation hoặc email đã gửi không tự cấp quyền chạy API/training.
5. Nếu được đề xuất route/sản phẩm khác, Owner xem xét riêng; không tự sửa cấu hình, chọn provider hoặc fallback.

Xem [B9 assessment](../DATA_PROVIDER_PERMISSION_ASSESSMENT.md). Không thay Data Readiness, Phase hoặc `selected_provider_id`.
