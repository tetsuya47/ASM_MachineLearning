# AGENTS.md — ASM_MachineLearning

Tài liệu này chứa các quy tắc bắt buộc dành cho Codex và các AI coding agents làm việc trong repository `ASM_MachineLearning`.

> **Phạm vi:** Quy tắc này điều khiển cách agent khảo sát, lập kế hoạch, sửa code, kiểm thử và báo cáo. Nó không phải xác nhận rằng các module trong kiến trúc mục tiêu đã tồn tại hoặc hoạt động.

## 1. Nguồn sự thật và thứ tự ưu tiên

- Local repository là nguồn sự thật về trạng thái code hiện tại. Không ghi đè code local bằng phiên bản GitHub hoặc bản tải ngoài chưa được kiểm tra.
- Đọc `PROJECT_ARCHITECTURE.md` trước khi đề xuất thay đổi kiến trúc.
- `AGENTS.md` là quy tắc bắt buộc; Skills trong `.agents/skills/` chỉ bổ sung hướng dẫn chuyên môn.
- Source code, config, tests, manifests và kết quả chạy là bằng chứng về trạng thái thực tế.
- README là tài liệu giới thiệu/hướng dẫn; không dùng README để khẳng định một module đã được triển khai nếu chưa có bằng chứng.
- Nếu yêu cầu mới mâu thuẫn với Test Firewall hoặc quy tắc bảo toàn dữ liệu, phải dừng và hỏi Project Owner.

## 2. Môi trường và phạm vi dự án

- Project root mục tiêu: `E:\ASM_MachineLearning`.
- Hệ điều hành mục tiêu: Windows.
- Python mục tiêu: 3.12.
- Dùng PowerShell trong các ví dụ lệnh dành cho môi trường Windows.
- Không giả định entry point, package, service hoặc dependency tồn tại. Phải kiểm tra source và cấu hình được phép trước khi sử dụng.
- Không tạo module trùng chức năng; ưu tiên mở rộng module hiện có sau khi audit.

## 3. Test Firewall — quy tắc tuyệt đối

`data/processed/` là vùng bị khóa theo yêu cầu của Project Owner.

**Không được truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép, di chuyển, đổi tên, chỉnh sửa, ghi đè hoặc xóa bất kỳ nội dung nào trong `data/processed/`.**

Các hành vi sau cũng bị cấm:
- Dùng glob, recursive listing, file search, indexing, IDE scan hoặc công cụ tương tự có thể đi vào `data/processed/`.
- Dùng script để thống kê, kiểm tra checksum, kiểm tra schema hoặc phát hiện file trong vùng này.
- Tạo bản sao, archive, cache, symlink hoặc export từ vùng này.
- Chạy test, training, inference, crawler hoặc pipeline có thể đọc vùng này một cách trực tiếp hoặc gián tiếp.
- Đọc log/manifest trung gian nếu chưa chắc chắn rằng thao tác đó không kéo theo truy cập vùng bị khóa.

Nếu một công cụ hoặc lệnh có phạm vi quét không thể giới hạn chắc chắn để loại trừ `data/processed/`, **không chạy lệnh đó**. Không được thử “chỉ đọc” để xác minh.

## 4. Quy tắc Phase 0 — Read-only Audit

Khi Phase 0 chưa được Project Owner đóng và phê duyệt:
- Chỉ được kiểm tra cấu trúc và đọc source/tài liệu nằm ngoài Test Firewall.
- Chỉ được xác định module tồn tại, module trùng, module thiếu, dependencies, entry points, migration risks và mapping source → target.
- Không tạo, sửa, đổi tên, di chuyển hoặc xóa file.
- Không cài/cập nhật/gỡ dependency.
- Không chạy crawler, training, inference, production pipeline hoặc evaluation trên Test.
- Không sửa README, architecture, configs hoặc source.
- Không thực hiện migration hoặc thay đổi dữ liệu.
- Kết thúc bằng báo cáo audit và chờ phê duyệt.

Việc người dùng yêu cầu “xem”, “kiểm tra” hoặc “lập kế hoạch” không tự động cho phép sửa file.

## 5. Quy trình trước khi sửa code (sau khi được duyệt)

1. Xác định phase và phạm vi đã được duyệt.
2. Đọc các phần liên quan trong `PROJECT_ARCHITECTURE.md`.
3. Đọc Skill phù hợp trong `.agents/skills/`.
4. Kiểm tra source/module/schema/test hiện có ngoài Test Firewall.
5. Xác định contract, dependencies, data flow, error states và failure modes.
6. Nêu kế hoạch file sẽ tạo/sửa và kiểm thử dự kiến.
7. Chỉ sửa trong phạm vi được duyệt; không mở rộng sang việc khác.
8. Chạy các kiểm thử an toàn, có phạm vi rõ ràng và không truy cập vùng bị khóa.
9. Báo cáo kết quả thực tế.

Nếu không thể đảm bảo một lệnh test không truy cập `data/processed/`, không chạy lệnh đó; báo lý do và đề xuất test thay thế bằng synthetic fixtures độc lập.

## 6. Nguyên tắc kiến trúc

- Python 3.12 là nền tảng chính.
- Backend mục tiêu là FastAPI theo modular monolith; không tự ý chuyển sang microservices.
- Router không chứa business logic hoặc logic ML phức tạp.
- Service điều phối use case; schema định nghĩa request/response; adapter cô lập provider/storage/model registry.
- Frontend gọi API/Prediction Service trung tâm, không gọi trực tiếp từng Base Model.
- MCP là lớp công cụ cho AI clients; không thay Prediction API và không nằm trong core inference path.
- Không thêm PostgreSQL, Redis, Kafka, Celery, Docker, Kubernetes hoặc broker chỉ vì “best practice”; cần use case và phê duyệt rõ ràng.
- Không tạo backend source code trong nhiệm vụ chỉ thiết lập tài liệu/Skills.

## 7. Quy tắc dữ liệu và nguồn

- Raw data bất biến; không chỉnh sửa raw payload tại chỗ.
- Mọi dữ liệu phải có provenance/source, timestamps, schema/version và quality status phù hợp.
- Không ghi đè run/result cũ; mỗi run mới cần định danh và metadata riêng.
- Không tự tạo timestamp, không suy diễn `published_at` từ `retrieved_at`.
- Phân biệt `published_at`, `first_seen_at`, `retrieved_at`, `available_at`, `prediction_as_of` và `event_time`.
- Chỉ dùng tin tức thỏa `available_at <= prediction_as_of`.
- Intraday polling 1–5 phút và candle 1m/5m là mục tiêu có điều kiện; phải xác minh provider, quyền truy cập, latency, rate limits và điều khoản.
- Không coi dữ liệu Vietcap là dữ liệu Vietstock nếu chưa xác minh/chấp thuận.
- Không vượt CAPTCHA, OTP, đăng nhập, paywall hoặc cơ chế kiểm soát truy cập.

## 8. Quy tắc Machine Learning và Ensemble

- Giữ phạm vi ASM Daily (`1d`) tách biệt với Intraday; không trộn target, feature schema, model version hoặc metrics.
- Các model đối chiếu bắt buộc của ASM: Logistic Regression, KNN, Decision Tree và Random Forest.
- Mỗi Base Model phải có output contract thống nhất, model version, config, metrics và manifest.
- Meta-model chỉ được train trên OOF hoặc walk-forward predictions hợp lệ; tuyệt đối không train trên in-sample predictions của Base Models.
- Không dùng Test để chọn model, tuning, calibration hoặc threshold.
- Tất cả preprocessing, feature selection, calibration và threshold selection phải tuân thủ temporal split.
- Training, evaluation, model acceptance, registry và production inference là các giai đoạn tách biệt.
- Production inference chỉ dùng model đã được đăng ký/duyệt theo policy; không tự train/retrain trong request path.
- Model thiếu/lỗi/version không tương thích hoặc dữ liệu stale phải có trạng thái rõ ràng; không giả thành xác suất 0.5 hợp lệ.
- Không diễn giải xác suất thành cam kết lợi nhuận hoặc khuyến nghị đầu tư chắc chắn.

## 9. Quy tắc Backend/API

- Dùng API versioning theo thiết kế (`/api/v1/...`).
- Dùng Pydantic schema cho request/response; validate ở ranh giới hệ thống.
- Response và error format phải nhất quán, có error code ổn định.
- Không trả traceback, secrets, nội dung nhạy cảm hoặc đường dẫn nội bộ cho client.
- Đặt timeout, giới hạn payload và xử lý lỗi provider/model.
- Health endpoint không được tiết lộ thông tin nhạy cảm.
- Không cho client chỉ định đường dẫn file, tên class Python, pickle path hoặc arbitrary model path.
- Không load artifact từ nguồn không tin cậy.
- Không thực hiện shell command, eval code hoặc dynamic import theo input người dùng.
- Không để HTTP request trực tiếp kích hoạt training hoặc truy cập Test.

## 10. Quy tắc MCP

- MCP chỉ cung cấp tools có schema input/output rõ ràng, validation, permission, timeout, error handling và audit logging.
- Không cung cấp shell tùy ý, arbitrary filesystem access, unrestricted Python execution hoặc model loading tùy ý.
- MCP không được bypass API/service/data access policy.
- Không truy cập Test Firewall qua MCP.
- Ưu tiên Data MCP, Registry MCP và Prediction MCP ở chế độ read-only/controlled inference trước; Research/Reporting bổ sung sau khi được duyệt.
- Không dựng nhiều MCP server process nếu một process module hóa đáp ứng giai đoạn hiện tại.

## 11. Dependency và môi trường

- Không tự ý cài, nâng cấp hoặc gỡ package.
- Trước khi đề xuất dependency, kiểm tra package hiện có và lý do kỹ thuật.
- Không đưa dependency mới chỉ để tạo abstraction không cần thiết.
- Không thay đổi Python version hoặc virtual environment nếu chưa được duyệt.
- Khi cần dependency mới, báo package, phiên bản, mục đích, rủi ro và phương án thay thế trước khi cài.

## 12. Testing

- Ưu tiên unit tests, contract tests, integration tests có dependency được kiểm soát và synthetic tests.
- Test fixtures phải độc lập, không lấy dữ liệu từ Test Firewall.
- Không chạy test suite không rõ phạm vi nếu có khả năng truy cập `data/processed/`.
- Test phải kiểm tra cả success path, validation failure, missing/stale data, provider timeout, model unavailable và version mismatch khi phù hợp.
- Không dùng test set để tuning.
- Báo rõ lệnh test đã chạy, số pass/fail/skip và test chưa chạy.
- Không tuyên bố “all tests passed” nếu không có output xác nhận.

## 13. Security và secrets

- Không ghi API keys, tokens, passwords, cookies hoặc credentials vào source, logs, fixtures hay tài liệu.
- Dùng environment/config secret mechanism hiện có; không tự thiết kế secret store mới nếu chưa cần.
- Validate input; áp dụng least privilege; không tin dữ liệu tool/provider.
- Không log payload nhạy cảm hoặc dữ liệu cá nhân không cần thiết.
- Mọi thao tác quản trị/ghi dữ liệu phải có authorization và audit trail.
- Không tự tạo auth system hoặc role model chưa được thống nhất.

## 14. Logging và Observability

- Log có cấu trúc, mức độ log phù hợp và correlation/run ID khi có.
- Không log secrets hoặc toàn bộ raw news/content khi không cần.
- Tách health/liveness khỏi readiness phụ thuộc provider/model.
- Metrics phải có đơn vị, nhãn giới hạn cardinality và ý nghĩa rõ ràng.
- Không tạo dashboards/monitoring stack mới nếu chưa nằm trong scope.
- Không coi endpoint trả HTTP 200 là bằng chứng model/data pipeline khỏe mạnh.

## 15. Quy tắc thay đổi tài liệu và code

- Không đồng bộ tài liệu bằng cách xóa chi tiết đã được Project Owner chốt.
- Khi thay đổi kiến trúc, cập nhật `PROJECT_ARCHITECTURE.md` và các Skill liên quan trong cùng phạm vi được duyệt.
- Khi thay đổi quy tắc bắt buộc, cập nhật `AGENTS.md`.
- Giữ Skills nhỏ theo một trách nhiệm; tránh sao chép toàn bộ AGENTS vào mọi Skill.
- Không tuyên bố tính năng đề xuất là tính năng đã triển khai.
- Không đổi tên/xóa file cũ nếu chưa có mapping và phê duyệt.

## 16. Báo cáo sau mỗi tác vụ

Báo cáo ngắn gọn nhưng đủ các mục:
1. Mục tiêu và phạm vi đã thực hiện.
2. File đã tạo/sửa/xóa (nếu có).
3. Quyết định kỹ thuật và lý do.
4. Kiểm thử/lệnh đã chạy và kết quả thực tế.
5. Kiểm thử chưa chạy và lý do.
6. Rủi ro, giả định và việc cần Project Owner quyết định.

Nếu chỉ thực hiện audit/tài liệu, nói rõ không có backend code hoặc dữ liệu nào được thay đổi.
