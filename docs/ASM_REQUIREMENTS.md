# ASM Core — yêu cầu và mapping Phase 1

Tài liệu này được lập từ các quyết định Phase 1.2/1.3 của Project Owner và source/config hiện hành. Đây không phải bản đề bài gốc của học phần và không xác nhận các phần ML đã được triển khai. Việc đối chiếu rubric/README gốc và xác nhận danh mục đa ngành với giảng viên còn pending.

## Phạm vi đã phê duyệt

Phase 1 xây nền tảng cấu hình, contracts dữ liệu daily, provenance, provider interface, validation và synthetic tests. Không thu thập dataset lịch sử/official, EDA, sinh label, chia dữ liệu, training, inference hoặc evaluation trong phase này. Ngoại lệ có giới hạn là một DNSE live smoke request HPG/1D đã được Owner cho phép; 5 record trả về không được lưu làm dataset ASM và không thay đổi data acceptance gate.

Bài toán được chốt là **binary classification** cho phiên giao dịch kế tiếp:

```text
target = 1 if next_close > current_close else 0
```

`next_close` thuộc **phiên giao dịch kế tiếp**, không phải ngày lịch kế tiếp. Giá giảm hoặc đứng giá có nhãn `0`. Phiên cuối chưa có giá của phiên kế tiếp phải giữ **unlabeled**. Đây mới là định nghĩa trong cấu hình; Phase 1 không cung cấp hàm sinh nhãn hoặc feature engineering.

## Universe và cấu hình

Nguồn cấu hình có thẩm quyền là `configs/universe.yaml`; runtime nhận universe từ cấu hình, không giữ nhiều danh sách ticker trong source.

| Vai trò | Danh mục đã được Owner chốt |
|---|---|
| `prediction_target` | VIC, VHM, VCB, BID, CTG, TCB, VPB, MBB, HPG, GAS |
| `market_context` | VNINDEX, VN30, VN100, HNXINDEX, HNX30, HNXUPCOMINDEX |

Sáu chỉ số là ngữ cảnh bổ trợ, không phải sáu cổ phiếu mục tiêu. `cross_sector_status` hiện là `pending_lecturer_confirmation`. Không tự thay đổi danh mục trong khi chờ xác nhận.

| File cấu hình | Trách nhiệm |
|---|---|
| `configs/project.yaml` | Project `0.1.0`, Python target `3.12`, classification, horizon một phiên, target rule, chính sách phiên cuối, timezone, history target 5 năm |
| `configs/universe.yaml` | Vai trò cổ phiếu/chỉ số và trạng thái xác nhận đa ngành |
| `configs/data_sources.yaml` | Provider Adapter registry schema 2.0.0; metadata candidate/permission/provenance và acceptance gate; DNSE integration in progress, unverified |
| `configs/validation.yaml` | VND, quarantine không sửa raw, calendar cung cấp rõ ràng, availability cần evidence |

Bốn file `.yaml` hiện sử dụng **JSON-compatible YAML 1.2**: cú pháp JSON với `{}`, `[]`, chuỗi có dấu ngoặc kép. Loader stdlib không hỗ trợ YAML block theo indentation, YAML tags, anchors hoặc comments. Registry v2 provider-neutral hiện được hỗ trợ; loader vẫn đọc cấu hình legacy v1. Không đổi file thành block YAML rồi kỳ vọng loader hiện tại đọc được.

`asm_ml.config.load_config(config_dir)` chỉ đọc bốn tên file cố định trong thư mục được caller chỉ định. `parse_config_documents(project, universe, data_sources, validation)` kiểm tra các mapping trong bộ nhớ. Không có dataset discovery. `FoundationConfig` cung cấp `.project`, `.universe`, `.sources`, `.validation`; `.universe.stock_tickers` và `.universe.market_indices` giữ hai vai trò riêng.

## Mapping yêu cầu

`Required` là bắt buộc theo quyết định hiện có; `Recommended` hỗ trợ chất lượng nhưng không mở rộng quyền thực thi; `Optional extension` nằm ngoài ASM Core Phase 1. “Có source” không đồng nghĩa đã chạy thành công; kết quả thực thi được báo riêng trong `PHASE_1_REPORT.md`.

| Mức | Yêu cầu | Module/deliverable | Trạng thái phạm vi |
|---|---|---|---|
| Required | Binary next-session classification, last row unlabeled | `configs/project.yaml`, tài liệu này | Định nghĩa cấu hình; chưa sinh nhãn |
| Required | 10 cổ phiếu và 6 chỉ số tách vai trò | `configs/universe.yaml`, `asm_ml.config` | Cấu hình foundation |
| Required | Historical securities market data từ provider đã xác minh và được phép; không hard-code provider/exchange | `configs/data_sources.yaml`, `DATA_SOURCE_POLICY.md` | Loader v2 hỗ trợ; chưa chọn provider, quyền/coverage chưa xác minh; một smoke request giới hạn đã trả 5 record HPG nhưng không đáp ứng data acceptance |
| Required | Versioned raw/normalized/quality/quarantine/provenance | `asm_ml.data.contracts`, `asm_ml.data.provenance` | Contracts trong bộ nhớ |
| Required | Provider interface, status và errors rõ ràng | `asm_ml.data.providers`, `asm_ml.core.errors` | Interface và DNSE adapter; API auth/smoke đã đạt trên request HPG/1D giới hạn; raw records chưa nghiệm thu |
| Required | 12 nhóm validation, không fill/merge/mất raw | `asm_ml.data.validation`, `tests/unit/test_validation.py` | Validator thuần bộ nhớ và synthetic tests |
| Required | Test isolation, không dữ liệu thật/network/credentials | Cấu hình pytest và tests Phase 1 | Phải kiểm tra scope trước mọi lần chạy |
| Required | Python 3.12, dependency manifest, hướng dẫn tái lập | `pyproject.toml`, `README.md` | Không cài dependency trong Phase 1 |
| Required | EDA, preprocessing, time split | Phase sau được Owner phê duyệt | Chưa triển khai |
| Required | Logistic Regression, KNN, Decision Tree, Random Forest | Phase ML sau foundation | Chưa triển khai; không được thay bằng model mở rộng |
| Required | Accuracy, Confusion Matrix, F1, ROC-AUC; kiểm thử 20 phiên mới | Báo cáo evaluation phase sau | Cần đối chiếu rubric; không chạy trên Test hiện tại |
| Recommended | Provenance đầy đủ, điều chỉnh giá, dữ liệu point-in-time | `DATA_SOURCE_POLICY.md`, acceptance dữ liệu phase sau | Metadata không tự chứng minh fact |
| Recommended | Reproducibility, temporal/leakage tests, báo cáo theo ticker | Synthetic tests và kế hoạch ML phase sau | Chỉ foundation được triển khai hiện tại |
| Optional extension | HGB, Ridge, OOF/stacking, calibration, registry | Kiến trúc dài hạn | Ngoài Phase 1; không thay baseline ASM |
| Optional extension | News NLP, regime, intraday, FastAPI, dashboard, MCP | Kiến trúc dài hạn | Ngoài Phase 1; không triển khai |

## Bằng chứng và điều kiện chuyển phase

Synthetic tests cho Fix A+B đạt **41 passed, 0 failed, 0 skipped**; PowerShell parser trả `PARSER_OK`. Một bounded live smoke đạt HTTP 200 và kiểm tra 5 record HPG/STOCK/1D; xem `PHASE_1_COMPLETION_REPORT.md` cho bằng chứng và giới hạn.

Trước khi chọn provider hoặc thu thập dataset ASM chính thức cần xác minh quyền/điều khoản, coverage universe, lịch sử 5 năm, mapping/exchange, adjustment và data quality; Owner cần duyệt nguồn và kế hoạch thu thập. `vn-market-data` v0.4.1 có code adapter riêng cho DNSE và Vietcap; CafeF, VNDirect, KBS chỉ được cấu hình theo khả năng package đã thấy và chưa có ASM daily OHLCV adapter. Chưa gọi API thật khi tích hợp package. Rubric gốc và xác nhận đa ngành vẫn pending. Foundation Phase 1 đã hoàn thành về triển khai, nhưng data readiness chưa đạt; overall Phase 1 được giữ `PARTIAL` theo acceptance gate nguồn/dữ liệu hiện hành. Phase 2 chưa bắt đầu. Test Firewall vẫn có hiệu lực.

