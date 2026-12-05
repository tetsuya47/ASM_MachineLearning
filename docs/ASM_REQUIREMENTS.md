# ASM Core — yêu cầu và mapping Phase 1

Tài liệu này được lập từ các quyết định Phase 1.2/1.3 của Project Owner và source/config hiện hành. Đây không phải bản đề bài gốc của học phần và không xác nhận các phần ML đã được triển khai. Việc đối chiếu rubric/README gốc và xác nhận danh mục đa ngành với giảng viên còn pending.

## Phạm vi đã phê duyệt

Phạm vi foundation ban đầu ngày 01/12/2026 gồm cấu hình, contracts dữ liệu daily, provenance, provider interface, validation và synthetic tests. Ở snapshot đó chưa triển khai EDA, labels, split, models hoặc interfaces. Owner sau đó đã duyệt software continuation offline ngày 03/12/2026, được ghi tại mục 28–29 của `PROJECT_ARCHITECTURE.md`: source hiện có các module này và chỉ dùng synthetic fixtures độc lập để kiểm chứng. Quyền này không cho phép real-data processing/training, thu thập dataset chính thức hoặc chuyển phase. Ngoại lệ live lịch sử vẫn chỉ là một DNSE smoke request HPG/1D; 5 record trả về không được lưu làm dataset ASM và không thay data acceptance gate.

Bài toán được chốt là **binary classification** cho phiên giao dịch kế tiếp:

```text
target = 1 if next_close > current_close else 0
```

`next_close` thuộc **phiên giao dịch kế tiếp**, không phải ngày lịch kế tiếp. Giá giảm hoặc đứng giá có nhãn `0`. Phiên cuối chưa có giá của phiên kế tiếp phải giữ **unlabeled**. `asm_ml.forecasting.labels` hiện thực quy tắc này trên panel/session tường minh; `asm_ml.features` và dataset builder đã có implementation offline. Chưa sinh hoặc nghiệm thu labels/features trên dữ liệu thật.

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

`Required` là bắt buộc theo quyết định hiện có; `Recommended` hỗ trợ chất lượng nhưng không mở rộng quyền thực thi; `Optional extension` không thay yêu cầu ASM Core. Bảng dưới mô tả source sau các continuation offline đã duyệt, không chỉ snapshot foundation ban đầu. “Có source” không đồng nghĩa real-data verification hoặc production acceptance; kết quả thực chạy và giới hạn được báo trong `PHASE_1_COMPLETION_REPORT.md` và `RUNTIME_VERIFICATION.md`.

| Mức | Yêu cầu | Module/deliverable | Trạng thái phạm vi |
|---|---|---|---|
| Required | Binary next-session classification, last row unlabeled | `configs/project.yaml`, `asm_ml.forecasting.labels` | Có implementation và synthetic verification; chưa labels dữ liệu thật |
| Required | 10 cổ phiếu và 6 chỉ số tách vai trò | `configs/universe.yaml`, `asm_ml.config` | Cấu hình foundation |
| Required | Historical securities market data từ provider đã xác minh và được phép; không hard-code provider/exchange | `configs/data_sources.yaml`, `DATA_SOURCE_POLICY.md` | Loader v2 hỗ trợ; chưa chọn provider, quyền/coverage chưa xác minh; một smoke request giới hạn đã trả 5 record HPG nhưng không đáp ứng data acceptance |
| Required | Versioned raw/normalized/quality/quarantine/provenance | `asm_ml.data.contracts`, `asm_ml.data.provenance` | Contracts trong bộ nhớ |
| Required | Provider interface, status và errors rõ ràng | `asm_ml.data.providers`, `asm_ml.core.errors` | DNSE/Vietcap vendored adapters và controlled boundary đã có; hardening raw fidelity/deadline được mô tả bên dưới; smoke lịch sử không chứng minh chart-route permission hoặc data acceptance |
| Required | 12 nhóm validation, không fill/merge/mất raw | `asm_ml.data.validation`, `tests/unit/test_validation.py` | Validator thuần bộ nhớ và synthetic tests |
| Required | Test isolation, không dữ liệu thật/network/credentials | Cấu hình pytest và tests Phase 1 | Phải kiểm tra scope trước mọi lần chạy |
| Required | Python 3.12, dependency manifest, hướng dẫn tái lập | `pyproject.toml`, `README.md` | Không cài dependency trong Phase 1 |
| Required | EDA, preprocessing, time split | `asm_ml.research.eda`, `asm_ml.features`, `asm_ml.forecasting.datasets` / `.training` | Có offline implementation, causal features/context và temporal purge; preprocessing chỉ fit Train; real dataset/split/EDA report chưa nghiệm thu |
| Required | Logistic Regression, KNN, Decision Tree, Random Forest | `asm_ml.forecasting.training` | Có bốn sklearn candidates, chỉ nhận `SYNTHETIC`; chưa real models hoặc performance acceptance |
| Required | Accuracy, Confusion Matrix, F1, ROC-AUC; kiểm thử 20 phiên mới | Báo cáo evaluation phase sau | Cần đối chiếu rubric; không chạy trên Test hiện tại |
| Recommended | Provenance đầy đủ, điều chỉnh giá, dữ liệu point-in-time | `DATA_SOURCE_POLICY.md`, acceptance dữ liệu phase sau | Metadata không tự chứng minh fact |
| Recommended | Reproducibility, temporal/leakage tests, báo cáo theo ticker | Synthetic tests và kế hoạch ML phase sau | Chỉ foundation được triển khai hiện tại |
| Optional extension | OOF/stacking, evaluation comparison, registry/acceptance, inference governance | `asm_ml.forecasting.oof` / `.stacking` / `.comparison`, `asm_ml.registry`, `asm_ml.serving` | Offline implementation; OOF-only meta, candidate metadata/review và blocked inference preflight; chưa production artifact approval/loading, calibration fit hoặc live inference |
| Optional extension | HGB, Ridge, learned regime, News NLP, intraday polling/models | Kiến trúc dài hạn | Chưa triển khai các model/transport này; news availability/revision và Intraday 1m/5m contracts đã có |
| Optional extension | REST API, dashboard, MCP | `asm_ml.api`, `asm_ml.dashboard`, `asm_ml.mcp` | Có implementation và offline ASGI/AppTest/SDK verification; không phải deployment hoặc production verification; state vẫn process-local |

## Bằng chứng và điều kiện chuyển phase

### Provider Data Integrity Hardening — 2026-12-04

Hai parser vendored DNSE/Vietcap giữ original response bytes bằng base64/digest trong `_raw_evidence`, vị trí series/bar, source values, missing/null/invalid states và parse issues. Không fill volume bằng zero, scale giá, sort hoặc bỏ invalid/out-of-window bars trước khi tạo raw evidence. Adapter giữ raw cells và unknown metadata; date projection có trace riêng. `SOURCE_PARSE_REJECTED` / `SOURCE_SCOPE_REJECTED` đưa lỗi vào validation/quarantine thay vì che lỗi bằng dữ liệu đã sửa. Chuyển giá chỉ qua strict `PriceScaleConversionPolicy` có evidence/lineage; không mặc định DNSE nhân 1000 hoặc tự xác nhận Vietcap units/mapping.

Controlled HTTP truyền một absolute monotonic deadline xuyên outer workflow, opening và từng lần `read_chunk`. Transport phải có `open_with_deadline` và response có deadline-aware reader; stdlib idle-timeout/plain callable không chứng minh total deadline và bị từ chối fail closed khi yêu cầu deadline. Legacy `create_vn_market_data_provider` mặc định cũng fail closed `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED` sau authorization, không còn đường vòng gọi unbounded source; private `_source_loader` chỉ phục vụ synthetic tests. Kiểm tra cancellation/deadline trước/sau các điểm đọc, cleanup response và không retry sau total deadline không chứng minh khả năng ngắt mọi blocking syscall của một transport thật. **B7 vẫn PARTIAL, real transport/live verification BLOCKED**; raw fidelity chỉ được chứng minh trong phạm vi parser/adapter và synthetic evidence đã kiểm tra. Hook synthetic không có original-body evidence giữ trạng thái `UNKNOWN`/`UNAVAILABLE`.

Xem checkpoint 2026-12-04 trong `PHASE_1_COMPLETION_REPORT.md` cho số test unique, static checks và limitations của lượt hardening. Các kết quả dưới đây là các checkpoint lịch sử, không cộng với nhau thành một tổng regression hiện hành.

Synthetic tests cho Fix A+B đạt **41 passed, 0 failed, 0 skipped**; PowerShell parser trả `PARSER_OK`. Một bounded live smoke đạt HTTP 200 và kiểm tra 5 record HPG/STOCK/1D; xem `PHASE_1_COMPLETION_REPORT.md` cho bằng chứng và giới hạn. Các module offline Data Readiness và strict v2 bổ sung (`src/asm_ml/data/validation/strict_daily.py`, `src/asm_ml/data/readiness/`, `ControlledDailyProvider`, `RetrievalLimits`/`DailySourcePage` numeric bounds — B1–B6) đã được triển khai và kiểm tra đối chiếu mã nguồn; báo cáo offline regression trước đó ghi nhận **957 passed, 0 failed, 0 skipped, exit code 0** (không chạy lại ở lượt đồng bộ tài liệu B8, và chỉ xác minh bằng offline synthetic tests).

Trước khi chọn provider hoặc thu thập dataset ASM chính thức cần giải quyết các blockers B7 và B9–B12: real provider transport operational bounds (B7), xác minh quyền/điều khoản và Owner authorization (B9), actual mapping/capability/exchange/calendar cho đủ 16 instruments (B10), units/volume semantics/adjustment/corporate actions/vintage/availability evidence (B11), và coverage lịch sử 5 năm/quality/Owner acceptance trên dữ liệu thật (B12). `vn-market-data` v0.4.1 có code adapter riêng cho DNSE và Vietcap; CafeF, VNDirect, KBS chỉ được cấu hình theo khả năng package đã thấy và chưa có ASM daily OHLCV adapter. Chưa gọi API thật khi tích hợp package. Rubric gốc và xác nhận đa ngành vẫn pending. Foundation Phase 1 đã hoàn thành về triển khai, nhưng data readiness vẫn `NOT_READY` (`selected_provider_id = null`, `real_readiness_eligible = false`, Real dataset acceptance `NOT_VERIFIABLE`); overall Phase 1 được giữ `PARTIAL` theo acceptance gate nguồn/dữ liệu hiện hành. Phase 2 giữ `NO` (chưa bắt đầu). Test Firewall vẫn có hiệu lực.

