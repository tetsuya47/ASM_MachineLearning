  # Data Readiness Specification — ASM_MachineLearning Daily

  **Version:** 0.1.0 — DRAFT_FOR_OWNER_REVIEW
  **Ngày soạn:** 2026-12-03 (đồng bộ trạng thái offline implementation B1–B6: 2026-12-03)
  **Repository baseline:** bd8ecb04f1996d4861309c11bfe865e12951e03f
  **Phạm vi:** tài liệu đặc tả, thiết kế kiểm thử offline và đối chiếu trạng thái triển khai kiểm thử offline (B1–B6, I1–I6, D1–D3); không phải chứng nhận dataset thật.

  | Trạng thái hiện hành phải giữ nguyên | Giá trị |
  |---|---|
  | Data Readiness | NOT_READY |
  | Phase 1 | PARTIAL |
  | Phase 2 | NO |
  | selected_provider_id | null |
  | real_readiness_eligible | false |
  | Owner acceptance của specification này | OWNER_DECISION_REQUIRED |
  | Owner acceptance của dataset thật | NOT_VERIFIABLE |

  Việc tạo specification không cấp quyền truy xuất, không chọn nguồn và không đổi cấu hình/runtime. Các acceptance conventions đề xuất phải được Owner review trước khi áp dụng. UNKNOWN/NOT_VERIFIABLE không có nghĩa approved.

  ## 1. Nguồn và phạm vi

  ### 1.1. Quyết định đã chốt

  - Daily first, interval chuẩn 1d; Intraday hoãn.
  - 5 năm lịch sử cho đủ 16 instruments; không đổi universe để phù hợp provider.
  - 10 STOCK là prediction targets; 6 INDEX là market context.
  - Target: 1 nếu Close phiên giao dịch kế tiếp > Close hiện tại; còn lại 0. Phiên cuối thiếu phiên kế tiếp hợp lệ giữ unlabeled. Không tạo label/feature trong task này.
  - Market timezone Asia/Ho_Chi_Minh; storage instants UTC.
  - Provider selection vẫn null; không provider nào được phê duyệt bởi tài liệu này.
  - Không automatic fallback, tự merge nguồn, tự suy alias/exchange hoặc lấp gap.
  - Phase 2 chỉ được xem xét sau Data Readiness đạt và Owner duyệt phạm vi riêng.

  ### 1.2. Nguồn đối chiếu

  | Nguồn | Nội dung sử dụng |
  |---|---|
  | [AGENTS.md](../AGENTS.md) | Test Firewall, bảo toàn dữ liệu, giới hạn phase/thay đổi |
  | [PROJECT_ARCHITECTURE.md](../PROJECT_ARCHITECTURE.md), mục 15 và 22–26 | Roadmap lịch sử và scope clarification hiện hành; mục 26 chốt 5 năm |
  | [ASM_REQUIREMENTS.md](ASM_REQUIREMENTS.md) | Universe, target, foundation scope, điều kiện chuyển phase |
  | [DATA_SOURCE_POLICY.md](DATA_SOURCE_POLICY.md) | Permission, gate nghiệm thu, mapping/units, adjustment, provenance/reproducibility |
  | [DATA_CONTRACT.md](DATA_CONTRACT.md) | Runtime v1/v2, validation, calendar, cutoff và khoảng cách acceptance |
  | [PHASE_1_DATA_READINESS_AUDIT.md](PHASE_1_DATA_READINESS_AUDIT.md) | Permission/coverage bị chặn; audit đó chưa xác minh 5 năm cho instrument nào |
  | [PHASE_1_COMPLETION_REPORT.md](PHASE_1_COMPLETION_REPORT.md), mục 10–11 | Integration và focused results lịch sử; không phải chứng nhận dữ liệu |
  | [VN_MARKET_DATA_INTEGRATION.md](VN_MARKET_DATA_INTEGRATION.md) | Factory, permission gate, source boundary và upstream limitations |
  | [project.yaml](../configs/project.yaml), [universe.yaml](../configs/universe.yaml), [data_sources.yaml](../configs/data_sources.yaml), [validation.yaml](../configs/validation.yaml) | Quyết định cấu hình hiện hành; chỉ đọc |
  | [daily.py](../src/asm_ml/data/validation/daily.py) | Hiện chuẩn hóa v1; unknown metadata/calendar có thể chỉ warning |
  | Source contracts/providers/provenance và [data-validation skill](../.agents/skills/data-validation/SKILL.md) đã đọc ở audit 2026-12-03, cùng baseline | Tái sử dụng bằng chứng static, không coi là kết quả chạy mới |

  Các ID I1–I6/D1–D3 dưới đây theo báo cáo tái đánh giá ngày 2026-12-03 trong phiên làm việc. Không khẳng định file audit cũ trong repository đã chứa các ID này.

  ### 1.3. Existing implementation và phần đã triển khai offline (B1–B6)

  - Đã có contracts v1/v2, provenance, provider interface, raw adapters và validator thuần bộ nhớ v1 (`src/asm_ml/data/validation/daily.py`).
  - Package adapter giữ exchange/currency chưa biết, adjustment unknown và không tự cấp available_at.
  - Đường kiểm định strict v2 bổ sung (`src/asm_ml/data/validation/strict_daily.py`, `validate_security_records`) đã được triển khai cho cả `STOCK` và `INDEX`, tạo `NormalizedDailySecurityRecord` v2 kèm `PriceScaleConversionPolicy`, `SecurityRecordMetadata`, `VolumeState` và `market_date_at`; validator v1 `validate_records` và output v1 giữ nguyên tương thích.
  - Controlled provider workflow (`src/asm_ml/data/providers/vn_market_data_adapter.py`: `create_controlled_daily_provider`, `ControlledDailyProvider`; `src/asm_ml/data/providers/__init__.py`: `RetrievalLimits`, `DailyRequestScope`, `DailySourcePage`) đã được triển khai cho I5–I6 với injected source/clock/sleep trong bộ nhớ; không có real transport đạt operational bounds (`_source_loader=None` fail-closed `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`).
  - Offline readiness reports và evidence packaging (`src/asm_ml/data/readiness/`: `coverage.py`, `quality.py`, `evidence.py`, `ReadinessException`) đã được triển khai cho D1–D3 và B5; `real_readiness_eligible` luôn khóa cứng `False` và `selected_provider_id` luôn `None`.
  - Trạng thái xác minh source B1–B6 đã kiểm tra:
    - **B1** (fixed 10-stock / 6-index universe & roles): triển khai tại `strict_daily.py` (`_APPROVED_STOCKS`, `_APPROVED_INDICES`), `readiness/quality.py` (`_STOCKS`, `_INDICES`, `_inventory`), `readiness/coverage.py` và `configs/universe.yaml` (`config/loader.py` và `_provider_symbol_types` giữ kiểm tra cấu trúc tổng quát cho config tests, không thay đổi cố định 16 mã ở strict validation/readiness).
    - **B2** (daily `1d`, `source_resolution`, `resolution_evidence`, 17-part `series_identity`): triển khai tại `strict_daily.py` (`SecurityRecordMetadata`, `series_identity`, `PriceScaleConversionPolicy`, `validate_security_records`), `readiness/quality.py` (`raw_identities`), `readiness/coverage.py` (`canonical_interval="1d"`) và `readiness/evidence.py` (`_accepted_content`).
    - **B3** (strict availability evidence, từ chối sentinel/placeholder): triển khai tại `strict_daily.py` (`_known`, `AVAILABILITY_UNKNOWN`, `AVAILABILITY_EVIDENCE_UNKNOWN`), giữ nguyên `ProviderProvenance` v1 và `daily.py` warning cho tương thích v1. Lưu ý: `quality.py` và `evidence.py` dùng danh sách sentinel hẹp hơn `strict_daily._known` cho các reference/exception ngoài trường availability.
    - **B4** (`VolumeState`: `OBSERVED`, `MISSING`, `UPSTREAM_IMPUTED_ZERO`, `UNKNOWN`): triển khai tại `strict_daily.py` (`VolumeState`, `volume_evidence`), `readiness/quality.py` và `readiness/evidence.py`; raw adapters vẫn chỉ xuất raw v1 chưa có upstream volume-fidelity evidence.
    - **B5** (`ReadinessException`, reviewer, disposition, `acceptance_impact`, scope linkage): triển khai tại `readiness/quality.py` (`_exception_assessment`) và `readiness/coverage.py` (`exception_refs`, `coverage_links`); `build_coverage_report(..., exceptions=None)` giữ tương thích cho `exception_refs` rỗng khi chạy độc lập trong khi `build_quality_report`/`build_evidence_package` gắn `EXCEPTIONS_NOT_REVIEWED`.
    - **B6** (stable numeric contract errors cho oversized ints, NaN, Inf, invalid types): triển khai tại `providers/__init__.py` (`_finite_number`, `RetrievalLimits`, `DailySourcePage`) và numeric parsers ở `daily.py`/`dnse_adapter.py`/`vn_market_data_adapter.py` (lưu ý `evidence.py:_typed` chuyển `int` qua `str()` nên integer >4300 chữ số đưa thẳng vào `canonical_json` sẽ gặp `ValueError` ngoài nhóm `(RecursionError, OverflowError)` đã bắt).
  - Factory gate của workflow kiểm configured authorization assertions; không xác minh nội dung permission hoặc sandbox mọi Python import.
  - Empty AVAILABLE, HTTP 200, is_valid=True, accepted rows hoặc smoke thành công không đủ readiness.
  - Controls của legacy DNSE HTTP client không tự áp dụng cho selectable package source.
  - Các tiêu chí B1–B6, I1–I6 và D1–D3 mới chỉ được kiểm thử bằng **offline synthetic tests** (báo cáo regression trước đó: **957 passed, 0 failed, 0 skipped, exit code 0** — đây là kết quả được báo cáo trước đó, không phải test vừa chạy lại). Các blockers **B7** và **B9–B12** đối với dữ liệu/nguồn thật vẫn chưa giải quyết.
  - Không mở rộng task thành production ingestion/storage, API/MCP, EDA, feature/label generation hoặc model.

  ## 2. Vocabulary và nguyên tắc evidence

  | Giá trị | Ý nghĩa |
  |---|---|
  | PASS | Tiêu chí cụ thể có kết quả và evidence phù hợp scope được duyệt |
  | PARTIAL | Chỉ có một phần contract/code/evidence; chưa đủ nghiệm thu |
  | FAIL | Có vi phạm hoặc thiếu implementation đã xác định |
  | UNKNOWN | Giá trị/fact chưa biết; không tự điền |
  | NOT_VERIFIABLE | Evidence được phép chưa đủ xác minh; không khẳng định nguồn thiếu capability |
  | OWNER_DECISION_REQUIRED | Cần Owner chốt convention/policy/quyền thực hiện |

  Tách transport outcome, structural validity, per-series coverage/quality/temporal và final acceptance. Đây là vocabulary báo cáo, không đổi enums runtime. Evidence reference phải có identity, nguồn phát hành, scope, version/hiệu lực khi có và reviewer/disposition. Reference không rỗng không chứng minh nội dung đúng. Public endpoint, package license hoặc HTTP 200 không phải market-data permission.

  ## 3. A — Historical coverage

  ### 3.1. Đầu vào chưa được xác lập

  | Trường | Trạng thái hiện tại | Điều kiện xác lập |
  |---|---|---|
  | assessment_as_of_utc (A) | UNKNOWN | Instant timezone-aware thật, đóng băng cho assessment được duyệt |
  | calendar_id/version/evidence_i | UNKNOWN | Calendar có thẩm quyền của instrument/exchange đã xác minh |
  | completion/finalization rule | OWNER_DECISION_REQUIRED | Bằng chứng phiên đã đóng và daily bar đã hoàn tất; không dùng max(response.date) |
  | latest_completed_session_i, L_i(A) | NOT_VERIFIABLE | Phiên cuối hoàn tất tại A theo calendar/rule; không phụ thuộc provider có trả đủ rows |
  | start_date S và end_date E cụ thể | UNKNOWN | Chỉ xác lập sau khi convention và đầu vào được duyệt |

  Exchange close, candle finality và data availability là ba fact khác nhau. Session đóng nhưng thiếu finality/availability evidence vẫn có blocker; không tự nhận bar final.

  ### 3.2. WINDOW-P1 — quy ước đề xuất, OWNER_DECISION_REQUIRED

  1. Dùng một requested market-date interval đóng hai đầu [S,E] cho 16 instruments.
  2. E là market date lớn nhất trong 16 giá trị L_i(A), sau khi calendars/completion rules được xác minh. Không dùng ngày soạn, smoke dates, đồng hồ máy hoặc ngày cuối provider trả về để tự điền E.
  3. S là ngày kỷ niệm lùi đúng 5 năm dân sự từ E. Nếu E là 29/02 và năm đích không có ngày này, leap_anniversary_rule phải được Owner chốt; không tự chọn 28/02 hoặc 01/03. Khi chưa chốt, S vẫn UNKNOWN.
  4. Expected_i là tập phiên theo authoritative calendar_i thuộc [S,E], đã hoàn tất tại A theo rule được duyệt. Giữ calendar gốc và mọi disposition về session status.
  5. first_expected_i=min(Expected_i), last_expected_i=max(Expected_i); phải chứng minh last_expected_i=L_i(A). Ngày đầu sau S do lịch nghỉ hợp lệ không rút ngắn requested span.
  6. Khác venue calendars có thể tạo first/last expected khác nhau; không ép chung tập phiên.
  7. Thiếu observed tail so với L_i(A) là stale/incomplete; không lùi E về ngày nguồn có dữ liệu để tạo PASS.
  8. Không dùng 5×365 ngày, fixed row count, weekdays hoặc rows trả về làm calendar. 5 năm là ranh giới lịch; coverage/continuity/horizon tính theo trading sessions thực.

  WINDOW-P1 chưa được phê duyệt. Convention khác cần decision/version mới; không âm thầm nới 5 năm/16 instruments. Không có S/E thực nào được tạo trong task này.

  ### 3.3. Coverage report riêng cho từng instrument

  Bắt buộc có canonical/source symbol, type/exchange/provider/service/mapping version; requested S/E và query thực; first/last expected; first/last raw observed và accepted; expected/raw/distinct-observed/accepted/quarantined counts; missing raw và missing accepted sessions; extra/non-trading/out-of-window dates; duplicates/order; chunks/pages/terminal evidence/caps/partial flags; gap categories/exception evidence; freshness; decision.

  coverage_raw và coverage_accepted dùng mẫu số Expected_i đã được chứng minh, không rỗng; không làm tròn để che thiếu phiên. Có đúng 16 dòng và totals reconcile với quality report/manifest. Raw-present nhưng quarantined không được tính accepted coverage.

  Acceptance đề xuất: requested span đủ 5 năm theo convention đã duyệt; calendar/evidence hợp lệ; accepted coverage=100% expected sessions; không missing/extra/duplicate/truncation chưa giải quyết; metadata, quality, temporal và provenance đạt. Trạng thái instrument đặc biệt cần rule/evidence rõ và báo riêng tác động đến yêu cầu 5 năm.

  ### 3.4. Exceptions không phải waiver

  Mỗi exception có instrument, ngày/phạm vi, loại, evidence, rule/version, disposition/reviewer và acceptance impact. Phân biệt holiday/market closure, suspension, late listing/delisting, provider outage, invalid row và missing response.

  Không xóa phiên khỏi mẫu số vì nguồn thiếu dữ liệu. Báo calendar gốc, expected-set derivation và mọi thay đổi có evidence. Late listing hoặc nguồn chỉ có lịch sử ngắn hơn vẫn không đủ 5 năm dù có note. Không tự rút window, thay mã, forward-fill, chế volume/OHLC hoặc thêm synthetic rows.

  ## 4. B — Instrument mapping và checklist 16 mã

  Đây là checklist yêu cầu, không phải verified mapping. Interval yêu cầu 1d; source resolution/semantics còn phải được chứng minh. UNKNOWN alias không có nghĩa source symbol bằng canonical.

  | Canonical | Type đã chốt | Vai trò | Source symbol/alias | Exchange | Mapping status |
  |---|---|---|---|---|---|
  | VIC | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | VHM | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | VCB | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | BID | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | CTG | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | TCB | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | VPB | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | MBB | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | HPG | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | GAS | STOCK | prediction_target | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | VNINDEX | INDEX | market_context | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | VN30 | INDEX | market_context | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | VN100 | INDEX | market_context | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | HNXINDEX | INDEX | market_context | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | HNX30 | INDEX | market_context | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |
  | HNXUPCOMINDEX | INDEX | market_context | UNKNOWN | UNKNOWN | NOT_VERIFIABLE |

  Mỗi dòng cần provider/service identity, source symbol/type, exchange evidence, source daily resolution→1d mapping, timezone, mapping evidence/version/effective period và verification disposition. Các candidate aliases HNX/UPCOM trong tài liệu trước không tự trở thành verified mappings.

  Checklist áp dụng độc lập cho từng dòng, không chỉ aggregate:

  - [ ] Mapping/type/exchange/interval có evidence.
  - [ ] STOCK currency/scale/volume unit hoặc INDEX point/volume semantics có evidence.
  - [ ] Adjustment/corporate-action/vintage policy rõ.
  - [ ] Requested/observed five-year coverage report đầy đủ và đạt.
  - [ ] Calendar, missing/extra sessions, quality và alignment đạt.
  - [ ] Provenance/availability/finality/freshness/cutoff evidence đạt.
  - [ ] Evidence references được review và Owner disposition được ghi.

  Thiếu một instrument hoặc required evidence thì dataset không đạt. Đủ count16 nhưng sai symbol/role cũng không đạt.

  ## 5. C — Normalization và units

  | Nội dung | STOCK | INDEX |
  |---|---|---|
  | Identity | Canonical/type/exchange và evidence bắt buộc | Cùng yêu cầu; không coi index là stock |
  | Currency | ISO-4217 alpha-3 có evidence; không tự mặc định VND | Contract v2 hiện yêu cầu null; points không phải tiền tệ |
  | Price unit/scale | Sourced scale; conversion phải có approved rule/version | Index points/scale có evidence; không tự rescale |
  | Volume | Hữu hạn, không âm; unit/meaning có evidence | Xác minh index volume semantics; không tự áp stock units hoặc điền0 |
  | OHLC | Decimal hữu hạn, dương và cùng basis/unit | Cùng kiểm tra số học với point semantics |
  | Adjustment | Raw/unadjusted/adjusted basis/version có evidence | Index methodology/revision phù hợp, không tự áp stock adjustment |
  | Unknown | Giữ unknown/null ở raw; block acceptance nếu required fact | Null currency đúng contract không thay evidence point/volume units |

  Bảo toàn provider_id/name, source record/symbol identity, raw reference, original values/missingness, request/run và mapping/normalization version. source_record_id do adapter dựng không tự chứng minh provider cấp raw ID ổn định. Không đổi nhãn nguồn, fill OHLC từ Close, đổi missing volume thành0 hoặc ngầm upgrade v1.

  Conversion chỉ theo approved rule/evidence, giữ raw bất biến và lineage của derived output. V1 compatibility giữ behavior/shape ở boundary v1; default VND của v1 không chứng minh source currency và không hạ chuẩn v2.

  Series identity tối thiểu: provider/service, canonical/source instrument, exchange, interval, currency/unit/scale, adjustment basis/version, mapping/normalization version và vintage/run. Không nối các đoạn khác identity thành một series accepted.

  ## 6. D — Data quality

  | ID | Kiểm tra | Acceptance/handling đề xuất |
  |---|---|---|
  | Q01 | Missing/null required fields | Reject/quarantine có field/reason; optional null đúng contract; không fill |
  | Q02 | Finite/positive numbers | Reject boolean/nonnumeric/NaN/+Inf/-Inf; OHLC>0 |
  | Q03 | OHLC consistency | low≤open≤high và low≤close≤high; không tự sửa |
  | Q04 | Volume | Finite, ≥0; phân biệt genuine0/null/upstream-imputed0; thiếu fidelity evidence vẫn block |
  | Q05 | Duplicates/conflicting sources | Logical session key trong series và competing source/date phải được báo; giữ mọi input; không tùy chọn một bản |
  | Q06 | Ordering | Kiểm trên input gốc theo series; không sort raw để che lỗi |
  | Q07 | Missing/extra sessions | So với Expected_i kể cả instrument vắng hoàn toàn; báo ngoài window/calendar |
  | Q08 | Incomplete candle | Không accepted in-progress/unfinalized daily Close; thiếu finality evidence block |
  | Q09 | Cross-instrument alignment | Join canonical session/date/cutoff đã duyệt; không row-position join, không mặc định chung calendar/ffill |
  | Q10 | Mixed provider/units/basis/vintage | Block mix chưa được duyệt; không average/rescale/precedence/fallback |
  | Q11 | Corporate actions/revisions | Evidence về coverage/methodology/effective dates/factors khi transformation cần; original/revised vintages tách được |
  | Q12 | Truncation/completeness | Terminal/pagination/budget evidence; chạm cap hoặc partial không thành complete vì HTTP200 |

  Price jump không phải bằng chứng split/dividend để tự tạo factor. Nếu policy dùng unadjusted prices trực tiếp, không bắt tạo factor không tồn tại; vẫn cần basis/revision evidence. Restated history hôm nay không tự là historical point-in-time vintage.

  Quality report reconcile raw/accepted/quarantined theo instrument/rule; issue count có thể lớn hơn row count. Invalid raw row không đóng accepted-session gap. Mọi exception cần disposition. Ngưỡng đề xuất: zero unresolved errors trong accepted dataset, zero unexplained missing/extra/duplicates, 100% required metadata/evidence. Tolerance khác là OWNER_DECISION_REQUIRED.

  ## 7. E — Temporal eligibility

  | Khái niệm | Định nghĩa |
  |---|---|
  | trading_date | Ngày phiên local, không phải retrieval date |
  | retrieved_at | Retrieval instant thật, aware; phải ghi semantics request-start/response-received nếu khác, không gọi là exact arrival khi chưa đo |
  | available_at | Eligibility instant có basis/evidence; chưa biết giữ null/UNKNOWN |
  | L_i(A) | Phiên cuối hoàn tất tại A theo authoritative calendar/rule |
  | assessment_as_of_utc | Cutoff đóng băng của readiness assessment, hiện UNKNOWN |
  | prediction_as_of | Cutoff use case dự báo/backtest được duyệt sau; không đồng nghĩa retrieval/assessment |
  | finality/publication/vintage | Facts/evidence riêng; daily date không tự tạo publication time |

  1. Instants phải aware và serialize UTC; giữ session date và declared market semantics, không lấy host timezone.
  2. Không suy availability từ retrieval, market close, filename, daily date hoặc constant hour.
  3. Có available_at phải có availability_basis/evidence đúng record/series/vintage. Nonempty string chỉ là structural check.
  4. Tại prediction_as_of: availability đã chứng minh ≤cutoff, bar final và vintage phù hợp; equality chỉ qua riêng rule availability.
  5. Giữ observed-data policy hiện tại: as_of_market_date được caller quy đổi đúng; trading_date≤as_of_market_date, retrieved_at≤as_of, available_at≤as_of nếu biết.
  6. Late backfill không tự vượt historical cutoff bằng available_at cũ. Alternative PIT policy cần evidence/Owner approval riêng; không relax runtime trong task này.
  7. Unknown availability/vintage vẫn là temporal blocker khi eligibility cần được chứng minh, dù structural validator chỉ warning.
  8. Freshness theo expected last session/finality và latency rule được duyệt, không chỉ age từ retrieval. Threshold/grace hiện OWNER_DECISION_REQUIRED. Nghỉ phiên đúng calendar không tự stale; missing tail không tự bỏ qua.

  ## 8. F — Evidence package

  Đây là logical field design, không tạo dataset, evidence directory, kết quả market validation hoặc storage adapter trong task này.

  | Nhóm | Nội dung tối thiểu |
  |---|---|
  | Identity | evidence_package_id, assessment_id, retrieval_run_id, spec version, evidence_class, real_readiness_eligible, actual assessment/review timestamps |
  | Permission | Provider/service/access route; issuer/document/version/scope/hiệu lực; ML research, retrieval/processing/retention/sharing/re-retrieval rights; Owner authorization ref |
  | Instruments | Đủ16 mapping/type/role/exchange/interval/evidence/version; STOCK/INDEX unit/scale/currency/volume semantics |
  | Window/calendar | Approved convention, S/E/L_i(A), first/last expected, calendar identity/version/provenance, exceptions/expected-set derivation |
  | Requests | Actual parameters/chunks/pages/budgets, retrieval/finality/completion instants và semantics, terminal/partial status; không secrets |
  | Observed | First/last raw/accepted, counts/session sets, gaps/extra/duplicates/order, raw→normalized lineage |
  | Validation | Rule/policy versions/results, quarantine reasons/counts, alignment, adjustment/corporate actions/vintage, temporal/freshness checks |
  | Software | Repo commit, adapter/package version và source commit, runtime/config/schema/mapping/normalization versions hoặc digests |
  | Reproducibility | Permitted payload/reference identities, content/config/manifest binding và canonicalization; revision/re-download/retention limits |
  | Decision | Known exceptions/unresolved blockers, evidence verification outcome, reviewer/disposition, Owner acceptance status/ref/time/scope |

  Reference phải đúng scope và được review nội dung/hiệu lực; giả/expired/mismatched hoặc chỉ candidate metadata thì NOT_VERIFIABLE. Provenance record nối được query/run/source/version. Nếu không được lưu raw, cần Owner duyệt traceability trong quyền cho phép; không hứa bit-for-bit reproduction. Hạn chế làm tiêu chí không chứng minh được phải thành blocker.

  Digest design đề xuất: canonical accepted records có unique keys, explicit Decimal/plain numeric representation, UTC instants/null/type/units; sort trên bản dẫn xuất không sửa raw. Dataset content digest tách run/time volatile; manifest binding bao content/config/policy/evidence. Ordering/duplicate checks vẫn độc lập, canonicalization không xóa evidence lỗi. Chỉ hash synthetic hoặc material được phép ở task sau, tuyệt đối không hash protected data.

  Không chứa credentials/tokens/signatures/raw secret-bearing diagnostics. Không chỉ định lưu market payload tại data/raw, data/processed, data/forecast, data/news, results. Vị trí/retention sau này phải được duyệt riêng; Test Firewall không đổi.

  ## 9. Aggregate acceptance checklist

  - [ ] Owner duyệt specification/conventions và verification plan riêng.
  - [ ] Permission/use/retention evidence hợp lệ; Owner authorization rõ.
  - [ ] Exact provider/service/access route đúng scope; không fallback.
  - [ ] Đủ16 mapping và required units/adjustment facts đã xác minh.
  - [ ] Calendar/completion/window có authority/evidence.
  - [ ] 16/16 reports đáp ứng5 năm và latest expected sessions.
  - [ ] Quality/alignment/provenance/temporal đều đạt.
  - [ ] Không unresolved truncation/required-evidence warning/exception/count mismatch.
  - [ ] Evidence package version-bound, limitations đã review.
  - [ ] Owner acceptance có ref/time/scope sau mọi mandatory criterion đạt.

  Thiếu mandatory item hoặc UNKNOWN/NOT_VERIFIABLE/OWNER_DECISION_REQUIRED ảnh hưởng tiêu chí thì NOT_READY. Không lấy average/đa số symbol pass/len(accepted)>0 làm acceptance. Source authorization không phải dataset acceptance; sign-off không tự thay evidence thiếu.

  Synthetic evidence luôn evidence_class=synthetic, real_readiness_eligible=false. Offline success không đổi provider thật, trạng thái dự án hoặc giải phóng Phase2.

  ## 10. Offline test design — 41 cases (đã triển khai synthetic offline trong `tests/`)

> **Cập nhật trạng thái kiểm thử:** Các nhóm I1–I6, D1–D3 và B1–B6 hiện đã được cài đặt thành offline synthetic tests trong `tests/unit/test_strict_daily.py`, `tests/unit/test_provider_controls.py`, `tests/contract/test_offline_security_workflow.py`, `tests/unit/test_data_readiness_reports.py`, `tests/unit/test_readiness_evidence.py`, `tests/unit/test_price_scale_conversion.py`, `tests/unit/test_offline_gap_boundaries.py`, `tests/unit/test_exceptions.py` và `tests/unit/test_numeric_bounds.py`. Báo cáo offline regression trước đó ghi nhận **957 passed, 0 failed, 0 skipped (exit code 0)** (không phải kết quả chạy lại trong lượt đồng bộ tài liệu B8). Mọi case chỉ chứng minh logic phần mềm với synthetic fixtures/doubles; dữ liệu thật, quyền thật và blockers B7, B9–B12 vẫn `NOT_VERIFIABLE` / chưa giải quyết.

  ### 10.1. Fixtures và cách đọc

  - U là exact16 symbols/roles ở mục4; T là ba ngày synthetic khai tường minh:2026-11-27,2026-11-30,2026-12-01. Không khẳng định calendar thật.
  - R là open100/high110/low90/close105/volume10; fake venue SYNTH_VENUE_A và synthetic-only evidence refs.
  - Inject fake source loader/source/transport/clock/sleep/calendar/evidence resolver; fail ngay nếu real network, credential/environment lookup, protected-path I/O hoặc repository write.
  - Positive authorization fixtures chỉ ở bộ nhớ với fake dependencies, không đổi provider config thật/import nguồn thật. Không cần credential values, kể cả mẫu.
  - Case PASS khi mọi expected result/assertion đúng; expected REJECT/BLOCK là test success. PASS test không phải Data Readiness PASS.
  - Budgets/conventions/instants trong fixtures không thành production defaults. Task này không viết hoặc chạy tests/temp fixtures.

  | Mã ranh giới | Evidence thật synthetic không thay được |
  |---|---|
  | R1 | Owner authorization, actual access/use/retention permission, provider/service/access-mode identity |
  | R2 | Actual mapping/calendar và đủ16/five-year coverage |
  | R3 | Actual units/scale, adjustment/corporate actions, revision/vintage |
  | R4 | Actual timestamp/availability/finality/freshness semantics |
  | R5 | Upstream operational/completeness controls, missingness/filtering fidelity |
  | R6 | Real run/dataset/evidence package và Owner review |

  Mọi dòng kiểm logic offline bằng doubles; cột cuối nêu evidence thực vẫn cần. Proposed cases không khẳng định runtime hiện tại đạt.

  ### 10.2. I1 — Normalization v2 và compatibility v1: 6 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | I1-01 | HPG STOCK, fake exchange/evidence, VND/scale/unit và R | V2 structural pass trong fixture | PASS khi exact identity/units/provenance giữ nguyên, không guessed fields | Offline; R2,R3 |
  | I1-02 | VN30 INDEX, point evidence; currency=null/VND | Null qua rule; VND reject | PASS khi index không tự nhận stock currency | Offline; R2,R3 |
  | I1-03 | Stock/index thiếu exchange/evidence/alias evidence | Required normalization/acceptance block | PASS khi từng thiếu sót có reason, không suy venue/alias | Offline; R2 |
  | I1-04 | Valid v1, valid v2 index, schema99.0.0, stock currencyZZZ | Giữ v1 behavior/shape; v2 riêng; unsupported reject | PASS khi không ngầm upgrade v1/hạ chuẩn v2 | Offline compatibility; R3 |
  | I1-05 | Mapping HPG STOCK nhưng row INDEX; alias chưa mapped | Identity conflict block | PASS khi không tự remap, raw giữ nguyên | Offline; R2 |
  | I1-06 | OHLC="bad", null volume, nested raw metadata | Reject/quarantine, preserve raw | PASS khi values/identity không đổi, không fill/rescale/drop evidence | Offline immutability; R3,R5 |

  ### 10.3. I2 — Universe/calendar/empty: 6 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | I2-01 | U; thiếu/thừa/trùng/sai mã dù count16/sai role | Chỉ exact U/roles qua universe rule | PASS khi report đúng diffs; count alone không đủ | Offline; R2 |
  | I2-02 | U×T; calendar absent/empty/unverified/synthetic | Không real readiness; không suy weekdays/authority | PASS khi thiếu calendar/scope có reason; synthetic chỉ isolated rule | Offline; R2 |
  | I2-03 | Bỏ phiên giữa1 stock, rồi toàn bộ1 index | Missing sessions/symbol block | PASS khi exact omissions kể cả absent instrument; không fabricate | Offline; R2 |
  | I2-04 | Đủ T + ngày ngoài T | Extra session block | PASS khi missing-only loop không bỏ qua extra | Offline; R2 |
  | I2-05 | AVAILABLE zero rows; variant15/16 có rows | Transport có thể AVAILABLE, aggregate block | PASS khi empty/missing symbol rõ, không fallback | Offline; R2,R5 |
  | I2-06 | Duplicate logical key; variant out-of-order | Duplicate/order violations | PASS khi giữ original/quarantine reason, không silent sort/dedup | Offline; R5 |

  ### 10.4. I3 — Series consistency/adjustment: 4 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | I3-01 | R nhưng adjustment unknown/basis evidence thiếu | Raw có thể giữ, readiness block | PASS khi warning không xóa mandatory blocker | Offline; R3 |
  | I3-02 | Mix provider/VND-thousandVND/rawOHLC-adjustedClose/basis/version | Mixed series block, nêu conflicts | PASS khi không average/rescale/precedence/fallback | Offline; R3 |
  | I3-03 | Price jump, segment thiếu action policy/factor nếu transformation cần | Giữ giá, evidence blocker | PASS khi không tự tạo split/dividend/factor | Offline; R3 |
  | I3-04 | Original/revised cùng session; vintages khác/thiếu/overwrite | Revisions traceable, ambiguous mixing block | PASS khi original lineage còn, không coi revised là historical-known | Offline; R3,R6 |

  ### 10.5. I4 — Temporal: 6 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | I4-01 | Naive retrieval/availability/cutoff, malformed offset | Reject timestamps | PASS khi không lấy host timezone | Offline; R4 |
  | I4-02 | 2026-11-30T17:30:00Z, fixture semantics rõ | UTC instant giữ; market date2026-12-01 | PASS khi dùng Asia/Ho_Chi_Minh, không UTC.date() thay phiên | Offline conversion; R4 |
  | I4-03 | Availability null; hoặc có nhưng thiếu basis/evidence | Temporal block/contract reject phù hợp | PASS khi không copy retrieval/fabricate availability | Offline; R4 |
  | I4-04 | Cutoff2026-12-01T09:00Z; availability bằng/sau1microsecond; late retrieval | Equality qua riêng availability; future/late retrieval block | PASS khi các instant/rules tách và không giả backfill PIT | Offline; R4 |
  | I4-05 | Fake clock/calendar đòi T3 final, synthetic grace=0 completed sessions; chỉ T2; variants finalT3/in-progressT3 | Stale/incomplete block; valid-final qua riêng rule | PASS khi đúng injected session/freshness policy, không live clock/response-tail rule hoặc production default | Offline; R2,R4 |
  | I4-06 | Chỉ session date, thiếu publication/finality time | Precision giữ; timing UNKNOWN | PASS khi không thêm midnight/close constant | Offline; R4 |

  ### 10.6. I5 — Operational limits: 5 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | I5-01 | start>end/outside fake scope/ticker lạ/invalid budget | Preflight reject | PASS khi source/transport counters0, không mở request | Offline preflight; R1,R2 |
  | I5-02 | Global cap2, source3; variant2+1 qua2 symbols | Limit error, không silent complete truncate | PASS khi cap toàn batch; không gọi post-return cap là network bound | Offline; R5 |
  | I5-03 | Fake timeout/429/retryable; retry budget2, body cap128bytes với responses128/129bytes, delay budget2s và Retry-After1s/3s | At most3 attempts; 129bytes reject; fake wait1s hợp budget; Retry-After3s vượt budget thì abort, không retry sớm | PASS khi current selected path đúng mọi ngưỡng, safe errors và không real wait/network hoặc mượn legacy test; đây chỉ là fixture budgets | Offline; R5 |
  | I5-04 | Advancing pages; cursor lặp/overlap/outside/partial; synthetic page budget2 và trang3 còn tiếp | Chỉ complete valid sequence qua; vượt page budget phải block trước request3 | PASS khi invalid/partial variants block, không vô hạn/promote partial và request counter≤2 | Offline; R5 |
  | I5-05 | Short success thiếu expected/terminal proof; synthetic duration budget1000ms và injected elapsed1001ms | Coverage/completion kiểm riêng; duration failure explicit tại1001ms | PASS khi bounded-invocation rule báo vượt1000ms, không real wait, và success list/len≤cap không tự chứng minh complete/bounded | Offline; R2,R5 |

  ### 10.7. I6 — Authorization/bypass: 5 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | I6-01 | In-memory selection=null, candidates | Fail before load/fetch/credential lookup | PASS khi loader/source/credential counters0, config thật không đổi | Offline; R1 |
  | I6-02 | Missing/unapproved access/permission/ml_research/evidence/capability/type/interval/credential mode | Mỗi variant fail closed | PASS khi counters0, generic research/flags không bypass | Offline; R1 |
  | I6-03 | Fake authorized snapshot tạo instance; workflow nhận revoked/new config | Workflow từ chối stale authorization, discard/replace instance | PASS khi revoked workflow không fetch; không giả immutable instance tự reload hoặc chống arbitrary mutation | Offline lifecycle design; R1 |
  | I6-04 | Chosen fake empty/unavailable; alternate sẵn nhưng forbidden | Phân biệt outcomes, không fallback | PASS khi alternate loader/source counters0 | Offline; R1,R5 |
  | I6-05 | Unauthorized workflow nhận legacy-provider/direct-fetch hook | Block trước hook.fetch/transport | PASS khi sentinel0; không claim factory sandbox mọi direct import | Offline workflow design; R1/path review |

  ### 10.8. D1 — Coverage reporting: 3 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | D1-01 | U×T accepted đủ, calendar synthetic | Exact16 rows, roles/dates/counts/gaps reconcile | PASS khi kể cả absent/count0 có output, real_readiness_eligible=false | Offline report; R2,R6 |
  | D1-02 | Fake approved[2021-12-01,2026-12-01]; shift/thiếu boundary/1825day shortcut; leapE2024-02-29 chưa rule; khác calendar/ngày biên nghỉ | Convention/span/session-set đúng mới qua isolated rule; unknown leap block; không đòi row ngày nghỉ | PASS khi không rút span/suy weekdays/lùi E vì stale tail, leap chưa chốt ghi OWNER_DECISION_REQUIRED | Offline window; R2/Owner |
  | D1-03 | Chunks phủT; overlap/gap/thiếu symbol; history3năm có exception | Reconcile union/conflicts; history thiếu vẫn block | PASS khi không double-count/bỏ symbol/waive5năm bằng note | Offline; R2,R5,R6 |

  ### 10.9. D2 — Quality/alignment: 3 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | D2-01 | 5raw=2valid+2duplicate+1invalidOHLC | 2accepted+3quarantined, issue counts riêng | PASS khi totals/reasons reconcile, errors vẫn block | Offline; R3,R6 |
  | D2-02 | Missing+extra count bằng; row chỉ rejected; context calendar riêng/available sau cutoff | Set/accepted coverage và eligibility block | PASS khi không row-position join/ffill/count-only, invalid row không đóng gap | Offline; R2,R4,R6 |
  | D2-03 | Missing/null OHLC/volume; NaN/Inf/bool/nonpositive/negativevolume/OHLCsai; genuine0/null/imputed0 | Invalid reject; genuine0 qua riêng numeric; null/imputed0 không tương đương | PASS khi Q01–Q04 có reasons/raw giữ, fake downstream không chứng minh upstream fidelity | Offline validation; R3,R5 |

  ### 10.10. D3 — Evidence/reproducibility: 3 cases

  | ID | Input synthetic | Expected result | Điều kiện test PASS/FAIL | Offline/evidence |
  |---|---|---|---|---|
  | D3-01 | Same accepted content/config, order biểu diễn khác; đổi1price/config/ref | Canonical content digest ổn định; changed binding khác | PASS khi raw ordering/errors độc lập, không mutate/drop evidence/giả timestamp | Offline canonicalization; R6 |
  | D3-02 | Bỏ từng required permission/calendar/mapping/version/window/universe/result/digest; fake/expired/mismatched ref | Completeness/evidence review block đúng mục | PASS khi nonempty ref không thay verification; fake resolver chỉ isolated | Offline structure/decision; R1–R6 |
  | D3-03 | All synthetic pass nhưng thiếu real signoff; reuse sau content/config đổi; synthetic giả real | real_readiness_eligible=false; stale/misclassified block | PASS khi không provider approval/READY/Phase2 release hoặc config thật đổi | Offline safeguards; R1–R6 |

  ## 11. Owner decisions còn chờ

  | ID | Quyết định/evidence | Hiện trạng/impact |
  |---|---|---|
  | OD-01 | Specification/conventions và verification scope riêng | OWNER_DECISION_REQUIRED; chưa cấp quyền implementation/test/retrieval |
  | OD-02 | WINDOW-P1/convention khác, A, leap-day rule | OWNER_DECISION_REQUIRED; S/E cụ thể UNKNOWN |
  | OD-03 | Calendar authority, completion/finality/session exceptions | NOT_VERIFIABLE; expected sessions thật chưa xác lập |
  | OD-04 | Permission, provider/service/access route, retention/reproducibility | NOT_VERIFIABLE; selection vẫn null |
  | OD-05 | Mappings/units/adjustment/corporate actions/vintage | NOT_VERIFIABLE; không mặc định source facts |
  | OD-06 | Availability/PIT/freshness thresholds | OWNER_DECISION_REQUIRED và source evidence; không relax observed-data policy |
  | OD-07 | Duration/page/record/retry/rate budgets, handling location sau này | OWNER_DECISION_REQUIRED; không mượn legacy limits/defaults |
  | OD-08 | Evidence/exception review, rubric/cross-sector, final acceptance | PENDING/NOT_VERIFIABLE; không tự đổi universe/chuyển phase |

  Các fixed decisions Daily/5năm/16 instruments/target/timezones/no fallback không được mở lại chỉ để test/provider pass.

  ## 12. Remediation order và khả năng offline

  1. Owner review specification/conventions và scope riêng.
  2. Triển khai offline v2 strict validation/checkers/evidence/report/controlled workflow và synthetic cases (B1–B6, I1–I6, D1–D3) bằng doubles không cần market data — **đã triển khai trong source/tests offline**.
  3. Song song Owner cung cấp permission/calendar/metadata evidence; không suy thiếu evidence là approval (**B9–B11**).
  4. Xác lập exact source facts/budgets và giải quyết operational bounds cho real provider transport (**B7**, **B10–B11**).
  5. Trước bounded verification phải có permission/Owner authorization; configured states phải trung thực. Nếu workflow chưa cho verify với facts chưa chứng minh, review scope/design thay vì giả capabilities_verified=true để mở gate.
  6. Chỉ authorization riêng mới cho phép provider/coverage/quality evidence collection (**B12**); không thuộc task này.
  7. Reconcile 16/evidence/exceptions và Owner acceptance; còn mandatory blocker thì `NOT_READY`.
  8. Phase 2 vẫn `NO` đến khi Data Readiness đạt và scope tiếp theo được duyệt.

  Offline chứng minh được logic cấu trúc/số học/tập phiên được cung cấp/timezone theo declared semantics/fail-closed/budget/cursor/report/immutability/canonicalization/evidence completeness bằng doubles.

  Synthetic không chứng minh permission thật, mappings/calendar facts, history5năm/market quality, upstream fidelity/operational behavior, historical availability/vintage hoặc Owner approval thật. Không cần xây production storage/ingestion hoặc labels để hoàn thành specification.

  **Blockers thực tế còn mở sau B1–B6:**
  - **B7:** Real provider transport operational bounds remain unresolved.
  - **B9 / B9.2 — cập nhật 2026-12-03:** Documentation review COMPLETE; Owner purpose CONFIRMED (academic research/student project; historical Daily OHLCV cho ML research/model training; commercial use không authorized/assumed). DNSE và Vietcap qua exact chart routes đều có Provider permission NEEDS_PROVIDER_CONFIRMATION; evidence NOT_VERIFIABLE, Runtime gate BLOCKED, B9 closure OPEN. Hai request đã chuẩn bị, chưa gửi; xem [Data Provider Permission Assessment](DATA_PROVIDER_PERMISSION_ASSESSMENT.md). Chỉ xem xét nguồn có permission đủ và vượt technical/data verification; không provider nào được approved/selected và không thay Data Readiness hoặc Phase.
  - **B10:** Actual mapping and source capability for all 16 instruments; exchange and calendar evidence.
  - **B11:** Units, volume semantics, adjustments, corporate actions, vintage and availability evidence.
  - **B12:** Actual five-year dataset coverage, quality and Owner acceptance.

  ## 13. Safety và trạng thái sau task

  - Chỉ tạo Markdown mới khi chưa có tài liệu tương đương, không ghi đè tài liệu cũ.
  - Không sửa production code/tests/configs/architecture/README/reports hiện có hoặc provider selection.
  - Không API/provider, credentials/.env, provider research thay thế hoặc automatic fallback.
  - Không truy cập/list/search/hash/copy data/raw, data/processed, data/forecast, data/news, results.
  - Không tests/Docker/crawler/pipeline/EDA/feature/labels/training/inference hoặc dependency operations.
  - Không stage/commit/push/Git history write. Document read-back không phải test execution.
  - Trong lượt đồng bộ tài liệu B8 (2026-12-03): chỉ cập nhật tài liệu dựa trên kiểm tra source/test hiện có; không sửa production code, tests, configs hoặc provider selection; không chạy lại test suite hoặc live API.

  **Data Readiness `NOT_READY`; Phase 1 `PARTIAL`; Phase 2 `NO`; `selected_provider_id = null`; `real_readiness_eligible = false`; Real dataset acceptance `NOT_VERIFIABLE`.**
