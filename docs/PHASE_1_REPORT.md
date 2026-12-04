# Báo cáo Phase 1 — ASM Foundation & Data Contract

**Ngày:** 01/12/2026
**Workspace:** E:\ASM_MachineLearning — xác nhận đây là project root Git hiện hành.
**Trạng thái tại snapshot ban đầu:** **PARTIAL — Phase 1 foundation, Phase 1.2 policy revision và Phase 1.3 DNSE code/config migration đã triển khai; DNSE live smoke chưa chạy tại thời điểm đó.** Snapshot ban đầu được giữ trong mục 1–8; mục 9–11 là các checkpoint lịch sử ngày 02–03/12/2026. Mục 12 cập nhật inventory và hardening ngày 04/12/2026; các câu chưa triển khai labels/features/models/interfaces hoặc transport cũ trong snapshot trước không mô tả source hiện hành. Phase 2 chưa bắt đầu. Mục tiêu history hiện hành là **5 năm**, thay mục tiêu 2–3 năm trong snapshot cũ.

## 1. Phạm vi đã thực hiện

Đã tạo nền tảng source tối thiểu cho classification daily: bốn cấu hình
versioned, loader cấu hình tường minh, data contracts/provenance/provider
boundary, validator thuần bộ nhớ, isolation cho pytest synthetic, dependency
manifest và tài liệu hướng dẫn. Không tạo label-generation, EDA, data split,
model, collector thật, inference, API, dashboard hoặc MCP.

Target trong config giữ đúng binary next-session: 1 khi next_close >
current_close; ngược lại 0. Phiên giao dịch kế tiếp không phải ngày lịch kế
tiếp; phiên cuối chưa có giá tiếp theo là unlabeled. Giữ 10 cổ phiếu và sáu
chỉ số tách vai trò; xác nhận danh mục đa ngành vẫn pending.

Phase 1.2 thay điều kiện Vietstock bắt buộc bằng provider-neutral acceptance: historical securities market data từ provider đã xác minh và được phép, đủ coverage và provenance. Registry `configs/data_sources.yaml` schema 2.0.0 hiện có Vietstock, Vietcap và SSI FastConnect ở vai trò candidate; `selected_provider_id=null`, không provider/exchange bắt buộc, và capability/permission/coverage chưa xác minh. Chưa gọi provider hoặc khai báo API credentials/capability đã tồn tại.

## Phase 1.2 — Data Source Policy Revision

Đã cập nhật trong phạm vi Owner duyệt: policy registry provider-neutral, normalized contract policy target và các yêu cầu/README/report liên quan. `PROJECT_ARCHITECTURE.md` còn ghi quyết định nguồn cũ ở mục 22 và chưa được sửa trong scope này; đây là blocker tài liệu cần Owner duyệt phạm vi đồng bộ riêng.

Provider abstraction hiện có vẫn là `MarketDataProvider` ABC, `DailyMarketRequest`, `ProviderBatch`, `ProviderStatus` và explicit errors; không có real adapter hoặc collector. Loader `src/asm_ml/config/loader.py` và tests v1 không tương thích registry v2 vì strict keys/schema/role assumptions và hard-code nguồn cũ; không sửa source trong Phase 1.2. `docs/DATA_CONTRACT.md` ghi rõ runtime record/provenance vẫn schema 1.0.0, còn 15-field normalized contract là policy target/partial.

**Files modified for Phase 1.2:** `configs/data_sources.yaml`, `docs/DATA_SOURCE_POLICY.md`, `docs/ASM_REQUIREMENTS.md`, `docs/DATA_CONTRACT.md`, `README.md`, `docs/PHASE_1_REPORT.md`. Không tạo adapter, không gọi API, không cài dependency và không thay đổi lịch sử.

## Phase 1.3 — DNSE Provider Integration

- Registry/config loader schema 2.0.0 provider-neutral đã triển khai; legacy config v1 vẫn được hỗ trợ. `selected_provider_id=null`.
- `NormalizedDailySecurityRecord` schema 2.0.0 được bổ sung theo kiểu additive; record v1 không bị nâng version âm thầm. DNSE adapter hiện trả raw v1 vì exchange/currency/adjustment chưa có evidence đủ để tạo normalized accepted record.
- DNSE authentication/client/daily OHLCV adapter code được triển khai. Endpoint-specific signer dùng `X-Aux-Date`; adapter yêu cầu explicit STOCK/INDEX mapping, bounds, timeout, response-size limit, retries hữu hạn, local rate pacing và pagination cap.
- DNSE chỉ ở trạng thái `integration_in_progress`/`unverified`; permission/access, từng symbol, exchange, adjustment và 2–3 năm coverage chưa xác minh. Không đánh dấu provider VERIFIED/permitted.
- Official docs hỗ trợ endpoint `/price/ohlc`, category STOCK/INDEX, interval 1D và schema `t/o/h/l/c/v/nextTime`; tài liệu rate-limit công bố ngưỡng endpoint 50,000/giờ, 100,000/ngày. Đây không phải bằng chứng quyền account hoặc coverage ASM. Index enum dùng `HNX`/`UPCOM` trong khi universe dùng `HNXINDEX`/`HNXUPCOMINDEX`; không remap tự động.
- `DNSE_API_KEY` và `DNSE_API_SECRET` không có trong process environment tại lần kiểm tra. Smoke test không chạy; không có record thật hoặc coverage thực tế nào được lấy.
- Kiểm thử tổng hợp đã chạy sau migration: `py -3.12 -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging -q tests/unit tests/contract` → **213 passed, 0 failed, 0 skipped**. Không bao gồm `tests/integration/test_dnse_api.py`.
- `PROJECT_ARCHITECTURE.md` đã cập nhật policy nguồn và bổ sung ranh giới Phase 1.3. Phase 2 không bắt đầu.

## 2. Files đã tạo

- README.md, pyproject.toml.
- configs/project.yaml, configs/universe.yaml,
  configs/data_sources.yaml, configs/validation.yaml.
- src/asm_ml/config/{__init__.py,loader.py}.
- src/asm_ml/core/{__init__.py,errors.py}.
- src/asm_ml/data/__init__.py và package contracts, provenance, providers,
  validation (src/asm_ml/data/{contracts,provenance,providers,validation}/).
- tests/conftest.py; synthetic unit tests cho config, isolation, provenance,
  validation; contract tests cho data contracts/provider.
- docs/ASM_REQUIREMENTS.md, docs/DATA_CONTRACT.md,
  docs/DATA_SOURCE_POLICY.md, docs/PHASE_1_REPORT.md.

## 3. Files hiện có đã sửa

- .gitignore: các quy tắc dữ liệu được neo ở root (/data/, /results/, /logs/,
  /artifacts/); Test Firewall /data/processed/ vẫn được ghi rõ. Quy tắc cũ
  data/ bỏ qua cả src/asm_ml/data/, khiến source package mới không được Git
  nhận diện. Đã kiểm chứng bằng git check-ignore trên các đường dẫn xác định:
  package source không bị bỏ qua; dữ liệu root và results/ vẫn bị ignore.
- README_SKILLS.md: phân biệt phạm vi gói Skills ban đầu và Phase 1 được
  Owner phê duyệt sau đó.
- PROJECT_ARCHITECTURE.md: bổ sung mục làm rõ ranh giới Phase 1 mới so với
  roadmap lịch sử, bảo toàn các mục tiêu kiến trúc trước đó.

Không có thay đổi source/config trong dữ liệu lịch sử, artifacts, logs hoặc
Test Firewall. Không có Git staging, commit, branch switch hay history change.

## 4. Quyết định cấu hình và dependency

Project config version 0.1.0; Python target 3.12; binary classification;
horizon một phiên; target rule, nhãn 0/1, timezone thị trường
Asia/Ho_Chi_Minh, storage timezone UTC và history target 2–3 năm.

Universe là nguồn duy nhất của danh sách/role: 10 stock targets, sáu market
indices ở vai trò context. Các index không bị coi là ticker mục tiêu.

Bốn file .yaml chứa **JSON-compatible YAML 1.2** và được load qua stdlib
json; loader chỉ đọc bốn tên file tường minh trong thư mục caller chỉ định.
Không có custom YAML parser. Block-style YAML, comments, anchors, tags,
duplicate keys và non-finite JSON constants không được hỗ trợ/chấp nhận.
Timezone target được kiểm tra theo tên đã cấu hình; loader không tạo timestamp.

Runtime contracts dùng stdlib, frozen dataclasses và schema version 1.0.0.
pyproject.toml khai báo Python >=3.12,<3.13, không có runtime dependency
bắt buộc; pytest, analysis libraries và schema tools chỉ là optional extras
với version ranges. Chưa có lockfile và chưa xác nhận tái lập bit-for-bit.
Không cài, nâng cấp hoặc gỡ package.

## 5. Data contracts, provenance và provider

Raw record giữ trường thiếu/sai trong bộ nhớ, bảo toàn thứ tự và không sửa
payload. Normalized daily stock contract dùng Decimal hữu hạn, giá dương,
volume không âm và OHLC nhất quán. Data quality issues có code/severity/
record context; quarantine giữ raw reference và lý do, không ghi file.
Currency stock mặc định VND. Chưa triển khai normalized contract riêng cho
chỉ số thị trường.

Provenance phân biệt provider/source record/retrieval/availability.
retrieved_at phải có timezone; available_at được giữ None khi không biết,
không suy ra từ retrieval. Khi cung cấp availability phải có basis và
evidence; kiểm tra sự hiện diện của evidence không xác minh nội dung evidence.

Provider boundary gồm bounded DailyMarketRequest, ProviderBatch,
ProviderStatus, ABC và errors có mã ổn định. Chỉ fake provider trong tests
dùng synthetic data. Không có adapter thực cho bất kỳ candidate provider nào.

Validator không truy cập filesystem/provider/network. Kiểm tra missing
fields, ticker, date, duplicate/cross-source, volume, OHLC, non-numeric/
non-finite values, provenance, order, explicit expected sessions, provider
status, cutoff và metadata. Không sort, merge, fill, fabricate, xóa record
hoặc ghi quarantine file. Thiếu calendar được cảnh báo; không đoán lịch
phiên theo weekday.

Cutoff timestamp aware yêu cầu caller cung cấp thêm as_of_market_date đã
quy đổi theo timezone thị trường; validation so sánh date-only trading
session với ngày này, còn retrieval/availability với timestamp cutoff.
Validator không tự dùng .date() trên UTC, tự chuyển timezone, hoặc đọc clock.
Đây là policy observed-data bảo thủ; payload lấy sau cutoff bị từ chối dù
caller nêu historical availability. Tests bao gồm biên ngày UTC/Vietnam.

## 6. Test isolation và kiểm thử

tests/conftest.py cài guard trước collection và từ chối chạy nếu chưa tắt
pytest plugin autoload, cache plugin, logging plugin hoặc file-based capture;
chỉ chấp nhận đường dẫn test tường minh trong tests/. Guard chặn truy cập
Python-level đến các vùng dữ liệu/kết quả, repository-root discovery,
recursive scan, path aliases/reparse, network/DNS, subprocess và ghi trong
repository. Fixtures chỉ dùng giá trị synthetic hoặc temporary path ngoài
repository. Guard giảm nguy cơ thao tác vô ý trong test đã review; đây không
phải OS sandbox chống native code.

**Lệnh cuối cùng đã chạy** bằng Python 3.12.10 sẵn có và pytest 9.2.0
đã có trong môi trường, không cài package:

~~~powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
& 'C:\Users\Admin\AppData\Local\Programs\Python\Python312\python.exe' -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging -q tests/unit/test_isolation.py tests/unit/test_config.py tests/unit/test_provenance.py tests/unit/test_validation.py tests/contract/test_contracts.py tests/contract/test_providers.py
~~~

**Kết quả lịch sử trước Phase 1.2:** 179 passed in 2.20s, exit code 0; fail 0, skipped 0. Đây là kết quả của bộ synthetic unit/contract tests với schema/config Phase 1 cũ; không phải bằng chứng registry 2.0.0 tương thích runtime và không chạy lại sau policy update vì loader v1 được biết là không tương thích.
Đây là unit/contract tests synthetic. Không test nào gọi API/provider, đọc
dataset lịch sử hoặc chạy pipeline. Một lần khởi động ban đầu bị guard từ chối
trước collection do pytest logging sink mặc định dùng Windows device path;
đã tắt logging plugin và dùng capture in-memory, giữ nguyên guard strict.

Kiểm tra bổ sung: AST parse thành công 18 Python source/test files; parse
JSON thành công 4 config documents; pyproject.toml parse thành công;
git diff --check scoped đến file được phép trả exit 0. Git phát cảnh báo
CRLF/LF cho các tài liệu hiện có bị sửa, không có whitespace error.

## 7. Test Firewall và vùng dữ liệu

Không đọc, liệt kê, tìm kiếm, hash, sao chép, di chuyển, sửa hoặc xóa nội
dung trong Test Firewall. Không chạy crawler, training, inference, API,
evaluation, project pipeline hoặc SSI call. Không cài dependency và không
tạo bản sao dữ liệu lịch sử. Các lần chạy test bị giới hạn vào sáu file
synthetic trong tests đã nêu.

## 8. Blockers, giới hạn và quyết định cần Owner

1. Chưa có provider nào được xác minh/permitted/selected. Cần xác nhận access/terms/method/capability, instruments/exchanges/intervals, coverage, adjustment, availability và rate limits cho provider được đề xuất.
2. Rubric/README gốc của môn và việc danh mục đa ngành cần giảng viên xác nhận vẫn pending; không còn điều kiện bắt buộc riêng Vietstock.
3. Chưa có lockfile; chưa cài hoặc xác minh dependency extras. Chưa thực
   hiện package build/install. setuptools build backend được khai báo
   nhưng chưa cài từ mạng hoặc thử build.
4. Evidence provenance chỉ được kiểm tra cấu trúc; chưa xác minh tính đúng của evidence, adjustment/vintage, coverage hay quyền nguồn.
5. Không có collector thực, dữ liệu provider được nghiệm thu, label/feature
   generation, EDA, model hoặc evaluation; các phần này ngoài Phase 1.

Vì các mục Owner/provider/environment chưa được quyết định, báo cáo không
đánh dấu Phase 1 COMPLETED ở cấp dự án dù foundation code và test đã
hoàn tất. Owner cần review và phê duyệt các quyết định/phạm vi còn lại trước
khi chuyển phase. **Phase 2 chưa bắt đầu.**

## 9. Cập nhật trạng thái Phase 1 — 2026-12-02

Phần 1–8 giữ lại snapshot trước đó. Trạng thái mới nhất được ghi trong
`docs/PHASE_1_COMPLETION_REPORT.md`: Fix A+B và synthetic test đạt; live DNSE
smoke test hiện đã xác thực thành công HTTP 200 và kiểm tra 5 bản ghi HPG/1D.
Kết quả này không xác minh provider permission, coverage toàn universe, lịch sử
2–3 năm hoặc acceptance dữ liệu. `configs/data_sources.yaml` vẫn để DNSE ở
trạng thái permission/access/verification chưa xác minh.

Owner sau đó xác nhận Docker Engine hoạt động, Compose config và image build
đều PASS, image `asm_machinelearning-config-check` đã tạo. Container
`asm_machinelearning-config-check-1` chạy xong với `Status=exited`, `ExitCode=0`
và error rỗng. Đây là one-shot config check; không có service API chạy nền.
Không có raw API response hay dữ liệu smoke nào được lưu trong repository hoặc
thư mục dữ liệu.

## 10. Kết luận checkpoint 2026-12-02 và acceptance gate

**Foundation implementation: COMPLETE.** Code foundation, Fix A+B, test được
chỉ định, bounded live smoke và Docker config/build/runtime đều có bằng chứng
đạt. Smoke chỉ xác nhận API authentication và các validation trên 5 record
HPG/STOCK/1D.

**Data readiness: NOT READY.** Theo acceptance gate provider-neutral hiện hành,
ASM cần provider được xác minh/permitted cùng coverage/provenance đủ cho bài
toán. DNSE vẫn `unverified`, chưa selected; permission, 10 stock targets, sáu
indices, lịch sử 2–3 năm, exchange mapping và adjustment chưa được xác minh.
Gate này được giữ nguyên; API HTTP 200 không thay thế bằng chứng data readiness.

Vì acceptance gate hiện hành yêu cầu dữ liệu từ provider verified/permitted và
coverage đủ trước khi chọn/nhận dữ liệu ASM, kết luận tổng thể tiếp tục là
`PHASE_1_PARTIAL`. Phase 2 chưa bắt đầu. Xem
`docs/PHASE_1_COMPLETION_REPORT.md` để có bảng trạng thái cuối.

## 11. Cập nhật Phase 1 — Đồng bộ Offline Data Readiness (B1–B6) — 2026-12-03

Các phần 1–10 giữ nguyên snapshot lịch sử tương ứng. Đối chiếu mã nguồn cho phần triển khai offline tiếp theo (`docs/DATA_READINESS_SPECIFICATION.md`) xác nhận:

- **Đã triển khai offline (B1–B6, I1–I6, D1–D3):**
  - `src/asm_ml/data/validation/strict_daily.py`: cố định 10 stocks / 6 indices và roles (B1); `1d` interval, `source_resolution`, `resolution_evidence`, 17-part `series_identity` (B2); strict availability evidence từ chối sentinel/placeholder (B3); `VolumeState` và `volume_evidence` (B4); `PriceScaleConversionPolicy`. Đường v1 (`validation/daily.py`, `NormalizedDailyMarketRecord`, `ProviderProvenance`) giữ nguyên tương thích.
  - `src/asm_ml/data/readiness/{coverage,quality,evidence}.py`: báo cáo coverage/quality 16 mã, `ReadinessException` với reviewer/disposition/`acceptance_impact`/scope linkage (B5), và `build_evidence_package` với `real_readiness_eligible = false` cố định.
  - `src/asm_ml/data/providers/{__init__,vn_market_data_adapter}.py`: `RetrievalLimits`, `DailySourcePage` với `ContractError` ổn định cho oversized ints, `NaN`, `Inf`, invalid types (B6) và `ControlledDailyProvider` (chỉ chạy với injected offline source doubles; real transport bị chặn vì thiếu operational bounds).
- **Bằng chứng kiểm thử được báo cáo trước đó (offline synthetic only):** Regression report trước đó ghi nhận **957 passed, 0 failed, 0 skipped, exit code 0** (không chạy lại trong lượt đồng bộ B8). Mọi yêu cầu B1–B6, I1–I6, D1–D3 chỉ mới được kiểm chứng qua synthetic fixtures/doubles; dữ liệu thật, quyền thật và upstream semantics chưa được chứng minh.
- **Trạng thái bắt buộc giữ nguyên:** Data Readiness `NOT_READY`, Phase 1 `PARTIAL`, Phase 2 `NO`, `selected_provider_id = null`, `real_readiness_eligible = false`, Real dataset acceptance `NOT_VERIFIABLE`.
- **Blockers còn lại:** B7 (real provider transport operational bounds), B9 (provider permission và Owner authorization evidence), B10 (actual mapping/capability cho đủ 16 instruments, exchange và calendar evidence), B11 (units, volume semantics, adjustments, corporate actions, vintage và availability evidence), B12 (actual five-year dataset coverage, quality và Owner acceptance).

## 12. Current offline inventory và Provider Data Integrity Hardening — 2026-12-04

Owner đã duyệt software continuation offline tại mục 28–29 của
`PROJECT_ARCHITECTURE.md`. Source hiện có `asm_ml.data.panel` / `.lineage`,
`asm_ml.features` (technical và six-index Daily context),
`asm_ml.forecasting` (labels, purged datasets, bốn Base Models ASM,
OOF/meta, evaluation/comparison), `asm_ml.research.eda`, candidate/acceptance
review và blocked inference governance/audit. REST, Dashboard và MCP đã có
implementation cùng offline framework verification. Các câu “chưa có” trong
mục 1–10 là lịch sử; không được dùng để kết luận các module này chưa bắt đầu.
Fitting/evaluation trong tests chỉ nhận synthetic inputs; không có real-data
training, accepted model, production inference hoặc phase promotion.

Hardening hiện hành sửa hai parser vendored DNSE/Vietcap và adapter để giữ
raw trước normalization: original body base64/digest, source values/presence/
states, series/bar ordering và parse issues. Không fill missing/invalid volume
bằng zero, sort, bỏ bar lỗi hoặc mặc định scale giá DNSE. Raw date projection
có trace; unknown units/mapping/adjustment/availability không được tự xác nhận.
Validators v1/v2 quarantine `SOURCE_PARSE_REJECTED` / `SOURCE_SCOPE_REJECTED`
với original raw reference. Chỉ explicit strict conversion policy có evidence
mới tạo normalized output và conversion lineage; raw values vẫn bất biến.

Absolute monotonic deadline đi từ outer workflow qua request opening và từng
lần đọc chunk; cancellation/deadline/byte bounds được kiểm tra ở các điểm đọc,
response được cleanup, retry không vượt total deadline. Controlled execution
đòi `open_with_deadline` và deadline-aware `read_chunk`; transport chỉ có idle
timeout hoặc plain callable bị từ chối `PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED`.
Legacy factory mặc định cũng fail closed sau authorization, không gọi unbounded
source; private `_source_loader` chỉ dành cho synthetic compatibility tests.
Không có real transport đã chứng minh hard bound cho blocking read/cleanup;
deadline-aware synthetic doubles chỉ chứng minh orchestration. **B7 vẫn
PARTIAL, real transport verification BLOCKED**, không đánh dấu raw fidelity
toàn hệ thống COMPLETE. Hook synthetic thiếu original-body evidence giữ
`UNKNOWN`/`UNAVAILABLE`.

Số test unique, lệnh thực chạy, focused/full regression, static/pip checks và
file inventory của hardening được tập trung ở mục 13, checkpoint 2026-12-04
của `PHASE_1_COMPLETION_REPORT.md`. Kết quả 957 và các checkpoint cũ phía trên
giữ nguyên phạm vi lịch sử; không cộng focused/full/history hoặc xem một run
trước đó là bằng chứng toàn current tree. `RUNTIME_VERIFICATION.md` lưu các
checkpoint ASGI/AppTest/MCP offline trước đây; đây không phải production
verification.

Data Readiness vẫn `NOT_READY`, Phase 1 `PARTIAL`, Phase 2 `NO`,
`selected_provider_id = null`, `real_readiness_eligible = false`, Real dataset
acceptance `NOT_VERIFIABLE`, production runtime gate `BLOCKED`.
B9 provider permission, B10 actual 16-instrument mapping/capability/calendar,
B11 source semantics/vintage/availability và B12 actual five-year coverage/
quality/Owner acceptance chưa đóng. Không chọn DNSE hoặc Vietcap, không gọi
live API, không truy cập `data/`, `.env` hoặc credentials, không sửa
dependencies hoặc Git staging/history trong lượt hardening.


