# ASM Machine Learning — ASM Core

Nền tảng Python 3.12 cho bài toán **classification xu hướng giá cổ phiếu trong
phiên giao dịch tiếp theo**. Phiên bản source hiện tại: **0.1.0**.

## Trạng thái và phạm vi — 2026-12-04

Source hiện có cấu hình, versioned data contracts/provenance, validation và
offline Data Readiness, Daily panel/lineage/labels/features, EDA, purged temporal
datasets, bốn Base Models ASM, OOF/meta-model, evaluation/comparison, candidate
registry/acceptance metadata, FastAPI, Streamlit Dashboard và MCP. Phần mềm này
được kiểm chứng bằng synthetic fixtures; việc có code và test offline không
chứng minh quyền dữ liệu, acceptance hoặc khả năng production.

Trạng thái quản trị vẫn là **Phase 1 `PARTIAL`**, **Phase 2 `NO`**, Data Readiness
`NOT_READY`, `selected_provider_id = null`, `real_readiness_eligible = false`,
real dataset acceptance `NOT_VERIFIABLE` và production inference `BLOCKED`.
Không provider nào được chọn hoặc xác minh. Chưa có real-data collection,
real-data acceptance, accepted production model, live inference, News Intelligence
pipeline hay Intraday model. Owner đã cho phép triển khai riêng Daily Data
Pipeline offline của Phase 2; phạm vi, kết quả kiểm thử và giới hạn được
tập trung tại [`docs/PHASE_2_REPORT.md`](docs/PHASE_2_REPORT.md). Quyền này
không mở real-data hoặc production gates. Daily Modeling offline và kết quả
Phase 3 được ghi tại [`docs/PHASE_3_REPORT.md`](docs/PHASE_3_REPORT.md). Xem
[`docs/FINAL_HANDOFF.md`](docs/FINAL_HANDOFF.md) để cài đặt, chạy các offline
interfaces và chuyển tiếp integration boundary; xem
[`docs/PHASE_1_COMPLETION_REPORT.md`](docs/PHASE_1_COMPLETION_REPORT.md) và
[`docs/RUNTIME_VERIFICATION.md`](docs/RUNTIME_VERIFICATION.md) để biết bằng chứng.

## Bài toán ASM đã chốt

- Nhãn 1 khi giá đóng cửa **phiên giao dịch kế tiếp** lớn hơn phiên hiện tại.
- Nhãn 0 khi giá đóng cửa phiên kế tiếp giảm hoặc đứng giá.
- Công thức định nghĩa: target = 1 if next_close > current_close else 0.
- Phiên giao dịch kế tiếp không đồng nghĩa ngày lịch kế tiếp.
- Phiên cuối chưa có giá kế tiếp phải giữ chưa gán nhãn; không gán mặc định 0.
- Không dùng dữ liệu tương lai làm feature. Offline label/feature workflows chỉ
  được kiểm chứng với synthetic fixtures; real-data training/acceptance chưa mở.
- Mục tiêu lịch sử cho ASM: **5 năm**; archive dài hơn không tự động trở thành
  dataset được chấp nhận.

Danh mục dự báo: **VIC, VHM, VCB, BID, CTG, TCB, VPB, MBB, HPG, GAS**.
Danh mục đa ngành vẫn **pending lecturer confirmation**.

Sáu chỉ số bổ trợ: **VNINDEX, VN30, VN100, HNXINDEX, HNX30, HNXUPCOMINDEX**.
Đây là market context, không phải sáu target cổ phiếu.

Danh sách và vai trò được đọc duy nhất từ configs/universe.yaml trong source;
danh sách trong tài liệu chỉ giải thích cấu hình đã được Owner chốt.

## Nguồn dữ liệu

ASM không hard-code Vietstock, Vietcap, SSI FastConnect hoặc một exchange cụ thể. Nguồn hợp lệ là historical securities market data thực từ provider đã xác minh và được phép, đủ coverage và provenance cho bài toán classification đã duyệt. Ngoài DNSE OpenAPI adapter, optional dependency `vn-market-data` v0.4.1 có adapter trực tiếp chọn riêng DNSE/Vietcap; nguồn này chưa được kiểm tra live. Quyền sử dụng, symbol support, exchange mapping, adjustment và coverage 5 năm vẫn chưa xác minh. Smoke test HPG trước đây không phải dataset ASM được nghiệm thu.

`configs/data_sources.yaml` là provider registry schema 2.0.0. Loader hỗ trợ registry v2 và giữ backward compatibility với config v1. Registry ghi riêng DNSE, Vietcap, VNDirect, CafeF và KBS; không provider nào selected/permitted/verified. Package v0.4.1 chỉ có daily OHLCV source adapter cho DNSE và Vietcap; các adapter khác chưa triển khai cho ASM. `selected_provider_id` vẫn null; xem `docs/DATA_SOURCE_POLICY.md` và `docs/VN_MARKET_DATA_INTEGRATION.md`.

Normalized policy contract yêu cầu `trading_date`, `symbol`, `instrument_type`, `exchange`, OHLCV, currency, source, retrieval/availability timestamps, adjustment policy và schema version. Runtime giữ record v1 với `ticker` và thêm `NormalizedDailySecurityRecord` v2; DNSE hiện chỉ trả raw v1 vì exchange/currency/adjustment chưa đủ chứng cứ cho normalized acceptance.

Không chấp nhận synthetic data làm dữ liệu huấn luyện hoặc nghiệm thu. Smoke test thành công chỉ chứng minh request HPG/STOCK/1D giới hạn đã trả dữ liệu và các kiểm tra trên 5 record nhận được đã đạt; không xác minh provider permission, toàn bộ 10 cổ phiếu/6 chỉ số, coverage 5 năm hoặc data acceptance. Xem `docs/PHASE_1_COMPLETION_REPORT.md` và `docs/DATA_SOURCE_POLICY.md` để biết trạng thái hiện hành.

## Cấu trúc source mới

~~~text
configs/                 Bốn cấu hình có schema_version
src/asm_ml/config/       Loader cấu hình tường minh
src/asm_ml/core/         Error types
src/asm_ml/data/
  contracts/             Raw, normalized v1/v2, quality issue, quarantine
  provenance/            Provider identity và timestamp evidence
  providers/             ABC, bounded daily request, provider batch, controlled workflow
  readiness/             Offline synthetic coverage, quality và evidence packaging
  validation/            Validator v1 (daily.py) và strict v2 (strict_daily.py), thuần bộ nhớ
tests/unit/              Synthetic unit tests và isolation-policy tests
tests/contract/          Contract và synthetic-provider tests
tests/conftest.py        Guard trước collection
docs/                    Requirements, contracts, source policy, readiness spec, Phase 1 reports
~~~

Dữ liệu lịch sử giữ nguyên vị trí; không tạo notebooks/reports hoặc module
rỗng chỉ để khớp cây thư mục.

## Cấu hình

Bốn file: configs/project.yaml, configs/universe.yaml,
configs/data_sources.yaml và configs/validation.yaml.

**Định dạng hỗ trợ là JSON-compatible YAML 1.2**: object/list, khóa có dấu
ngoặc kép và boolean kiểu JSON. Đây là cú pháp hợp lệ của YAML 1.2.
Loader dùng json chuẩn Python; không hỗ trợ block YAML, comment YAML, tags,
anchors hoặc arbitrary object construction. Duplicate keys, NaN và schema
version không hỗ trợ bị từ chối. Không có parser YAML tự viết.

Thiết kế này cho phép chạy Phase 1 không cài dependency. PyYAML/Pydantic chỉ
được khai báo trong optional schema-tools cho đánh giá sau; chưa dùng runtime.
Thay parser/schema framework cần test tương thích và phê duyệt phù hợp.

load_config nhận đường dẫn configs rõ ràng; không tự dò root/glob/dataset.
Validator nhận allowlists/policy từ caller, không hard-code ticker trong source.

## Python và dependencies

Mục tiêu: Python **3.12**, ràng buộc >=3.12,<3.13. Runtime foundation chỉ dùng
stdlib. pyproject.toml khai báo:

| Nhóm | Package | Mục đích |
|---|---|---|
| test | pytest >=8,<10 | Unit, contract và offline framework tests |
| analysis | pandas, numpy | Offline panel, features và số học |
| analysis | scikit-learn | Bốn Daily Base Models và OOF/meta workflow trên synthetic inputs |
| analysis | matplotlib, seaborn | EDA/report utilities; không truy cập market data |
| schema-tools, tùy chọn | pydantic, PyYAML | Đánh giá schema/YAML tooling sau |
| api | FastAPI, Pydantic, Starlette, Uvicorn | REST API `/api/v1`; prediction result vẫn blocked |
| dashboard | Streamlit | Offline metadata and software status UI |
| mcp | MCP SDK, Pydantic, Starlette, Uvicorn | Bounded MCP tools over stdio for a trusted local host |
| market-data, tùy chọn | `vn-market-data` v0.4.1, pinned source commit | Daily source adapter riêng cho DNSE/Vietcap; không dùng cache/fallback API |
| build | setuptools >=69,<85 | Đóng gói src layout khi được phép |

Các dependency ở trên là optional extras; môi trường tối thiểu không cài chúng.
Clean install của các extras offline được kiểm tra riêng; xem runbook để biết
chính xác lệnh và giới hạn. `market-data` là VCS pin và được tách riêng: cài
package không cấp quyền provider, không chọn provider và không mở network gate.
Version constraints không phải lockfile và không cam kết tái lập bit-for-bit.
Docker Compose hiện chỉ cung cấp one-shot config check, không triển khai API,
dashboard, provider hoặc model.

## Docker cho Phase 1

Docker Compose chạy một lần để nạp và kiểm tra bốn cấu hình Phase 1. Image dùng
Python 3.12.10 trên Debian Bookworm; runtime chỉ dùng stdlib nên không cài
package dự án. Container chạy read-only, tắt network, không mount thư mục dữ
liệu và không nhận `.env`. `.dockerignore` loại toàn bộ `/data/` (bao gồm Test
Firewall), results, credentials và môi trường cục bộ khỏi build context.

~~~powershell
docker compose config
docker compose build config-check
docker compose run --rm config-check
~~~

Lệnh cuối chạy `load_config('/app/configs')`; exit code 0 chứng minh image đọc và
chấp nhận cấu hình hiện có. Nó không kiểm tra provider, không truy cập market
data và không thay thế kiểm thử unit/contract.

Kết quả nghiệm thu Docker đã được Owner xác nhận: `docker compose config` và
build đều PASS; image `asm_machinelearning-config-check` đã tạo. Container
`asm_machinelearning-config-check-1` chạy xong với `Status=exited`, `ExitCode=0`
và không có lỗi. Đây là one-shot config check; không có API server hay service
chạy nền được triển khai/xác minh.

Để cài các offline software interfaces, xem hướng dẫn PowerShell và môi trường
isolated trong [`docs/FINAL_HANDOFF.md`](docs/FINAL_HANDOFF.md). Ví dụ rút gọn:

~~~powershell
Set-Location E:\ASM_MachineLearning
py -3.12 -m venv .venv-handoff
.\.venv-handoff\Scripts\python.exe -m pip --isolated --require-hashes -r docs\runtime_verification\resolved-requirements.txt
.\.venv-handoff\Scripts\python.exe -m pip --isolated --no-deps --editable .
.\.venv-handoff\Scripts\python.exe -m pip --isolated check
~~~

Không cài `market-data` để chạy offline interfaces. Chỉ cài/khởi chạy provider
adapter sau khi quyền, provider và phạm vi sử dụng được Owner xác nhận. Không
đặt credentials trong source hoặc commit.

## Chạy kiểm thử synthetic an toàn

Regression selection, isolation flags, static checks và kết quả thực tế được
ghi tại [`docs/FINAL_HANDOFF.md`](docs/FINAL_HANDOFF.md). Không chạy pytest trống
hoặc discovery ở repository root; chỉ dùng lệnh đã review trong runbook. Guard
synthetic chặn truy cập data/result paths, recursive discovery, network/DNS,
subprocess và ghi trong repository. Guard này giảm thao tác vô ý, không phải OS
sandbox cho native code. Test Firewall vẫn tuyệt đối; không thử truy cập để kiểm
chứng.

## Roadmap và blockers

1. Xác minh provider access/terms/capability, supported instruments và coverage.
2. Xác minh dữ liệu lịch sử 5 năm theo từng mã, exchange mapping, calendar,
   adjustment/vintage và data acceptance; Owner duyệt nguồn/kế hoạch thu thập.
3. Đối chiếu rubric gốc và xác nhận đa ngành.
4. Chỉ sau Owner approval và việc đóng các data/provider gates mới có thể bắt đầu
   real-data ingestion, acceptance hoặc chuyển governance phase.
5. Offline labels/features/models, OOF/stacking, candidate metadata và
   API/Dashboard/MCP đã có source; production acceptance/inference, News và
   Intraday vẫn chưa được triển khai hoặc kích hoạt.

Không tự chuyển phase từ một test result thành công. Synthetic metrics không
phải kết quả đầu tư hoặc bằng chứng về model performance trên dữ liệu thật.


