# ASM Machine Learning — ASM Core

Nền tảng Python 3.12 cho bài toán **classification xu hướng giá cổ phiếu trong
phiên giao dịch tiếp theo**. Phiên bản source hiện tại: **0.1.0**.

## Trạng thái và phạm vi

Phase 1 foundation đã triển khai cấu hình, data contracts có version,
provenance, provider interface, validation thuần bộ nhớ, Fix A+B, synthetic
tests và Docker one-shot config check. Một bounded DNSE live smoke test cũng
đã đạt cho HPG/1D. Báo cáo nghiệm thu hiện hành ở
`docs/PHASE_1_COMPLETION_REPORT.md`. Foundation implementation hoàn tất;
overall Phase 1 vẫn `PARTIAL` vì provider permission và data coverage chưa đạt
acceptance gate. Phase 2 chưa bắt đầu.

Chưa có collector thực, EDA, feature engineering, label-generation pipeline,
train/test split, model, inference, registry, API, dashboard hoặc MCP.
Phase 2 chưa bắt đầu. Đây là hướng dẫn mới cho foundation, không phải bản
khôi phục README/rubric gốc của giảng viên.

## Bài toán ASM đã chốt

- Nhãn 1 khi giá đóng cửa **phiên giao dịch kế tiếp** lớn hơn phiên hiện tại.
- Nhãn 0 khi giá đóng cửa phiên kế tiếp giảm hoặc đứng giá.
- Công thức định nghĩa: target = 1 if next_close > current_close else 0.
- Phiên giao dịch kế tiếp không đồng nghĩa ngày lịch kế tiếp.
- Phiên cuối chưa có giá kế tiếp phải giữ chưa gán nhãn; không gán mặc định 0.
- Không dùng dữ liệu tương lai làm feature. Chưa tạo nhãn/feature trong Phase 1.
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
  contracts/             Raw, normalized, quality issue, quarantine
  provenance/            Provider identity và timestamp evidence
  providers/             ABC, bounded daily request và provider batch
  validation/            Validator không filesystem/provider/network
tests/unit/              Synthetic unit tests và isolation-policy tests
tests/contract/          Contract và synthetic-provider tests
tests/conftest.py        Guard trước collection
docs/                    Requirements, contracts, source policy, Phase 1 report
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
| test | pytest >=8,<10 | Unit/contract tests synthetic |
| analysis, phase sau | pandas, numpy | Bảng dữ liệu và số học |
| analysis, phase sau | scikit-learn | Bốn baseline ASM sau phê duyệt |
| analysis, phase sau | matplotlib, seaborn | EDA/báo cáo sau phê duyệt |
| schema-tools, tùy chọn | pydantic, PyYAML | Đánh giá schema/YAML tooling sau |
| market-data, tùy chọn | `vn-market-data` v0.4.1, pinned source commit | Daily source adapter riêng cho DNSE/Vietcap; không dùng cache/fallback API |
| build | setuptools >=69,<85 | Đóng gói src layout khi được phép |

Không có FastAPI, Streamlit, MCP hoặc inference service. Docker Compose chỉ
cung cấp one-shot config check, không phải hạ tầng triển khai model.
Optional extras chưa được dùng triển khai model. `vn-market-data` là VCS pin
và chưa được cài trong task tích hợp. Version ranges không phải lockfile;
chưa kiểm chứng toàn bộ tổ hợp dependency hoặc tái lập bit-for-bit.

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

**Không có lệnh cài đặt nào được chạy trong Phase 1.** Ví dụ sau chỉ là hướng
dẫn khi Owner cho phép tạo môi trường/cài package; không tự chạy:

~~~powershell
Set-Location E:\ASM_MachineLearning
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[market-data,test]"
~~~

Không cần nhóm analysis/schema-tools để chạy foundation. Không tự đổi Python
hoặc virtual environment hiện tại.

## Chạy kiểm thử synthetic an toàn

Trước khi chạy, đọc pyproject.toml, tests/conftest.py và đúng test files.
Chỉ chạy source đã review. Không dùng pytest trống hoặc chọn root.

Lệnh PowerShell sau không cài package; Python được chọn phải đã có pytest:

~~~powershell
Set-Location E:\ASM_MachineLearning
$phase1Names = @(
  'PYTEST_DISABLE_PLUGIN_AUTOLOAD', 'PYTEST_ADDOPTS',
  'PYTEST_PLUGINS', 'PYTHONPATH', 'PYTHONDONTWRITEBYTECODE'
)
$phase1Previous = @{}
foreach ($phase1Name in $phase1Names) {
  $phase1Previous[$phase1Name] = [Environment]::GetEnvironmentVariable($phase1Name, 'Process')
}
try {
  $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
  $env:PYTHONDONTWRITEBYTECODE = '1'
  Remove-Item Env:PYTEST_ADDOPTS,Env:PYTEST_PLUGINS,Env:PYTHONPATH -ErrorAction SilentlyContinue
  py -3.12 -X utf8 -B -m pytest -c pyproject.toml --rootdir=tests --confcutdir=tests --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging -q tests/unit tests/contract
}
finally {
  foreach ($phase1Name in $phase1Names) {
    [Environment]::SetEnvironmentVariable($phase1Name, $phase1Previous[$phase1Name], 'Process')
  }
}
~~~

Pytest cache/logging plugins được tắt, capture dùng memory streams để không
tạo file/cache hoặc mở Windows device log sink. Guard được cài trước collection:
chặn data/results/logs/artifacts,
root dataset discovery, recursive discovery, aliases, network/DNS, subprocess
và ghi trong repository. Fixtures chỉ dùng synthetic nội tuyến hoặc tmp_path
ngoài repository. Cấu hình đã commit là source/config được phép đọc, không
phải market fixture.

Đây là phòng ngừa thao tác vô ý trong Python đã review, không phải OS sandbox
chống native code độc hại. Không dùng test/import/plugin chưa review.
Test Firewall vẫn tuyệt đối; không thử truy cập để chứng minh.

## Roadmap và blockers

1. Xác minh provider access/terms/capability, supported instruments và coverage.
2. Xác minh dữ liệu lịch sử 5 năm theo từng mã, exchange mapping, calendar,
   adjustment/vintage và data acceptance; Owner duyệt nguồn/kế hoạch thu thập.
3. Đối chiếu rubric gốc và xác nhận đa ngành.
4. Chỉ sau Owner review/approval mới bắt đầu Phase 2: ingestion, EDA,
   labels/splits và bốn baseline.
5. OOF/stacking, News, Intraday, registry, API/Dashboard/MCP thuộc phase sau.

Không có lệnh collector/training/inference/evaluation trong foundation.
Không tự chuyển phase từ một test result thành công.


