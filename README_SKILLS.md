# ASM_MachineLearning — Agent Rules & Skills Pack

Bộ tài liệu này bổ sung lớp vận hành cho AI coding agents. Nó không triển khai backend source code.

## Nội dung

- `AGENTS.md`: quy tắc bắt buộc, Test Firewall, Phase 0, kiến trúc, testing và báo cáo.
- `PROJECT_ARCHITECTURE.md`: tài liệu kiến trúc gốc, giữ nội dung đã cung cấp và bổ sung mục 21 về Agent Operating Model & Skills.
- `.agents/skills/`: 8 Skills chi tiết:
  1. `fastapi-backend`
  2. `api-contract-design`
  3. `ml-inference-serving`
  4. `data-validation`
  5. `pytest-engineering`
  6. `backend-security`
  7. `mcp-server-development`
  8. `backend-observability`

## Cách sử dụng

1. Giải nén ZIP vào thư mục repository `E:\ASM_MachineLearning`.
2. Đảm bảo các file `AGENTS.md` và `PROJECT_ARCHITECTURE.md` được đặt tại project root.
3. Giữ nguyên `.agents/skills/` tại project root để Codex nhận diện các repository Skills.
4. Mở repository bằng Codex. Khi tác vụ phù hợp, agent có thể đọc Skill tương ứng.
5. Không bắt đầu triển khai backend cho đến khi Phase 0 audit hoàn tất và Project Owner phê duyệt.

## Quy tắc an toàn nổi bật

`data/processed/` là Test Firewall. Không truy cập, đọc, liệt kê, tìm kiếm, hash, sao chép, sửa, di chuyển hoặc xóa nội dung trong thư mục này. Phase 0 chỉ cho phép audit read-only ngoài vùng bị khóa.

## Phạm vi ban đầu của gói tài liệu

Gói tài liệu hướng dẫn này ban đầu chỉ tạo tài liệu và Skills, không bao gồm backend source code. Phase 1 sau đó được Project Owner phê duyệt riêng để tạo ASM Core foundation có phạm vi giới hạn. Xem README.md và docs/PHASE_1_REPORT.md để biết source/config cụ thể và kết quả đã thực hiện.
