# Hướng Dẫn Giải Thích Các Công Thức Đánh Giá Mô Hình Khi Thuyết Trình

> **Mục đích:** Giúp bạn giải thích ngắn gọn, dễ hiểu và chính xác các chỉ số trong bảng **"So sánh các mô hình"** tại trang `/phan-tich` → `Đánh giá mô hình` trước giảng viên.

---

## 1. Bối Cảnh Cần Nói Trước Khi Giải Thích Số Liệu

- Mỗi dòng trong bảng đánh giá **cùng 177 phiên kiểm tra (Test)** của cổ phiếu (ví dụ `HPG`, khung `1D`: dự báo phiên kế tiếp Tăng hay Giảm/đứng giá).
- Hệ thống dùng **dữ liệu chứng khoán thực tế từ DNSE**, chia theo trình tự thời gian `70% Train / 15% Validation / 15% Test`, có khoảng đệm chống rò rỉ dữ liệu (`purge gap`).
- Toàn bộ chỉ số trong bảng được tính sẵn ở backend từ kết quả dự đoán trên tập Test, **frontend chỉ định dạng và tô xanh giá trị tốt nhất từng cột**.

---

## 2. Giải Thích Từng Chỉ Số Bằng Ngôn Ngữ Dễ Hiểu

### 1. Accuracy (Độ chính xác toàn phần)
- **Ý nghĩa:** Trong `100` phiên dự báo, mô hình đoán đúng tổng cộng bao nhiêu phiên (cả đoán đúng Tăng lẫn đoán đúng Giảm).
- **Công thức:** $\text{Accuracy} = \frac{\text{Đoán đúng Tăng} + \text{Đoán đúng Giảm}}{\text{Tổng số phiên}}$.
- **Khi nào dễ bị đánh lừa?** Nếu thị trường có 70% số phiên Giảm, một mô hình lười biếng chỉ đoán "Giảm" cũng đạt 70% Accuracy. Vì vậy cần xem thêm `Bal. Acc` và `Macro-F1`.

### 2. Balanced Accuracy (`Bal. Acc` — Độ chính xác cân bằng)
- **Ý nghĩa:** Lấy trung bình cộng khả năng đoán đúng của **nhóm phiên Tăng** và **nhóm phiên Giảm** (mỗi nhóm chiếm 50% trọng số).
- **Công thức:** $\text{Bal. Acc} = \frac{\text{Tỷ lệ đoán đúng phiên Tăng} + \text{Tỷ lệ đoán đúng phiên Giảm}}{2}$.
- **Điểm nhấn thuyết trình:** Đây là chỉ số chống lệch lớp, được hệ thống ưu tiên dùng để chọn mô hình trên Validation.

### 3. Macro-F1 (Độ cân bằng F1 hai lớp)
- **Ý nghĩa:** Tính điểm $F_1$ (hài hòa giữa độ chắc chắn và độ phủ) riêng cho lớp `Giảm/đứng giá` và lớp `Tăng`, rồi lấy trung bình cộng đều hai lớp (thang `0–1`).
- **Điểm nhấn thuyết trình:** Mô hình có `Macro-F1` cao nghĩa là đoán tốt đều cả 2 chiều Tăng và Giảm, không bỏ rơi lớp nào.

### 4. Precision (Độ chính xác khi báo Tăng)
- **Ý nghĩa:** Trong số các phiên mô hình hô **"Tăng"**, có bao nhiêu phần trăm **thực sự tăng**?
- **Công thức:** $\text{Precision} = \frac{\text{Đoán Tăng và đúng}}{\text{Tổng số lần đoán Tăng}}$.
- **Ví dụ thực tế trên HPG:** Extra Trees có `Precision = 66,7%` (đoán Tăng 21 lần, đúng 14 lần), tức ít báo nhầm tín hiệu mua giả.

### 5. Recall (Độ nhạy / Tỷ lệ bắt sóng Tăng)
- **Ý nghĩa:** Trong tất cả các phiên **thực sự Tăng** của thị trường, mô hình bắt được bao nhiêu phần trăm?
- **Công thức:** $\text{Recall} = \frac{\text{Đoán Tăng và đúng}}{\text{Tổng số phiên thực sự Tăng}}$.
- **Sự đánh đổi với Precision:** Extra Trees báo Tăng rất chắc (`Precision 66,7%`) nhưng quá thận trọng nên chỉ bắt được `20,0%` số phiên Tăng (`Recall 20,0%`). Ngược lại `HistGradientBoosting` bắt được `51,4%` số phiên Tăng (`Recall`).

### 6. Acc lọc (`selective_accuracy`) & Coverage (`selective_coverage`) — Điểm nhấn quan trọng
- **Ý tưởng cốt lõi:** Khi xác suất dự báo nằm lấp lửng quanh `50%` (ví dụ `48%–52%`), mô hình đang "phân vân". Hệ thống đặt một **vùng đệm tin cậy** quanh `0,5` (chọn trên tập Validation):
  - Nếu xác suất **đủ cao** ($\ge 0{,}5 + \text{margin}$) hoặc **đủ thấp** ($\le 0{,}5 - \text{margin}$): **Phát tín hiệu**.
  - Nếu nằm ở vùng giữa: **Bỏ qua (Trung lập / Abstain)**.
- **Coverage:** Tỷ lệ phần trăm số phiên mô hình đủ tự tin để phát tín hiệu trên tổng `177` phiên (ví dụ `HistGradientBoosting` giữ lại `98/177 = 55,4%`).
- **Acc lọc:** Độ chính xác tính **riêng trên các phiên đã qua bộ lọc** (`98` phiên tự tin của `HistGradientBoosting` đạt `65,3%`, cao hơn mức `56,5%` khi đoán cả 100% phiên).
- **Nếu giảng viên hỏi:** *"Tại sao không chỉ nhìn Acc lọc cho cao?"* → Trả lời: *Luôn phải đọc `Acc lọc` đi kèm `Coverage`. Lọc càng gắt thì `Acc lọc` càng dễ tăng nhưng `Coverage` giảm (ít cơ hội giao dịch hơn).*

### 7. Ma trận nhầm lẫn, ROC-AUC & Ngưỡng phân loại
- **Ma trận nhầm lẫn (Confusion Matrix):** Bảng `2×2` đếm trực tiếp 4 ô (`Đoán Giảm đúng`, `Đoán nhầm Tăng`, `Bỏ sót Tăng`, `Đoán Tăng đúng`) — toàn bộ các chỉ số tỷ lệ phía trên đều suy ra từ 4 con số này.
- **ROC-AUC:** Đo khả năng xếp hạng xác suất của mô hình ở mọi ngưỡng (`0,5` là đoán ngẫu nhiên, càng gần `1,0` càng phân biệt tốt giữa phiên Tăng và Giảm).
- **Ngưỡng phân loại:** Mỗi mô hình được chọn ngưỡng tối ưu riêng trên tập Validation (ví dụ `0,40`–`0,48`) thay vì cố định cứng `0,50`, giúp thích ứng tốt hơn với phân phối xác suất từng thuật toán.
