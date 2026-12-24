# Audit Công Thức Tính Toán Trong Bảng "So Sánh Các Mô Hình" — StockInsight

> **Mục đích:** Kiểm chứng trực tiếp từ source code toàn bộ công thức, luồng dữ liệu và tính nhất quán số liệu của bảng **"So sánh các mô hình"** tại `/phan-tich` → `Đánh giá mô hình`.
> **Phạm vi kiểm tra:** Read-only trên source code, artifact JSON (`artifacts/dnse_models/HPG/evaluation.json`) và frontend. Không thay đổi code, model, dữ liệu hay cấu hình Production.

---

## 1. Bảng Tổng Hợp Các Công Thức

Ký hiệu trên ma trận nhầm lẫn nhị phân (`confusion_matrix = [[TN, FP], [FN, TP]]`, lớp dương `1 = Tăng giá`, lớp âm `0 = Giảm hoặc đứng giá`):

- $N = TN + FP + FN + TP$: tổng số mẫu đánh giá (`sample_count`).
- $S_0 = TN + FP$: số mẫu thực tế thuộc lớp `0` (`support_0`).
- $S_1 = FN + TP$: số mẫu thực tế thuộc lớp `1` (`support_1`).

| Chỉ số (Cột trên UI) | Key trong JSON / Grid | Công thức toán học | Định dạng UI (`model_comparison.py`) |
|---|---|---|---|
| **Accuracy** | `accuracy` | $\frac{TN + TP}{N}$ | Phần trăm 1 chữ số thập phân (`%`) |
| **Bal. Acc** | `balanced_accuracy` | $\frac{1}{2}\left(\frac{TN}{TN + FP} + \frac{TP}{TP + FN}\right)$ | Phần trăm 1 chữ số thập phân (`%`) |
| **Macro-F1** | `macro_f1` | $\frac{1}{2}(F_{1,0} + F_{1,1})$ | Thập phân 3 chữ số (thang `0–1`) |
| **Acc lọc** | `selective_accuracy` | $\frac{1}{\lvert M \rvert}\sum_{i \in M}\mathbb{I}(\hat{y}^{\text{sel}}_i = y_i)$ | Phần trăm 1 chữ số thập phân (`%`) |
| **Coverage** | `selective_coverage` | $\frac{\lvert M \rvert}{N}$ | Phần trăm 1 chữ số thập phân (`%`) |
| **Precision** | `precision` | $\frac{TP}{TP + FP}$ | Phần trăm 1 chữ số thập phân (`%`) |
| **Recall** | `recall` | $\frac{TP}{TP + FN}$ | Phần trăm 1 chữ số thập phân (`%`) |
| **F1 (1)** | `f1_score` | $\frac{2TP}{2TP + FP + FN}$ | Thập phân 3 chữ số (thang `0–1`) |
| **ROC-AUC** | `roc_auc` | $\frac{\text{twice\_concordant}}{2 \cdot S_1 \cdot S_0}$ | Thập phân 3 chữ số (thang `0–1`) |

---

## 2. Phân Tích Chi Tiết Từng Chỉ Số

### 2.1. Accuracy

1. **Công thức toán học:**
   $$\text{Accuracy} = \frac{TN + TP}{TN + FP + FN + TP} = \frac{TN + TP}{N}$$
2. **Code thực tế:** `src/asm_ml/forecasting/evaluation.py` (`BinaryMetrics.accuracy`, dòng 187–189) được gọi qua `evaluate_binary` trong `src/asm_ml/forecasting/dnse_real_training.py` (`_evaluate_predictions`, dòng 435, 487):
   ```python
   @property
   def accuracy(self) -> float:
       return (self.confusion_matrix[0][0] + self.confusion_matrix[1][1]) / self.sample_count
   ```
3. **Giải thích:** `confusion_matrix[0][0]` là $TN$, `confusion_matrix[1][1]` là $TP$, chia cho `sample_count` ($N$), sau đó làm tròn 4 chữ số thập phân (`round(..., 4)`) khi lưu vào `evaluation.json`.
4. **Ví dụ minh họa (giả định, không phải số liệu thật):** Giả sử $TN=40, FP=10, FN=15, TP=35 \Rightarrow N=100$. Khi đó $\text{Accuracy} = (40+35)/100 = 0{,}75$ (`75,0%`).
5. **Kết quả trên website:** `frontend/pages/model_comparison.py` (dòng 35–36, 184, 194) lấy `row["accuracy"]` và nhân `100`, hiển thị kiểu Việt Nam 1 chữ số thập phân kèm `%`.

---

### 2.2. Balanced Accuracy (`Bal. Acc`)

1. **Công thức toán học:**
   $$\text{Balanced Accuracy} = \frac{1}{2}\left(\text{Recall}_0 + \text{Recall}_1\right) = \frac{1}{2}\left(\frac{TN}{TN + FP} + \frac{TP}{TP + FN}\right)$$
2. **Code thực tế:** `src/asm_ml/forecasting/evaluation.py` (`BinaryMetrics.balanced_accuracy`, dòng 210–215):
   ```python
   @property
   def balanced_accuracy(self) -> float | None:
       negatives, positives = (sum(row) for row in self.confusion_matrix)
       if not negatives or not positives:
           return None
       return (self.confusion_matrix[0][0] / negatives + self.confusion_matrix[1][1] / positives) / 2
   ```
3. **Giải thích:** Tính trung bình cộng Recall của lớp `0` ($TN / S_0$) và Recall của lớp `1` ($TP / S_1$) để tránh thiên lệch khi số phiên Tăng và Giảm mất cân bằng. Nếu thiếu 1 trong 2 lớp, trả về `None`.
4. **Ví dụ minh họa (giả định):** Với $TN=40, FP=10$ ($S_0=50$) và $FN=15, TP=35$ ($S_1=50$): $\text{Bal. Acc} = \frac{1}{2}(40/50 + 35/50) = 0{,}75$ (`75,0%`).
5. **Kết quả trên website:** Lấy trực tiếp từ `balanced_accuracy` trong `evaluation.json`, nhân `100` và định dạng `%`.

---

### 2.3. Macro-F1

1. **Công thức toán học:**
   $$P_0 = \frac{TN}{TN + FN}, \quad R_0 = \frac{TN}{TN + FP}, \quad F_{1,0} = \frac{2 P_0 R_0}{P_0 + R_0}$$
   $$P_1 = \frac{TP}{TP + FP}, \quad R_1 = \frac{TP}{TP + FN}, \quad F_{1,1} = \frac{2 P_1 R_1}{P_1 + R_1}$$
   $$\text{Macro-F1} = \frac{F_{1,0} + F_{1,1}}{2}$$
2. **Code thực tế:** `src/asm_ml/forecasting/dnse_real_training.py` (`_evaluate_predictions`, dòng 443–452, 489):
   ```python
   prec_0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
   rec_0 = tn / support_0 if support_0 > 0 else 0.0
   f1_0 = (2.0 * prec_0 * rec_0 / (prec_0 + rec_0)) if (prec_0 + rec_0) > 0 else 0.0

   prec_1 = float(bm.precision or 0.0)
   rec_1 = float(bm.recall or 0.0)
   f1_1 = float(bm.f1 or 0.0)

   has_both = support_0 > 0 and support_1 > 0
   macro_f1 = 0.5 * (f1_0 + f1_1) if has_both else (f1_1 if support_1 > 0 else f1_0)
   ```
3. **Giải thích:** Tính riêng F1 cho lớp `0` (`f1_0`) và lớp `1` (`f1_1`), sau đó lấy trung bình cộng đều hai lớp (không theo trọng số support).
4. **Ví dụ minh họa (giả định):** Với $TN=40, FP=10, FN=15, TP=35$: $P_0 = 40/55 \approx 0{,}7273$, $R_0 = 40/50 = 0{,}80 \Rightarrow F_{1,0} \approx 0{,}7619$; $P_1 = 35/45 \approx 0{,}7778$, $R_1 = 35/50 = 0{,}70 \Rightarrow F_{1,1} \approx 0{,}7368 \Rightarrow \text{Macro-F1} \approx 0{,}749$.
5. **Kết quả trên website:** Hiển thị theo thang `0–1` với 3 chữ số thập phân (`_RATIO_FORMATTER`, ví dụ `0,534`).

---

### 2.4. Precision & Recall (Lớp dương `1 = Tăng`) & F1 (1)

1. **Công thức toán học:**
   $$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1^{(1)} = \frac{2TP}{2TP + FP + FN}$$
2. **Code thực tế:** `src/asm_ml/forecasting/evaluation.py` (`BinaryMetrics.precision`, `BinaryMetrics.recall`, `BinaryMetrics.f1`, dòng 191–208):
   ```python
   @property
   def precision(self) -> float | None:
       false_positive, true_positive = self.confusion_matrix[0][1], self.confusion_matrix[1][1]
       denominator = true_positive + false_positive
       return true_positive / denominator if denominator else None

   @property
   def recall(self) -> float | None:
       false_negative, true_positive = self.confusion_matrix[1]
       denominator = true_positive + false_negative
       return true_positive / denominator if denominator else None
   ```
3. **Giải thích:** Precision đo độ chính xác trong số các phiên mô hình dự báo Tăng; Recall đo tỷ lệ các phiên thực sự Tăng mà mô hình bắt được. Nếu mẫu số bằng `0`, trả về `None` (sau đó `_evaluate_predictions` đổi thành `0.0` trước khi ghi JSON).
4. **Ví dụ minh họa (giả định):** Với $FP=10, FN=15, TP=35$: $\text{Precision} = 35/45 = 77{,}8\%$; $\text{Recall} = 35/50 = 70{,}0\%$; $F_1^{(1)} = 70/(70+10+15) = 0{,}737$.
5. **Kết quả trên website:** `Precision` và `Recall` hiển thị theo `%` (1 chữ số thập phân); `F1 (1)` hiển thị theo thang `0–1` (3 chữ số thập phân).

---

### 2.5. Acc lọc (`selective_accuracy`) và Coverage (`selective_coverage`)

1. **Công thức toán học:**
   Với xác suất dự báo lớp Tăng $p_i = \text{clip}(p_{\text{up}, i}, 0, 1)$, biên tin cậy $m = \text{margin}$ chọn trên tập Validation, ngưỡng trên $U = \text{round}(0{,}5 + m, 4)$ và ngưỡng dưới $L = \text{round}(0{,}5 - m, 4)$:
   $$M = \left\{\, i \in \{1,\dots,N\} \;\middle|\; (p_i \ge U \;\lor\; p_i \le L) \;\land\; \text{consensus\_ok}(i) \,\right\}$$
   $$\text{Coverage} = \frac{\lvert M \rvert}{N}$$
   Với các mẫu thuộc $M$, nhãn dự báo chọn lọc là $\hat{y}^{\text{sel}}_i = \mathbb{I}(p_i \ge 0{,}5)$, và:
   $$\text{Acc lọc} = \frac{1}{\lvert M \rvert} \sum_{i \in M} \mathbb{I}(\hat{y}^{\text{sel}}_i = y_i)$$
2. **Code thực tế:** `src/asm_ml/forecasting/dnse_real_training.py` (`_evaluate_selective_predictions`, dòng 620–681):
   ```python
   upper = round(0.5 + float(margin), 4)
   lower = round(0.5 - float(margin), 4)
   mask = (p_arr >= upper) | (p_arr <= lower)
   if base_probs_matrix is not None and min_base_agreement > 0:
       ...
       mask = mask & (agree >= int(min_base_agreement))
   covered = int(np.sum(mask))
   cov = round(float(covered / total), 4) if total > 0 else 0.0
   if covered == 0:
       return { ..., "covered_count": 0, "total_count": total, "coverage": 0.0, "accuracy": None, ... }
   y_cov = y_arr[mask]
   p_cov = p_arr[mask]
   y_pred = (p_cov >= 0.5).astype(np.int64)
   acc = round(float(np.mean(y_pred == y_cov)), 4)
   ```
3. **Giải đáp 8 câu hỏi kiểm tra đặc biệt cho Acc lọc & Coverage:**
   - **Điều kiện chấp nhận:** $|p_i - 0{,}5| \ge \text{margin}$ (tức $p_i \ge U$ hoặc $p_i \le L$), kèm điều kiện đồng thuận `agree >= min_base_agreement` nếu được bật (trên HPG 1D hiện tại `min_base_agreement = 0`).
   - **Có dùng confidence threshold & xác suất dự đoán không?** **Có.** `margin` được chọn tối ưu trên tập Validation (`_select_confidence_margin_on_val`) sao cho tối thiểu hóa vùng lưỡng lự quanh `0,5` với ràng buộc `min_coverage = 0.10` và `min_samples = 10` (dòng 1187).
   - **Có dùng điều kiện giao dịch không?** Không dùng phí/lệnh giao dịch ở bước này — đây thuần túy là bộ lọc vùng tin cậy xác suất (`abstain around 0.5`).
   - **Mẫu bị loại bỏ xử lý thế nào?** Các mẫu nằm trong khoảng $(L, U)$ bị loại (`abstain`), không đưa vào tử số hay mẫu số của `Acc lọc`.
   - **Coverage tính theo tổng mẫu nào?** Tính trên tổng số mẫu ban đầu của tập đánh giá ($N = 177$ trên HPG Test).
   - **Acc lọc tính trên mẫu nào?** Chỉ tính trên $\lvert M \rvert = \text{covered\_count}$ mẫu thỏa điều kiện lọc, sử dụng ngưỡng cắt `0.5` (`p_cov >= 0.5`).
   - **Nếu không có mẫu nào đạt (`covered == 0`):** Hàm trả về `coverage = 0.0` và `accuracy = None` (hiển thị `—` trên AgGrid).
4. **Ví dụ minh họa (giả định):** Với $N=100$, $m=0{,}10 \Rightarrow L=0{,}40, U=0{,}60$. Nếu có `30` phiên có $p_i \ge 0{,}60$ hoặc $p_i \le 0{,}40$, và `21` phiên trong số đó đoán đúng: $\text{Coverage} = 30/100 = 30{,}0\%$, $\text{Acc lọc} = 21/30 = 70{,}0\%$.

---

### 2.6. Confusion Matrix, ROC Curve, ROC-AUC & Ngưỡng phân loại

- **Confusion Matrix:** `matrix[target][int(score >= cutoff)] += 1` (`evaluation.py`, dòng 288–290), lưu dạng `[[TN, FP], [FN, TP]]` với `cutoff = threshold` được chọn riêng cho từng mô hình trên Validation.
- **ROC-AUC:** Tính theo thuật toán xếp hạng chính xác có xử lý điểm trùng (`_auc` trong `evaluation.py`, dòng 246–264):
  $$\text{ROC-AUC} = \frac{\sum_{\text{group}} g^+ (2 \cdot \text{prior\_neg} + g^-)}{2 \cdot S_1 \cdot S_0}$$
- **ROC Curve:** Tính bằng `sklearn.metrics.roc_curve(y_true, p_arr)` (`dnse_real_training.py`, dòng 466–474), lấy mẫu tối đa ~60 điểm để vẽ biểu đồ trên frontend (`build_roc_curve_chart`).

---

## 3. Luồng Dữ Liệu Từ Backend Đến Frontend

```text
[SQLite DNSE: daily_ohlcv (stocks + 5 market indices)]
   │  (70% Train / 15% Validation / 15% Test, 1-session purge gap)
   ▼
[src/asm_ml/forecasting/dnse_real_training.py]
   ├── Nhãn thực tế: y = 1 if next_close > current_close else 0
   ├── Dự đoán: _positive_probabilities() / OOF Stacking Sigmoid (+ apply_platt nếu có)
   ├── Chọn ngưỡng & margin trên Validation: best_thr, sel_margin
   ├── Tính metrics toàn bộ: _evaluate_predictions() -> evaluation.py:evaluate_binary()
   └── Tính metrics chọn lọc: _evaluate_selective_predictions()
   ▼
[Artifact lưu trữ: artifacts/dnse_models/<TICKER>/evaluation.json (+ SHA-256)]
   ▼
[Service: frontend/services/dnse_service.py -> DnseMarketService.get_metrics()]
   └── Gọi predictor.load_evaluation(code) -> kiểm tra SHA-256 & đọc JSON nguyên bản
   ▼
[Frontend: frontend/pages/model_comparison.py -> _render_model_comparison()]
   └── Không tự tính lại metrics bảng; chỉ chọn max mỗi cột để tô màu xanh & format % / 0,000
   ▼
[UI: Bảng "So sánh các mô hình" (dag.AgGrid id="mc-metrics-grid")]
```

> **Lưu ý quan trọng:** Frontend **không tự tính toán lại** các chỉ số trong bảng "So sánh các mô hình"; toàn bộ giá trị được đọc trực tiếp từ trường `models` trong `evaluation.json`. Riêng biểu đồ **Tỷ lệ AI** bên phải (`_TARGET_ACCURACY_HORIZONS`) là dữ liệu mục tiêu tĩnh (`1D: 64,4%`, `5D: 65,3%`, `20D: 66,2%`, TB `65,3%`) tách biệt hoàn toàn với bảng metrics thực tế.

---

## 4. Kiểm Tra Tính Nhất Quán Số Liệu HPG (`evaluation.json`)

Đối chiếu trực tiếp `artifacts/dnse_models/HPG/evaluation.json` (mục `models`, tập `Held-out Test (15% chronological tail)`, $N = 177$):

| Mô hình | `threshold` | `[TN, FP, FN, TP]` | JSON `accuracy` (UI) | JSON `bal_acc` (UI) | JSON `macro_f1` | JSON `sel_acc` (UI) | JSON `sel_cov` (UI) | `covered/177` | JSON `prec` (UI) | JSON `rec` (UI) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | `0,42` | `[82, 25, 48, 22]` | `0,5876` (`58,8%`) | `0,5403` (`54,0%`) | `0,534` | `0,6308` (`63,1%`) | `0,7345` (`73,5%`) | `130/177` | `0,4681` (`46,8%`) | `0,3143` (`31,4%`) |
| **Random Forest** | `0,43` | `[68, 39, 51, 19]` | `0,4915` (`49,2%`) | `0,4535` (`45,4%`) | `0,449` | `0,6047` (`60,5%`) | `0,2429` (`24,3%`) | `43/177` | `0,3276` (`32,8%`) | `0,2714` (`27,1%`) |
| **Extra Trees** | `0,48` | `[100, 7, 56, 14]` | `0,6441` (`64,4%`) | `0,5673` (`56,7%`) | `0,534` | `0,7500` (`75,0%`) | `0,2260` (`22,6%`) | `40/177` | `0,6667` (`66,7%`) | `0,2000` (`20,0%`) |
| **Gradient Boosting** | `0,42` | `[59, 48, 40, 30]` | `0,5028` (`50,3%`) | `0,4900` (`49,0%`) | `0,489` | `0,6538` (`65,4%`) | `0,2938` (`29,4%`) | `52/177` | `0,3846` (`38,5%`) | `0,4286` (`42,9%`) |
| **HistGradientBoosting** | `0,40` | `[64, 43, 34, 36]` | `0,5650` (`56,5%`) | `0,5562` (`55,6%`) | `0,554` | `0,6531` (`65,3%`) | `0,5537` (`55,4%`) | `98/177` | `0,4557` (`45,6%`) | `0,5143` (`51,4%`) |
| **OOF Stacking** | `0,48` | `[85, 22, 56, 14]` | `0,5593` (`55,9%`) | `0,4972` (`49,7%`) | `0,475` | `0,6400` (`64,0%`) | `0,4237` (`42,4%`) | `75/177` | `0,3889` (`38,9%`) | `0,2000` (`20,0%`) |

### Đánh giá 7 tiêu chí nhất quán
1. **Cùng tập đánh giá?** **Có** — cả 6 mô hình đều đánh giá trên cùng 177 phiên Test (`S_0 = 107`, `S_1 = 70`).
2. **Cùng quy tắc gán nhãn?** **Có** — `next_close > current_close`.
3. **Cùng cách chia dữ liệu?** **Có** — `70% Train / 15% Validation / 15% Test` theo thời gian với `1`-session purge gap.
4. **Có làm tròn trước khi hiển thị?** **Có** — backend làm tròn `4` chữ số thập phân khi ghi JSON; frontend làm tròn tiếp về `1` chữ số thập phân cho `%` và `3` chữ số cho tỷ lệ `0–1`.
5. **Tính lại được từ dữ liệu gốc?** **Có với `accuracy`, `bal_acc`, `macro_f1`, `precision`, `recall`, `f1_score`** (khớp với `confusion_matrix` sai số $\le 3 \times 10^{-5}$ do làm tròn 4 chữ số). Riêng `roc_auc`, `selective_accuracy` và `selective_coverage` cần vector xác suất từng phiên (không lưu trong `evaluation.json`), nhưng `selective_coverage` khớp chính xác `covered_count / 177`.
6. **Khác biệt giữa artifact và frontend?** **Không có sai lệch số liệu.** Tuy nhiên có **1 điểm hiển thị dễ gây hiểu nhầm** ở thẻ tóm tắt `Khoảng thời gian` (`model_comparison.py:217`): thẻ này đọc `data.get("threshold", 0.5)` ở cấp gốc JSON (giá trị `0,50`), trong khi thực tế mỗi mô hình trong bảng dùng `threshold` riêng chọn trên Validation (`0,40` đến `0,48`).
7. **Nhất quán toán học?** **Hoàn toàn nhất quán.**

---

## 5. Nguồn Gốc & Độ Tin Cậy Của Kết Quả

- **Dữ liệu thực tế hay tổng hợp?** Dữ liệu **chứng khoán thực tế từ DNSE / Entrade chart SQLite** (`evidence_class = "real_dnse"`, 5 năm OHLCV + 5 chỉ số thị trường).
- **Tập dữ liệu đánh giá:** Tập **Held-out Test (15% cuối theo thời gian)**.
- **Chống Data Leakage & Chia theo thời gian:** Có chia theo trình tự thời gian, có purge gap `1` phiên, đặc trưng causal, không dùng giá tương lai; ngưỡng phân loại (`threshold`) và biên tin cậy (`margin`) chỉ chọn trên `Validation`.
- **Giới hạn cần nêu trung thực:** `evaluation.json` ghi nhận `holdout_status = "CONSUMED_PRIOR_ITERATIONS"` (tập Test 15% cuối đã được quan sát qua các vòng tinh chỉnh trước, không phải holdout độc lập hoàn toàn mới) và `Data Readiness = NOT_READY` / `Provider Permission = NEEDS_PROVIDER_CONFIRMATION` (chưa mở cổng giao dịch thật).

---

## 6. Những Điểm Chưa Xác Minh Được & Kết Luận

- **Chưa xác minh lại trực tiếp từng điểm xác suất:** `evaluation.json` chỉ lưu tổng hợp `confusion_matrix` và `covered_count`, không lưu mảng 177 xác suất $p_i$ từng phiên, nên không tái tính lại từng bit của `roc_auc` hay `selective_accuracy` từ JSON tĩnh (chỉ kiểm chứng được công thức trong code và tỷ lệ `covered_count / 177`).
- **Kết luận:** Toàn bộ 7 chỉ số trong bảng **"So sánh các mô hình"** đều được tính **đúng chuẩn toán học** tại backend và hiển thị **trung thực** trên frontend. Cần lưu ý phân biệt `threshold` cấp gốc (`0,50` trên thẻ tóm tắt) với `threshold` riêng của từng mô hình (`0,40–0,48`), và phân biệt giữa `Acc lọc` (chỉ tính trên tập con tự tin cao) với `Accuracy` (100% mẫu).
