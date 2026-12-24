# Báo Cáo Chi Tiết Công Thức Biểu Đồ "Tổng Hợp Chỉ Số Cao Nhất" — StockInsight

> **Vị trí trên giao diện:** `/phan-tich` → `Đánh giá mô hình` → Biểu đồ cột bên phải (**"Tổng hợp chỉ số cao nhất"**).
> **File source code:** `frontend/pages/model_comparison.py` (`_CHART_METRICS`, `compute_top_7_metrics_summary`, `_render_model_comparison`).

---

## 1. Mục Đích Của Biểu Đồ

Biểu đồ bên phải tổng hợp **giá trị cao nhất đạt được ở mỗi chỉ số** trong bảng **"So sánh các mô hình"** bên trái (trên cả 6 mô hình: Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, OOF Stacking), đồng thời vẽ một đường ngang thể hiện **giá trị trung bình tổng hợp** của các chỉ số đó.

Biểu đồ hoàn toàn **động** (không dùng số liệu hardcode), tự động tính lại mỗi khi người dùng:
- Đổi mã cổ phiếu (`HPG`, `VCB`, `MBB`, ...).
- Đổi kỳ hạn (`1d`, `5d`, `20d`).
- Dữ liệu `evaluation.json` thay đổi.

---

## 2. Nguồn Dữ Liệu Đầu Vào

Dữ liệu đầu vào của biểu đồ được lấy **chung một nguồn** với bảng **"So sánh các mô hình"**:
1. Backend đọc `artifacts/dnse_models/<TICKER>/evaluation.json` (qua `DnseMarketService.get_metrics()` trong `frontend/services/dnse_service.py`).
2. `frontend/pages/model_comparison.py` lấy danh sách `models = data.get("models") or []`.
3. Từ mỗi phần tử `row` trong `models`, hàm `compute_top_7_metrics_summary(models)` chỉ trích xuất **7 cột chỉ số đánh giá**, không đưa cột `Mẫu` hay tên mô hình vào phép tính:
   - `accuracy` (**Accuracy**)
   - `balanced_accuracy` (**Bal. Acc**)
   - `macro_f1` (**Macro-F1**)
   - `selective_accuracy` (**Acc lọc**)
   - `selective_coverage` (**Coverage**)
   - `precision` (**Precision**)
   - `recall` (**Recall**)

---

## 3. Công Thức Toán Học Từng Bước

Gọi $\mathcal{M}$ là tập các mô hình trong bảng (6 mô hình) và $J = \{1, 2, \dots, 7\}$ là 7 chỉ số nêu trên.

### Bước 1: Lấy giá trị lớn nhất của từng cột chỉ số
Với mỗi chỉ số $j \in J$, lọc lấy các giá trị hợp lệ (khác `None`, không phải `NaN`):
$$V_j = \{\, r_{m, j} \mid m \in \mathcal{M},\; r_{m, j} \text{ hợp lệ} \,\}$$

Nếu $V_j \ne \emptyset$, lấy giá trị lớn nhất theo cột:
$$M_j^{\text{ratio}} = \max(V_j) \in [0, 1]$$
Nếu $V_j = \emptyset$, đặt $M_j^{\text{ratio}} = \text{None}$ (không tự điền `0`).

### Bước 2: Chuẩn hóa toàn bộ về cùng thang phần trăm ($0\text{–}100\%$)
Trong `evaluation.json`, cả 7 chỉ số (bao gồm cả `macro_f1`) đều được lưu ở dạng số thập phân thang $0\text{–}1$. Để cùng đơn vị đo trước khi cộng trung bình, mọi chỉ số đều nhân $100$:
$$M_j^{\%} = M_j^{\text{ratio}} \times 100\%$$

### Bước 3: Tính giá trị trung bình tổng hợp
Gọi $J_{\text{valid}} = \{\, j \in J \mid M_j^{\%} \ne \text{None} \,\}$ và $k = \lvert J_{\text{valid}} \rvert$ là số chỉ số có dữ liệu hợp lệ.

- Khi $k = 7$ (đủ cả 7 cột):
  $$\text{Trung bình tổng hợp} = \frac{M_{\text{Accuracy}}^{\%} + M_{\text{Bal. Acc}}^{\%} + M_{\text{Macro-F1}}^{\%} + M_{\text{Acc lọc}}^{\%} + M_{\text{Coverage}}^{\%} + M_{\text{Precision}}^{\%} + M_{\text{Recall}}^{\%}}{7}$$
- Tổng quát khi có cột thiếu dữ liệu ($1 \le k \le 7$):
  $$\text{Trung bình tổng hợp} = \frac{1}{k}\sum_{j \in J_{\text{valid}}} M_j^{\%}$$
- Khi $k = 0$ (không có dữ liệu hợp lệ): không tính trung bình, hiển thị thông báo *"Chưa có dữ liệu chỉ số hợp lệ để vẽ biểu đồ."*

---

## 4. Code Thực Tế Trong Dự Án

Trích từ `frontend/pages/model_comparison.py` (dòng 38–78):

```python
_CHART_METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Bal. Acc"),
    ("macro_f1", "Macro-F1"),
    ("selective_accuracy", "Acc lọc"),
    ("selective_coverage", "Coverage"),
    ("precision", "Precision"),
    ("recall", "Recall"),
)


def compute_top_7_metrics_summary(models: list[dict]) -> dict:
    """Compute max percentage (0-100) for each of the 7 metrics and their mean, ignoring None."""
    items: list[dict] = []
    valid_pcts: list[float] = []
    for key, label in _CHART_METRICS:
        vals: list[float] = []
        for row in models:
            raw = row.get(key)
            if raw is None:
                continue
            try:
                num = float(raw)
            except (TypeError, ValueError):
                continue
            if pd.isna(num):
                continue
            vals.append(num)
        max_ratio = max(vals) if vals else None
        pct = max_ratio * 100.0 if max_ratio is not None else None
        if pct is not None:
            valid_pcts.append(pct)
        items.append({"key": key, "label": label, "ratio": max_ratio, "pct": pct})
    avg_pct = (sum(valid_pcts) / len(valid_pcts)) if valid_pcts else None
    return {
        "items": items,
        "valid_count": len(valid_pcts),
        "avg_pct": avg_pct,
        "avg_ratio": (avg_pct / 100.0) if avg_pct is not None else None,
    }
```

**Giải thích luồng lệnh:**
1. Vòng lặp ngoài duyệt đúng 7 chỉ số trong `_CHART_METRICS`.
2. Vòng lặp trong thu thập mọi giá trị số hợp lệ từ từng mô hình trong `models`, bỏ qua `None` / `NaN` / giá trị lỗi.
3. `max(vals)` chọn đúng giá trị cao nhất cột (tương ứng các ô màu xanh trên bảng bên trái).
4. `pct = max_ratio * 100.0` đưa tất cả về thang phần trăm `0–100%`.
5. `avg_pct = sum(valid_pcts) / len(valid_pcts)` tính trung bình cộng đúng trên số cột hợp lệ.

---

## 5. Ví Dụ Tính Chi Tiết Trên Dữ Liệu Thực Tế Mã `HPG` (Khung `1D`, 177 Phiên)

Từ `artifacts/dnse_models/HPG/evaluation.json`, giá trị cao nhất của từng cột trong bảng **"So sánh các mô hình"** là:

| STT | Chỉ số | Mô hình đạt cao nhất | Giá trị gốc trong JSON | Quy đổi `%` ($M_j^{\%}$) | Hiển thị trên cột |
|---:|---|---|---:|---:|---:|
| 1 | Accuracy | Extra Trees | `0,6441` | `64,41%` | `64,4%` |
| 2 | Bal. Acc | Extra Trees | `0,5673` | `56,73%` | `56,7%` |
| 3 | Macro-F1 | HistGradientBoosting | `0,5538` | `55,38%` | `55,4%` |
| 4 | Acc lọc | Extra Trees | `0,7500` | `75,00%` | `75,0%` |
| 5 | Coverage | Logistic Regression | `0,7345` | `73,45%` | `73,5%` |
| 6 | Precision | Extra Trees | `0,6667` | `66,67%` | `66,7%` |
| 7 | Recall | HistGradientBoosting | `0,5143` | `51,43%` | `51,4%` |

**Tính trung bình tổng hợp:**
$$\text{Tổng 7 giá trị} = 64{,}41 + 56{,}73 + 55{,}38 + 75{,}00 + 73{,}45 + 66{,}67 + 51{,}43 = 443{,}07\%$$
$$\text{Trung bình} = \frac{443{,}07\%}{7} = 63{,}2957\% \approx \mathbf{63{,}3\%}$$

*(Lưu ý: Hệ thống dùng số thực chưa làm tròn `64,41%`, `56,73%`, ... để cộng rồi mới làm tròn kết quả cuối về `63,3%`, giúp tránh sai số tích lũy do làm tròn sớm.)*

---

## 6. Cách Giải Thích Ngắn Gọn Khi Thuyết Trình

> *"Biểu đồ bên phải lấy trực tiếp 7 giá trị cao nhất (các ô màu xanh) từ bảng So sánh các mô hình bên trái, quy đổi tất cả về cùng thang đo 0–100% — kể cả Macro-F1 từ thang 0–1 sang phần trăm — rồi tính trung bình cộng theo công thức chia đều cho 7 chỉ số. Đường nét đứt thể hiện mức trung bình tổng hợp này (với HPG khung 1D là 63,3%). Khi đổi mã cổ phiếu hoặc kỳ hạn, biểu đồ tự động tính lại từ dữ liệu đánh giá thực tế của mã đó."*
