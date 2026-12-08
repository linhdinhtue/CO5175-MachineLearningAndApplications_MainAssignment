# Tổng hợp kết quả thực nghiệm

Nhóm tổng hợp các kết quả thực nghiệm đã lưu để làm mốc đối chiếu khi chạy lại và viết báo cáo. Các bảng dưới đây lấy từ các artifact trong thư mục `results/` và bảng đối chiếu trong [reports/evidence.md](reports/evidence.md). Nhóm trình bày các chỉ số trên tập test (`adult.test`, $N = 16{,}281$) dưới dạng **mean ± std** (`ddof=1`) qua 3 seed (`42`, `2026`, `5175`), với ngưỡng phân loại cố định `0.5`.

---

## 1. Hiệu năng dự đoán trên tập Test (RQ1)

| Mô hình | ROC-AUC | Average Precision | F1 | Balanced Accuracy | Accuracy | Log-Loss |
| --- | --- | --- | --- | --- | --- | --- |
| **Baseline** (Logistic L2, `C=1`) | 0.9033 ± 0.0000 | 0.7580 ± 0.0000 | 0.6561 ± 0.0000 | 0.7639 ± 0.0000 | 0.8523 ± 0.0000 | 0.3205 ± 0.0000 |
| **Logistic L1** (tuned) | 0.9033 ± 0.0002 | 0.7580 ± 0.0002 | 0.6553 ± 0.0008 | 0.7634 ± 0.0005 | 0.8521 ± 0.0003 | 0.3206 ± 0.0002 |
| **Logistic L2** (tuned) | 0.9035 ± 0.0001 | 0.7581 ± 0.0000 | 0.6556 ± 0.0004 | 0.7634 ± 0.0002 | 0.8524 ± 0.0002 | 0.3204 ± 0.0000 |
| **Logistic Elastic Net** (tuned) | 0.9033 ± 0.0000 | 0.7581 ± 0.0000 | 0.6559 ± 0.0000 | 0.7637 ± 0.0000 | 0.8523 ± 0.0000 | 0.3206 ± 0.0000 |
| **GBDT** (tuned) | 0.9270 ± 0.0000 | 0.8248 ± 0.0000 | 0.7068 ± 0.0000 | 0.7952 ± 0.0000 | 0.8730 ± 0.0000 | 0.2782 ± 0.0000 |
| **GBDT extended** *(exploratory)* | 0.9273 ± 0.0000 | 0.8255 ± 0.0000 | 0.7070 ± 0.0002 | 0.7962 ± 0.0002 | 0.8724 ± 0.0001 | 0.2768 ± 0.0000 |
| **EBM GAM** *(1 config)* | 0.9267 ± 0.0002 | 0.8254 ± 0.0003 | 0.7069 ± 0.0012 | 0.7958 ± 0.0008 | 0.8727 ± 0.0005 | 0.2768 ± 0.0003 |
| **EBM GA2M** *(1 config)* | **0.9272 ± 0.0002** | **0.8266 ± 0.0004** | **0.7088 ± 0.0009** | **0.7973 ± 0.0007** | **0.8732 ± 0.0004** | **0.2758 ± 0.0004** |

### So sánh theo cặp với Paired Bootstrap 95% CI (Seed 42, $N_{\text{boot}} = 1{,}000$)

| Cặp so sánh | Δ ROC-AUC (95% CI) | Δ Average Precision (95% CI) | Δ Log-Loss (95% CI) |
| --- | --- | --- | --- |
| `GBDT - Logistic L2` | +0.0234 `[0.0209, 0.0258]` | +0.0667 `[0.0599, 0.0739]` | −0.0422 `[−0.0461, −0.0384]` |
| `EBM GA2M - Logistic L2` | +0.0235 `[0.0211, 0.0258]` | +0.0681 `[0.0611, 0.0752]` | −0.0442 `[−0.0483, −0.0401]` |
| `GBDT - EBM GA2M` | −0.0001 `[−0.0014, 0.0013]` | −0.0015 `[−0.0042, 0.0012]` | +0.0020 `[−0.0004, 0.0043]` |

> **Nhận xét của nhóm:** GBDT và EBM vượt trội rõ rệt so với Logistic Regression (+0.0234 đến +0.0235 ROC-AUC, +0.0667 đến +0.0681 AP, giảm ~0.042–0.044 Log-Loss), với khoảng tin cậy 95% không chứa 0. Khác biệt giữa GBDT và EBM GA2M quá nhỏ nên không có ý nghĩa thống kê.

---

## 2. Siêu tham số tối ưu, Độ phức tạp và Chi phí tính toán

| Mô hình | Siêu tham số tốt nhất (theo CV ROC-AUC) | Độ phức tạp mô hình | Kích thước | Tuning (s/seed) | Refit (s) | Inference (s) |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic L1** | `C = 1.52` (seed 42, 2026); `0.53` (seed 5175) | 81 coef + 1 intercept (56–65 active) | ~5.1 KB | 296.6–308.5 | 4.98–9.46 | ~0.019 |
| **Logistic L2** | `C = 0.19` (seed 42); `0.53` (seed 2026, 5175) | 81 coef + 1 intercept (81 active) | ~5.1 KB | 443.1–453.6 | 3.62–6.04 | ~0.035 |
| **Logistic Elastic Net** | `C = 1.0`, `l1_ratio = 0.8` (cả 3 seed) | 81 coef + 1 intercept (64 active) | ~5.1 KB | 237.0–241.0 | 9.21–9.43 | ~0.028 |
| **GBDT** | `n_estimators=200`, `lr=0.1`, `max_depth=4` | 200 cây, 5,938 nút, 3,069 lá | ~502 KB | 146.2–146.3 | 9.95–10.04 | ~0.064 |
| **GBDT extended** | `n_estimators=400`, `lr=0.1`, `max_depth=4` | 400 cây, 11,646 nút, 6,023 lá | ~976 KB | 403.7–434.5 | 18.49–19.31 | ~0.080 |
| **EBM GAM** | `interactions = 0` | 12 terms (0 interaction), 449 term scores | ~72.6 KB | 250.8–282.3 | 110.08–133.34 | ~0.016 |
| **EBM GA2M** | `interactions = 10` | 22 terms (10 interaction), 7,255–7,584 scores | ~1.00–1.05 MB | 276.0–325.2 | 120.99–147.15 | ~0.019 |

---

## 3. Ablation Study về Regularization tại `C = 1.0` (RQ2)

Trong thí nghiệm ablation, nhóm giữ cố định pipeline, CV split, solver `saga` và `C = 1.0` (`l1_ratio = 0.5` cho Elastic Net):

| Penalty | Test ROC-AUC | Số hệ số active (`\|coef\| > 1e-6`) | Độ thưa (Sparsity) | Refit Time (s) |
| --- | --- | --- | --- | --- |
| **L2** | 0.9033 ± 0.0000 | 81.0 ± 0.0 / 81 | 0.0% (0 hệ số bị triệt tiêu) | 5.4806 ± 0.0174 |
| **Elastic Net** (`l1_ratio=0.5`) | 0.9033 ± 0.0000 | 66.0 ± 0.0 / 81 | 18.5% (15 hệ số bị triệt tiêu) | 7.5851 ± 0.0091 |
| **L1** | 0.9033 ± 0.0000 | 63.0 ± 0.0 / 81 | 22.2% (18 hệ số bị triệt tiêu) | 11.2287 ± 0.0328 |

> **Nhận xét của nhóm:** L1 và Elastic Net giúp loại bỏ 15–18 đặc trưng one-hot ít đóng góp mà gần như không làm giảm hiệu năng dự đoán, đổi lại thời gian hội tụ của solver `saga` tăng lên so với L2.

---

## 4. Giải thích mô hình bằng SHAP (RQ3)

Nhóm đọc kết quả giải thích từ `results/explain-4/` (seed 42; 100 mẫu background từ train; 500 mẫu test cố định; đơn vị raw log-odds):

### 4.1. Kiểm tra tính cộng (Local Accuracy / Additivity) và Thời gian SHAP

| Mô hình | Explainer | Max Abs Error | Mean Abs Error | Thời gian SHAP (s) |
| --- | --- | --- | --- | --- |
| **GBDT** | `TreeExplainer` (interventional, raw) | 5.13 × 10⁻⁸ | 9.78 × 10⁻⁹ | 0.455 |
| **Logistic Elastic Net** | `LinearExplainer` (Independent masker) | 7.11 × 10⁻¹⁵ | 2.71 × 10⁻¹⁶ | 0.006 |

### 4.2. Thứ hạng độ quan trọng đặc trưng gốc (`mean |SHAP|`)

| Đặc trưng gốc | Mean \|SHAP\| (GBDT) | Hạng (GBDT) | Mean \|SHAP\| (Logistic) | Hạng (Logistic) |
| --- | --- | --- | --- | --- |
| `marital-status` | 0.9264 | 1 | 1.1159 | 1 |
| `age` | 0.6227 | 2 | 0.2599 | 7 |
| `capital-gain` | 0.5830 | 3 | 0.7874 | 2 |
| `education-num` | 0.4032 | 4 | 0.5614 | 3 |
| `hours-per-week` | 0.3052 | 5 | 0.2570 | 8 |
| `occupation` | 0.2694 | 6 | 0.3748 | 5 |
| `sex` | 0.1730 | 7 | 0.3801 | 4 |
| `relationship` | 0.1546 | 8 | 0.3055 | 6 |
| `workclass` | 0.0633 | 9 | 0.0863 | 9 |
| `capital-loss` | 0.0579 | 10 | 0.0749 | 10 |
| `race` | 0.0424 | 11 | 0.0529 | 11 |
| `native-country` | 0.0301 | 12 | 0.0520 | 12 |

---

## 5. Độ ổn định giải thích qua 30 lần Bootstrap (`results/stability-7/`)

| Mô hình | Spearman Mean (Min) vs Full | Jaccard Top-5 Mean (Min) | Top-1 Feature Agreement | Cross-model Spearman (GBDT vs Elastic Net) |
| --- | --- | --- | --- | --- |
| **Logistic Elastic Net** | 0.983 (0.965) | 0.889 (0.667) | 1.000 (`marital-status`) | 0.825 |
| **GBDT** | 0.981 (0.895) | 0.900 (0.667) | 1.000 (`marital-status`) | — |

---

## 6. Phân tích hiệu năng theo nhóm nhân khẩu học (`results/analysis-7/`)

Nhóm đối chiếu kết quả trên tập test (seed 42) theo thuộc tính nhạy cảm `sex`:

| Mô hình | Nhóm | Số mẫu ($n$) | Tỉ lệ nhãn dương thực tế | Selection Rate | TPR (Recall) | FPR | PPV (Precision) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Logistic L2** | Female | 5,421 | 0.1088 | 0.0730 | 0.5119 | 0.0195 | 0.7626 |
| **Logistic L2** | Male | 10,860 | 0.2998 | 0.2518 | 0.6103 | 0.0984 | 0.7265 |
| **GBDT** | Female | 5,421 | 0.1088 | 0.0815 | 0.5864 | 0.0199 | 0.7828 |
| **GBDT** | Male | 10,860 | 0.2998 | 0.2542 | 0.6588 | 0.0810 | 0.7769 |
| **EBM GA2M** | Female | 5,421 | 0.1088 | 0.0852 | 0.6051 | 0.0217 | 0.7727 |
| **EBM GA2M** | Male | 10,860 | 0.2998 | 0.2570 | 0.6628 | 0.0832 | 0.7732 |

---

## 7. Tái hiện bài báo Lundberg & Lee (2017) — Figure 4 (`results/reproduce_shap_v2-6/`)

Nhóm đối chiếu **Exact Shapley**, **Kernel SHAP** và **LIME** trên hai trò chơi mô phỏng (*Sickness* và *Max Profit*):

| Game | Feature | Exact Shapley | Kernel SHAP | LIME (tái hiện) | Paper Human / SHAP | Paper LIME |
| --- | --- | --- | --- | --- | --- | --- |
| `sickness` | Fever | 1.000 | 1.000 | 0.370 | 1.0 | -1.17 |
| `sickness` | Cough | 1.000 | 1.000 | 0.380 | 1.0 | -1.17 |
| `sickness` | Congestion | 0.000 | 0.000 | 0.015 | 0.0 | -0.07 |
| `max_profit` | Man 1 | 3.000 | 3.000 | 2.682 | 3.0 | 1.93 |
| `max_profit` | Man 2 | 2.000 | 2.000 | 1.688 | 2.0 | 0.93 |
| `max_profit` | Man 3 | 0.000 | 0.000 | 0.007 | 0.0 | -0.03 |
