# Cấu trúc dự án

| Mục đích | Thư mục / lệnh |
| --- | --- |
| Học code theo luồng dữ liệu và mục 4 | [Learning guide](docs/learning_guide.md) |
| Cấu trúc subfolder và thay đổi đường dẫn | [Reorganisation](docs/reorganisation.md) |
| Phân tích chi tiết của nhóm | [Analysis and discussion](docs/analysis_and_discussion.md) |
| Bản thảo report theo cấu trúc đề | [Report](reports/report.md) |
| Bảng số liệu có kiểm tra dự đoán | [Evidence](reports/evidence.md), sinh bằng `python -m reports.build_evidence` |
| Kiểm tra code nhanh | `python -m unittest discover -s tests -v` |
| Lập kế hoạch chạy lại | `python -m experiments.run_suite --suite baseline --run-id my-baseline-01` |
| Chạy kế hoạch | Thêm `--execute`; kết quả vào `results/reproductions/<run-id>/` |

## Tổng hợp nhận xét kết quả

* **Hiệu năng dự đoán (RQ1):** Các mô hình cây và cộng tính phi tuyến (**GBDT**, **EBM GAM**, **EBM GA2M**) vượt trội rõ rệt so với **Logistic Regression** trên tập test (`ROC-AUC ≈ 0.927` so với `0.903`, `Average Precision ≈ 0.825–0.827` so với `0.758`, `Log-Loss ≈ 0.276–0.278` so với `0.320`). Kiểm định *paired bootstrap* 95% CI xác nhận mức cải thiện có ý nghĩa thống kê (`+0.0234` ROC-AUC cho GBDT vs Logistic L2), trong khi chênh lệch giữa GBDT và EBM GA2M không có ý nghĩa thống kê.
* **Ảnh hưởng của Regularization (RQ2):** Trong thí nghiệm ablation tại `C = 1.0`, **L1** và **Elastic Net** (`l1_ratio = 0.5`) triệt tiêu lần lượt **18/81** (`22.2%`) và **15/81** (`18.5%`) hệ số one-hot mà giữ nguyên `ROC-AUC = 0.9033`, đổi lại thời gian refit với solver `saga` lâu hơn L2 (`11.23s` và `7.59s` so với `5.48s`).
* **Giải thích SHAP & Độ ổn định (RQ3):** `TreeExplainer` (GBDT) và `LinearExplainer` (Logistic) đều thỏa tính cộng (*local accuracy* với sai số tối đa lần lượt `5.13e-8` và `7.11e-15`). Cả hai mô hình đều xếp `marital-status` ở vị trí quan trọng nhất, nhưng GBDT đánh giá cao hơn các biến phi tuyến/tương tác như `age` (hạng 2 vs 7) và `hours-per-week` (hạng 5 vs 8). Qua 30 lần bootstrap, thứ hạng đặc trưng rất ổn định (`Spearman ≈ 0.98`, `Top-1 agreement = 1.0`).
* **Tái hiện bài báo & Công bằng nhóm:** Tái hiện Figure 4 của Lundberg & Lee (2017) cho thấy **Kernel SHAP** khớp chính xác với **Exact Shapley** trên cả hai toy game (*Sickness*, *Max Profit*), khắc phục sai lệch của LIME. Phân tích theo nhóm `sex` ghi nhận `TPR` trên nhóm `Male` cao hơn `Female` ở mọi mô hình, và GBDT/EBM giúp cải thiện `TPR` cho cả hai nhóm so với Logistic L2.

Xem các bảng số liệu chi tiết tại [RESULT.md](RESULT.md) (và bản thảo báo cáo đầy đủ tại [reports/report.md](reports/report.md)).

## Proposal và protocol của nhóm

Danh sách thành viên:

| Mã số SV | Họ |Tên | Email | Thành viên |
| --- | --- | --- | --- | --- |
| 2570441 | Đinh Trương Tuệ  | Linh | linh.dinhtruongtue@hcmut.edu.vn | Trưởng Nhóm |
| 2570508 | Đinh Thị Thu | Thủy | thuy.dinhthithu273@hcmut.edu.vn |  Thành viên |
| 2580869 | Hứa Phước | Trường | truong.huaphuoc@hcmut.edu.vn | Thành viên |

## 1. Bài toán và mục tiêu

Nghiên cứu đánh đổi giữa hiệu năng dự đoán và khả năng diễn giải khi so sánh Logistic Regression với regularization L1, L2, Elastic Net và Gradient Boosting Decision Trees (GBDT). Dataset đề xuất là **UCI Adult**, với nhãn nhị phân thu nhập trên 50.000 USD/năm. Đây là bài toán phân loại dùng Logistic Regression, phù hợp mô tả Topic 1; không dùng metric hồi quy như RMSE.

Nghiên cứu đánh giá ba câu hỏi theo đề bài: (RQ1) GBDT cải thiện hiệu năng bao nhiêu so với Logistic Regression? (RQ2) Regularization ảnh hưởng thế nào đến hiệu năng và độ thưa của hệ số? (RQ3) Hệ số và SHAP cung cấp thông tin gì về dự đoán, và giới hạn của mỗi cách giải thích là gì? Không đặt trước kết luận mô hình nào thắng.

## 2. Paper chính và phương pháp

**Paper chính:** Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* [1]

Baseline ban đầu: Logistic Regression L2, `C=1`. Kết quả chính: Logistic Regression L1/L2/Elastic Net được tuning và `GradientBoostingClassifier`.

Với xác suất $p_i=\sigma(b+x_i^T\beta)$, mục tiêu lý thuyết là:

$$
\min_{b,\beta}\; -\frac{1}{n}\sum_i
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
+\lambda\left[
\alpha\|\beta\|_1+
\frac{1-\alpha}{2}\|\beta\|_2^2
\right].
$$

L1 ứng với \($\alpha=1$\), L2 ứng với \($\alpha=0$\); `C` nghịch đảo của độ mạnh regularization.

## 3. Dataset và thiết kế thực nghiệm

Dùng các tệp train/test chính thức của Adult [2], kiểm tra checksum, kích thước để tránh lỗi trong quá trình fetch dữ liệu, preprocess để loại bản ghi trùng. Test được giữ riêng. Trên train, dùng phương pháp **Stratified 5-fold CV** để chia datasets nhằm giảm tỷ lệ lệch của nhãn (do tỷ lệ thu nhập >50k khá ít so với còn lại): bốn fold để fit, một fold validation, luân phiên; không cần thêm một validation holdout. Mọi mô hình dùng cùng fold trong mỗi seed. Chạy **3 seed: 42, 2026, 5175**; test cố định, seed thay đổi CV và thành phần ngẫu nhiên của thuật toán.

Pipeline: chuẩn hóa nhãn, chuyển `?` thành missing; impute số bằng median, biến phân loại bằng mode; one-hot với nhóm tham chiếu được lưu. StandardScaler cho biến số của Logistic Regression. Fit imputer/encoder/scaler chỉ trong training fold. Cố định giá trị đối với `fnlwgt` và hai biến xử lý trùng thông tin trước khi chạy: dự kiến bỏ `fnlwgt`, giữ `education-num` và bỏ `education`.

| Mô hình | Không gian tuning dự kiến | Cấu hình mỗi seed |
| --- | --- | --- |
| Logistic L1 | 12 giá trị `C` log-spaced từ 0.001 đến 100 | 12 cấu hình × 5 fold |
| Logistic L2 | Cùng dãy `C` | 12 cấu hình × 5 fold |
| Logistic Elastic Net | `C` ∈ {0.01, 0.1, 1, 10}; `l1_ratio` ∈ {0.2, 0.5, 0.8} | 12 cấu hình × 5 fold |
| GBDT | `n_estimators` ∈ {100, 200}; `learning_rate` ∈ {0.03, 0.1}; `max_depth` ∈ {2, 3, 4} | 12 cấu hình × 5 fold |

Note: Mỗi cấu hình bằng nhau theo **số cấu hình/fold cho mỗi biến thể**, không bảo đảm thời gian bằng nhau; tổng ngân sách của ba biến thể Logistic lớn hơn một GBDT. Chọn cấu hình theo **ROC-AUC validation**, refit trên toàn train. Báo cáo test ROC-AUC, average precision (AP), F1, balanced accuracy, accuracy và log-loss; ngưỡng phân loại cố định 0.5. Mọi metric chính trình bày **mean ± sample std** qua ba seed.

**Ablation:** so sánh L1/L2/Elastic Net tại cùng `C=1` (Elastic Net dùng `l1_ratio=0.5`), giữ pipeline/split/solver nhất quán; tách khỏi bảng mô hình đã tuning. Đo hiệu năng và số hệ số có trị tuyệt đối lớn hơn `1e-6`.

## 4. Kế hoạch analysis và discussion

Phân tích chênh lệch hiệu năng theo cặp cùng seed, lỗi false positive/false negative, hệ số và odds ratio có điều kiện, SHAP toàn cục/cục bộ, chi phí tính toán và giới hạn của giải thích. Báo cáo thời gian tuning, refit, suy luận và SHAP riêng. Với Logistic ghi số hệ số + intercept; với GBDT ghi số cây, nút, lá và số giá trị lá, không coi các đại lượng này tương đương trực tiếp với số tham số Logistic.

SHAP dự kiến dùng 100 mẫu background từ train và tối đa 500 mẫu test cố định, lưu ID và cấu hình explainer. Kiểm tra tổng attribution khớp đầu ra được giải thích. Mở rộng tùy nguồn lực: bootstrap 30 lần trên train với siêu tham số cố định để kiểm tra độ ổn định; fairness theo nhóm chỉ khi báo cáo cả cỡ mẫu và định nghĩa metric. Nội dung chi tiết ở [Analysis and discussion](docs/analysis_and_discussion.md).

## 5. Tiến độ, phân công và tài nguyên

| Thời gian | Công việc và sản phẩm | Phụ trách dự kiến |
| --- | --- | --- |
| Tuần 1 | Chốt bài toán, paper, proposal 1–2 trang; nộp điểm kiểm tra | Cả nhóm; trưởng nhóm nộp |
| Tuần 2–3 | Đọc paper, công thức, kiểm tra dữ liệu; baseline và báo cáo tiến độ cuối tuần 3 | Cả nhóm |
| Tuần 4–6 | Tuning ba seed, tái hiện, ablation, log và biểu đồ | Linh, Thủy |
| Tuần 7–8 | Analysis, hạn chế, báo cáo, slide/video, kiểm tra chạy lại | Trường, cả nhóm phản biện |


## 6. Tái lập và sản phẩm

Yêu cầu dùng Python 3.10+, scikit-learn, SHAP; giữ dependencies trong `requirements.txt`, config từng thí nghiệm trong `configs/`, mã trong `src/`, kết quả lưu trong `results/`, báo cáo lưu trong `reports/`.

### 6.1. Cách chạy lại

**Cài đặt cục bộ** (Python 3.10; dữ liệu Adult tự tải từ UCI ở lần chạy đầu vào `data/raw/`):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trên Windows PowerShell, dùng Python 3.10 để tạo môi trường cục bộ:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu đã có môi trường Conda của dự án, chạy `conda activate ml_assignment`. Môi trường `.venv` chứa đường dẫn tuyệt đối đến Python trên máy tạo nó. Khi chuyển máy, tạo môi trường trong thư mục mới (ví dụ .venv-local nếu .venv đã tồn tại) và cài gói từ `requirements.txt`. Có thể kiểm tra Python đang dùng bằng `python -c "import sys; print(sys.executable)"`.

**Chạy một thí nghiệm:** `python -m experiments.<nhóm>.<task> --config configs/<nhóm>/<tên>.json`. Kết quả vẫn ghi vào `results/<tên config>/`, không thêm cấp thư mục nhóm (kèm `config.json` và `env.json` gồm phiên bản thư viện, CPU, RAM). Ví dụ `configs/modeling/baseline.json` vẫn tạo thư mục `baseline/`. Các lệnh dưới đây thay cho entry point phẳng trước khi reorganise.

| Bước | Lệnh | Nội dung |
| --- | --- | --- |
| Verify Dữ liệu | `python -m experiments.data.check --config configs/data/data_check.json` | Kiểm tra checksum, số dòng, nhãn, missing |
| Baseline | `python -m experiments.modeling.baseline --config configs/modeling/baseline.json` | Logistic L2 `C=1`, 5-fold × 3 seed |
| Tuning | `python -m experiments.modeling.tuning --config configs/modeling/tuning_logistic_l1.json` (tương tự `_l2`, `_elasticnet`, `tuning_gbdt`, `tuning_gbdt_extended`, `tuning_ebm_gam`, `tuning_ebm_ga2m`) | GridSearchCV theo ROC-AUC, refit, test |
| Ablation | `python -m experiments.modeling.ablation --config configs/modeling/ablation.json` | L1/L2/EN tại `C=1` |
| SHAP | `python -m experiments.explainability.explain --config configs/explainability/explain.json` | TreeExplainer/LinearExplainer, kiểm tra tính cộng, hình |
| Tái hiện paper | `python -m experiments.reproduction.reproduce_shap --config configs/reproduction/reproduce_shap_v2.json` | Figure 3 và Figure 4 của Lundberg & Lee (2017) |
| Đo độ ổn định & giải thích | `python -m experiments.explainability.stability --config configs/explainability/stability.json` | Bootstrap 30 lần trên train |
| Phân tích bổ sung | `python -m experiments.analysis.supplementary --config configs/analysis/analysis.json` | KTC bootstrap test, fairness, dependence plot |

**Chạy trên GitHub Actions** (cách nhóm đã dùng, runner Ubuntu 4 CPU): workflow `.github/workflows/run-experiment.yml` đang sử dụng branch `Thuy-branch`. 

Lưu ý: chạy cục bộ mới dùng `configs/suites.json`. Toàn bộ thí nghiệm có thể mất vài giờ tùy máy.

Workflow dùng task có dấu chấm, ví dụ `modeling.baseline`, và đường dẫn config đầy đủ. Nếu bỏ trống config, `src/common/config.py` cung cấp mặc định; riêng `modeling.tuning` phải chỉ rõ config mô hình. Workflow manual `active_workflows.yaml` checkout ref được chọn khi dispatch để chạy đúng cấu trúc của ref đó. Manifest CI giữ nguyên danh sách rỗng. Ví dụ một phần tử khi nhóm muốn bật CI: `{"task": "modeling.tuning", "config": "configs/modeling/tuning_logistic_l2.json"}`.

**Nguồn mã:** toàn bộ mã trong `src/` và `experiments/` do nhóm tự viết; chỉ gọi thư viện `scikit-learn`, `shap`, `lime`, `interpret-core`. Shapley chính xác và Shapley sampling trong `experiments/reproduction/reproduce_shap.py` do nhóm tự cài đặt theo công thức của paper.

**Khai báo AI:** Nhóm có sử dụng các công cụ AI để hỗ trợ nghiên cứu. OpenAI Codex hỗ trợ soạn proposal, khung phân tích, refactor phần dùng chung/diagnostics, runner tái hiện, kiểm tra và bản thảo report; Claude Code hỗ trợ viết mã thực nghiệm ban đầu. GitHub Copilot hỗ trợ workflow GitHub Actions và tổng hợp số liệu vào `docs/`.

## Tài liệu

1. Lundberg & Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
2. UCI Machine Learning Repository. [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult).
3. Tibshirani (1996). *Regression Shrinkage and Selection via the Lasso*; Zou & Hastie (2005). *Regularization and Variable Selection via the Elastic Net* — tài liệu nền tảng được đề bài gợi ý, cần đọc ở tuần 2.
4. [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html); [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html). Khi triển khai, đối chiếu API với phiên bản đã cài.
5. `00_ML-Assignment-Topics.pdf`: Topic 1 (trang 3–4), mục 4 (trang 12), sản phẩm nộp (trang 13).
