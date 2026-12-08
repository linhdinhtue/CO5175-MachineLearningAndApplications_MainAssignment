# Hồi quy có khả năng diễn giải và giải thích dự đoán trên bộ dữ liệu Adult

Nhóm 8 dùng kho mã này để chạy lại thí nghiệm, đối chiếu với kết quả đã lưu và tổng hợp báo cáo. Nhóm tiếp nối mã thực nghiệm ban đầu của Thủy, giữ lại kết quả gốc để so sánh và ghi riêng từng lần chạy lại. Phần đề cương bên dưới là kế hoạch ban đầu của nhóm.

| Bắt đầu ở đâu? | Tài liệu / lệnh |
| --- | --- |
| Cấu trúc subfolder và thay đổi đường dẫn | [Reorganisation](docs/reorganisation.md) |
| Phân tích chi tiết của nhóm | [Analysis and discussion](docs/analysis_and_discussion.md) |
| Bản thảo report theo cấu trúc đề | [Report](reports/report.md) |
| Báo cáo đối chiếu kết quả | [Final report](reports/final_report.md) |
| Nguồn LaTeX Nhóm 8 và hướng dẫn | [main.tex](reports/latex/main.tex), [README LaTeX](reports/latex/README.md) |
| Gói nguồn LaTeX mới nhất | [ZIP LaTeX](output/pdf/final_report_latex.zip) |
| Bảng số liệu có kiểm tra dự đoán | [Evidence](reports/evidence.md), sinh bằng `python -m reports.build_evidence` |
| Kiểm tra code nhanh | `python -m unittest discover -s tests -v` |
| Lập kế hoạch chạy lại | `python -m experiments.run_suite --suite baseline --run-id my-baseline-01` |
| Chạy kế hoạch | Thêm `--execute`; kết quả vào `results/reproductions/<run-id>/` |

Khi chạy lại, nhóm giữ nguyên các kết quả gốc trong `results/*-<run-number>/`. Mỗi lần chạy dùng ID mới; nhóm đối chiếu cấu hình, checksum và chỉ số trước khi đưa số liệu mới vào báo cáo. Các config `explain`, `stability`, `analysis` dùng hyperparameter cố định từ lần chạy cũ; xem hướng dẫn khi tuning lại chọn cấu hình khác. `configs/suites.json` chứa ba bộ `baseline`, `core`, `full`; `configs/ci_runs.json` đang rỗng nên CI push hiện không chạy thí nghiệm nào.

**Cập nhật báo cáo 07/12/2026:** nguồn LaTeX xưng “nhóm”, trình bày quá trình thực nghiệm lại và đối chiếu kết quả theo Topic 1. Phần Adult là thực nghiệm ứng dụng; phần tái hiện bài báo SHAP có phạm vi và điều chỉnh riêng. ZIP đã đồng bộ với nguồn. Lần này chỉ cập nhật nguồn, không biên dịch PDF; các PDF có sẵn chưa phản ánh toàn bộ thay đổi mới. Phần việc chưa xác nhận và tỷ lệ đóng góp vẫn được ghi rõ trong phụ lục.

## Nghiên cứu mở rộng trên dữ liệu RealEstate (GBDT + Mean |SHAP|)

Thí nghiệm mở rộng trên tập tin đăng bất động sản (`8,827` mẫu hợp lệ sau lọc giá VND trong $[10^8, 10^{12}]$; chia `7,061` train / `1,766` test) dự đoán $\log_{10}(\text{listPrice})$ bằng `GradientBoostingRegressor` (`learning_rate=0.1`):

| `n_estimators` | `max_depth` | $R^2$ | $\text{RMSE}_{\log_{10}}$ | $\text{MAE}_{\log_{10}}$ | Số nút / lá | Fit (s) |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 50 | 3 | 0.4444 | 0.1949 | 0.1236 | 750 / 400 | 2.01 |
| 100 | 3 | 0.4776 | 0.1890 | 0.1197 | 1,466 / 783 | 2.61 |
| 200 | 3 | 0.4981 | 0.1853 | 0.1168 | 2,864 / 1,532 | 4.93 |
| 200 | 2 | 0.4756 | 0.1894 | 0.1201 | 1,386 / 793 | 2.36 |
| **200** | **4** | **0.5056** | **0.1839** | **0.1144** | 5,596 / 2,898 | 4.50 |
| 200 | 5 | 0.5030 | 0.1844 | 0.1148 | 10,038 / 5,119 | 8.73 |

Trên mô hình tốt nhất (`n_estimators=200, max_depth=4`), giá trị **Mean |SHAP|** (200 mẫu test, gom one-hot theo thuộc tính gốc) cho thấy diện tích đất và tọa độ địa lý chi phối mạnh nhất:

| Hạng | Thuộc tính | Mean \|SHAP\| | Hạng | Thuộc tính | Mean \|SHAP\| |
| ---: | --- | ---: | ---: | --- | ---: |
| 1 | `lotSizeArea` | 0.0545 | 6 | `buildingArea` | 0.0225 |
| 2 | `latitude` | 0.0427 | 7 | `bathrooms` | 0.0188 |
| 3 | `longitude` | 0.0390 | 8 | `district` | 0.0060 |
| 4 | `bedrooms` | 0.0386 | 9 | `propertySubType` | 0.0057 |
| 5 | `stories` | 0.0282 | 10 | `city` | 0.0002 |

Nguồn chi tiết: [realestate_gbdt.py](experiments/modeling/realestate_gbdt.py), [ablation_results.csv](results/realestate_gbdt/ablation_results.csv), [mean_shap.csv](results/realestate_gbdt/mean_shap.csv).

## Đề cương và quy trình thực nghiệm

**Học phần:** Machine Learning and Applications · **Chủ đề:** Topic 1
**Trạng thái:** Nhóm giữ đề cương và quy trình dự kiến để đối chiếu với mã đang chạy. Kho mã đã có kết quả thực nghiệm, nhưng nhóm chưa xác nhận hồ sơ nộp/duyệt proposal.
**Thành viên / MSSV / trưởng nhóm:**

| Mã số ID | Họ |Tên | Email | Thành viên |
| --- | --- | --- | --- | --- |
| 2570441 | Đinh Trương Tuệ  | Linh | linh.dinhtruongtue@hcmut.edu.vn | Trưởng Nhóm |
| 2570508 | Đinh Thị Thu | Thủy | thuy.dinhthithu273@hcmut.edu.vn |  Thành viên |
| 2580869 | Hứa Phước | Trường | truong.huaphuoc@hcmut.edu.vn | Thành viên |

## 1. Bài toán và mục tiêu

Nhóm thực nghiệm và phân tích sự đánh đổi giữa hiệu năng dự đoán và khả năng diễn giải khi so sánh Logistic Regression với regularization L1, L2, Elastic Net và Gradient Boosting Decision Trees (GBDT). Dataset đề xuất là **UCI Adult**, với nhãn nhị phân thu nhập trên 50.000 USD/năm. Đây là bài toán phân loại dùng Logistic Regression, phù hợp mô tả Topic 1; không dùng metric hồi quy như RMSE.

Ba câu hỏi thực nghiệm trong đề cương: (RQ1) GBDT cải thiện hiệu năng bao nhiêu so với Logistic Regression? (RQ2) Regularization ảnh hưởng thế nào đến hiệu năng và độ thưa của hệ số? (RQ3) Hệ số và SHAP cung cấp thông tin gì về dự đoán, và giới hạn của mỗi cách giải thích là gì? Không đặt trước kết luận mô hình nào thắng.

## 2. Bài báo tham khảo chính và phương pháp

**Paper chính:** Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* [1]. Phạm vi tái hiện đề xuất là mô hình giải thích cộng tính và một thí nghiệm kiểm tra local accuracy trên bài toán nhỏ có thể tính Shapley chính xác; sau đó áp dụng giải thích lên GBDT trên Adult. Phần Adult là thực nghiệm ứng dụng, không được gọi là tái hiện nguyên vẹn benchmark của paper. Khi đọc paper ở tuần 2, phải chốt hình/bảng/thí nghiệm gốc để đối chiếu, thiết lập tương ứng và số liệu tham chiếu trước khi chạy; nếu không tái lập được, báo cáo rõ giới hạn này.

Baseline ban đầu: Logistic Regression L2, `C=1`. Kết quả chính: Logistic Regression L1/L2/Elastic Net được tuning và `GradientBoostingClassifier`. GAM/EBM là mở rộng sau yêu cầu tối thiểu.

Với xác suất $p_i=\sigma(b+x_i^T\beta)$, mục tiêu lý thuyết là:

$$
\min_{b,\beta}\; -\frac{1}{n}\sum_i
\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
+\lambda\left[
\alpha\|\beta\|_1+
\frac{1-\alpha}{2}\|\beta\|_2^2
\right].
$$

L1 ứng với $\alpha=1$, L2 ứng với $\alpha=0$; intercept không bị phạt. Dự kiến dùng solver SAGA; `C` điều khiển nghịch độ mạnh regularization, cần đối chiếu chuẩn hóa loss của phiên bản thư viện khi liên hệ với $\lambda$. GBDT học cộng dồn cây để giảm log-loss. SHAP phân rã đầu ra thành giá trị nền và đóng góp đặc trưng; giải thích không đồng nghĩa với quan hệ nhân quả.

## 3. Bộ dữ liệu và thiết kế thực nghiệm

Dùng các tệp train/test chính thức của Adult [2], lưu nguồn, checksum, kích thước, phân bố nhãn và quy tắc xử lý bản ghi trùng. Test được giữ riêng. Trên train, dùng **Stratified 5-fold CV**: bốn fold để fit, một fold validation, luân phiên; không cần thêm một validation holdout. Mọi mô hình dùng cùng fold trong mỗi seed. Chạy **3 seed: 42, 2026, 5175**; test cố định, seed thay đổi CV và thành phần ngẫu nhiên của thuật toán.

Pipeline: chuẩn hóa nhãn, chuyển `?` thành missing; impute số bằng median, biến phân loại bằng mode; one-hot với nhóm tham chiếu được lưu. StandardScaler cho biến số của Logistic Regression. Fit imputer/encoder/scaler chỉ trong training fold. Cố định chính sách đối với `fnlwgt` và hai biến giáo dục trùng thông tin trước khi chạy: dự kiến bỏ `fnlwgt`, giữ `education-num` và bỏ `education`; ghi rõ đây là lựa chọn thiết kế. Không dùng test để chọn biến hoặc siêu tham số.

| Mô hình | Không gian tuning dự kiến | Ngân sách mỗi seed |
| --- | --- | --- |
| Logistic L1 | 12 giá trị `C` log-spaced từ 0.001 đến 100 | 12 cấu hình × 5 fold |
| Logistic L2 | Cùng dãy `C` | 12 cấu hình × 5 fold |
| Logistic Elastic Net | `C` ∈ {0.01, 0.1, 1, 10}; `l1_ratio` ∈ {0.2, 0.5, 0.8} | 12 cấu hình × 5 fold |
| GBDT | `n_estimators` ∈ {100, 200}; `learning_rate` ∈ {0.03, 0.1}; `max_depth` ∈ {2, 3, 4} | 12 cấu hình × 5 fold |

Ngân sách bằng nhau theo **số cấu hình/fold cho mỗi biến thể**, không bảo đảm thời gian bằng nhau; tổng ngân sách của ba biến thể Logistic lớn hơn một GBDT và phải công bố. Chọn cấu hình theo **ROC-AUC validation**, refit trên toàn train. Báo cáo test ROC-AUC, average precision (AP), F1, balanced accuracy, accuracy và log-loss; ngưỡng phân loại cố định 0.5. Mọi metric chính trình bày **mean ± sample std** qua ba seed.

**Ablation bắt buộc:** so sánh L1/L2/Elastic Net tại cùng `C=1` (Elastic Net dùng `l1_ratio=0.5`), giữ pipeline/split/solver nhất quán; tách khỏi bảng mô hình đã tuning. Đo hiệu năng và số hệ số có trị tuyệt đối lớn hơn `1e-6`.

## 4. Kế hoạch phân tích và thảo luận

Phân tích chênh lệch hiệu năng theo cặp cùng seed, lỗi false positive/false negative, hệ số và odds ratio có điều kiện, SHAP toàn cục/cục bộ, chi phí tính toán và giới hạn của giải thích. Báo cáo thời gian tuning, refit, suy luận và SHAP riêng. Với Logistic ghi số hệ số + intercept; với GBDT ghi số cây, nút, lá và số giá trị lá, không coi các đại lượng này tương đương trực tiếp với số tham số Logistic.

SHAP dự kiến dùng 100 mẫu background từ train và tối đa 500 mẫu test cố định, lưu ID và cấu hình explainer. Kiểm tra tổng attribution khớp đầu ra được giải thích. Mở rộng tùy nguồn lực: bootstrap 30 lần trên train với siêu tham số cố định để kiểm tra độ ổn định; fairness theo nhóm chỉ khi báo cáo cả cỡ mẫu và định nghĩa metric. Nội dung chi tiết ở [Analysis and discussion](docs/analysis_and_discussion.md).

## 5. Tiến độ, phân công và tài nguyên

| Thời gian dự kiến | Công việc theo đề cương |
| --- | --- |
| Tuần 1 | Xác định bài toán, chọn bài báo tham khảo và nộp đề cương. |
| Tuần 2–3 | Nghiên cứu phương pháp, kiểm tra dữ liệu, xây dựng mô hình cơ sở và báo cáo tiến độ. |
| Tuần 4–6 | Tinh chỉnh mô hình với ba seed, tái hiện kết quả và khảo sát ảnh hưởng của dạng điều chuẩn. |
| Tuần 7–8 | Phân tích kết quả, thảo luận các hạn chế, hoàn thiện báo cáo và chuẩn bị phần trình bày. |

Nhóm dự kiến chạy trên CPU với 16 GB RAM và sử dụng Colab nếu cần thêm tài nguyên. Phần việc của từng thành viên được ghi trong Phụ lục B của [báo cáo cuối kỳ](reports/final_report.md).

## 6. Tái lập và sản phẩm

Python 3.10+, scikit-learn, SHAP; giữ dependencies trong `requirements.txt`, config từng thí nghiệm trong `configs/`, mã trong `src/`, kết quả trong `results/`, báo cáo trong `reports/`. Dùng Git, commit theo mốc thực tế; ghi rõ code thư viện, code tham khảo và phần nhóm tự viết/sửa.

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
| Dữ liệu | `python -m experiments.data.check --config configs/data/data_check.json` | Checksum, số dòng, nhãn, missing |
| Baseline | `python -m experiments.modeling.baseline --config configs/modeling/baseline.json` | Logistic L2 `C=1`, 5-fold × 3 seed |
| Tuning | `python -m experiments.modeling.tuning --config configs/modeling/tuning_logistic_l1.json` (tương tự `_l2`, `_elasticnet`, `tuning_gbdt`, `tuning_gbdt_extended`, `tuning_ebm_gam`, `tuning_ebm_ga2m`) | GridSearchCV theo ROC-AUC, refit, test |
| Ablation | `python -m experiments.modeling.ablation --config configs/modeling/ablation.json` | L1/L2/EN tại `C=1` |
| SHAP | `python -m experiments.explainability.explain --config configs/explainability/explain.json` | TreeExplainer/LinearExplainer, kiểm tra tính cộng, hình |
| Tái hiện paper | `python -m experiments.reproduction.reproduce_shap --config configs/reproduction/reproduce_shap_v2.json` | Figure 3 và Figure 4 của Lundberg & Lee (2017) |
| Ổn định giải thích | `python -m experiments.explainability.stability --config configs/explainability/stability.json` | Bootstrap 30 lần trên train |
| Phân tích bổ sung | `python -m experiments.analysis.supplementary --config configs/analysis/analysis.json` | KTC bootstrap test, fairness, dependence plot |
| RealEstate (mở rộng) | `python -m experiments.modeling.realestate_gbdt` | Ablation GBDT và Mean \|SHAP\| trên `realestate.data` |

**Chạy trên GitHub Actions** (cách nhóm đã dùng, runner Ubuntu 4 CPU): workflow `.github/workflows/run-experiment.yml` có trigger trên nhánh `Thuy-branch`, nhưng `configs/ci_runs.json` hiện có `runs: []`, nên không có job thí nghiệm khi push. Muốn chạy cần điền danh sách task/config hoặc dùng workflow_dispatch khi workflow khả dụng trên nhánh mặc định. Không tự sửa danh sách CI chỉ để chạy cục bộ. Bộ chạy cục bộ mới dùng `configs/suites.json`. Toàn bộ thí nghiệm có thể mất vài giờ tùy máy.

Workflow dùng task có dấu chấm, ví dụ `modeling.baseline`, và đường dẫn config đầy đủ. Nếu bỏ trống config, `src/common/config.py` cung cấp mặc định; riêng `modeling.tuning` phải chỉ rõ config mô hình. Workflow manual `active_workflows.yaml` checkout ref được chọn khi dispatch để chạy đúng cấu trúc của ref đó. Manifest CI giữ nguyên danh sách rỗng. Ví dụ một phần tử khi nhóm muốn bật CI: `{"task": "modeling.tuning", "config": "configs/modeling/tuning_logistic_l2.json"}`.

**Nguồn mã:** toàn bộ mã trong `src/` và `experiments/` do nhóm tự viết; chỉ gọi API của thư viện `scikit-learn`, `shap`, `lime`, `interpret-core`. Shapley chính xác và Shapley sampling trong `experiments/reproduction/reproduce_shap.py` do nhóm tự cài đặt theo công thức của paper.

Sản phẩm cuối theo mục 5 của đề: báo cáo PDF khoảng 8–12 trang chưa kể phụ lục, slide hoặc video, mã nguồn và README.

### Công cụ AI đã sử dụng

Khi xây dựng mã thực nghiệm, nhóm sử dụng Claude Code để hỗ trợ viết mã và GitHub Copilot khi cấu hình GitHub Actions, tổng hợp số liệu. Nhóm sử dụng OpenAI Codex trong quá trình lập đề cương, xây dựng khung phân tích, chỉnh sửa mã, chuẩn bị công cụ chạy lại và biên tập bản thảo. Nhóm kiểm tra các chỉ số bằng cách tính lại từ những tệp dự đoán đã lưu, đối chiếu kết quả giữa các mô hình và xác định phạm vi kết luận trong báo cáo.

## Tài liệu

1. Lundberg & Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
2. UCI Machine Learning Repository. [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult).
3. Tibshirani (1996). *Regression Shrinkage and Selection via the Lasso*; Zou & Hastie (2005). *Regularization and Variable Selection via the Elastic Net* — tài liệu nền tảng được đề bài gợi ý, cần đọc ở tuần 2.
4. [scikit-learn: Linear models](https://scikit-learn.org/stable/modules/linear_model.html); [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html). Khi triển khai, đối chiếu API với phiên bản đã cài.
5. `00_ML-Assignment-Topics.pdf`: Topic 1 (trang 3–4), mục 4 (trang 12), sản phẩm nộp (trang 13).
