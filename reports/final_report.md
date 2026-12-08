# Hồi quy có khả năng diễn giải và giải thích dự đoán trên bộ dữ liệu Adult

**Phiên bản ngày 27/11/2026.**

**Học phần:** Machine Learning and Applications — Topic 1.  
**Nhóm:** Đinh Trương Tuệ Linh (2570441), Đinh Thị Thu Thủy (2570508), Hứa Phước Trường (2580869).

Nhóm tiếp nhận mã và kết quả thực nghiệm ban đầu để chạy lại, kiểm tra và tổng hợp báo cáo. Nhóm đối chiếu các chỉ số với tệp dự đoán đã lưu, đồng thời ghi riêng phạm vi và kết quả của từng lần chạy lại. Những phần chưa chạy lại đầy đủ vẫn được nêu rõ.

## Tóm tắt

Trên bộ dữ liệu Adult, nhóm so sánh ba biến thể hồi quy logistic (điều chuẩn L1, L2 và Elastic Net) với mô hình cây tăng cường theo gradient (GBDT). Nhóm diễn giải dự đoán qua hệ số hồi quy và giá trị SHAP. Với mỗi mô hình chính, nhóm đánh giá 12 cấu hình bằng kiểm định chéo 5 phần và lặp lại với ba giá trị khởi tạo ngẫu nhiên (seed). Trên tập kiểm tra, GBDT đạt ROC-AUC khoảng 0.9270, còn các biến thể hồi quy logistic đạt khoảng 0.9033–0.9035. Việc đổi dạng điều chuẩn ảnh hưởng rõ nhất đến số hệ số khác 0. EBM được khảo sát bổ sung như một mô hình cộng tính phi tuyến; kết quả gần GBDT về mặt số học nhưng chưa chứng minh tương đương thống kê hoặc tính dễ hiểu đối với người dùng. Thí nghiệm SHAP trên bài toán nhỏ và cây tổng hợp minh họa local accuracy và hiệu quả mẫu dưới các giả định được công bố. Các kết luận áp dụng cho bộ dữ liệu và quy trình thực nghiệm của nhóm.

## 1. Giới thiệu

### 1.1. Bài toán và động cơ

Nhóm dùng dữ liệu Adult để dự đoán nhãn thu nhập `>50K` từ các đặc trưng nhân khẩu học và công việc. Đây là phân loại nhị phân, phù hợp với Logistic Regression được nêu trong Topic 1. Mục tiêu học thuật không chỉ là tối đa hóa accuracy: nhóm khảo sát mô hình sử dụng đặc trưng nào, vì sao các mô hình khác nhau và khi nào lời giải thích có thể thiếu ổn định. Nhóm giới hạn kết luận trong bài toán thực nghiệm trên Adult, chưa dùng kết quả này làm căn cứ triển khai các quyết định đối với con người ngoài thực tế.

### 1.2. Các hướng tiếp cận và câu hỏi thực nghiệm

| Hướng | Ưu điểm | Giới hạn |
| --- | --- | --- |
| Logistic có regularization | Hàm dự đoán gọn, đọc hệ số và odds ratio; L1/Elastic Net có thể tạo nghiệm thưa | Tuyến tính trên log-odds; quan hệ phi tuyến cần thiết kế thêm đặc trưng |
| GBDT + SHAP | Học được quan hệ phi tuyến; khảo sát đóng góp theo từng quan sát | Ensemble khó đọc toàn bộ; attribution phụ thuộc cách định nghĩa giá trị nền/đặc trưng vắng mặt |
| EBM/GAM, GA2M | Biểu diễn bằng hàm một biến và một số tương tác | Nhiều hàm/bin vẫn cần người đọc kiểm tra; chi phí fit và kích thước không nhất thiết nhỏ |

Các câu hỏi thực nghiệm và bằng chứng được tổ chức như sau:

| Câu hỏi | Thí nghiệm trả lời | Phạm vi kết luận |
| --- | --- | --- |
| RQ1. GBDT cải thiện hiệu năng so với Logistic bao nhiêu? | Tuning ba seed; paired bootstrap test | Adult, các grid và split đã xét |
| RQ2. Penalty ảnh hưởng hiệu năng và độ thưa thế nào? | Ablation C=1, cùng pipeline | So loại penalty tại một C; không so với mô hình không regularization |
| RQ3. Hệ số/SHAP khác nhau ở đâu và ổn định đến đâu? | Coefficient, global/local SHAP, bootstrap train | Giải thích hành vi mô hình; ổn định global có điều kiện |
| RQ4 (mở rộng). EBM và phân tích nhóm bổ sung gì cho đánh đổi accuracy–interpretability? | GAM/GA2M, dependence, group metrics | Thăm dò cấu trúc và khác biệt nhóm; chưa đo khả năng hiểu của người dùng |

 Paper SHAP [1] là tài liệu tái hiện; InterpretML [2] cung cấp hướng mở rộng EBM. Nhóm phân biệt việc áp dụng SHAP trên Adult với tái hiện thí nghiệm của paper.

## 2. Phương pháp

### 2.1. Hồi quy logistic và điều chuẩn (regularization)

Với $p_i=\sigma(b+x_i^T\beta)$, mục tiêu lý thuyết:

$$
\min_{b,\beta}-\frac{1}{n}\sum_i\{y_i\log p_i+(1-y_i)\log(1-p_i)\}
+\lambda\left(\alpha\|\beta\|_1+\frac{1-\alpha}{2}\|\beta\|_2^2\right).
$$

L1 ứng với $\alpha=1$, L2 ứng với $\alpha=0$, Elastic Net dùng giá trị trung gian; intercept không bị phạt. SAGA tối ưu mục tiêu bằng cập nhật gradient có giảm phương sai, xử lý thành phần L1 bằng bước proximal. `C` nhỏ làm regularization mạnh hơn; khi đối chiếu $\lambda$ cần giữ đúng cách chuẩn hóa loss của thư viện [3], không mặc định mọi biểu thức phần mềm đều dùng $\lambda=1/C$.

Nhóm đọc hệ số biến số theo một độ lệch chuẩn của tập huấn luyện và hệ số one-hot so với nhóm tham chiếu. Khi các biến khác giữ nguyên, odds nhân với $\exp(\beta_j)$ khi biến tăng một đơn vị. Đây là quan hệ trong mô hình, không phải kết luận nhân quả. Hệ số lớn không tự đồng nghĩa tầm quan trọng dự đoán lớn nếu đơn vị/phân bố biến khác nhau.

### 2.2. GBDT

GBDT xây dựng hàm điểm $F_T(x)=F_0+\eta\sum_{t=1}^{T}h_t(x)$; các cây được bổ sung theo hướng giảm loss, với xác suất lớp dương lấy qua sigmoid. Độ sâu cây, số cây và learning rate điều khiển độ phức tạp. So với Logistic không có đặc trưng tương tác, cây có thể biểu diễn ngưỡng và tương tác. So sánh hiệu năng chỉ gợi ý lợi ích của biểu diễn này, chưa tách được riêng tác động của từng thành phần.

### 2.3. SHAP và tái hiện

Với $N$ là tập đặc trưng và $v_x(S)$ là đầu ra kỳ vọng theo cách masking đã chọn, attribution Shapley là:

$$
\phi_j(x)=\sum_{S\subseteq N\setminus\{j\}}\frac{|S|!(M-|S|-1)!}{M!}\big[v_x(S\cup\{j\})-v_x(S)\big],\qquad F(x)=\phi_0+\sum_j\phi_j(x).
$$

**Đặc trưng vắng mặt (missingness).** Trong cách biểu diễn của Lundberg và Lee [1, mục 3], mỗi đặc trưng có một chỉ báo cho biết nó có mặt trong quan sát đang được giải thích hay không. Nếu đặc trưng $j$ được biểu diễn là vắng mặt ($x'_j=0$), phần đóng góp được gán cho nó bằng 0 ($\phi_j=0$). Trên dữ liệu Adult, dấu `?` ở cột `occupation` mang nghĩa thiếu thông tin trong hồ sơ gốc. Quy trình tiền xử lý của nhóm điền nghề phổ biến nhất trong tập huấn luyện rồi mới mã hóa và tính SHAP. Vì vậy, lời giải thích phản ánh giá trị nghề nghiệp sau khi điền; một hồ sơ thiếu nghề trong dữ liệu gốc vẫn có thể nhận đóng góp SHAP khác 0 cho biến này.

**Tính nhất quán (consistency).** Với cùng một quan sát, dữ liệu nền và cách biểu diễn đặc trưng, xét mức thay đổi đầu ra khi thêm biến $j$ vào một tập biến $S$: $\Delta_j(S)=v_x(S\cup\{j\})-v_x(S)$. Nếu chuyển sang mô hình mới mà $\Delta_j(S)$ tăng hoặc giữ nguyên với **mọi** tập $S$ chưa chứa $j$, thì giá trị SHAP có dấu của biến đó cũng tăng hoặc giữ nguyên. Điều này xuất phát từ công thức trên: $\phi_j$ là trung bình có trọng số dương của các mức thay đổi ấy [1, mục 3]. Trong hồ sơ số 47 ở mục 3.5, đóng góp của `capital-gain` khác dấu giữa hồi quy logistic và GBDT. Hai giá trị đó cho biết hai mô hình giải thích dự đoán khác nhau. Để kiểm tra trực tiếp tính nhất quán ở hồ sơ này, cần đối chiếu đóng góp biên trên từng tập $S$. Thí nghiệm của nhóm kiểm tra tính cộng ở từng dự đoán và độ ổn định của thứ hạng qua bootstrap; hai phép kiểm tra này trả lời những câu hỏi riêng.

Trong thí nghiệm Adult, TreeExplainer dùng interventional/raw và LinearExplainer dùng background độc lập; đầu ra được đối chiếu với decision_function. Với Logistic, $\phi_j=\beta_j(z_j-\bar z_{j,bg})$, nên hệ số dương vẫn có thể cho SHAP âm khi giá trị thấp hơn trung bình background. Global importance theo biến gốc $g$ là $I_g=n^{-1}\sum_i|\sum_{j\in g}\phi_j(x_i)|$. Chỉ áp dụng sigmoid sau khi cộng base value và mọi attribution; không coi một SHAP value là thay đổi xác suất.

SHAP biểu diễn một dự đoán thành giá trị nền và tổng attribution. Nhóm giải thích GBDT/Logistic trên thang raw log-odds, kiểm tra sai số cộng tính và tổng hợp các cột one-hot theo biến gốc. Thí nghiệm paper gồm Figure 3 trên cây tổng hợp và Figure 4 trên hai trò chơi nhỏ. Nhóm ghi riêng cách tạo dữ liệu, giá trị tham chiếu và phân chia ngân sách lấy mẫu vì các thiết lập này không hoàn toàn giống bài báo [1]. Tổng attribution đúng không tự chứng minh mô hình dự đoán đúng hoặc lời giải thích mang ý nghĩa nhân quả.

### 2.4. EBM và kiểm tra ổn định

Nhóm khảo sát EBM với cấu trúc cộng tính $F(x)=b+\sum_j f_j(x_j)$ và phiên bản thêm hàm cặp $\sum_{j,k}f_{jk}(x_j,x_k)$. Hai cấu hình GAM/GA2M giúp khảo sát biểu diễn phi tuyến có thể đọc theo term [2]. Bootstrap train 30 lần đo thay đổi hệ số và thứ hạng SHAP khi refit với hyperparameter cố định; bootstrap test 1.000 lần đo chênh lệch metric có điều kiện trên các mô hình đã fit. Hai phép bootstrap trả lời hai câu hỏi khác nhau.

## 3. Thực nghiệm

### 3.1. Dữ liệu và cách phòng tránh rò rỉ thông tin

Nhóm sử dụng cách chia dữ liệu chính thức của Adult [4]. Tập huấn luyện có 32.561 hồ sơ, trong đó 7.841 người có thu nhập trên 50.000 USD/năm (24,08%). Tập kiểm tra có 16.281 hồ sơ, trong đó 3.846 người thuộc nhóm thu nhập này. Trên tập huấn luyện, chỉ cần dự đoán mọi người đều có thu nhập từ 50.000 USD trở xuống thì độ chính xác đã đạt 75,92%, dù bỏ sót toàn bộ người có thu nhập cao. Vì vậy, nhóm xem xét thêm F1 của lớp thu nhập cao và độ chính xác cân bằng khi đánh giá mô hình.

[Phân tích khám phá dữ liệu](../notebooks/view_data.ipynb) được thực hiện trên tập huấn luyện trước khi điền giá trị thiếu. Có 2.399 hồ sơ thiếu ít nhất một thông tin. Nghề nghiệp (`occupation`) và loại hình làm việc (`workclass`) có tỷ lệ thiếu cao nhất, lần lượt là 5,66% và 5,64%; quốc gia xuất xứ (`native-country`) thiếu ở 1,79% số hồ sơ. Các nhóm phân loại cũng có quy mô rất khác nhau: riêng khu vực tư nhân chiếm 69,70% toàn bộ hồ sơ, nên khi so sánh các loại hình làm việc, nhóm đọc tỷ lệ cùng với số quan sát của từng loại.

Trong các biến số, 91,67% hồ sơ có lãi vốn bằng 0 và 95,33% có lỗ vốn bằng 0. Giá trị trung bình của hai biến này vì thế chủ yếu phản ánh một nhóm nhỏ có phát sinh lãi hoặc lỗ. Trong sáu biến số ban đầu, trình độ học vấn (`education-num`) có tương quan Pearson dương cao nhất với nhãn thu nhập cao ($r=0{,}335$). Hệ số này mô tả mối liên hệ khi xét riêng trình độ học vấn, trước khi tính đến tuổi, nghề nghiệp hay số giờ làm việc.

Khi xây dựng mô hình, nhóm bỏ trọng số khảo sát (`fnlwgt`) và cột học vấn dạng phân loại (`education`), giữ lại `education-num`. Quy trình tiền xử lý điền giá trị thiếu bằng trung vị đối với biến số và bằng giá trị phổ biến nhất đối với biến phân loại, sau đó mã hóa các nhóm bằng one-hot. Riêng hồi quy logistic có thêm bước chuẩn hóa biến số. Trong kiểm định chéo, mỗi bước tiền xử lý chỉ học từ phần dữ liệu dùng để huấn luyện của lượt đó. Nhóm giữ lại các bản ghi trùng (24 ở tập huấn luyện, 5 ở tập kiểm tra); nếu các bản ghi giống nhau nằm ở hai phần khác nhau của kiểm định chéo, điểm đánh giá có thể lạc quan hơn thực tế.

Nhóm chọn siêu tham số bằng kiểm định chéo phân tầng 5 phần trên tập huấn luyện. Trong mỗi lượt, một phần dành cho đánh giá và bốn phần còn lại dùng để huấn luyện. Các mô hình dùng chung ba seed 42, 2026 và 5175. Sau khi chọn cấu hình, nhóm huấn luyện lại trên toàn bộ tập huấn luyện rồi đánh giá trên tập kiểm tra độc lập. Các chỉ số dựa trên nhãn dự đoán dùng ngưỡng xác suất 0.5. Các phân tích mở rộng có tính thăm dò vì nhóm thiết kế chúng sau khi xem kết quả trên tập kiểm tra.

### 3.2. Mô hình cơ sở, ngân sách tinh chỉnh và môi trường thực nghiệm

Baseline Logistic L2 `C=1` kiểm tra pipeline trước tuning, đạt test ROC-AUC xấp xỉ 0.9033 trong artifact `baseline-1`. Các mô hình chính thử 12 cấu hình × 5 fold mỗi seed: L1/L2 dùng 12 C log-spaced từ 0.001 đến 100; Elastic Net thử C ∈ {0.01, 0.1, 1, 10} và l1_ratio ∈ {0.2, 0.5, 0.8}; GBDT thử số cây {100, 200}, learning rate {0.03, 0.1}, độ sâu {2, 3, 4}. Chọn bằng ROC-AUC CV. Mỗi biến thể có ngân sách tương đương theo số lần fit; tổng ba biến thể Logistic không bằng một GBDT về ngân sách họ mô hình.

Artifact gốc ghi Ubuntu runner, 4 CPU, khoảng 15.6 GB RAM, Python 3.10, scikit-learn 1.7.2. Bản ghi đầy đủ nằm ở `env.json` của từng artifact. Thời gian tuning/refit/inference tách riêng. Số hệ số Logistic, số nút/lá GBDT và số term/bin EBM là các cách đếm khác nhau, không dùng chúng như một thước đo tham số đồng nhất.

### 3.3. Kết quả chính và sai số

Nhóm tổng hợp đầy đủ sáu chỉ số, trung bình ± độ lệch chuẩn mẫu qua ba seed, từ CSV vào [evidence.md](evidence.md); script tính lại metric từ các dự đoán đã lưu và dừng nếu phát hiện sai lệch. Nhóm tổng hợp các bảng dưới đây từ kết quả thực nghiệm đã lưu. Std rất nhỏ được ghi bằng ký pháp khoa học để tránh hiểu số làm tròn 0 là không có biến động.

GBDT đạt ROC-AUC khoảng 0.9270, AP 0.8248, F1 0.7068; Elastic Net tương ứng khoảng 0.9033, 0.7581, 0.6559. Cả ba biến thể Logistic gần nhau. Trên mô hình seed 42, bootstrap test cho chênh ROC-AUC GBDT − Elastic Net khoảng +0.0236 với khoảng percentile 95% [0.0212, 0.0261], từ `analysis-7/paired_bootstrap.csv`. Khoảng này có điều kiện trên dữ liệu test và mô hình đã fit, không bao gồm toàn bộ bất định huấn luyện, tuning hoặc dịch chuyển phân phối.

Nhóm ghi nhận độ lệch chuẩn qua các seed rất nhỏ vì một số cấu hình được chọn giống nhau và quá trình huấn luyện gần như tất định. Kết quả này chưa cho biết độ bất định trên quần thể. Nhóm cũng không dùng độ lệch chuẩn giữa các fold CV làm khoảng tin cậy vì các tập huấn luyện chồng lấn.

**Bảng 1. Hiệu năng test, mean ± sample std qua ba seed.**

| Mô hình | ROC-AUC | AP | F1 | Balanced accuracy | Accuracy | Log loss |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic L1 | 0.903307 ± 1.76e-04 | 0.758034 ± 1.97e-04 | 0.655342 ± 7.75e-04 | 0.763377 ± 4.97e-04 | 0.852118 ± 2.84e-04 | 0.320597 ± 2.04e-04 |
| Logistic L2 | 0.903476 ± 7.13e-05 | 0.758115 ± 3.55e-06 | 0.655648 ± 4.39e-04 | 0.763445 ± 2.43e-04 | 0.852405 ± 2.13e-04 | 0.320435 ± 3.15e-05 |
| Logistic Elastic Net | 0.903331 ± 1.51e-07 | 0.758056 ± 1.26e-07 | 0.655883 ± 0.00e+00 | 0.763704 ± 1.36e-16 | 0.852343 ± 1.36e-16 | 0.320559 ± 2.78e-08 |
| GBDT | 0.926962 ± 8.13e-06 | 0.824782 ± 1.00e-05 | 0.706767 ± 0.00e+00 | 0.795214 ± 0.00e+00 | 0.873042 ± 1.36e-16 | 0.278192 ± 1.41e-05 |
| GBDT extended (exploratory) | 0.927274 ± 2.37e-05 | 0.825527 ± 4.84e-05 | 0.707033 ± 2.11e-04 | 0.796205 ± 1.50e-04 | 0.872408 ± 7.09e-05 | 0.276832 ± 4.37e-05 |
| EBM GAM (1 config) | 0.926740 ± 1.55e-04 | 0.825420 ± 2.53e-04 | 0.706880 ± 1.25e-03 | 0.795768 ± 8.40e-04 | 0.872653 ± 4.61e-04 | 0.276784 ± 3.08e-04 |
| EBM GA2M (1 config) | 0.927218 ± 2.07e-04 | 0.826615 ± 4.22e-04 | 0.708840 ± 9.45e-04 | 0.797330 ± 6.51e-04 | 0.873165 ± 3.74e-04 | 0.275810 ± 3.89e-04 |

Nguồn: `results/tuning_*/test_metrics.csv`, tên artifact và hash trong [evidence_review.md](evidence_review.md). GBDT extended là mở rộng thăm dò; EBM chỉ có một cấu hình mỗi biến thể.

**Bảng 2. Chi phí và độ phức tạp.** Thời gian là trung bình ba seed, đơn vị giây; cấu trúc minh họa ở seed 42.

| Mô hình | Tuning (s) | Refit (s) | Cấu trúc seed 42 |
| --- | --- | --- | --- |
| Logistic L1 | 304.26 | 7.95 | 81 hệ số + 1 intercept; 65 active |
| Logistic L2 | 449.01 | 5.21 | 81 hệ số + 1 intercept; 81 active |
| Logistic Elastic Net | 239.22 | 9.30 | 81 hệ số + 1 intercept; 64 active |
| GBDT | 146.27 | 10.00 | 200 cây; 5938 nút; 3069 lá |
| GBDT extended (exploratory) | 416.50 | 18.89 | 400 cây; 11646 nút; 6023 lá |
| EBM GAM (1 config) | 271.24 | 122.26 | 12 term (0 tương tác); 449 giá trị term |
| EBM GA2M (1 config) | 301.80 | 134.70 | 22 term (10 tương tác); 7574 giá trị term |

Thời gian phụ thuộc runner và song song hóa, không phải benchmark tốc độ độc lập phần cứng. Với EBM một ứng viên, cột tuning vẫn bao gồm đánh giá CV. Số nút, số term và số hệ số không phải cùng một định nghĩa số tham số. Trường `processor` trong tệp môi trường gốc để trống nên chưa xác định được mẫu CPU.

### 3.4. Ảnh hưởng của dạng điều chuẩn (ablation)

Trong ablation, nhóm thay dạng điều chuẩn L1/L2/Elastic Net tại C=1, giữ nguyên pipeline, seed và bộ tối ưu; Elastic Net dùng l1_ratio=0.5. Hiệu năng gần nhau nhưng số hệ số hoạt động khác nhau; bảng cụ thể nằm trong evidence. Ngưỡng hoạt động là $|\beta|>10^{-6}$. Thiết kế này tách khỏi bảng sau tuning: nó đo thay penalty tại một C cố định, không bảo đảm độ mạnh phạt hiệu dụng bằng nhau. Độ thưa không đủ để kết luận người dùng hiểu mô hình tốt hơn.

**Bảng 3. Ảnh hưởng của dạng điều chuẩn khi C=1; Elastic Net có l1_ratio=0.5.**

| Penalty | ROC-AUC mean ± std | Active / 81 | Fit mean (s) |
| --- | --- | --- | --- |
| elasticnet | 0.903343 ± 8.45e-08 | 66/81 | 7.585 |
| l1 | 0.903317 ± 2.41e-08 | 63/81 | 11.229 |
| l2 | 0.903339 ± 6.04e-08 | 81/81 | 5.481 |

Nguồn: [ablation_metrics.csv](../results/ablation-3/ablation_metrics.csv). Chênh lệch AUC trung bình lớn nhất chỉ khoảng 0.000026; L1 có 18 hệ số bằng/ gần 0 theo ngưỡng, Elastic Net có 15. Đây là cột sau mã hóa, không phải 18 hoặc 15 biến gốc. Không có nhánh penalty=None nên chưa đo lợi ích regularization so với không regularization.

### 3.5. Giải thích và phân tích sai số

Artifact `explain-4` dùng background 100 mẫu train và 500 mẫu test cố định, thêm các trường hợp TP/TN/FP/FN và bất đồng. Sai số cộng tính lớn nhất khoảng $5.1\times10^{-8}$ với GBDT và $7.1\times10^{-15}$ với Logistic. `marital-status` đứng đầu ở cả hai; `age` đứng thứ hai ở GBDT và thứ bảy ở Logistic. Các khác biệt này mô tả cách hai mô hình sử dụng dữ liệu dưới lựa chọn background, không phải tầm quan trọng nhân quả của tuổi hoặc tình trạng hôn nhân.

![Mean absolute SHAP theo biến gốc của GBDT](../results/explain-4/plots/bar_grouped_gbdt.png)

Trường hợp dòng 47 có nhãn âm: GBDT dự đoán xác suất khoảng 0.15, Logistic khoảng 0.70; attribution `capital-gain` khác dấu. Trường hợp riêng lẻ minh họa sự bất đồng, không đại diện toàn bộ test. Dependence plot gợi ý các quan hệ phi tuyến ở age/capital-gain/hours-per-week. Đường shape của một term EBM GA2M chưa bao gồm các term tương tác nên không được đọc như toàn bộ ảnh hưởng của biến.

![SHAP và shape functions trên các biến số](../results/analysis-7/plots/dependence.png)

**Bảng 4. Hệ số Elastic Net sau tuning, seed 42.**

| Cột | Hệ số | Odds ratio | Đơn vị đối chiếu |
| --- | ---: | ---: | --- |
| age | 0.314221 | 1.369192 | Tăng một độ lệch chuẩn train |
| education-num | 0.772147 | 2.164409 | Tăng một độ lệch chuẩn train |
| hours-per-week | 0.392449 | 1.480602 | Tăng một độ lệch chuẩn train |
| workclass_Private | −0.520364 | 0.594304 | So với Federal-gov |

Nguồn: [features_seed42.csv](../results/tuning_logistic_elasticnet-3/features_seed42.csv), [reference_categories.json](../results/tuning_logistic_elasticnet-3/reference_categories.json). Odds ratio không phải tỷ lệ tăng xác suất. Cấu hình giải thích Elastic Net dùng l1_ratio=0.8, khác ablation 0.5. Các ca lỗi được chọn theo ID nhỏ nhất trong nhóm, không đại diện cho toàn bộ lỗi.

Global importance chỉ dùng 500 mẫu test ngẫu nhiên, không tính thêm các ca đặc biệt. Gom attribution bằng tổng SHAP của các cột thuộc cùng biến trong mỗi mẫu rồi mới lấy trị tuyệt đối và trung bình. Phép gom không phải tính lại Shapley trên trò chơi với biến gốc là người chơi. EBM shape trong hình là main effect, không phải SHAP; không so từng độ cao như cùng một phép phân bổ đóng góp.

### 3.6. Tái hiện Hình 3 và Hình 4 của bài báo SHAP

Figure 4: trò chơi sickness cho attribution (1, 1, 0); trò chơi max với scores (5, 4, 0) cho (3, 2, 0). Kernel SHAP khớp phép tính Shapley chính xác; LIME của nhóm khác các số đọc từ hình paper. Khác biệt phiên bản thư viện, lấy mẫu lân cận, kernel và regularization là các giả thuyết giải thích chênh lệch; chưa có đối chứng xác định nguyên nhân. Nhóm không chạy lại khảo sát người dùng hoặc DeepLIFT; các cột paper_human và paper_orig_deeplift được nhập từ số liệu tham chiếu, không phải kết quả mới.

Figure 3: cây dense dùng 10 đặc trưng và cây sparse hướng tới 3/100 đặc trưng. Nhóm dùng các lần lặp này để khảo sát nhiễu khi ước lượng lời giải thích, không thay cho ba seed đánh giá mô hình chính. Lần 1 cấp toàn bộ ngân sách sampling cho một biến; lần 2 chỉ tính biến được chọn với phần ngân sách danh nghĩa chia cho M (không thực sự ước lượng đủ M biến), đồng thời đổi điều kiện cây sparse và thêm biến thể Kernel SHAP. Do nhiều yếu tố thay đổi, kết luận về nguyên nhân chênh lệch phải dựa trên đối chứng cùng thiết lập, không chỉ so hai ảnh tổng quát.

![Thí nghiệm Figure 3 phiên bản 2](../results/reproduce_shap_v2-6/plots/figure3.png)

Dải Kernel SHAP hẹp hơn sampling khi cấp cho biến được chọn phần ngân sách n/M trong thiết lập này. Chưa đếm thống nhất mọi lượt đánh giá mô hình bên trong thư viện, nên trục ngân sách là danh nghĩa; không suy ra ưu thế tuyệt đối về thời gian chạy. Đó là kết quả tái hiện định tính dưới giả định công bố, chưa phải phục dựng chính xác code/dữ liệu paper. Các giá trị và chênh lệch chi tiết ở mục 6 của tài liệu analysis. Refactor đặt `sampling_budget` rõ trong từng config để chạy lại hai phiên bản có ý nghĩa như artifact ban đầu.

**Bảng 5. Sai lệch định lượng trong tái hiện.**

| Thiết lập | Đáp án/ tham chiếu | Kết quả nhóm | Diễn giải |
| --- | --- | --- | --- |
| Figure 4 sickness, SHAP | (1, 1, 0) | Exact và Kernel: (1, 1, 0) | Khớp trong sai số số học |
| Figure 4 max, SHAP | (3, 2, 0) | Exact và Kernel: (3, 2, 0) | Khớp trong sai số số học |
| Figure 4 sickness, LIME | ≈(−1.17, −1.17, −0.07), đọc từ hình | (0.3697, 0.3796, 0.0145) | Không khớp số liệu tham chiếu |
| Figure 4 max, LIME | ≈(1.93, 0.93, −0.03), đọc từ hình | (2.6818, 1.6880, 0.0073) | Không khớp số liệu tham chiếu |
| Figure 3 dense v2, n=1000 | Exact cho cây nhóm: 2.089953 | Kernel AIC median 2.090664; P10–P90 rộng 0.026220 | Gần đáp án của chính cây dựng lại |
| Figure 3 sparse v2, n=1000 | Exact cho cây nhóm: 0.332365 | Kernel AIC median 0.314191; P10–P90 rộng 0.053444 | Còn sai lệch xuống |

Nguồn: [fig4_values.csv](../results/reproduce_shap_v2-6/fig4_values.csv), [fig3_summary.csv](../results/reproduce_shap_v2-6/fig3_summary.csv), [fig3_setups.json](../results/reproduce_shap_v2-6/fig3_setups.json). Figure 3 dùng 200 lần ước lượng tại mỗi ngân sách 200–1000 trên một cây/input mỗi thiết lập. Percentile 10–90 là độ phân tán ước lượng, không phải khoảng tin cậy của trung bình. `abs_error_median` là sai số của trung vị, không phải trung vị sai số tuyệt đối.

V1 có cây sparse dùng thêm biến 61; v2 thêm điều kiện giảm impurity để cây chỉ dùng ba biến. Cây, input và reference do nhóm dựng lại nên không lấy chênh attribution với cây gốc làm sai số tái hiện số học. Sampling dành riêng cho một biến có thể có sai số trung vị nhỏ hơn Kernel SHAP; kết luận ưu thế phải nêu tiêu chí và ngân sách. Nhóm chưa chạy lại khảo sát người dùng hoặc thí nghiệm MNIST trong bài báo.

## 4. Phân tích mở rộng

EBM GAM đạt ROC-AUC khoảng 0.9267, GA2M khoảng 0.9272, gần GBDT 0.9270. Mỗi EBM chỉ chạy một cấu hình, khác ngân sách 12 cấu hình của mô hình chính; trình bày như phân tích bổ sung. Chưa tuning không biến điểm test thành “cận dưới”: tuning tiếp vẫn có thể làm test tốt hoặc xấu hơn.

Kết quả gợi ý hàm phi tuyến một biến thu hẹp phần lớn khoảng cách Logistic–GBDT trên Adult. Từ kết quả này, nhóm chưa thể kết luận tương tác không quan trọng hoặc EBM tương đương GBDT: khoảng tin cậy chênh lệch chứa 0 chỉ cho thấy chưa phân biệt được với thiết lập đó. Nhóm chưa đặt biên tương đương từ trước nên chưa thực hiện kiểm định tương đương. Chưa có đánh giá người dùng nên không kết luận đánh đổi hiệu năng–khả năng hiểu đã biến mất.

Bootstrap train cho thấy thứ hạng SHAP tương đối ổn định trong protocol có điều kiện trên hyperparameter/background; không bao gồm tuning lại. Fairness theo sex/race dùng TPR, FPR, PPV và tỷ lệ chọn, kèm cỡ nhóm. Các nhóm ít ca dương cho ước lượng kém ổn định; chỉ ngưỡng 100 mẫu tổng chưa bảo đảm đủ mẫu số cho từng metric. Đây là phân tích mô tả, không phải chứng nhận mô hình công bằng.

### 4.1. Chênh lệch hiệu năng có điều kiện trên mô hình seed 42

| Cặp | Metric | Chênh lệch | Percentile 95% bootstrap test |
| --- | --- | ---: | --- |
| GBDT − Elastic Net | ROC-AUC | +0.023626 | [0.021203, 0.026096] |
| GBDT − Elastic Net | Log loss | −0.042360 | [−0.046300, −0.038495] |
| GBDT − EBM có tương tác | ROC-AUC | −0.000066 | [−0.001373, 0.001318] |

Nguồn: [paired_bootstrap.csv](../results/analysis-7/paired_bootstrap.csv). Mỗi lần lấy lại mẫu dùng cùng chỉ số test cho mọi mô hình; không refit. `share_boot_delta_le_0` là tỷ lệ bootstrap, không phải p-value đã hiệu chỉnh. Có nhiều cặp và metric nhưng không hiệu chỉnh đa so sánh; các khoảng được dùng mô tả phân tích bổ sung. EBM ở bảng này là cấu hình interactions=10 tại seed 42, không phải GAM hoặc trung bình ba seed.

### 4.2. Độ ổn định của kết quả giải thích toàn cục

| Mô hình | Spearman mean / min so với full | Jaccard top-5 mean / min | Giữ nguyên top-1 |
| --- | --- | --- | --- |
| Elastic Net | 0.9828 / 0.9650 | 0.8889 / 0.6667 | 30/30 |
| GBDT | 0.9814 / 0.8951 | 0.9000 / 0.6667 | 30/30 |

Nguồn: [stability_summary.csv](../results/stability-7/stability_summary.csv). Train được lấy mẫu có hoàn lại 30 lần; mỗi lần fit lại preprocessing và mô hình, giữ hyperparameter, seed mô hình, 100 dòng background và 500 dòng test gốc. Spearman đo thứ hạng 12 biến; Jaccard đo giao/hợp tập top-5. Không đo trực tiếp độ ổn định waterfall cá nhân. Marital-status luôn hạng 1 nhưng độ lớn SHAP vẫn thay đổi. Relationship ở GBDT dao động hạng 4–8. Hệ số category nhỏ có thể đổi dấu; scaler/encoder được fit lại nên đơn vị chuẩn hóa và nhóm tham chiếu cần kiểm tra khi so hệ số. 30 bootstrap không thay thế ba seed của kết quả chính.

### 4.3. Phân tích nhóm tại ngưỡng 0.5

| Mô hình | Selection-rate gap theo sex | TPR gap theo sex | FPR gap theo sex |
| --- | ---: | ---: | ---: |
| Elastic Net | 17.82 điểm % | 9.70 điểm % | 7.85 điểm % |
| GBDT | 17.27 điểm % | 7.23 điểm % | 6.11 điểm % |
| EBM có tương tác | 17.18 điểm % | 5.77 điểm % | 6.15 điểm % |

Nguồn: [group_gaps.csv](../results/analysis-7/group_gaps.csv), [group_metrics.csv](../results/analysis-7/group_metrics.csv). Gap = max − min giữa các nhóm có ít nhất 100 mẫu. Với GBDT, base rate Female/Male là 10.88%/29.98%, TPR là 58.64%/65.88%; chênh lệch một tỷ lệ không thể tự tách ảnh hưởng phân bố dữ liệu và hành vi mô hình. Phân tích race có nhóm 159 người nhưng chỉ 19 nhãn dương. Chưa có khoảng bất định cho gap, phân tích giao nhóm hoặc khảo sát nhiều ngưỡng; không xếp hạng fairness tổng quát.

### 4.4. Hiệu năng dự đoán và khả năng diễn giải

**Đổi từ mô hình tuyến tính sang mô hình cây đem lại lợi ích gì?** Trong so sánh chính, GBDT đạt ROC-AUC trung bình 0.9270, còn các biến thể hồi quy logistic đạt 0.9033–0.9035. Khi so sánh GBDT với Elastic Net trên cùng các quan sát ở seed 42, khoảng bootstrap 95% của chênh lệch ROC-AUC nằm hoàn toàn phía trên 0 (mục 4.1). Kết quả này củng cố nhận xét về khả năng xếp hạng của hai mô hình đã huấn luyện. Một cách giải thích là quan hệ giữa đặc trưng và thu nhập có thành phần phi tuyến: chỉ với các hàm một biến, EBM GAM đã đạt ROC-AUC khoảng 0.9267. Tuy nhiên, EBM và GBDT còn khác nhau về thuật toán huấn luyện và ngân sách tinh chỉnh. Phép so sánh hiện tại chưa tách riêng mức đóng góp của tính phi tuyến và của tương tác giữa các biến.

**Lợi thế về hiệu năng đi cùng chi phí nào?** Trong môi trường chạy của nhóm, tinh chỉnh GBDT mất trung bình 146.27 giây, thấp hơn 239.22 giây của Elastic Net. Khi huấn luyện lại cấu hình đã chọn, GBDT mất 10.00 giây và Elastic Net mất 9.30 giây (Bảng 2). Vì vậy, chi phí phụ thuộc vào bước đang xét. Sự khác biệt rõ hơn nằm ở cách kiểm tra dự đoán: với hồi quy logistic, nhóm có thể lần theo từng hệ số; với GBDT gồm 200 cây ở seed 42, nhóm dùng SHAP để phân tích đóng góp của đặc trưng. Các thời gian trong Bảng 2 chỉ bao gồm tinh chỉnh và huấn luyện lại; chi phí tính SHAP là một khoản riêng.

**Mô hình thưa hơn có giúp việc diễn giải đáng tin cậy hơn?** Ở thí nghiệm giữ cố định C=1, L1 còn 63 hệ số hoạt động, Elastic Net còn 66 và L2 có 81. Chênh lệch ROC-AUC lớn nhất chỉ khoảng 0.000026. Như vậy, L1 làm giảm số hệ số cần xem xét mà vẫn giữ ROC-AUC gần với L2 trên tập kiểm tra này. Độ thưa và độ ổn định là hai câu hỏi riêng. Ở phân tích bootstrap với cấu hình đã tinh chỉnh, cả Elastic Net và GBDT đều xếp tình trạng hôn nhân ở vị trí đầu trong 30 lần lấy mẫu lại, trong khi thứ hạng của một số biến khác dao động (mục 4.2). Thí nghiệm đo độ ổn định của thứ hạng toàn cục; khả năng người đọc hiểu một dự đoán cá nhân vẫn là câu hỏi mở.

## 5. Kết luận và hạn chế

Trên tập kiểm tra Adult, GBDT đạt hiệu năng dự đoán cao nhất trong nhóm mô hình có cùng ngân sách tinh chỉnh (RQ1). Với hồi quy logistic, thay dạng điều chuẩn tại C=1 ảnh hưởng rõ nhất đến số hệ số hoạt động (RQ2). Khi giải thích dự đoán, hai mô hình cùng xếp tình trạng hôn nhân ở vị trí đầu nhưng phân bổ đóng góp khác nhau cho một số đặc trưng, trong đó có tuổi (RQ3). EBM cho thấy một mô hình có thể biểu diễn quan hệ phi tuyến bằng các hàm một biến và vẫn đạt ROC-AUC gần GBDT. Ở ngưỡng 0.5, chênh lệch tỷ lệ dương tính đúng giữa các nhóm giới tính vẫn xuất hiện ở cả ba mô hình trong mục 4.3 (RQ4).

Các kết luận trên dựa vào một bộ dữ liệu, một tập kiểm tra cố định và ba seed. Nhóm giữ các bản ghi trùng theo thiết kế ban đầu. Độ lệch chuẩn nhỏ giữa ba seed mô tả dao động trên cùng cách chia dữ liệu; khả năng khái quát sang một quần thể khác cần được đánh giá riêng. Mỗi biến thể EBM chỉ dùng một cấu hình và các phân tích mở rộng được thiết kế sau khi nhóm đã xem kết quả chính. Kết quả EBM giúp nhóm xem xét thêm vai trò của quan hệ phi tuyến trong các mô hình đã thử. Việc xác lập hai mô hình tương đương về hiệu năng, đánh giá khả năng hiểu của người dùng hoặc suy luận nhân quả đều cần thiết kế thí nghiệm riêng.

## 6. Tài liệu tham khảo

1. Lundberg, S. M., & Lee, S.-I. (2017). [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
2. Nori, H., Jenkins, S., Koch, P., & Caruana, R. (2019). [InterpretML: A Unified Framework for Machine Learning Interpretability](https://arxiv.org/abs/1909.09223).
3. scikit-learn 1.7. [Linear models](https://scikit-learn.org/1.7/modules/linear_model.html); [GridSearchCV](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GridSearchCV.html).
4. UCI Machine Learning Repository. [Adult](https://archive.ics.uci.edu/dataset/2/adult). Nguồn tải và checksum được lưu trong artifact `data_check-1`.
5. Đề bài học phần, `00_ML-Assignment-Topics.pdf`, Topic 1, mục 4 và mục 5.1.

## Phụ lục A. Khả năng tái lập và truy vết

Nhóm ghi các bước cài đặt và chạy lại trong [README của dự án](../README.md). `run_suite` lưu nhật ký và trạng thái từng bước. Tệp `env.json` ghi thông tin môi trường và mã băm của mã nguồn. Nhóm dùng `reports.build_evidence` để tính lại các chỉ số từ kết quả đã lưu. Chức năng ghi cảnh báo hội tụ theo từng fold được bổ sung khi tái cấu trúc mã nguồn. [Nhật ký kiểm chứng](../docs/refactor_validation.md) ghi phạm vi các lần chạy lại.

### Phạm vi kiểm chứng số liệu

Các kết quả chính lấy từ các thí nghiệm đã lưu của nhóm. Nhóm tính lại sáu chỉ số từ 21 tệp dự đoán và đối chiếu kết quả với sai số cho phép 1e-10. Bản thảo trước ghi nhận lần chạy lại mô hình cơ sở mang mã `section4-baseline-20261126`. Trong lần đối chiếu được ghi ở đây, nhóm chưa xác minh lại được tệp `baseline/test_metrics.csv` của lần chạy đó do giới hạn truy cập. [Bảng kiểm chứng số liệu](evidence_review.md).

## Phụ lục B. Đóng góp của các thành viên và việc sử dụng AI

### Phần việc của từng thành viên

| Thành viên | Phần việc ghi nhận | Đóng góp thực tế (%) |
| --- | --- | --- |
| Đinh Trương Tuệ Linh | Trưởng nhóm. Trực tiếp rà soát và chỉnh sửa báo cáo. Theo phân công, phụ trách tái hiện thí nghiệm và tích hợp kết quả. | Chưa xác nhận |
| Đinh Thị Thu Thủy | Xây dựng mã cho các thí nghiệm ban đầu, chạy thí nghiệm và tổng hợp kết quả. | Chưa xác nhận |
| Hứa Phước Trường | Chưa xác nhận phần việc | Chưa xác nhận |

### Công cụ AI đã sử dụng

Khi xây dựng mã thực nghiệm, nhóm sử dụng Claude Code để hỗ trợ viết mã và GitHub Copilot khi cấu hình GitHub Actions, tổng hợp số liệu. Nhóm sử dụng OpenAI Codex trong quá trình lập đề cương, xây dựng khung phân tích, chỉnh sửa mã, chuẩn bị công cụ chạy lại và biên tập bản thảo. Nhóm kiểm tra các chỉ số bằng cách tính lại từ những tệp dự đoán đã lưu, đối chiếu kết quả giữa các mô hình và xác định phạm vi kết luận trong báo cáo.


## Phụ lục C. Đối chiếu nội dung thực nghiệm với yêu cầu của chủ đề 1 và mục 4

| Yêu cầu | Nội dung tương ứng | Trạng thái/giới hạn |
| --- | --- | --- |
| Regularized regression + CV; ít nhất một black-box | Mục 2–3, bảng 1 | Có L1/L2/Elastic Net và GBDT |
| Trình bày hệ số và SHAP | Mục 3.5, bảng 4 và hình | Có, giải thích đúng đơn vị/reference |
| Proposal trước thực nghiệm; báo cáo baseline tuần 3 | README proposal, artifact baseline | Chưa xác nhận ngày nộp |
| Toán học và ưu/nhược điểm | Mục 1–2 | Hàm mục tiêu, thuật toán tối ưu và giới hạn của từng phương pháp |
| Tái hiện paper, chênh lệch, ablation | Mục 3.4, 3.6 | Tái hiện có điều chỉnh một phần; chưa toàn bộ paper |
| Ba seed, mean ± std, split rõ | Mục 3.1–3.3 | Có cho kết quả chính; các phân tích một seed ghi riêng |
| Ngân sách tuning tương đương | Mục 3.2 | 12 cấu hình mỗi biến thể chính; EBM/extended là thăm dò |
| Phần cứng, thời gian, số tham số | Mục 3.2, bảng 2, env.json | Thiếu model CPU trong metadata gốc; cách đếm khác loại mô hình |
| Code, README, config, nguồn | Phụ lục A và tài liệu repo | Không khẳng định đã chạy lại toàn bộ suite |
| AI và đóng góp | Phụ lục B | Tỷ lệ đóng góp chưa được xác nhận |
