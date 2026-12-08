# Hướng dẫn chạy bằng GitHub Actions

Nhóm dùng hai workflow trong `.github/workflows/` để chạy lại thí nghiệm trên GitHub Actions. Các bước dưới đây ghi cách chuẩn bị, chọn cấu hình và lấy kết quả về để đối chiếu.

## 1. Hai quy trình chạy trên GitHub Actions

| Workflow hiển thị trong Actions | File | Cách kích hoạt | Task | Timeout job thực nghiệm |
| --- | --- | --- | --- | --- |
| **Run experiment** | `run-experiment.yml` | Manual hoặc push có điều kiện vào `Thuy-branch` | Nhập task dạng dấu chấm; push lấy từ `configs/ci_runs.json` | 300 phút |
| **Run selected experiment** | `active_workflows.yaml` | Chỉ manual | Dropdown chỉ có `data.check`, `modeling.baseline` | 120 phút |

Cả hai dùng `ubuntu-latest`, Python **3.10**, cài `requirements.txt`, cache dữ liệu `data/raw` với key `adult-raw-v1`, rồi upload kết quả dưới dạng artifact. Workflow không chạy unittest, không tạo report và không commit kết quả trở lại repository.

**Trạng thái hiện tại:** `configs/ci_runs.json` là `{"runs": []}`. Push đúng điều kiện có thể kích hoạt workflow `Run experiment`, nhưng job thực nghiệm sẽ bị skip vì danh sách rỗng. Thay đổi `configs/suites.json` không bật CI: file đó dành cho runner local.

## 2. Các bước nhóm chuẩn bị trên GitHub

1. Đưa code, config, requirements và workflow hiện tại lên repository GitHub.
2. Kiểm tra repository cho phép chạy Actions trong **Settings → Actions → General** nếu Actions đang bị tắt.
3. Để chạy manual, workflow phải có trên **default branch** và tài khoản cần quyền ghi vào repository. Sau đó có thể chọn branch muốn chạy trong hộp **Run workflow**. Xem [điều kiện và thao tác chạy manual của GitHub](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).
4. Branch được chọn phải chứa cấu trúc module/config hiện tại. Cả hai workflow checkout ref của lần chạy; không cố định checkout `Thuy-branch` cho manual.

Code hiện tại tải Adult công khai, không yêu cầu secret dataset hay file `.env`. Muốn chạy bằng giao diện web không cần cài Python trên máy local.

## 3. Chạy kiểm tra dữ liệu bằng giao diện web

1. Mở repository → **Actions**.
2. Chọn **Run selected experiment** → **Run workflow**.
3. Chọn branch chứa code muốn chạy.
4. Chọn `task` là `data.check`.
5. Điền `config` là `configs/data/data_check.json` (hoặc để trống để dùng mặc định).
6. Bấm **Run workflow**, mở lần chạy vừa tạo và theo dõi job `run`.
7. Chờ các step cài dependencies, cache dataset, chạy experiment và upload hoàn tất.

Lệnh thực tế workflow sẽ chạy:

```bash
python -m experiments.data.check --config configs/data/data_check.json
```

Kết quả nằm tại `results/data_check/` trên runner, artifact tên `data_check-<run_number>`. Kiểm tra `data_meta.json`, `config.json`, `env.json` sau khi tải xuống.

## 4. Chạy baseline

Lặp lại bước 3, đổi input:

| Input | Giá trị |
| --- | --- |
| `task` | `modeling.baseline` |
| `config` | `configs/modeling/baseline.json` hoặc để trống |

Workflow chạy Logistic L2 `C=1`, 5-fold CV, seed `42`, `2026`, `5175`. Artifact có tên `baseline-<run_number>`; đọc `cv_metrics.csv`, `test_metrics.csv`, `test_summary.csv` và metadata. Dataset sẽ được tải nếu chưa có cache hợp lệ.

## 5. Chạy tuning, SHAP và các task khác

Chọn workflow **Run experiment**, vì **Run selected experiment** chỉ có hai lựa chọn data check/baseline.

1. Chọn **Run experiment → Run workflow** và branch mong muốn.
2. Điền task **không có tiền tố `experiments.`**, ví dụ `modeling.tuning`.
3. Điền đầy đủ đường dẫn config, ví dụ `configs/modeling/tuning_logistic_l2.json`.
4. Bấm chạy, mở job `plan` để kiểm tra matrix task/config.
5. Mở job mang tên config, ví dụ `tuning_logistic_l2`, để theo dõi cài đặt và huấn luyện.
6. Tải artifact `tuning_logistic_l2-<run_number>` khi hoàn tất.

| Mục đích | `task` | `config` |
| --- | --- | --- |
| Tuning Logistic L1 | `modeling.tuning` | `configs/modeling/tuning_logistic_l1.json` |
| Tuning Logistic L2 | `modeling.tuning` | `configs/modeling/tuning_logistic_l2.json` |
| Tuning Elastic Net | `modeling.tuning` | `configs/modeling/tuning_logistic_elasticnet.json` |
| Tuning GBDT | `modeling.tuning` | `configs/modeling/tuning_gbdt.json` |
| GBDT mở rộng | `modeling.tuning` | `configs/modeling/tuning_gbdt_extended.json` |
| EBM GAM | `modeling.tuning` | `configs/modeling/tuning_ebm_gam.json` |
| EBM GA2M | `modeling.tuning` | `configs/modeling/tuning_ebm_ga2m.json` |
| Ablation | `modeling.ablation` | `configs/modeling/ablation.json` |
| Giải thích SHAP | `explainability.explain` | `configs/explainability/explain.json` |
| Tái hiện paper v2 | `reproduction.reproduce_shap` | `configs/reproduction/reproduce_shap_v2.json` |
| Tái hiện với config cũ | `reproduction.reproduce_shap` | `configs/reproduction/reproduce_shap.json` |
| Độ ổn định | `explainability.stability` | `configs/explainability/stability.json` |
| Phân tích bổ sung | `analysis.supplementary` | `configs/analysis/analysis.json` |

`modeling.tuning` **bắt buộc chỉ rõ config**, vì không có mặc định. Các task khác trong bảng có mặc định qua `src/common/config.py`; riêng reproduction mặc định là bản **v2**. Nên nhập rõ config để dễ đối chiếu lần chạy.

Mỗi lần manual chỉ chạy một task. Workflow hiện tại không nhận input `suite`, `run-id` hoặc `--execute` của runner local. Có thể chạy lần lượt data check → baseline → tuning → ablation → explain/reproduction → stability/analysis. Các task explain/stability/analysis tự fit model theo config cố định, không tự dùng output tuning; đối chiếu hyperparameter trước khi diễn giải kết quả.

**Chú ý concurrency:** `Run experiment` đặt `cancel-in-progress: true` theo ref. Nếu dispatch hoặc push một lần mới trên cùng ref khi lần trước đang chạy, lần trước có thể bị hủy. Đợi hoàn tất rồi dispatch task kế tiếp; nếu cần nhiều task trong cùng một lần chạy, dùng matrix ở bước 7.

## 6. Tải và kiểm tra artifact

1. Vào **Actions**, mở lần chạy vừa hoàn tất.
2. Trong trang summary, tìm **Artifacts** và bấm tên artifact để tải ZIP. Cần đăng nhập bằng tài khoản có quyền đọc repository; xem [hướng dẫn tải artifact của GitHub](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts).
3. Giải nén vào thư mục riêng, ví dụ `results/downloads/baseline-123/`; giữ lại tên có run number để truy vết.
4. Kiểm tra step chạy experiment thành công và đọc `config.json`, `env.json`, các file CSV/plot tương ứng.

Upload dùng `if: always()` nên run thất bại vẫn có thể có artifact một phần. Có artifact không đồng nghĩa thực nghiệm hoàn tất. Nếu lỗi xảy ra trước khi tạo kết quả, step upload có thể chỉ cảnh báo không có file; workflow manual nhỏ còn yêu cầu đã xác định `RESULT_NAME` trước khi upload.

Tên artifact được ghép từ **tên file config bỏ `.json`** và `github.run_number`, ví dụ `tuning_logistic_l2-123`. Kết quả trên runner là `results/tuning_logistic_l2/`; không có thư mục `results/modeling/...` và không có `run.json` cấp suite như local. Lưu thêm URL run để phân biệt hai workflow có thể có cùng run number.

## 7. Bật chạy tự động khi push (tùy chọn)

Chỉ cần phần này nếu muốn thay trạng thái CI đang rỗng. Để chạy manual, không phải sửa manifest.

### 7.1. Điền danh sách thí nghiệm

Sửa `configs/ci_runs.json`, ví dụ:

```json
{
  "runs": [
    {"task": "data.check", "config": "configs/data/data_check.json"},
    {"task": "modeling.baseline", "config": "configs/modeling/baseline.json"},
    {"task": "modeling.tuning", "config": "configs/modeling/tuning_logistic_l2.json"}
  ]
}
```

Mỗi phần tử cần `task` và `config` đầy đủ. Chọn các config có tên file khác nhau để tên artifact trong cùng run không trùng. Đây là **matrix job độc lập, có thể chạy song song**, không phải chuỗi tuần tự như local suite. `fail-fast: false` cho phép các job khác tiếp tục nếu một job lỗi.

### 7.2. Commit và push đúng branch

Sau khi kiểm tra `git branch --show-current` đang là `Thuy-branch`:

```bash
git add configs/ci_runs.json
git commit -m "Configure CI experiment runs"
git push origin Thuy-branch
```

Trigger push chỉ áp dụng cho **`Thuy-branch`**, và commit phải thay đổi ít nhất một đường dẫn thuộc:

- `src/**`
- `experiments/**`
- `configs/**`
- `requirements.txt`
- `.github/workflows/run-experiment.yml`

Chỉ sửa `docs/`, `README.md` hoặc `active_workflows.yaml` không thỏa bộ lọc này. Push lên branch khác cũng không kích hoạt trigger hiện tại.

### 7.3. Theo dõi và tắt lại khi không cần

Mở **Actions → Run experiment**, kiểm tra `plan` tạo đúng matrix và tải artifact của từng job. Các lần push phù hợp sau đó sẽ tiếp tục chạy danh sách này. Để ngừng chạy thí nghiệm khi push, trả manifest về `{"runs": []}`, commit và push; manual vẫn sử dụng input riêng.

## 8. Dùng GitHub CLI thay giao diện (tùy chọn)

Cần cài `gh`, đăng nhập bằng `gh auth login` và mở terminal tại repository. Các ví dụ chọn `Thuy-branch`; thay bằng branch thực tế có code hiện tại. Điều kiện workflow có trên default branch vẫn áp dụng.

```bash
gh workflow run active_workflows.yaml --ref Thuy-branch -f task=data.check -f config=configs/data/data_check.json
gh run list --workflow active_workflows.yaml --limit 5
```

Lấy ID của lần chạy vừa tạo từ danh sách (không dùng artifact run number để thay thế). Thay `RUN_ID` dưới đây bằng ID đó:

```bash
gh run watch RUN_ID --exit-status
gh run download RUN_ID --dir results/downloads/data-check-ci-01
```

Ví dụ dispatch tuning sau khi lần chạy trước đã hoàn tất:

```bash
gh workflow run run-experiment.yml --ref Thuy-branch -f task=modeling.tuning -f config=configs/modeling/tuning_logistic_l2.json
gh run list --workflow run-experiment.yml --limit 5
```

## 9. Xử lý lỗi thường gặp

| Hiện tượng | Nguyên nhân/cách xử lý |
| --- | --- |
| Không có nút Run workflow | Kiểm tra workflow có trên default branch, có `workflow_dispatch`, Actions đang bật và tài khoản có quyền ghi |
| Push không có run | Kiểm tra branch `Thuy-branch` và bộ lọc đường dẫn ở bước 7 |
| `plan` xanh nhưng job thực nghiệm skipped | `configs/ci_runs.json` đang có `runs: []` |
| `Specify a config explicitly for task` | Nhập config cụ thể, nhất là `modeling.tuning` |
| Không có tuning trong dropdown | Chuyển sang workflow `Run experiment` |
| `No module named experiments...` hoặc config không tồn tại | Kiểm tra branch/ref được chọn, task dạng dấu chấm và đường dẫn config đầy đủ |
| Install dependencies thất bại | Đọc lỗi pip đầu tiên; kiểm tra phiên bản pin, Python 3.10 và khả năng truy cập package index |
| Timeout/tải Adult thất bại | Xem step chạy experiment và kết nối UCI; cache miss sẽ cần tải dữ liệu |
| Run bị canceled | Kiểm tra có run mới cùng ref của `Run experiment` hay người dùng hủy không |
| Job quá thời gian | Giới hạn YAML là 300 hoặc 120 phút; chọn task nhỏ hơn hoặc chạy local |
| Không có artifact / chỉ có một phần | Xem lỗi trước step upload và trạng thái job; không dùng artifact thiếu như kết quả hoàn chỉnh |

Nhóm ghi hướng dẫn này theo workflow trong kho mã. Việc có hướng dẫn chưa xác nhận rằng phiên bản workflow tương ứng đã có trên default branch hoặc đã chạy thành công trên GitHub; nhóm kiểm tra lịch sử từng lần chạy để xác nhận.
