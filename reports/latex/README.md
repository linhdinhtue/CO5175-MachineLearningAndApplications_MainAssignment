# Báo cáo LaTeX BKHCM — CO5175 — Nhóm 8

`main.tex` là bản biên tập từ `../final_report.md`, không phải phép chuyển đổi tự động giữ nguyên từng đoạn. Bảng chi tiết và nhật ký đọc chéo vẫn được lưu trong Markdown. Nội dung báo cáo không thay đổi logic hoặc artifact thí nghiệm.

## Nguồn định dạng

Mẫu được lấy từ project **ML DL Viz Data**, gồm các tệp `G3-report.tex`, `g3report.sty` và `assets/hcmut-logo.png`. `hcmut-ml.sty` chuyển thể màu xanh, font TeX Gyre Pagella/Source Sans Pro, lề A4 (trên 2.6 cm, dưới/trái/phải 2.4 cm), logo, bìa song ngữ và header/footer sang học phần CO5175. Nhóm sử dụng mẫu này làm cơ sở dàn trang cho học phần CO5175.

## Biên dịch

Từ thư mục này, với Tectonic đã cài:

```powershell
tectonic main.tex --keep-logs
```

Hoặc dùng XeLaTeX hai lần để cập nhật tham chiếu và tổng số trang:

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

Các ảnh, style và bảng đã có sẵn trong project, không cần Python để biên dịch. Có thể tải cả thư mục lên Overleaf và chọn XeLaTeX.

`prepare_assets.py` chỉ dùng khi cần sinh lại các bảng tham chiếu `cost.tex`, `performance.tex` và sao chép ảnh từ artifact: chạy bằng Python có pandas/Pillow từ repo. Các hàng bảng đã được đưa trực tiếp vào `main.tex` để tránh lỗi nạp trong `tabularx`; nếu sinh lại bảng phải cập nhật phần tương ứng trong `main.tex`. Chỉ cập nhật số liệu sau khi kiểm chứng artifact và sửa phần nhận xét tương ứng.

## Nội dung và dàn trang

Báo cáo xưng “nhóm”, diễn đạt theo bản `final_report.md` và trình bày quá trình thực nghiệm lại, đối chiếu kết quả. Phần áp dụng trên Adult được phân biệt với phần tái hiện có điều chỉnh Hình 3–4 của bài báo SHAP. Bản PDF có sẵn gồm 11 trang nội dung/tài liệu tham khảo, một bìa và một trang phụ lục (13 trang); số trang này không phải kết quả kiểm tra bản nguồn vừa sửa. Công thức được đánh số; bảng số liệu chính thể hiện mean và std; dependence được chia thành hai hàng. Phần ghi chú kiểm chứng và nguồn định dạng được tách khỏi nội dung nộp. Bản Markdown gốc được giữ nguyên làm nguồn đối chiếu.

Cập nhật nguồn ngày **07/12/2026**: đồng bộ `main.tex`, README và `../../output/pdf/final_report_latex.zip` cho **Nhóm 8**. ZIP chứa nguồn LaTeX, style, ảnh, bảng tham chiếu và script chuẩn bị tài nguyên; không kèm PDF hoặc log.

**Chưa biên dịch PDF trong lần cập nhật này.** `../../output/pdf/final_report.pdf` và `main.pdf` được giữ nguyên, chưa phản ánh toàn bộ sửa đổi mới và không được xem là hai bản đồng bộ. Khi cần xuất bản nộp, biên dịch lại rồi kiểm tra số trang, công thức, bảng và ảnh render trước khi thay PDF giao nộp.

## Các thông tin cần nhóm xác nhận

Mã nhóm đã xác nhận là **Nhóm 8**; bìa hiện không có dòng tên giảng viên.

- Họ tên giảng viên nếu cần bổ sung theo yêu cầu nộp bài.
- Phần việc và tỷ lệ đóng góp từng thành viên, tổng 100% (Phụ lục B).
- Mốc nộp proposal, hồ sơ báo cáo baseline tuần 3.
- Phương án slide/Q&A hoặc video, ngày nộp chính thức.

Không tự điền các thông tin này từ mẫu G3 của học phần khác.

## Đọc chéo nguồn ngày 07/12/2026

Đã đối chiếu `main.tex` với `../final_report.md`, Topic 1 và mục 4 trong đề gốc. Bổ sung cách đọc SHAP, cấu hình giải thích, chi tiết tái hiện, độ lệch chuẩn của ablation, hướng dẫn tái lập, nguồn thư viện và bảng đối chiếu yêu cầu. Giữ nguyên bản Markdown và số liệu gốc; sửa câu văn theo cách xưng “nhóm”.

Đã kiểm tra tĩnh dấu ngoặc, cặp môi trường LaTeX, khóa trích dẫn và ảnh tham chiếu; ZIP được đối chiếu từng tệp với nguồn. Chưa biên dịch hoặc kiểm tra dàn trang của bản sửa này. Các bảng phụ trong Markdown (đủ sáu chỉ số và GBDT mở rộng) vẫn là nguồn tra cứu chi tiết; LaTeX chọn các kết quả chính để thảo luận. Ngày nộp proposal/baseline, tên mẫu CPU, việc chạy lại độc lập toàn bộ thí nghiệm và thông tin đóng góp chưa xác nhận vẫn được ghi rõ.

## Cấu trúc nội dung chính, tài liệu tham khảo và phụ lục

Phần nội dung chính kết thúc ở “Kết luận và giới hạn”. “Tài liệu tham khảo” bắt đầu ở trang riêng, chỉ giữ tài liệu khoa học, tài liệu thư viện và nguồn dữ liệu; không đưa đề bài assignment vào danh mục tham khảo. Phần đối chiếu yêu cầu của đề vẫn được giữ ở phụ lục để kiểm tra phạm vi thực hiện.

- Phụ lục A: Khả năng tái lập và nguồn mã.
- Phụ lục B: Phân công và khai báo sử dụng AI.
- Phụ lục C: Đối chiếu với yêu cầu của đề bài.

Mỗi phụ lục bắt đầu ở trang riêng; số trang tiếp tục liên tục để tiện tra cứu. Nhãn LaTeX `main-report-end` đánh dấu cuối phần nội dung chính để kiểm tra độ dài khi biên dịch.

Mục tiêu biên tập của nhóm là 8–12 trang nội dung chính, tách tài liệu tham khảo và phụ lục. Tuy nhiên, mục 5.1 của đề chỉ ghi “khoảng 8–12 trang chưa kể phụ lục”, không nói rõ loại tài liệu tham khảo khỏi giới hạn. Vì vậy, khi kiểm tra bản PDF cần thống kê cả số trang nội dung chính lẫn tổng số trang trước phụ lục, không mặc định đề đã miễn tính tài liệu tham khảo. Lần cập nhật này chưa biên dịch PDF nên chưa xác nhận số trang.
