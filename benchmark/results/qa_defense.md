# Tài liệu Hỏi đáp & Bảo vệ Đồ án (Q&A Defense Cheat Sheet)

> File riêng để cả nhóm ôn và đối đáp nhanh khi thuyết trình/vấn đáp với thầy, **không nhét vào [report_en.pdf](report_en.pdf) / [report.pdf](report.pdf)** để báo cáo chính luôn súc tích 4 trang.
>
> **Tài liệu kèm theo:** [report_en.pdf](report_en.pdf) | [report_en.md](report_en.md) | [report.pdf](report.pdf) | [report.md](report.md) | [fig0_full_pipeline_en.png](fig0_full_pipeline_en.png) | [fig0_full_pipeline.png](fig0_full_pipeline.png) | [fig1_pca_analysis.png](fig1_pca_analysis.png) | [fig2_k_selection.png](fig2_k_selection.png) | [fig3_clustering_vs_random.png](fig3_clustering_vs_random.png) | [fig4_cluster_overview.png](fig4_cluster_overview.png)

---

## Bảng số liệu vàng cần nhớ khi vấn đáp

| Hạng mục | Số liệu chính xác trên nhánh `vmh/phase2-final-clean` |
|---|---|
| **Dữ liệu** | `6.500` ảnh RGB (`1.697` ảnh `288x288` xám có 2 viền đen trên/dưới + `4.803` ảnh `416x416` màu nền trắng/pastel). Gộp 1 tập không nhãn duy nhất, không chia `train/valid/test`, không đọc `captcha_text`. |
| **Tiền xử lý** | `PIL`: `convert("L")` (xám `0-255`) + `resize((32, 32), BILINEAR)` -> `1.024D` -> `StandardScaler` (Z-score). |
| **PCA** | Giữ `90,05%` phương sai -> còn **`41` chiều** (theo `DM 3 - Statistics and PCA`, Slide 29: giữ `80-90%`). `2D` chỉ giữ `72,8%`; ngưỡng `80%` cần `6` chiều. |
| **K-means (`K = 3`)** | `init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`. |
| **3 chỉ số slide** | Theo `DM3 - Clustering` (Slides 43-44): **SSE = `1.387.562,4`** (Random 20 lần: `5.992.144,0 ± 776,8`); **Davies-Bouldin = `1,2905`** (Random: `102,9202 ± 23,1395`); **Dunn Index = `0,2861`** (Random: `0,0067 ± 0,0018`). |
| **3 cụm kết quả** | Cụm `00`: `2.444` ảnh (`37,6%`, `416x416`, độ sáng TB `209,9`, pastel đậm/tối hơn). Cụm `01`: `1.697` ảnh (`26,1%`, `288x288`, độ sáng TB `90,6`, có 2 viền đen trên/dưới). Cụm `02`: `2.359` ảnh (`36,3%`, `416x416`, độ sáng TB `234,0`, nền trắng/pastel sáng). |
| **Quét K (mốc chính)** | `K=2`: `SSE=1.740.163,5`, `DB=0,4886`, `Dunn=0,9389`, cụm `1697-4803`. **`K=3`**: `SSE=1.387.562,4` (giảm `352.601`), `DB=1,2905`, `Dunn=0,2861`, cụm `1697-2444`. `K=4`: `SSE=1.258.038,7` (giảm chậm còn `129.524`), `DB=1,2712`, `Dunn=0,2861`, cụm `792-2444`. |
| **So sánh ở `K = 3`** | `Original 1024D + K-means`: `SSE=2.049.834,6`, `DB=1,5595`, `Dunn=0,2571`. `PCA 2D + K-means`: `SSE=243.541,7`, `DB=0,4447`, `Dunn=0,4873`. **`PCA 41D + K-means`**: `SSE=1.387.562,4`, `DB=1,2905`, `Dunn=0,2861`. `PCA 41D + AHC (Ward)`: `SSE=1.450.302,4`, `DB=1,3466`, `Dunn=0,2784`. |
| **Thử độ phân giải** | `32x32` (`1.024D`, `26,6 MB`, PCA `41D`, `DB=1,2905`, `Dunn=0,2861`, trùng `100,00%`) vs `64x64` (`4.096D`, `106,5 MB`, PCA `104D`, `DB=1,4853`, `Dunn=0,2659`, trùng `99,43%`) vs `128x128` (`16.384D`, `426,0 MB`, PCA `172D`, `DB=1,6279`, `Dunn=0,2524`, trùng `99,35%`). |

---

## Phần 1: Phạm vi đề tài & Tổng quan OCR

### Câu 1: Đề tài là OCR mà sao chưa ra được kết quả chuỗi chữ (text)?
- **Trả lời nhanh (~15-20 giây):** Thưa thầy, nhóm em chia hệ thống OCR giải CAPTCHA làm 2 giai đoạn. Giai đoạn 1 trong báo cáo này tập trung đúng trọng tâm môn **Data Mining**: tiền xử lý ảnh, giảm chiều PCA và phân cụm không giám sát để gom các ảnh có phong cách thị giác giống nhau (viền, nền, độ sáng) thành từng nhóm. Phần tách ký tự và phân loại có nhãn để xuất chuỗi chữ là Giai đoạn 2, nhóm em trình bày rõ ở Mục 5 (Hướng cải thiện).
- **Nếu thầy hỏi sâu thêm:** Khi dữ liệu CAPTCHA đến từ nhiều nguồn có phong cách rất khác nhau (ảnh xám 2 viền đen, ảnh màu nền trắng sáng, ảnh nền pastel tối), việc gom cụm trước giúp Giai đoạn 2 thiết kế bước khử nhiễu hoặc bộ nhận diện riêng cho từng cụm thay vì ép 1 mô hình chung. Ngoài ra, bộ dữ liệu hiện tại chỉ có ảnh thô và chuỗi chữ tổng (chưa có bounding box tọa độ từng ký tự trong `data/canonical/annotations/`), nên ở giai đoạn Data Mining nhóm em ưu tiên giải quyết trọn vẹn bài toán khám phá dữ liệu không nhãn trước.

### Câu 2: Tại sao không dùng nhãn `captcha_text`? Pipeline chỉ đọc ảnh đảm bảo cái gì?
- **Trả lời nhanh (~15-20 giây):** Dạ, vì phân cụm (`Clustering`) là học **không giám sát** (`unsupervised`), mục tiêu là gom nhóm dựa trên đặc trưng hình ảnh chứ không dùng đáp án chữ. Việc code chỉ đọc pixel `.jpg` và bỏ qua hoàn toàn `captcha_text` đảm bảo **4 điều**: (1) đúng bản chất không giám sát, (2) **không rò rỉ nhãn** (ví dụ nguồn `416x416` có `4` ký tự còn `288x288` có `5-6` ký tự, đọc nhãn sẽ ăn gian được), (3) gom theo **phong cách thị giác** chứ không theo nội dung chữ, và (4) dùng được ngoài thực tế trên ảnh CAPTCHA mới chưa biết chữ.
- **Nếu thầy hỏi sâu thêm:** Để kiểm chứng cụm có tốt thật hay không khi không dùng nhãn, nhóm em dùng **3 chỉ số nội bộ** đúng trong slide `DM3 - Clustering` (Slides 43-44: `SSE`, `Davies-Bouldin`, `Dunn Index`), đối chiếu với **chia nhóm ngẫu nhiên 20 lần (`Random Grouping`)**, và mở ảnh đại diện từng cụm ([fig4_cluster_overview.png](fig4_cluster_overview.png)) ra kiểm tra bằng mắt. Kết quả cho thấy phân cụm tốt hơn hẳn chia ngẫu nhiên cùng kích thước cụm: SSE giảm hơn 4 lần (`5.992.144,0` xuống `1.387.562,4`), DB giảm từ `102,92` xuống `1,2905`, Dunn tăng hơn 42 lần (`0,0067` lên `0,2861`). Xem thêm [fig3_clustering_vs_random.png](fig3_clustering_vs_random.png).

### Câu 3: Tại sao không làm Data Augmentation (xoay, làm mờ, nhiễu salt-and-pepper)?
- **Trả lời nhanh (~15-20 giây):** Dạ, Data Augmentation thường dùng để chống overfitting khi huấn luyện mô hình có nhãn (Classification/Deep Learning) với ít dữ liệu. Ở đây nhóm em đã có sẵn `6.500` ảnh đa dạng từ 2 nguồn khác nhau và đang làm **phân cụm khám phá cấu trúc thật** của dữ liệu gốc. Nếu tự thêm nhiễu, xoay hoặc làm mờ ảnh rồi đem đi phân cụm thì sẽ làm biến dạng phân phối thật của dữ liệu và khiến pixel `32x32` càng lệch cụm vô ích.
- **Nếu thầy hỏi sâu thêm:** Với bài toán CAPTCHA, nếu sau này ở Giai đoạn 2 cần thêm dữ liệu để train mô hình đọc chữ, ta có thể sinh CAPTCHA mới bằng thuật toán tạo ảnh (generator) rất nhanh và chính xác hơn là thêm nhiễu nhân tạo vào tập phân cụm.

### Câu 4: Tại sao không crawl ảnh từ Dịch vụ công / Ngân hàng mà dùng 2 nguồn Roboflow?
- **Trả lời nhanh (~15-20 giây):** Dạ, vì việc thu thập tự động hàng nghìn ảnh từ cổng Dịch vụ công hay Ngân hàng có thể vướng giới hạn truy cập, vấn đề pháp lý/điều khoản dịch vụ và không đảm bảo tính tái lập cho người khác chạy lại. Nhóm em chọn 2 bộ dữ liệu Text CAPTCHA công khai trên Roboflow Universe (`6.500` ảnh, gồm nguồn `288x288` và `416x416`) để ai trong nhóm cũng tải và tái lập được đúng một bộ số liệu cố định.
- **Nếu thầy hỏi sâu thêm:** Việc ghép 2 nguồn công khai khác hẳn phong cách (1 nguồn ảnh xám có viền đen letterbox, 1 nguồn ảnh màu pastel có đường gạch và chấm nhiễu) đã tạo ra bài toán trộn nhiều kiểu CAPTCHA thực tế rất phù hợp để kiểm chứng khả năng phân cụm.

---

## Phần 2: Dữ liệu & Tiền xử lý

### Câu 5: Tại sao KHÔNG chia `train / valid / test` khi làm tiền xử lý và phân cụm?
- **Trả lời nhanh (~15-20 giây):** Dạ, chia `train / valid / test` là dành cho học **có giám sát** (cần tập giữ riêng để đo độ chính xác dự đoán nhãn). Ở đây nhóm em đang làm tiền xử lý, giảm chiều PCA và phân cụm **không giám sát** để gom nhóm toàn bộ dữ liệu sẵn có, đúng như quy trình trong `TD-Clustering` và `Labwork 2` (nạp toàn bộ mẫu rồi chạy PCA và K-means). Vì vậy nhóm em gộp hết `6.500` ảnh từ 3 thư mục có sẵn thành một tập không nhãn duy nhất.
- **Nếu thầy hỏi sâu thêm:** Nếu sau này làm tiếp Giai đoạn 2 (nhận diện ký tự / Classification có nhãn), lúc đó nhóm sẽ bắt buộc dùng lại chia tập `train / valid / test` để tránh rò rỉ dữ liệu.

### Câu 6: Resize xuống `32x32` bằng cách nào? Ảnh có bị méo không?
- **Trả lời nhanh (~15-20 giây):** Dạ, nhóm em dùng thư viện `Pillow` (`PIL`) trong Python qua 2 bước: `img.convert("L")` để chuyển sang ảnh xám 1 kênh (`0-255`), rồi `.resize((32, 32), Image.Resampling.BILINEAR)` để nội suy song tuyến (lấy trung bình có trọng số các pixel lân cận) thu nhỏ ảnh. Cả 2 nguồn ảnh gốc đều là hình vuông (`288x288` và `416x416`, tỷ lệ `1:1`) nên thu về `32x32` hoàn toàn **không bị méo hình**.
- **Nếu thầy hỏi sâu thêm:** Công thức chuyển xám cụ thể (chuẩn BT.601 nội bộ của Pillow) **không có trong slide thầy**, nên báo cáo chính chủ động **không đưa công thức đó vào** mà chỉ mô tả thao tác chuyển ảnh xám `0-255`. Nhóm có thể mở trực tiếp ô số 2 trong [fig0_full_pipeline_en.png](fig0_full_pipeline_en.png) (hoặc [fig0_full_pipeline.png](fig0_full_pipeline.png)) để thầy thấy ảnh thật sau khi resize `32x32`: đường viền đen trên/dưới, vùng nền sáng/tối và bóng dáng chữ vẫn còn nhìn rõ.

### Câu 7: Ảnh `32x32` bé như con muỗi thì nhìn được cái gì? Tại sao không dùng `64x64` hay `128x128`?
- **Trả lời nhanh (~15-20 giây):** Dạ, câu này nhóm em đã chạy thực nghiệm kiểm chứng trên đủ `6.500` ảnh luôn ạ. Giai đoạn 1 chỉ phân cụm **phong cách toàn cục** (viền đen, độ sáng nền, bố cục) chứ chưa đọc từng chữ cái, nên `32x32` vẫn giữ đủ thông tin (xem ô 2 của [fig0_full_pipeline.png](fig0_full_pipeline.png)). Hơn nữa, trong chính `Labwork 2 (TD-Clustering)`, bộ ảnh chữ số `Semeion` cũng chỉ có `16x16` (`256` chiều). Khi nhóm thử tăng lên `64x64` và `128x128`, kết quả phân cụm **trùng nhau hơn `99,3%`**, trong khi chỉ số `Davies-Bouldin` và `Dunn Index` còn **tệ đi** và tốn RAM gấp `4-16` lần.
- **Nếu thầy hỏi sâu thêm:** Đưa thẳng bảng thực nghiệm đối chiếu trên toàn bộ `6.500` ảnh (`PCA 90% + K-means, K = 3`):

| Kích thước | Số chiều gốc | RAM ma trận (`float32`) | Số chiều PCA giữ 90% | Phương sai 2D | Davies-Bouldin (↓) | Dunn Index (↑) | Trùng cụm với `32x32` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`32x32` (đang chọn)** | `1.024` | **`26,6 MB`** | **`41`** (`90,05%`) | `72,8%` | **`1,2905`** | **`0,2861`** | `100,00%` |
| `64x64` | `4.096` (x4) | `106,5 MB` | `104` (`90,02%`) | `70,1%` | `1,4853` | `0,2659` | **`99,43%`** |
| `128x128` | `16.384` (x16) | `426,0 MB` | `172` (`90,01%`) | `68,3%` | `1,6279` | `0,2524` | **`99,35%`** |

  - *Lưu ý quan trọng về chỉ số:* Nhóm **không so sánh `SSE` thô** giữa `32x32`, `64x64` và `128x128` vì `SSE` phụ thuộc trực tiếp vào số chiều (`41D` vs `104D` vs `172D`); tăng số chiều thì tổng bình phương khoảng cách tự động phình lên. Thay vào đó, `Davies-Bouldin`, `Dunn Index` và **tỷ lệ trùng cụm** là thước đo công bằng nhất.
  - *Chi tiết độ ổn định cụm:* Cả 3 độ phân giải đều tách đúng `100%` cụm `288x288` (`1.697` ảnh). Với 2 cụm `416x416`, `64x64` chỉ lệch khoảng `37` ảnh biên trên `6.500` ảnh so với `32x32` (`99,43%`), `128x128` chỉ lệch khoảng `42` ảnh (`99,35%`), và `64x64` vs `128x128` trùng `99,83%`.
  - *Lý do `DB`/`Dunn` xấu dần:* Hiện tượng **lời nguyền số chiều** (`curse of dimensionality`). Ảnh càng to, pixel càng chi tiết làm vị trí chữ cái khác nhau biến thành nhiễu khi đo khoảng cách Euclidean, PCA phải giữ tới `104-172` chiều để đạt `90%` phương sai, khiến các cụm bị loãng hơn. Đặc biệt, ngay trong **`DM 3 - Statistics and PCA` (Slide 34)**, thầy cũng lưu ý rằng khi số chiều lớn cỡ **`d ≈ 10^4`** (`128x128 = 16.384D`), ma trận hiệp phương sai `C` kích thước `d x d` trở nên quá nặng. Điều này càng củng cố lựa chọn `32x32` (`1.024D`).

### Câu 8: Tại sao chuyển ảnh xám Grayscale (`0-255`) và chuẩn hóa Z-score?
- **Trả lời nhanh (~15-20 giây):** Dạ, chuyển về ảnh xám giúp giảm ngay 3 lần số chiều (từ `32x32x3 = 3.072` xuống `1.024` chiều) và giống cách biểu diễn ảnh trong `Labwork 2`, tập trung vào cấu trúc sáng tối của nền và nét chữ. Sau đó, chuẩn hóa **Z-score** (`mean = 0, std = 1`) đảm bảo mỗi vị trí pixel có cùng trọng số phương sai trước khi chạy PCA và K-means, tránh để một số vùng pixel có độ lệch lớn lấn át các vùng còn lại.
- **Nếu thầy hỏi sâu thêm:** Hạn chế của việc bỏ màu RGB là mất thông tin màu sắc ở nguồn `416x416` (nền hồng/xanh/vàng pastel). Nhóm em cũng đã ghi nhận thẳng nhược điểm này ở Mục 5 và đề xuất bổ sung histogram màu/texture nếu tiếp tục cải thiện theo hướng cổ điển.

---

## Phần 3: Giảm chiều PCA

### Câu 9: PCA làm gì? Tại sao chọn `41` chiều mà không phải `2D` hay `3D`?
- **Trả lời nhanh (~15-20 giây):** Dạ, PCA tìm các trục phương sai lớn nhất để nén `1.024` chiều pixel (vốn tương quan rất mạnh với nhau) thành ít chiều hơn mà vẫn giữ phần lớn thông tin. Nhóm em chọn **`41` chiều** vì đúng quy tắc trong slide **`DM 3 - Statistics and PCA` (Slide 29)**: giữ đủ số eigenvector để đạt **`80-90%` phương sai**. `41` chiều giữ **`90,05%`**, trong khi `2D` (`PC1 + PC2`) chỉ giữ **`72,8%`** (hụt mất `27,2%` thông tin) nên `2D` chỉ dùng để vẽ biểu đồ minh họa ([fig1_pca_analysis.png](fig1_pca_analysis.png)).
- **Nếu thầy hỏi sâu thêm:** Nếu chọn ngưỡng dưới của slide là `80%` thì chỉ cần `6` chiều. Nhóm em chọn ngưỡng trên `90%` (`41` chiều) để giữ lại thêm nhiều chi tiết về độ sáng nền và mật độ nét chữ hơn so với `6` chiều, mà vẫn nén gọn tới `96%` số chiều ban đầu (`1.024` xuống `41`).

### Câu 10: Trong bảng so sánh mục 4.2, sao `PCA 2D` có SSE, DB, Dunn trông "đẹp hơn" `PCA 41D` mà vẫn chọn `41D`?
- **Trả lời nhanh (~15-20 giây):** Dạ, đây là cái bẫy khi so sánh chỉ số khoảng cách giữa **các không gian khác số chiều** ạ. `PCA 2D` đã vứt bỏ `27,2%` thông tin ảnh, nên các điểm bị ép sát lại gần nhau trên mặt phẳng 2D, làm khoảng cách Euclidean ngắn hẳn đi: `SSE` (`243.541,7`), `DB` (`0,4447`) và `Dunn` (`0,4873`) đều trông đẹp hơn về mặt con số, chứ không phải cụm giữ được cấu trúc ảnh tốt hơn. Vì vậy không nên so trực tiếp độ lớn SSE giữa `2D`, `41D` và `1024D`; nhóm em chọn `41D` vì tuân thủ ngưỡng `80-90%` phương sai trong slide `DM 3`.
- **Nếu thầy hỏi sâu thêm:** Trong cùng không gian `41D`, so sánh giữa các thuật toán (`K-means` vs `AHC Ward` vs `Random Grouping`) là hoàn toàn công bằng vì cùng một hệ tọa độ và cùng số chiều.

---

## Phần 4: K-means, Chọn K & Chỉ số đánh giá

### Câu 11: K-means hoạt động thế nào? `k-means++`, `n_init = 20`, `random_seed = 42` để làm gì?
- **Trả lời nhanh (~15-20 giây):** Dạ, K-means lặp lại 2 bước: gán mỗi ảnh vào tâm cụm gần nhất theo khoảng cách Euclidean, rồi cập nhật tâm cụm bằng trung bình các ảnh trong cụm cho tới khi hội tụ. Vì K-means dễ rơi vào cực tiểu cục bộ nếu chọn tâm ban đầu xấu (slide `DM3 - Clustering`, Slide 34), nhóm em dùng `k-means++` (chọn các tâm ban đầu cách xa nhau), chạy lặp lại `n_init = 20` lần để lấy kết quả SSE thấp nhất, và cố định `random_seed = 42` để cả nhóm chạy lại ra đúng 1 kết quả giống hệt nhau.
- **Nếu thầy hỏi sâu thêm:** Đổi `random_seed` chỉ đổi cách khởi tạo tâm ngẫu nhiên ban đầu; vì đã dùng `k-means++` kết hợp `n_init = 20`, kết quả phân cụm hầu như ổn định trên cùng bộ dữ liệu `6.500` ảnh.

### Câu 12: Tại sao chọn `K = 3` mà không chọn `K = 2` (DB/Dunn cao hơn) hay `K = 4` (DB thấp hơn chút)?
- **Trả lời nhanh (~15-20 giây):** Dạ, nhìn vào [fig1_pca_analysis.png](fig1_pca_analysis.png) và [fig2_k_selection.png](fig2_k_selection.png), `K = 2` chỉ làm mỗi việc tách thô 2 kích thước nguồn (`288x288` vs `416x416`), chưa khám phá thêm được gì bên trong nguồn `416x416`. Từ `K >= 3`, **`K = 3`** là điểm khuỷu tay (Elbow) rõ nhất trên đồ thị SSE: giảm mạnh **`352.601`** từ `K=2` sang `K=3` (`1.740.163,5` -> `1.387.562,4`), rồi chậm hẳn lại còn **`129.524`** sang `K=4` (`1.258.038,7`). Ngoài ra `K = 3` đạt `Dunn = 0,2861` ngang `K = 4`, trong khi `K = 4` chỉ giảm `DB` rất ít (`1,2905` -> `1,2712`) nhưng lại bị tách lẻ thành một cụm nhỏ `792` ảnh.
- **Nếu thầy hỏi sâu thêm:** Ở `K = 3`, 3 cụm rất cân đối (`2.444`, `1.697`, `2.359` ảnh) và có ý nghĩa trực quan rõ ràng: 1 cụm ảnh xám `288x288` có 2 viền đen, 1 cụm `416x416` nền trắng/pastel rất sáng (độ sáng TB `234,0`), và 1 cụm `416x416` nền pastel đậm/tối hơn (độ sáng TB `209,9`).

### Câu 13: Tại sao bỏ `Silhouette` và chỉ dùng `SSE`, `Davies-Bouldin`, `Dunn Index`?
- **Trả lời nhanh (~15-20 giây):** Dạ, vì nhóm em bám sát `100%` kiến thức đã học trên lớp. Trong slide **`DM3 - Clustering` (Slides 43-44)**, phần chỉ số nội bộ (`Internal Validation`) thầy dạy chính thức gồm `SSE` (phương sai nội cụm), `Davies-Bouldin Index` và `Dunn Index`, **không dạy `Silhouette`**. Bỏ `Silhouette` giúp báo cáo gọn, đúng phạm vi bài giảng và tránh dùng công thức ngoài slide.
- **Nếu thầy hỏi sâu thêm:** Về ý nghĩa 3 chỉ số: **SSE** đo độ gom chặt trong cụm (càng thấp càng tốt, dùng vẽ Elbow); **Davies-Bouldin** đo tỷ lệ độ phân tán nội cụm trên khoảng cách giữa tâm cụm (càng thấp càng tốt); **Dunn Index** lấy khoảng cách nhỏ nhất giữa 2 tâm cụm chia cho đường kính lớn nhất của 1 cụm (càng cao càng tốt). Công thức trong code dùng đúng `pdist` để tính đường kính chính xác.

### Câu 14: Tại sao chọn `K-means` thay vì `AHC (Ward)`?
- **Trả lời nhanh (~15-20 giây):** Dạ, nhóm em đã chạy đối chiếu cả hai ở Mục 4.2 trên cùng không gian `PCA 41D` tại `K = 3`. `K-means` thắng `AHC (Ward)` trên **cả 3 chỉ số**: SSE thấp hơn (`1.387.562,4` so với `1.450.302,4`), Davies-Bouldin thấp hơn (`1,2905` so với `1,3466`), và Dunn Index cao hơn (`0,2861` so với `0,2784`), lại chạy nhanh và tốn ít RAM hơn nhiều khi dữ liệu lớn.
- **Nếu thầy hỏi sâu thêm:** `AHC (Ward)` phải tính và giữ ma trận khoảng cách cặp `O(N^2)` (với `6.500` ảnh tốn vài trăm MB), nên không mở rộng tốt bằng `K-means` có độ phức tạp gần tuyến tính `O(N * K * D * iter)`.

### Câu 15: `Random Grouping` là gì và tại sao phải đối chiếu với nó?
- **Trả lời nhanh (~15-20 giây):** Dạ, `Random Grouping` là chia ngẫu nhiên `6.500` ảnh vào 3 cụm nhưng **giữ nguyên đúng kích thước của 3 cụm thật** (`2.444`, `1.697`, `2.359`), lặp lại `20` lần rồi lấy trung bình. Mục đích là để chứng minh điểm số của `PCA + K-means` đến từ việc học được cấu trúc thật trong ảnh chứ không phải do ăn may hay do tỷ lệ chia cụm.
- **Nếu thầy hỏi sâu thêm:** Kết quả trên [fig3_clustering_vs_random.png](fig3_clustering_vs_random.png) cho thấy chênh lệch áp đảo: SSE `1.387.562,4` vs `5.992.144,0 ± 776,8`; Davies-Bouldin `1,2905` vs `102,9202 ± 23,1395`; Dunn `0,2861` vs `0,0067 ± 0,0018`.

---

## Phần 5: Hạn chế thực tế & Hướng cải thiện

### Câu 16: Hạn chế lớn nhất của mô hình hiện tại là gì?
- **Trả lời nhanh (~15-20 giây):** Dạ, nhóm em nói thẳng từ ảnh thật ở [fig4_cluster_overview.png](fig4_cluster_overview.png): đặc trưng `pixel 32x32 grayscale` **chỉ tách được bố cục viền đen và độ sáng tổng thể của nền** (`K = 3`). Bên trong các cụm `416x416`, ảnh có gạch chéo đậm, gạch ngang, ít gạch và chữ bị mờ vẫn trộn chung; bên trong cụm `288x288`, chữ nét đậm và chữ nét rỗng mờ vẫn nằm chung một cụm.
- **Nếu thầy hỏi sâu thêm:** Nguyên nhân gốc là so sánh cường độ từng điểm ảnh sau khi thu nhỏ rất nhạy với vị trí ký tự, góc xoay, độ sáng nền và nhiễu điểm; đồng thời bỏ mất thông tin màu sắc khi chuyển sang ảnh xám.

### Câu 17: Tại sao đề xuất `DINOv2` ở Mục 5 mà không chạy trong bài chính? Tại sao ghi `384` chiều chứ không phải `583`?
- **Trả lời nhanh (~15-20 giây):** Dạ, nhóm em giữ phần chạy chính `100%` trong phạm vi lý thuyết môn Data Mining (tiền xử lý, Z-score, PCA, K-means) nên **không chạy `DINOv2`** hay Deep Learning để tránh vượt phạm vi bài học. `DINOv2` chỉ được đưa vào Mục 5 như một **hướng cải thiện tiềm năng** cho giai đoạn tiếp theo. Về số chiều, theo kiến trúc chính thức của mô hình **`DINOv2 ViT-S/14`**, vector đặc trưng đầu ra (CLS embedding) có đúng **`384` chiều** (một số ghi chú nháp trước đó ghi nhầm thành `583` chiều nên nhóm đã chỉnh lại cho chuẩn).
- **Nếu thầy hỏi sâu thêm:** Ngoài `DINOv2`, Mục 5 còn nêu 2 hướng cải thiện thực tế rất sát môn học:
  1. **Cắt bỏ viền đen thừa (letterbox)** ở nguồn `288x288` và thử thêm đặc trưng màu/kết cấu (`histogram` màu, `texture`) để phân biệt kiểu nhiễu tốt hơn.
  2. **Hoàn thiện đầu ra chữ OCR:** sau khi có cụm phong cách ổn định, bổ sung tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (`Classification`) cho từng cụm để xuất chuỗi text hoàn chỉnh.

---

## Phần 6: Bản chất toán học hay bị hỏi sâu (PCA, Z-score, Davies-Bouldin)

### Câu 18: Tại sao phương sai PCA đo theo `%` và càng cao càng tốt? Điểm `O` trong hình học PCA là gì?
- **Trả lời nhanh (~15-20 giây):** Dạ, theo **Định lý Pitago** với mọi điểm ảnh chiếu vuông góc lên trục `PC`: `(Tổng phương sai gốc 100%) = (Phương sai giữ lại dọc trục A)^2 + (Sai số chiếu vuông góc B)^2`. Vì tổng là hằng số cố định, nên muốn **sai số mất mát `(B)` càng nhỏ** (`9,95%`) thì **phương sai giữ lại `(A)` phải càng cao** (`90,05%`). Còn điểm **`O`** chính là **bức ảnh trung bình** (tâm trọng lực `(0, 0, ..., 0)` của cả `6.500` ảnh sau khi chuẩn hóa Z-score).
- **Nếu thầy hỏi sâu thêm:**
  - *Ví dụ con cá:* Chụp ngang hông con cá giữ được gần hết chiều dài thân cá (phương sai dọc mặt phẳng ảnh `~95%`, sai số mất mát `~5%`), còn chụp thẳng từ mũi cá dồn hết thành 1 chấm tròn (phương sai giữ lại rất nhỏ). Điểm `O` chính là **tâm bụng con cá** nơi trục `PC` xuyên qua để xoay.
  - *Vì sao đo theo `%`?* Sau Z-score, tổng phương sai gốc bằng đúng số chiều (`1.024` với `32x32`, `4.096` với `64x64`). Chia cho tổng phương sai để đổi ra `%` giúp quy tắc **`80-90%`** ở Slide 29 (`DM 3`) áp dụng thống nhất cho mọi bộ dữ liệu.
  - *Không nhầm với K-means:* PCA có **1 gốc chung `O`** làm chốt xoay trục, còn K-means có **3 tâm cụm riêng `w_0, w_1, w_2`** được tìm sau khi đã chiếu sang `41D`.

### Câu 19: Chuẩn hóa Z-score (`Standard score`) là gì? Tính `mean`, `std` và chuẩn hóa bằng tay ra sao?
- **Trả lời nhanh (~15-20 giây):** Dạ, công thức đúng trên **`DM 2` Slide 19** là `f' = (f - mu) / sigma`, thực hiện **riêng cho từng cột pixel** trên cả `6.500` ảnh. Phép trừ `mu` đưa trung bình cột về `0` (dịch tâm về gốc `O`), còn phép chia `sigma` đưa độ lệch chuẩn về `1` để mọi vị trí pixel (cả vùng viền biến thiên mạnh lẫn vùng chữ biến thiên nhỏ) có trọng số công bằng ngang nhau trước khi chạy PCA và K-means.
- **Nếu thầy hỏi sâu thêm:** Ví dụ nhẩm tay với `4` ảnh × `2` cột pixel:
  - Cột 1 gốc `[5, 95, 125, 215]` -> `mu_1 = 440 / 4 = 110`, phương sai `= 22.500 / 4 = 5.625` -> `sigma_1 = 75`.
  - Cột 2 gốc `[186, 214, 198, 202]` -> `mu_2 = 800 / 4 = 200`, phương sai `= 400 / 4 = 100` -> `sigma_2 = 10`.

| Ảnh | Cột 1 gốc | Cột 1 sau Z-score | Cột 2 gốc | Cột 2 sau Z-score |
|---|---:|---:|---:|---:|
| Ảnh 1 | `5` | **`-1,4`** | `186` | **`-1,4`** |
| Ảnh 2 | `95` | **`-0,2`** | `214` | **`+1,4`** |
| Ảnh 3 | `125` | **`+0,2`** | `198` | **`-0,2`** |
| Ảnh 4 | `215` | **`+1,4`** | `202` | **`+0,2`** |
| Mean / Std mới | `110 / 75` | **`0,0 / 1,0`** | `200 / 10` | **`0,0 / 1,0`** |

  - Trước chuẩn hóa, Cột 1 dao động gấp `7,5` lần Cột 2; sau chuẩn hóa, cả 2 cột đều có `mean = 0, std = 1` và độ lệch tối đa ngang nhau (`±1,4`).

### Câu 20: Chỉ số Davies-Bouldin (DB) là gì? Sao `Random Grouping` lại vọt lên `102,92`?
- **Trả lời nhanh (~15-20 giây):** Dạ, theo **`DM3 - Clustering` (Slide 44)**, tưởng tượng mỗi cụm như 1 hình tròn có bán kính trung bình `mu_i` (độ phân tán nội cụm) và khoảng cách tới tâm cụm khác là `d(w_i, w_j)`. DB lấy trung bình theo từng cụm của tỷ số tệ nhất `max_{j != i} (mu_i + mu_j) / d(w_i, w_j)` (dùng hệ số `1/K` chuẩn, chỉnh lỗi in `1/N` trên slide). **`DB` càng nhỏ càng tốt** vì cụm càng gọn (`mu` nhỏ) và càng đứng xa nhau (`d` lớn).
- **Nếu thầy hỏi sâu thêm:**
  - *Ví dụ cụm đẹp:* 3 cụm bán kính `2`, tâm cách nhau `10` -> `R = (2+2)/10 = 0,4` -> `DB = 0,4`.
  - *Tại sao Random Grouping lên `102,92`?* Khi chia ngẫu nhiên, cụm nào cũng chứa lẫn ảnh `288x288` và `416x416` -> bán kính `mu` phình rất to (`~25`), trong khi 3 tâm cụm **dính gần như trùng khít nhau** tại gốc `O` (`d(w_i, w_j) ~ 0,5`), nên `(25+25)/0,5 = 100`!
  - *Tại sao `K = 2` (`0,4886`) thấp hơn `K = 3` (`1,2905`)?* Vì `K = 2` tách 2 nguồn đứng rất xa nhau (`d` khổng lồ), còn `K = 3` chia tiếp bên trong nguồn `416x416` (2 cụm đứng sát nhau hơn). Tuy nhiên `1,2905` vẫn thấp hơn gần `80` lần so với chia ngẫu nhiên (`102,92`).
  - *Mẹo nhớ so với Dunn Index:* Hai chỉ số là phân số lộn ngược nhau: `DB` = `(độ rộng) / (khoảng cách tâm)` (**càng thấp càng tốt**); `Dunn` = `(khoảng cách tâm nhỏ nhất) / (đường kính lớn nhất)` (**càng cao càng tốt**).
