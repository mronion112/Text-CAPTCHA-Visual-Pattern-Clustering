# Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)

**Nhóm thực hiện:** Nguyễn Hoàng Anh (2410064), Vũ Minh Hoàng (2410325), Nguyễn Quang Vũ Hoàng (2410313), Nguyễn Văn Đức (2411150), Nguyễn Hoàng Minh (2410601), Trần Đức Minh (23BI14280), Phạm Tuấn Tùng Lâm (2410566)

> Ngày chạy (UTC): `2026-12-28T05:52:28.539629+00:00` | Nhãn chữ `captcha_text`: **không sử dụng** | Phạm vi: **toàn bộ 6.500 ảnh không nhãn** (không chia train/valid/test).

> **Tóm tắt ngắn gọn:** Báo cáo thực hiện **Giai đoạn 1** của hệ thống OCR theo đúng quy trình sách vở Data Mining trên toàn bộ **6.500 ảnh Text CAPTCHA** (gộp một tập không nhãn duy nhất, không chia train/valid/test): resize `32x32` ảnh xám (`0-255`, `1.024` chiều), chuẩn hóa Z-score, giảm chiều PCA giữ **90,05%** phương sai (còn **`41` chiều**), và phân cụm bằng **K-means (`K = 3`)**. **Tại sao `41` chiều mà không phải 2D/3D?** Vì slide `DM 3 - Statistics and PCA` (Slide 29) yêu cầu giữ **80-90%** phương sai; 2D chỉ giữ **72,8%** nên chỉ dùng để vẽ minh họa. **Tại sao `K = 3`?** Vì `K = 2` chỉ tách 2 kích thước ảnh nguồn (`288x288` và `416x416`), còn `K = 3` là điểm khuỷu tay SSE rõ nhất (giảm **352.601** từ `K=2` sang `3`, sau đó chậm lại còn **129.524** sang `4`) và đạt Dunn **0,2861** (cao nhất ở nhóm `K >= 3` cân đối cụm). Đánh giá bằng đúng **3 chỉ số trong slide `DM3 - Clustering` (Slides 43-44)**: **SSE = 1.387.562,4** (so với Random **5.992.144,0**), **Davies-Bouldin = 1,2905** (so với **102,92**), **Dunn = 0,2861** (so với **0,0067**).

## 1. Tổng quan bài toán (Study the General Problem of OCR)

**OCR (Optical Character Recognition)** là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với **Text CAPTCHA**, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang hoặc chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.

**Phạm vi của đồ án (đúng trọng tâm môn Data Mining):** Báo cáo này giải quyết **Giai đoạn 1** của hệ thống OCR, gồm **tiền xử lý -> giảm chiều PCA -> phân cụm không giám sát (Visual Pattern Clustering)** để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo **chưa thực hiện** bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).

## 2. Dữ liệu thô (Collect Raw Data)

- **Tổng số ảnh:** **6.500 ảnh RGB** từ 2 nguồn công khai trên Roboflow Universe (giấy phép CC BY 4.0, giữ nguyên pixel gốc):
  - Nguồn `416x416` [[1]](#ref-1): **4.803 ảnh** (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).
  - Nguồn `288x288` [[2]](#ref-2): **1.697 ảnh** (ảnh xám có 2 viền đen trên/dưới).
- **Cách dùng dữ liệu:** Gộp toàn bộ **6.500 ảnh** từ các thư mục có sẵn thành **một tập dữ liệu không nhãn duy nhất** để làm tiền xử lý và phân cụm (đúng `TD-Clustering` / `Labwork 2`). Không chia `train/valid/test` vì giai đoạn này không huấn luyện mô hình phân loại có nhãn.
- **Nguyên tắc không rò rỉ nhãn:** pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.

## 3. Tiền xử lý & Giảm chiều dữ liệu (Pre-process: Resize, Grayscale, Normalize, PCA)

1. **Resize `32x32` + Grayscale (`0-255`):** chuyển mỗi ảnh sang mức xám (`0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector **`1.024` chiều** (cùng hướng biểu diễn ảnh chữ số `Semeion 16x16` trong Labwork 2 [[3]](#ref-3)). Kiểm chứng thực nghiệm trên cùng `6.500` ảnh cho thấy tăng lên `64x64` (`4.096D`, PCA `104D`) hoặc `128x128` (`16.384D`, PCA `172D`, vượt mốc `d ≈ 10^4` nêu ở Slide 34 `DM 3`) cho phân cụm trùng khớp `99,43%` và `99,35%` với `32x32`, nhưng `Davies-Bouldin` xấu dần (`1,2905 -> 1,4853 -> 1,6279`), `Dunn Index` giảm dần (`0,2861 -> 0,2659 -> 0,2524`), và RAM tăng gấp `4-16` lần.
2. **Chuẩn hóa Standard Score / Z-score (`DM 2`, Slide 19):** đưa từng chiều pixel về `mean = 0, std = 1` trên toàn bộ **6.500 ảnh**:

$$f' = \frac{f - \mu}{\sigma}$$

3. **Giảm chiều PCA (`DM 3 - Statistics and PCA`, Slides 17, 27 & 29):** đưa dữ liệu về tâm trung bình, tính vector riêng của ma trận hiệp phương sai `C`, rồi chiếu dữ liệu lên `p` thành phần chính đầu tiên:

$$X_{\text{adj}} = X - \operatorname{mean}(X), \qquad C\mathbf{v} = \lambda\mathbf{v}, \qquad Y = V^T X_{\text{adj}}^T$$

Chọn số thành phần chính giữ **90%** phương sai (đúng quy tắc 80-90% ở Slide 29), nén **`1.024 -> 41` chiều** (tổng phương sai giữ lại: **90,05%**, tương đương sai số mất mát sau phép chiếu chỉ còn **9,95%**). Để so sánh: 2D (`PC1+PC2`) chỉ giữ **72,8%** phương sai nên chỉ dùng để vẽ biểu đồ 2D; ngưỡng 80% cần `6` chiều.

![Sơ đồ toàn bộ quy trình tiền xử lý và phân cụm](../../benchmark/results/fig0_full_pipeline.png)

![Phân tích PCA trên toàn bộ dữ liệu](../../benchmark/results/fig1_pca_analysis.png)

## 4. Thuật toán chính & Kết quả phân cụm (Main Algorithm & Results)

Thuật toán chính là **K-means** (`DM3 - Clustering`, Slide 28; `init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), dùng khoảng cách Euclidean (`DM 2`, Slide 20) để gán cụm và cập nhật tâm:

$$D(\mathbf{x}_1, \mathbf{x}_2) = \sqrt{\sum_{i=1}^{d} (x_{1,i} - x_{2,i})^2}$$

$$k = \arg\min_{k=1,\dots,K} \|x_i - w_k\|^2, \qquad w_k = \frac{1}{n_k}\sum_{j=1}^{n_k} x_j$$

Đánh giá bằng đúng **3 chỉ số nội bộ có trong slide `DM3 - Clustering` (Slides 43-44)**:
- **SSE (Sum of Squared Errors, Slide 28 & 43):** tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm (càng thấp càng tốt, dùng để tìm điểm khuỷu tay Elbow):

$$\text{SSE} = \sum_{k=1}^{K}\sum_{x_i \in C_k} \|x_i - w_k\|^2$$

- **Davies-Bouldin Index (DB, Slide 44):** tỷ lệ độ phân tán nội cụm trên khoảng cách giữa hai tâm cụm (càng thấp càng tốt; dùng hệ số chuẩn `1/K` thay cho lỗi in `1/N` trên slide):

$$\text{DB} = \frac{1}{K}\sum_{i=1}^{K}\max_{j,\, i \neq j}\frac{\mu_i + \mu_j}{d(w_i, w_j)}, \qquad \mu_i = \frac{1}{n_i}\sum_{j=1}^{n_i} d(w_i, x_j)$$

- **Dunn Index (Slide 44):** tỷ lệ giữa khoảng cách nhỏ nhất giữa hai tâm cụm và đường kính lớn nhất của một cụm (càng cao càng tốt):

$$\text{Dunn} = \min_{i=1,\dots,K}\left(\min_{j=1,\dots,K;\, i \neq j}\frac{d(w_i, w_j)}{\max_{l=1,\dots,K}\Delta(l)}\right), \qquad \Delta(l) = \max_{x, y \in C_l} d(x, y)$$

### 4.1. Chọn số cụm `K` (trên toàn bộ 6.500 ảnh)

| K | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) | Min-Max |
|---:|---:|---:|---:|---|
| 2 | 1.740.163,5 | 0,4886 | 0,9389 | 1697-4803 |
| **3** | 1.387.562,4 | 1,2905 | 0,2861 | 1697-2444 |
| 4 | 1.258.038,7 | 1,2712 | 0,2861 | 792-2444 |
| 5 | 1.138.837,2 | 1,3881 | 0,2727 | 753-2193 |
| 6 | 1.072.323,3 | 1,6245 | 0,1958 | 704-1519 |
| 7 | 1.024.886,7 | 1,6992 | 0,1807 | 459-1344 |
| 8 | 992.003,5 | 1,8411 | 0,1760 | 387-1266 |

![Chọn K bằng SSE, Davies-Bouldin và Dunn Index](../../benchmark/results/fig2_k_selection.png)

Lý do chọn **`K = 3`**: `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` vs `416x416`). Từ `K >= 3`, **`K = 3`** là điểm khuỷu tay (Elbow) rõ nhất trên đồ thị SSE (giảm **352.601** từ `K=2->3`, rồi giảm chậm lại còn **129.524** từ `K=3->4`), đạt **Dunn Index 0,2861** (ngang `K = 4` ở mức 4 chữ số thập phân nhưng `K = 4` bị tách lẻ thành cụm nhỏ 792 ảnh), giữ **Davies-Bouldin** ở mức thấp và kích thước 3 cụm cân đối, đồng thời tách thêm được nhóm nền sáng vs nền pastel đậm bên trong nguồn `416x416`.

### 4.2. So sánh các cách biểu diễn và thuật toán (`K = 3`, 6.500 ảnh)

| Phương pháp | Số chiều | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) |
|---|---:|---:|---:|---:|
| `Original 1024D (Z-score) + K-means` | 1024 | 2.049.834,6 | 1,5595 | 0,2571 |
| `PCA 2D + K-means` | 2 | 243.541,7 | 0,4447 | 0,4873 |
| **`PCA 41D (90%) + K-means`** | 41 | 1.387.562,4 | 1,2905 | 0,2861 |
| `PCA 41D (90%) + AHC (Ward)` | 41 | 1.450.302,4 | 1,3466 | 0,2784 |

Nhận xét: không gian `2D` (`PC1+PC2`) cho SSE/DB/Dunn thấp/cao hơn về mặt con số vì **chỉ giữ 72,8% phương sai** (đã lược bỏ 27,2% thông tin ảnh nên khoảng cách Euclidean ngắn lại, không nên so trực tiếp độ lớn SSE giữa các số chiều khác nhau). Theo quy tắc **80-90%** của slide `DM 3` (Slide 29), **`PCA 41D (90%) + K-means`** vừa giảm mạnh SSE, Davies-Bouldin và tăng Dunn rõ rệt so với chạy trực tiếp trên `1024D`, vừa giữ đủ thông tin ảnh; đồng thời cho kết quả tốt hơn `AHC (Ward)` trên cùng `41D` với tốc độ nhanh hơn.

### 4.3. So sánh `PCA + K-means (K = 3)` với `Random Grouping` (6.500 ảnh)

| Phương pháp | K | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) | Ghi chú |
|---|---:|---:|---:|---:|---|
| `clustering` | 3 | 1.387.562,4 | 1,2905 | 0,2861 | Fit Z-score + PCA 41D + K-means trên toàn bộ ảnh |
| `random_grouping` | 3 | 5.992.144,0 ± 776,8 | 102,9202 ± 23,1395 | 0,0067 ± 0,0018 | Trung bình 20 lần chia ngẫu nhiên (cùng kích thước cụm) |

Trên toàn bộ **6.500 ảnh**, phân cụm `PCA + K-means` giảm SSE từ **5.992.144,0** xuống **1.387.562,4**, giảm Davies-Bouldin từ **102,92** xuống **1,2905**, và tăng Dunn Index từ **0,0067** lên **0,2861**, chứng tỏ thuật toán gom cụm thực sự tìm được cấu trúc chứ không chia ngẫu nhiên.

![So sánh Clustering vs Random Grouping](../../benchmark/results/fig3_clustering_vs_random.png)

### 4.4. Tóm tắt 3 cụm phát hiện được

| Cụm | Tổng ảnh | Tỷ lệ | 288x288 | 416x416 | Độ sáng TB (0-255) | Mô tả trực quan |
|---:|---:|---:|---:|---:|---:|---|
| `00` | 2.444 | 37,6% | 0 | 2.444 | 209,9 | Ảnh màu 416x416 nền pastel đậm/tối hơn |
| `01` | 1.697 | 26,1% | 1.697 | 0 | 90,6 | Ảnh xám 288x288 có 2 viền đen trên/dưới, chữ và nền trắng ở giữa |
| `02` | 2.359 | 36,3% | 0 | 2.359 | 234,0 | Ảnh màu 416x416 nền trắng/pastel rất sáng (nhiều khoảng sáng) |

![Ảnh đại diện các cụm](../../benchmark/results/fig4_cluster_overview.png)

## 5. Phân tích hạn chế & Hướng cải thiện (Analyze Results & Propose to Improve)

### Hạn chế thực tế quan sát được từ ảnh kết quả

Quan sát trực tiếp `../../benchmark/results/fig4_cluster_overview.png`, biểu diễn `pixel 32x32 grayscale` **chỉ tách được theo bố cục viền đen và độ sáng tổng thể của nền** (`K = 3`):
- Bên trong các cụm ảnh `416x416`, vẫn còn trộn lẫn nhiều kiểu nhiễu khác nhau như đường gạch chéo đậm, đường gạch ngang, ảnh ít gạch, và chữ bị làm mờ (blur).
- Bên trong cụm ảnh `288x288`, chữ nét đậm và chữ nét rỗng mờ nhạt vẫn bị gộp chung vào một cụm.
- Nguyên nhân cốt lõi: so sánh trực tiếp cường độ từng điểm ảnh sau khi thu nhỏ về `32x32` rất nhạy với vị trí chữ cái, góc xoay, độ sáng nền và nhiễu điểm; đồng thời bỏ mất thông tin màu sắc.

### 3 hướng cải thiện đề xuất (ngoài phạm vi chạy chính)

1. **Thay vector pixel `32x32` bằng mô hình trích xuất đặc trưng ảnh sâu:** Ví dụ **DINOv2 (`ViT-S/14`)** mã hóa mỗi ảnh thành vector đặc trưng **`384` chiều** (lưu ý: không phải `583` chiều), giúp nắm bắt hình dạng, đường gạch và độ mờ bất biến hơn với vị trí ký tự.
2. **Chuẩn hóa viền đen letterbox và bổ sung đặc trưng màu/texture:** Cắt bỏ phần viền đen thừa trên/dưới ở nguồn `288x288` và kết hợp thêm histogram màu/đặc trưng kết cấu để mô tả nhiễu tốt hơn.
3. **Hoàn thiện pipeline OCR đầu ra chuỗi text:** Sau khi có cụm phong cách ảnh ổn định, bổ sung dữ liệu tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (Classification) cho từng cụm để xuất ra chuỗi text CAPTCHA hoàn chỉnh.

## 6. Kết luận (Conclusion)

Quy trình Data Mining thuần sách vở (`32x32` grayscale `0-255` -> Standard score -> PCA `41D` giữ `90,05%` phương sai -> K-means `K = 3`) trên toàn bộ **6.500 ảnh không nhãn** cho thấy hiệu quả tổ chức dữ liệu vượt trội so với chia nhóm ngẫu nhiên trên cả 3 chỉ số trong slide (`SSE`, `Davies-Bouldin`, `Dunn Index`). Kết quả tách sạch 2 nguồn độ phân giải và phân tầng thêm độ sáng nền trong nguồn `416x416`, tạo tiền đề rõ ràng để nâng cấp đặc trưng và nối sang mô-đun nhận diện chuỗi ký tự ở Giai đoạn 2.

## Tài liệu tham khảo & Nguồn dữ liệu (References)

- <a id="ref-1"></a>**[1]** Bi B Trng, *CAPTCHA 4 Characters (Version 4)*, Roboflow Universe (nguồn `416x416`), License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). URL: https://universe.roboflow.com/bi-b-trng/captcha-4-characters
- <a id="ref-2"></a>**[2]** Testing, *Yolo Captcha Test (Version 7)*, Roboflow Universe (nguồn `288x288`), License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). URL: https://universe.roboflow.com/testing-a8gzs/yolo-captcha-test
- <a id="ref-3"></a>**[3]** Dr. Nhat-Quang Doan, *Data Mining Lecture Slides (`DM 2 - Data Preparation and Analysis`, `DM 3 - Statistics and PCA`, `DM3 - Clustering`, `TD-Clustering`)*, USTH.
