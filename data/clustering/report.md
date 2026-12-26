# Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)

> Ngày chạy (UTC): `2026-12-26T16:21:05.656882+00:00` | Nhãn chữ `captcha_text`: **không sử dụng** | Fit Z-score, PCA & K-means: **chỉ trên `train` (5200 ảnh)**.

## 1. Tổng quan bài toán (Study the General Problem of OCR)

**OCR (Optical Character Recognition)** là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với **Text CAPTCHA**, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang/chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.

**Phạm vi của đồ án (đúng trọng tâm môn Data Mining):** Báo cáo này giải quyết **Giai đoạn 1** của hệ thống OCR, gồm **tiền xử lý -> giảm chiều PCA -> phân cụm không giám sát (Visual Pattern Clustering)** để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo **chưa thực hiện** bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).

## 2. Dữ liệu thô (Collect Raw Data)

- **Tổng số ảnh:** **6500 ảnh RGB** (từ 2 nguồn công khai trên Roboflow Universe, giữ nguyên pixel gốc):
  - Nguồn `288x288`: **1697 ảnh** (ảnh xám có 2 viền đen trên/dưới).
  - Nguồn `416x416`: **4803 ảnh** (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).
- **Chia tập cố định:** `train = 5200` (80%), `valid = 650` (10%), `test = 650` (10%).
- **Nguyên tắc không rò rỉ nhãn:** pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.

## 3. Tiền xử lý & Giảm chiều dữ liệu (Pre-process: Resize, Grayscale, Normalize, PCA)

1. **Resize `32x32` + Grayscale (`0-255`):** chuyển mỗi ảnh về mức xám (`L`, giá trị `0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector **`1024` chiều** (giống cách biểu diễn ảnh chữ số `Semeion` trong Labwork 2).
2. **Chuẩn hóa Z-score (`StandardScaler`):** đưa từng chiều pixel về `mean = 0, std = 1`, chỉ fit trên `train`.
3. **Giảm chiều PCA:** chọn số thành phần chính giữ **90%** phương sai (đúng gợi ý 80-90% trong slide `DM 3`), nén **`1024 -> 41` chiều** (tổng phương sai giữ lại: **`90.08%`**). Để tham chiếu: ngưỡng 80% cần `6` chiều.

![Phân tích PCA trên tập train](../../benchmark/results/fig1_pca_analysis.png)

## 4. Thuật toán chính & Kết quả phân cụm (Main Algorithm & Results)

Thuật toán chính là **K-means** (`init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), đánh giá bằng **3 chỉ số cốt lõi dễ giải thích**:
- **SSE (Sum of Squared Errors):** tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm (`sum ||x_i - w_{c_i}||^2`), **càng thấp càng tốt** (dùng để xem điểm khuỷu tay Elbow).
- **Davies-Bouldin Index (DB):** mức chồng lấn giữa các cụm (có trong slide `DM3 - Clustering`), **càng thấp càng tốt**.
- **Silhouette Score:** mức gắn kết trong cụm so với cụm gần nhất (từ `-1` đến `1`), **càng cao càng tốt**.

### 4.1. Chọn số cụm `K` (trên tập `valid`, chưa đụng `test`)

| K | Valid SSE (↓) | Valid Davies-Bouldin (↓) | Valid Silhouette (↑) | Min-Max |
|---:|---:|---:|---:|---|
| 2 | 178793.2 | 0.4909 | 0.6472 | 169-481 |
| **3** | 141322.8 | 1.2651 | 0.3568 | 169-244 |
| 4 | 128947.8 | 1.2443 | 0.2981 | 82-244 |
| 5 | 116131.4 | 1.3768 | 0.2896 | 82-205 |
| 6 | 109758.5 | 1.6047 | 0.2250 | 82-141 |
| 7 | 104518.5 | 1.6630 | 0.2274 | 50-126 |
| 8 | 101114.7 | 1.8108 | 0.2179 | 42-119 |

![Chọn K trên tập valid](../../benchmark/results/fig2_k_selection.png)

Lý do chọn **`K = 3`**: `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` vs `416x416`). Từ `K >= 3`, **`K = 3`** đạt Silhouette cao nhất và Davies-Bouldin gần thấp nhất trong khi kích thước cụm vẫn rất cân đối, và tách thêm được nhóm nền sáng vs nền pastel đậm bên trong nguồn `416x416`.

### 4.2. So sánh ngắn gọn trên tập `valid` (`K = 3`)

| Phương pháp | Số chiều | Valid SSE (↓) | Valid DB (↓) | Valid Silhouette (↑) |
|---|---:|---:|---:|---:|
| `Original 1024D (Z-score) + K-means` | 1024 | 210931.4 | 1.5299 | 0.3032 |
| `PCA 41D (90%) + K-means` | 41 | 141322.8 | 1.2651 | 0.3568 |
| `PCA 41D (90%) + AHC (Ward)` | 41 | 143741.7 | 1.2794 | 0.3570 |

Nhận xét: sau khi giảm từ `1024` xuống `41` chiều bằng PCA, K-means cải thiện rõ cả Davies-Bouldin lẫn Silhouette so với chạy trực tiếp trên `1024D`, và cho kết quả tương đương AHC (Ward) với tốc độ nhanh hơn.

### 4.3. Kết quả chính thức (`train` / `valid` / `test`) và so sánh `Random Grouping`

| Split | Phương pháp | K | SSE (↓) | Davies-Bouldin (↓) | Silhouette (↑) | Ghi chú |
|---|---|---:|---:|---:|---:|---|
| `train` | `clustering` | 3 | 1114004.4 | 1.2964 | 0.3512 | Fit Z-score + PCA + K-means chỉ trên train |
| `valid` | `clustering` | 3 | 141322.8 | 1.2651 | 0.3568 | Fit Z-score + PCA + K-means chỉ trên train |
| `valid` | `random_grouping` | 3 | 603099.2 ± 1437.9 | 29.5261 ± 5.9170 | -0.0190 ± 0.0057 | Trung bình 20 lần chia ngẫu nhiên (cùng kích thước cụm) |
| `test` | `clustering` | 3 | 128290.1 | 1.2377 | 0.3642 | Fit Z-score + PCA + K-means chỉ trên train |
| `test` | `random_grouping` | 3 | 587545.2 ± 1093.3 | 32.7481 ± 6.9613 | -0.0196 ± 0.0095 | Trung bình 20 lần chia ngẫu nhiên (cùng kích thước cụm) |

Trên tập `test` giữ riêng, phân cụm `PCA + K-means` giảm SSE từ **587545.2** xuống **128290.1**, giảm Davies-Bouldin từ **32.75** xuống **1.2377**, và tăng Silhouette từ **-0.0196** lên **0.3642** (tương đồng với `valid`: Sil **0.3568** vs Random **-0.0190**).

![So sánh Clustering vs Random Grouping](../../benchmark/results/fig3_clustering_vs_random.png)

### 4.4. Tóm tắt 3 cụm phát hiện được

| Cụm | Tổng ảnh | Tỷ lệ | Train | Valid | Test | 288x288 | 416x416 | Độ sáng TB (0-255) | Mô tả trực quan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `00` | 2445 | 37.6% | 1965 | 237 | 243 | 0 | 2445 | 209.9 | Ảnh màu 416x416 nền pastel đậm/tối hơn |
| `01` | 1697 | 26.1% | 1358 | 169 | 170 | 1697 | 0 | 90.6 | Ảnh xám 288x288 có 2 viền đen trên/dưới, chữ và nền trắng ở giữa |
| `02` | 2358 | 36.3% | 1877 | 244 | 237 | 0 | 2358 | 234.0 | Ảnh màu 416x416 nền trắng/pastel rất sáng (nhiều khoảng sáng) |

![Ảnh đại diện các cụm](../../benchmark/results/fig4_cluster_overview.png)

## 5. Phân tích hạn chế & Hướng cải thiện (Analyze Results & Propose to Improve)

### Hạn chế thực tế quan sát được từ ảnh kết quả

Quan sát trực tiếp `../../benchmark/results/fig4_cluster_overview.png`, biểu diễn `pixel 32x32 grayscale` **chỉ tách được theo bố cục viền đen và độ sáng tổng thể của nền** (`K = 3`):
- Bên trong các cụm ảnh `416x416`, vẫn còn trộn lẫn nhiều kiểu nhiễu khác nhau như đường gạch chéo đậm, đường gạch ngang, ảnh ít gạch, và chữ bị làm mờ (blur).
- Bên trong cụm ảnh `288x288`, chữ nét đậm và chữ nét rỗng mờ nhạt vẫn bị gộp chung vào một cụm.
- Nguyên nhân cốt lõi: so sánh trực tiếp cường độ từng điểm ảnh sau khi thu nhỏ về `32x32` rất nhạy với vị trí chữ cái, góc xoay, độ sáng nền và nhiễu điểm; đồng thời bỏ mất thông tin màu sắc.

### 3 hướng cải thiện đề xuất (ngoài phạm vi chạy chính)

1. **Thay vector pixel `32x32` bằng mô hình trích xuất đặc trưng ảnh sâu:** Ví dụ **DINOv2 (`ViT-S/14`)** mã hóa mỗi ảnh thành vector đặc trưng **`384` chiều** (lưu ý: không phải `583` chiều), giúp nắm bắt hình dạng, đường gạch và độ mờ bất biến hơn với vị trí ký tự.
2. **Chuẩn hóa viền đen letterbox ở nguồn `288x288`:** Cắt bỏ phần viền đen thừa trên/dưới trước khi đưa vào trích xuất đặc trưng để thuật toán tập trung vào vùng chứa chữ.
3. **Hoàn thiện pipeline OCR đầu ra chuỗi text:** Sau khi có cụm phong cách ảnh ổn định, bổ sung dữ liệu tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (Classification) cho từng cụm để xuất ra chuỗi text CAPTCHA hoàn chỉnh.
