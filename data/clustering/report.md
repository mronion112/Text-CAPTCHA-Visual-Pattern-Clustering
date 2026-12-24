# Báo cáo Phân cụm Đặc trưng Thị giác Text CAPTCHA (Phase 2)

> Ngày chạy (UTC): `2026-12-24T17:21:27.081233+00:00` | Nhãn chữ `captcha_text`: **không sử dụng** | Fit PCA & KMeans: **chỉ trên `train` (5200 ảnh)**.

## 1. Cấu hình đã chốt

- **Encoder:** `dinov2_vits14` (frozen, pooling `cls`, `384` chiều, resize vuông `224x224` bicubic).
- **Chuẩn hóa & giảm chiều:** L2-normalize đầu vào + PCA giữ `0.95` phương sai (`384 -> 80` chiều, tổng phương sai giữ lại: `0.9506`).
- **Thuật toán:** `KMeans(n_clusters=6, n_init=20, max_iter=300, random_state=42)`.
- **Tái lập artifacts:** Đã xác minh `predict_from_artifacts()` khớp **100%** với `data/clustering/assignments.csv` trên cả `6500` ảnh (`train=5200`, `valid=650`, `test=650`).

### Bằng chứng chọn `K` (trên `train` -> `valid`, chưa đụng `test`)

| K | Valid Silhouette | Valid Davies-Bouldin | Valid Calinski-Harabasz | Valid Min-Max |
|---:|---:|---:|---:|---|
| 2 | 0.5133 | 0.7243 | 782.3 | 169-481 |
| 3 | 0.2574 | 1.8247 | 485.1 | 169-287 |
| 4 | 0.2024 | 1.6980 | 372.4 | 84-287 |
| 5 | 0.1939 | 1.8966 | 316.1 | 84-176 |
| **6** | 0.1958 | 1.8623 | 271.3 | 66-173 |
| 7 | 0.1906 | 2.0279 | 234.8 | 53-154 |
| 8 | 0.1829 | 2.2291 | 209.6 | 43-126 |
| 9 | 0.1753 | 2.2460 | 189.4 | 41-120 |
| 10 | 0.1665 | 2.3130 | 172.5 | 42-119 |
| 12 | 0.1519 | 2.5578 | 145.8 | 22-85 |

Lý do chọn `K = 6`: `K = 2` chỉ tách 2 nguồn ảnh (`416x416` vs `288x288`); `K = 3, 4` kém ổn định khi đổi seed; `K = 6` đạt cực trị cục bộ tốt hơn cả `K = 5` lẫn `K = 7` trên Silhouette và Davies-Bouldin, có độ ổn định cao nhất trong mọi `K > 2`, và tách rõ các phong cách thị giác dễ mô tả.

## 2. Kết quả theo 5 nhóm tiêu chí đánh giá

### 2.1. Chất lượng phân cụm (Cluster Quality)

| Split | Không gian | N | Silhouette (cao tốt) | Davies-Bouldin (thấp tốt) | Calinski-Harabasz (cao tốt) | Min-Max |
|---|---|---:|---:|---:|---:|---|
| `train` | `l2_pca_80` | 5200 | 0.1840 | 1.9416 | 2118.16 | 673-1259 |
| `train` | `l2_384_ref` | 5200 | 0.1645 | 2.0964 | 1829.61 | 673-1259 |
| `valid` | `l2_pca_80` | 650 | 0.1958 | 1.8623 | 271.26 | 66-173 |
| `valid` | `l2_384_ref` | 650 | 0.1747 | 2.0168 | 232.76 | 66-173 |
| `test` | `l2_pca_80` | 650 | 0.1848 | 1.9304 | 272.20 | 77-162 |
| `test` | `l2_384_ref` | 650 | 0.1644 | 2.0865 | 233.34 | 77-162 |

### 2.2. Nhất quán đặc trưng thị giác (Semantic Consistency - chờ gán nhãn thủ công)

- Đã tạo mẫu gán nhãn mù gồm **180 ảnh `test`** (đã xáo trộn ngẫu nhiên, không có `cluster_id` hay `captcha_text`) tại `benchmark/results/manual_labeling_template.csv`.
- Sau khi reviewer điền các cột thuộc tính thị giác (`distortion_level`, `background_noise`, `line_type`, `blur_level`, `contrast_level`), chạy:
  ```bash
  python -m benchmark.evaluation.score_semantic_labels --assignments data/clustering/assignments.csv --labels benchmark/results/manual_labeling_template.csv
  ```
- Trạng thái hiện tại: **chưa có nhãn thủ công độc lập** (không dùng `captcha_text` thay thế).

### 2.3. Độ ổn định (Clustering Stability - trên `train`)

| Kiểm tra | Số lần / cặp | ARI mean ± std | ARI min | NMI mean ± std | Ghi chú |
|---|---|---:|---:|---:|---|
| seed_stability | 20 runs / 190 pairs | 0.9709 ± 0.0799 | 0.7304 | 0.9766 ± 0.0577 | KMeans n_init=5 across 20 seeds on train |
| subsample_stability | 10 runs / 45 pairs | 0.9771 ± 0.0061 | 0.9602 | 0.9698 ± 0.0068 | ratio=0.8, min_overlap=3302 IDs |

### 2.4. Khả năng diễn giải cụm (Interpretability)

- Ảnh tổng hợp toàn bộ 6 cụm: `data/clustering/representative_images/overview_k6.png`.
- Ảnh chi tiết từng cụm (12 ảnh gần tâm + 8 ảnh ngẫu nhiên): `data/clustering/representative_images/cluster_00.png` .. `cluster_05.png`.

| Cụm | Tổng ảnh | Tỷ lệ | Train | Valid | Test | 288x288 | 416x416 | Khoảng cách TB | Mô tả thị giác quan sát thực tế (chờ reviewer độc lập xác nhận) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `00` | 846 | 13.0% | 703 | 66 | 77 | 0 | 846 | 0.3953 | Nền sáng/pastel, chữ nét rõ, **đường gạch chéo đậm** cắt qua ký tự, chấm nhiễu |
| `01` | 849 | 13.1% | 685 | 85 | 79 | 849 | 0 | 0.2295 | Ảnh xám viền đen trên/dưới, **chữ xám-đen đậm, tương phản cao**, có đường gạch mảnh |
| `02` | 1488 | 22.9% | 1171 | 155 | 162 | 0 | 1488 | 0.3394 | Nền pastel, chữ nét rõ sắc cạnh, **đường cong/ngang** cắt qua kèm chấm nhiễu |
| `03` | 890 | 13.7% | 709 | 87 | 94 | 0 | 890 | 0.3275 | Nền trắng/pastel rất sáng, chữ nét rõ, **ít/không có đường gạch** (chủ yếu chấm nhiễu) |
| `04` | 1579 | 24.3% | 1259 | 173 | 147 | 0 | 1579 | 0.3423 | Nền pastel, chữ **bị nhòe/mờ (blur)** kèm đường ngang cắt qua và chấm nhiễu |
| `05` | 848 | 13.0% | 673 | 84 | 91 | 848 | 0 | 0.2007 | Ảnh xám viền đen trên/dưới, **chữ nét rỗng/rất mờ nhạt, tương phản thấp** |

### 2.5. Hiệu quả tổ chức dữ liệu (Data Organization: Raw vs Random vs Clustering)

| Split | Phương pháp | K | Silhouette | Davies-Bouldin | Calinski-Harabasz | Ghi chú |
|---|---|---:|---:|---:|---:|---|
| `valid` | Raw Dataset | 1 | n/a | n/a | n/a | Ungrouped dataset baseline (no fake cluster scores assigned) |
| `valid` | random_grouping | 6 | -0.0429 ± 0.0138 | 21.3143 | 1.01 | Mean across 20 permutations preserving exact cluster sizes |
| `valid` | clustering | 6 | 0.1958 | 1.8623 | 271.26 | Fitted on train only; predicted via saved pca.joblib + kmeans.joblib |
| `test` | Raw Dataset | 1 | n/a | n/a | n/a | Ungrouped dataset baseline (no fake cluster scores assigned) |
| `test` | random_grouping | 6 | -0.0393 ± 0.0104 | 21.6786 | 1.00 | Mean across 20 permutations preserving exact cluster sizes |
| `test` | clustering | 6 | 0.1848 | 1.9304 | 272.20 | Fitted on train only; predicted via saved pca.joblib + kmeans.joblib |

Biểu đồ so sánh: `benchmark/results/data_organization_chart.png` và phân bố 2D tập test: `benchmark/results/pca_2d_test_clusters.png`.

## 3. Giới hạn & Lưu ý

- Tập dữ liệu đến từ 2 nguồn Roboflow có khác biệt lớn về kích thước gốc (`288x288` xám viền đen vs `416x416` màu), nên cụm `K=6` tách bạch 100% giữa 2 nguồn trước khi tách phong cách con bên trong mỗi nguồn.
- Embedding DINOv2 được trích xuất với `exact_square_resize` `(224x224)` (phù hợp vì cả 2 nguồn hiện tại đều vuông).
- Đánh giá Semantic Consistency (Purity/NMI/ARI) và Cohen's Kappa cần nhãn thị giác thủ công từ reviewer độc lập; `captcha_text` không được phép dùng làm nhãn đánh giá.
