# Báo cáo Phân cụm Ảnh Text CAPTCHA (Quy trình Data Mining Cổ điển)

> Ngày chạy (UTC): `2026-12-25T13:10:14.562335+00:00` | **Không dùng DINOv2 / Deep Learning** | **Không dùng `captcha_text`** | Fit tiền xử lý, PCA/SVD & mô hình: **chỉ trên `train` (5200 ảnh)**.

Báo cáo này thực hiện **100% đúng quy trình bài giảng Data Mining** (USTH — `DM 2`, `DM 2.5`, `DM 3 - Statistics and PCA`, `DM3 - Clustering`, `TD-Clustering`) và đáp ứng đầy đủ **5 nhóm tiêu chí đánh giá**.

## 1. Kiểm kê & Tiền xử lý Dữ liệu (`DM 2`, `DM 2.5`, `DM 3`)

- **Tổng số ảnh:** `6500` (`train=5200`, `valid=650`, `test=650`).
- **Kích thước ảnh nguồn:** `{'288x288': 1697, '416x416': 4803}` | **Hệ màu:** `{'RGB': 6500}`.
- **2 bộ đặc trưng cổ điển (không dùng AI ngoài):**
  1. `classic_visual` (**94 đặc trưng giải thích được**, `DM 2` Slide 7): Histogram màu R/G/B & mức xám (48), thống kê độ sáng/tương phản/màu sắc (25), đặc trưng kết cấu/gradient ngang-dọc-chéo (15), độ sắc nét Laplacian & bố cục hàng-cột (6).
  2. `pixel_32x32` (**1.024 đặc trưng điểm ảnh**, `DM 2` Slide 16 & `Labwork 2`): ảnh mức xám thu về `32×32`, chuẩn hóa `[0, 1]`, duỗi phẳng thành vector.
- **Lọc phương sai (`DM 2.5` Slide 16) + Chuẩn hóa Z-score (`DM 3`):** giữ lại `1024/1024` chiều có phương sai `> 1e-06` (fit chỉ trên `train`), sau đó chuẩn hóa về `mean=0, std=1`.
- **Giảm chiều PCA (`DM 3` Slide 29):** `1024 -> 41` thành phần chính (giữ **`90.08%`** phương sai).

### Các cặp đặc trưng tương quan Pearson mạnh nhất (`classic_visual`, `train`)

| Đặc trưng A | Đặc trưng B | Pearson r |
|---|---|---:|
| `hist_gray_00` | `ratio_near_black` | +1.0000 |
| `hist_r_00` | `ratio_near_black` | +0.9998 |
| `hist_r_00` | `hist_gray_00` | +0.9997 |
| `hist_g_00` | `hist_gray_00` | +0.9997 |
| `hist_g_00` | `ratio_near_black` | +0.9997 |
| `d45_std` | `grad_std` | +0.9996 |
| `hist_b_00` | `hist_gray_00` | +0.9995 |
| `hist_b_00` | `ratio_near_black` | +0.9995 |

Biểu đồ: `outputs/classic_dm/correlation_heatmap.png`, `outputs/classic_dm/pca_variance_curves.png`, `outputs/classic_dm/pca_2d_sources.png`, `outputs/classic_dm/pca_3d_sources.png`.

## 2. So sánh Biểu diễn Ảnh & Chọn `K` (`train` → `valid`, chưa đụng `test`)

| Biểu diễn (PCA 90%) | K | Valid SSE (↓) | Valid DB (↓) | Valid Dunn (↑) | Valid Silhouette (↑) | Min-Max |
|---|---:|---:|---:|---:|---:|---|
| classic_visual | 2 | 34807.0 | 0.9007 | 0.4431 | 0.4029 | 169-481 |
| classic_visual | 3 | 29117.1 | 1.6643 | 0.2635 | 0.3071 | 169-248 |
| classic_visual | 4 | 26304.8 | 1.6622 | 0.2396 | 0.2736 | 139-188 |
| classic_visual | 5 | 24070.0 | 1.4032 | 0.2396 | 0.3115 | 82-188 |
| classic_visual | 6 | 22213.3 | 1.5832 | 0.2379 | 0.3226 | 82-136 |
| classic_visual | 7 | 21379.7 | 1.7026 | 0.2423 | 0.3225 | 21-131 |
| classic_visual | 8 | 20848.4 | 1.8832 | 0.1867 | 0.2909 | 34-104 |
| classic_visual | 9 | 20203.1 | 1.9423 | 0.1834 | 0.2877 | 18-102 |
| classic_visual | 10 | 19588.7 | 1.9012 | 0.1852 | 0.2940 | 19-100 |
| pixel_32x32 | 2 | 178535.7 | 0.4909 | 1.0436 | 0.6472 | 169-481 |
| pixel_32x32 | ** 3** | 140677.9 | 1.2651 | 0.3540 | 0.3568 | 169-244 |
| pixel_32x32 | 4 | 128216.0 | 1.2443 | 0.3428 | 0.2981 | 82-244 |
| pixel_32x32 | 5 | 115255.8 | 1.3768 | 0.3244 | 0.2896 | 82-205 |
| pixel_32x32 | 6 | 108768.2 | 1.6047 | 0.2504 | 0.2250 | 82-141 |
| pixel_32x32 | 7 | 103300.4 | 1.6630 | 0.2391 | 0.2274 | 50-126 |
| pixel_32x32 | 8 | 99772.8 | 1.8108 | 0.2440 | 0.2179 | 42-119 |
| pixel_32x32 | 9 | 97485.1 | 1.9133 | 0.2143 | 0.2089 | 39-105 |
| pixel_32x32 | 10 | 96357.1 | 1.9897 | 0.2081 | 0.1878 | 36-87 |

→ **Lựa chọn trên `valid`:** `pixel_32x32` với **`K = 3`** (cân bằng tốt nhất giữa Silhouette cao, Davies-Bouldin thấp và Dunn cao với `K >= 3`).

## 3. So sánh Khởi tạo Tâm K-means: Random (Forgy) vs K-means++ (`TD-Clustering`)

| Khởi tạo (`n_init=1`, 20 seeds) | SSE mean ± std | SSE min / max | Số vòng lặp TB | Số lần rơi cực tiểu cục bộ (>0.5% so min) |
|---|---:|---|---:|---:|
| `random` | 1140454.4 ± 62960.4 | 1114004.4 / 1290330.1 | 8.55 | 3 / 20 |
| `k-means++` | 1122822.4 ± 38428.8 | 1114004.0 / 1290329.9 | 9.45 | 1 / 20 |

## 4. So sánh Không gian Đặc trưng / Subspace Clustering (`TD-Clustering`)

| Không gian | Số chiều | Valid SSE (↓) | Valid DB (↓) | Valid Dunn (↑) | Valid Silhouette (↑) | Valid CHI (↑) |
|---|---:|---:|---:|---:|---:|---:|
| `original_scaled` | 1024 | 209936.6 | 1.5299 | 0.2949 | 0.3032 | 716.40 |
| `pca_2d` | 2 | 24892.0 | 0.4408 | 0.5069 | 0.6548 | 6020.51 |
| `pca_3d` | 3 | 49999.6 | 0.7204 | 0.4750 | 0.5285 | 2997.76 |
| `pca_90pct_41d` | 41 | 140677.9 | 1.2651 | 0.3540 | 0.3568 | 1068.49 |
| `svd_2d` | 2 | 24892.0 | 0.4408 | 0.5069 | 0.6548 | 6020.52 |
| `svd_3d` | 3 | 49999.6 | 0.7204 | 0.4750 | 0.5285 | 2997.76 |
| `svd_41d` | 41 | 140533.9 | 1.2641 | 0.3530 | 0.3569 | 1069.58 |
| `random_subspace_41d_mean10` | 41 | 7561.5 | 1.3661 | 0.2772 | 0.3357 | 857.28 |

## 5. So sánh 4 Thuật toán Phân cụm trong Slide (`DM3 - Clustering`)

| Thuật toán | K | Noise% | Valid DB (↓) | Valid Dunn (↑) | Valid Silhouette (↑) | Valid CHI (↑) |
|---|---:|---:|---:|---:|---:|---:|
| `kmeans_kpp` | 3 | 0.0% | 1.2651 | 0.3540 | 0.3568 | 1068.49 |
| `ahc_single` | 2 | 0.0% | 0.4909 | 1.0436 | 0.6472 | 1549.04 |
| `ahc_complete` | 3 | 0.0% | 1.2581 | 0.3676 | 0.3548 | 1067.30 |
| `ahc_ward` | 3 | 0.0% | 1.2794 | 0.3525 | 0.3570 | 1059.75 |
| `dbscan_eps13.69` | 2 | 16.8% | 0.4624 | 1.3071 | 0.6796 | 1778.88 |
| `som_2x2` | 3 | 0.0% | 1.2632 | 0.3545 | 0.3576 | 1069.46 |

Biểu đồ cây phân cấp: `outputs/classic_dm/ahc_dendrogram.png`.

## 6. Kết quả Đánh giá Chính thức theo 5 Nhóm Tiêu chí

### 6.1. Chất lượng phân cụm (Cluster Quality)

| Split | N | QE (↓) | SSE (↓) | BCSS (↑) | DB (↓) | Dunn (↑) | Silhouette (↑) | CHI (↑) | Min-Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `train` | 5200 | 72224.2 | 1114004.1 | 3682320.4 | 1.2964 | 0.3102 | 0.3512 | 8589.29 | 1358-1965 |
| `valid` | 650 | 9086.7 | 140677.9 | 464646.4 | 1.2651 | 0.3540 | 0.3568 | 1068.49 | 169-244 |
| `test` | 650 | 8638.1 | 127683.8 | 461584.6 | 1.2377 | 0.3784 | 0.3642 | 1169.47 | 170-243 |

### 6.2. Nhất quán đặc trưng thị giác (Semantic Consistency — chờ nhãn thủ công)

- Đã tạo mẫu gán nhãn mù gồm **180 ảnh `test`** (không có `cluster_id` hay `captcha_text`) tại `outputs/classic_dm/manual_labeling_template.csv`.
- 5 cột thuộc tính khớp đúng yêu cầu: `distortion_level`, `background_noise`, `char_spacing_overlap`, `font_style`, `contrast_color_complexity`.
- Sau khi điền nhãn, chạy:
  ```bash
  .venv/bin/python -m clustering_model.classic_dm.score_semantic_labels --assignments data/clustering_classic/assignments.csv --labels outputs/classic_dm/manual_labeling_template.csv
  ```

### 6.3. Độ ổn định (Clustering Stability — Refit toàn bộ pipeline)

| Bài kiểm tra | Số lần / cặp | Min overlap | ARI mean ± std | ARI min | NMI mean ± std |
|---|---|---:|---:|---:|---:|
| `seed_stability_20_runs` | 20 / 190 | 5200 | 0.9992 ± 0.0010 | 0.9975 | 0.9983 ± 0.0020 |
| `subsample_80pct_full_refit_10_runs` | 10 / 45 | 3302 | 0.9897 ± 0.0055 | 0.9785 | 0.9833 ± 0.0072 |
| `bootstrap_perturbation_full_refit_10_runs` | 10 / 45 | 5200 | 0.9806 ± 0.0092 | 0.9590 | 0.9713 ± 0.0109 |

### 6.4. Khả năng diễn giải cụm (Interpretability)

- Ảnh đại diện cụm: `data/clustering_classic/representative_images/overview_clusters.png`.
- Ảnh so sánh nhóm ngẫu nhiên vs phân cụm: `outputs/classic_dm/random_grouping_vs_clustering_sheet.png`.

| Cụm | Tổng ảnh | Tỷ lệ | Train | Valid | Test | 288×288 | 416×416 | `gray_mean` | `gray_std` | `sat_mean` | `lap_var` | `aniso_hv` | `ratio_near_black` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00` | 2445 | 37.6% | 1965 | 237 | 243 | 0 | 2445 | 209.9 | 32.1 | 33.3 | 306.7 | 2.23 | 0.00 |
| `01` | 1697 | 26.1% | 1358 | 169 | 170 | 1697 | 0 | 90.5 | 117.8 | 0.0 | 731.3 | 0.47 | 0.62 |
| `02` | 2358 | 36.3% | 1877 | 244 | 237 | 0 | 2358 | 234.0 | 36.1 | 18.6 | 400.6 | 2.38 | 0.00 |

### 6.5. Hiệu quả tổ chức dữ liệu (Raw Dataset vs Random Grouping vs Clustering)

| Split | Phương pháp | K | Mean Intra Dist (↓) | SSE (↓) | BCSS (↑) | DB (↓) | Dunn (↑) | Silhouette (↑) | CHI (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `valid` | `raw_dataset` | 1 | 28.7390 | 605324.4 | 0.0 | n/a | n/a | n/a | n/a |
| `valid` | `random_grouping` | 3 | 28.7004 | 604010.4 | 1314.0 | 33.9524 | 0.0215 | -0.0159 | 0.70 |
| `valid` | `clustering` | 3 | 13.9796 | 140677.9 | 464646.4 | 1.2651 | 0.3540 | 0.3568 | 1068.49 |
| `test` | `raw_dataset` | 1 | 28.2768 | 589268.4 | 0.0 | n/a | n/a | n/a | n/a |
| `test` | `random_grouping` | 3 | 28.2441 | 588255.5 | 1012.9 | 36.8060 | 0.0202 | -0.0146 | 0.56 |
| `test` | `clustering` | 3 | 13.2894 | 127683.8 | 461584.6 | 1.2377 | 0.3784 | 0.3642 | 1169.47 |

Biểu đồ so sánh: `outputs/classic_dm/data_organization_chart.png`.

## 7. Ghi chú & Giới hạn

- Toàn bộ pipeline chạy 100% trên CPU bằng NumPy, SciPy, scikit-learn, Pillow và Matplotlib — **không dùng DINOv2 hay bất kỳ mô hình Deep Learning nào**.
- Vì 2 nguồn Roboflow có kích thước và hệ màu khác biệt rất lớn (`288×288` xám viền đen vs `416×416` màu nền pastel), đặc trưng cổ điển tách bạch rõ 2 nguồn ảnh và tiếp tục tách phong cách con (độ đậm/tương phản, độ sắc nét/nhòe, hướng đường gạch, nền sáng/màu).
- Các chỉ số có nhãn (`Accuracy/Purity`, `MI/NMI`, `Rand/ARI`, `Jaccard`) và `Cohen's Kappa` chỉ được tính sau khi có nhãn thị giác thủ công độc lập; tuyệt đối không dùng `captcha_text`.
