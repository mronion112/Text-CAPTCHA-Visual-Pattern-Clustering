# Visual Pattern Clustering for Text CAPTCHAs (Stage 1 of OCR)

**Team Members:** Nguyễn Hoàng Anh (2410064), Vũ Minh Hoàng (2410325), Nguyễn Quang Vũ Hoàng (2410313), Nguyễn Văn Đức (2411150), Nguyễn Hoàng Minh (2410601), Trần Đức Minh (23BI14280), Phạm Tuấn Tùng Lâm (2410566)

> Run timestamp (UTC): `2026-12-28T05:52:28.539629+00:00` | Ground-truth `captcha_text`: **not used** | Scope: **all 6,500 unlabeled images** (no train/valid/test split).

> **Executive Summary:** This report executes **Stage 1** of an OCR system strictly following the Data Mining textbook workflow on all **6,500 Text CAPTCHA images** (combined into one unlabeled dataset without a train/valid/test split): resize to `32x32` grayscale (`0-255`, `1,024` dims), Standard score (Z-score) normalization, PCA retaining **90.05%** variance (**`41` dims**), and **K-means (`K = 3`)**. **Why `41D` instead of `2D/3D`?** `DM 3 - Statistics and PCA` (Slide 29) recommends retaining **80-90%** of variance; `2D` keeps only **72.8%** and is reserved for visualization. **Why `K = 3`?** `K = 2` only separates the two source resolutions (`288x288` vs `416x416`), whereas `K = 3` marks the sharpest SSE elbow (dropping **352,601** from `K=2` to `3`, then slowing to **129,524** to `4`) and ties the best Dunn score (`0.2861`) among balanced `K >= 3` partitions. Evaluated strictly with the **3 internal metrics from `DM3 - Clustering` (Slides 43-44)**: **SSE = 1,387,562.4** (vs Random **5,992,144.0**), **Davies-Bouldin = 1.2905** (vs **102.92**), and **Dunn = 0.2861** (vs **0.0067**).

## 1. Problem Overview (Study the General Problem of OCR)

**Optical Character Recognition (OCR)** detects and transcribes text characters from images. For **Text CAPTCHAs**, recognition is challenging because samples come from heterogeneous sources with different visual styles: colored or white backgrounds, black letterbox borders, crossing lines, dot noise, blur, and geometric distortion.

**Project scope (aligned with Data Mining):** This report addresses **Stage 1** of the OCR workflow: **preprocessing -> PCA dimensionality reduction -> unsupervised Visual Pattern Clustering**. Grouping visually similar CAPTCHAs lays the groundwork for specialized downstream denoising and recognition. Character-level text transcription is outside Stage 1 and is outlined in Section 5.

## 2. Raw Data (Collect Raw Data)

- **Total images:** **6,500 RGB images** from two public Roboflow Universe datasets (CC BY 4.0 license, original pixels preserved):
  - `416x416` source [[1]](#ref-1): **4,803 images** (color images on white or pastel backgrounds with line and dot noise).
  - `288x288` source [[2]](#ref-2): **1,697 images** (grayscale images with top and bottom black letterbox borders).
- **Dataset usage:** All **6,500 images** across the repository folders are pooled into **one unlabeled dataset** for preprocessing and clustering (matching `TD-Clustering` / `Labwork 2`). No `train/valid/test` split is used because this stage trains no supervised classifier.
- **Zero label leakage:** the pipeline reads `.jpg` image files only and never reads `captcha_text` or any ground-truth annotation file.

## 3. Preprocessing & Dimensionality Reduction (Resize, Grayscale, Normalize, PCA)

1. **Resize `32x32` + Grayscale (`0-255`):** each image is converted to grayscale (`0-255`), resized to `32x32` (bilinear interpolation), and flattened into a **`1,024`-dimensional vector** (matching the `Semeion 16x16` digit vectorization in Labwork 2 [[3]](#ref-3)). Empirical verification on the same `6,500` images shows that increasing to `64x64` (`4,096D`, PCA `104D`) or `128x128` (`16,384D`, PCA `172D`, exceeding the `d ≈ 10^4` limit noted on Slide 34 of `DM 3`) yields `99.43%` and `99.35%` partition agreement with `32x32`, while worsening `Davies-Bouldin` (`1.2905 -> 1.4853 -> 1.6279`), lowering `Dunn Index` (`0.2861 -> 0.2659 -> 0.2524`), and consuming `4-16x` more RAM.
2. **Standard score / Z-score normalization (`DM 2`, Slide 19):** standardizes every pixel feature to `mean = 0, std = 1` across all **6,500 images**:

$$f' = \frac{f - \mu}{\sigma}$$

3. **PCA dimensionality reduction (`DM 3 - Statistics and PCA`, Slides 17, 27 & 29):** centers the data, computes eigenvectors of the covariance matrix `C`, and projects samples onto the top `p` principal components:

$$X_{\text{adj}} = X - \operatorname{mean}(X), \qquad C\mathbf{v} = \lambda\mathbf{v}, \qquad Y = V^T X_{\text{adj}}^T$$

Following the **80-90% variance rule** on Slide 29, PCA compresses **`1,024 -> 41` dimensions** (retaining **90.05%** variance, which means squared projection loss is only **9.95%**). By comparison, `2D` (`PC1+PC2`) retains only **72.8%** variance and is used solely for visualization; the `80%` threshold requires `6` dimensions.

![Full preprocessing and clustering pipeline](../../benchmark/results/fig0_full_pipeline_en.png)

![PCA analysis on the full dataset](../../benchmark/results/fig1_pca_analysis.png)

## 4. Main Algorithm & Clustering Results

The main clustering algorithm is **K-means** (`DM3 - Clustering`, Slide 28; `init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), using Euclidean distance (`DM 2`, Slide 20) for assignment and centroid updates:

$$D(\mathbf{x}_1, \mathbf{x}_2) = \sqrt{\sum_{i=1}^{d} (x_{1,i} - x_{2,i})^2}$$

$$k = \arg\min_{k=1,\dots,K} \|x_i - w_k\|^2, \qquad w_k = \frac{1}{n_k}\sum_{j=1}^{n_k} x_j$$

Clustering quality is evaluated exclusively with the **3 internal metrics taught in `DM3 - Clustering` (Slides 43-44)**:
- **SSE (Sum of Squared Errors, Slides 28 & 43):** total squared distance from each point to its cluster centroid (lower is better; used for the Elbow plot):

$$\text{SSE} = \sum_{k=1}^{K}\sum_{x_i \in C_k} \|x_i - w_k\|^2$$

- **Davies-Bouldin Index (DB, Slide 44):** ratio of intra-cluster scatter to inter-centroid separation (lower is better; using the standard `1/K` factor correcting the `1/N` typo on the slide):

$$\text{DB} = \frac{1}{K}\sum_{i=1}^{K}\max_{j,\, i \neq j}\frac{\mu_i + \mu_j}{d(w_i, w_j)}, \qquad \mu_i = \frac{1}{n_i}\sum_{j=1}^{n_i} d(w_i, x_j)$$

- **Dunn Index (Slide 44):** ratio of minimum inter-centroid distance to maximum cluster diameter (higher is better):

$$\text{Dunn} = \min_{i=1,\dots,K}\left(\min_{j=1,\dots,K;\, i \neq j}\frac{d(w_i, w_j)}{\max_{l=1,\dots,K}\Delta(l)}\right), \qquad \Delta(l) = \max_{x, y \in C_l} d(x, y)$$

### 4.1. Choosing the Number of Clusters `K` (all 6,500 images)

| K | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) | Min-Max |
|---:|---:|---:|---:|---|
| 2 | 1,740,163.5 | 0.4886 | 0.9389 | 1697-4803 |
| **3** | 1,387,562.4 | 1.2905 | 0.2861 | 1697-2444 |
| 4 | 1,258,038.7 | 1.2712 | 0.2861 | 792-2444 |
| 5 | 1,138,837.2 | 1.3881 | 0.2727 | 753-2193 |
| 6 | 1,072,323.3 | 1.6245 | 0.1958 | 704-1519 |
| 7 | 1,024,886.7 | 1.6992 | 0.1807 | 459-1344 |
| 8 | 992,003.5 | 1.8411 | 0.1760 | 387-1266 |

![Selecting K via SSE, Davies-Bouldin, and Dunn Index](../../benchmark/results/fig2_k_selection.png)

Justification for **`K = 3`**: `K = 2` only splits the two source resolutions (`288x288` vs `416x416`). Among `K >= 3`, **`K = 3`** yields the sharpest SSE elbow (dropping **352,601** from `K=2->3`, then slowing to **129,524** from `K=3->4`), matches the top **Dunn Index (`0.2861`)** (tied with `K = 4` to four decimal places, whereas `K = 4` isolates a smaller 792-image cluster), keeps **Davies-Bouldin** low with balanced cluster sizes, and separates bright vs darker pastel backgrounds within `416x416`.

### 4.2. Comparing Representations and Algorithms (`K = 3`, 6,500 images)

| Method | Dims | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) |
|---|---:|---:|---:|---:|
| `Original 1024D (Z-score) + K-means` | 1024 | 2,049,834.6 | 1.5595 | 0.2571 |
| `PCA 2D + K-means` | 2 | 243,541.7 | 0.4447 | 0.4873 |
| **`PCA 41D (90%) + K-means`** | 41 | 1,387,562.4 | 1.2905 | 0.2861 |
| `PCA 41D (90%) + AHC (Ward)` | 41 | 1,450,302.4 | 1.3466 | 0.2784 |

Note: `PCA 2D` appears to yield better numerical scores only because it **retains 72.8% variance** (discarding 27.2% of image variation and shortening Euclidean distances; raw SSE magnitudes are not directly comparable across different dimensions). Following the **80-90%** variance rule (`DM 3`, Slide 29), **`PCA 41D (90%) + K-means`** clearly outperforms `1024D` on all three metrics while preserving full structure, and outperforms `AHC (Ward)` on the same `41D` space with faster runtime.

### 4.3. `PCA + K-means (K = 3)` vs `Random Grouping` (6,500 images)

| Method | K | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) | Notes |
|---|---:|---:|---:|---:|---|
| `clustering` | 3 | 1,387,562.4 | 1.2905 | 0.2861 | Z-score + PCA 41D + K-means on full dataset |
| `random_grouping` | 3 | 5,992,144.0 ± 776.8 | 102.9202 ± 23.1395 | 0.0067 ± 0.0018 | Mean of 20 random permutations (matched sizes) |

Across all **6,500 images**, `PCA + K-means` cuts SSE from **5,992,144.0** to **1,387,562.4**, cuts Davies-Bouldin from **102.92** to **1.2905**, and raises Dunn Index from **0.0067** to **0.2861**, confirming genuine visual structure rather than chance grouping.

![Clustering vs Random Grouping](../../benchmark/results/fig3_clustering_vs_random.png)

### 4.4. Summary of the 3 Discovered Clusters

| Cluster | Count | Ratio | 288x288 | 416x416 | Mean Gray (0-255) | Visual Description |
|---:|---:|---:|---:|---:|---:|---|
| `00` | 2,444 | 37.6% | 0 | 2,444 | 209.9 | Color 416x416 with darker pastel background |
| `01` | 1,697 | 26.1% | 1,697 | 0 | 90.6 | Grayscale 288x288 with top/bottom black borders, centered text on white strip |
| `02` | 2,359 | 36.3% | 0 | 2,359 | 234.0 | Color 416x416 with white or very bright pastel background |

![Representative samples per cluster](../../benchmark/results/fig4_cluster_overview.png)

## 5. Limitations & Proposed Improvements (Analyze Results & Propose Improvements)

### Observed limitations from representative samples

Inspecting `../../benchmark/results/fig4_cluster_overview.png`, the `32x32` grayscale pixel representation **primarily separates letterbox borders and overall background brightness** (`K = 3`):
- Inside the `416x416` clusters, distinct noise patterns remain mixed (heavy diagonal lines, horizontal strikes, sparse noise, and blurred glyphs).
- Inside the `288x288` cluster, bold dark strokes and faint hollow glyphs remain grouped together.
- Root cause: raw pixel comparisons after downsampling are sensitive to character position, rotation, background brightness, and point noise, while discarding color cues.

### 3 proposed improvements (outside the main run)

1. **Replace `32x32` pixel vectors with deep visual embeddings:** For example, **DINOv2 (`ViT-S/14`)** encodes each image into a **`384`-dimensional** feature vector (note: not `583`), capturing glyph shape, stroke lines, and blur more invariantly to character position.
2. **Remove black letterbox borders and add color/texture features:** Crop excess top/bottom black borders on `288x288` samples and combine color histograms or texture descriptors to capture noise styles more faithfully.
3. **Complete the end-to-end OCR text pipeline:** Once stable style clusters exist, add character bounding boxes (or segmentation) and a supervised classifier per cluster to output full CAPTCHA strings.

## 6. Conclusion

A textbook Data Mining pipeline (`32x32` grayscale `0-255` -> Standard score -> PCA `41D` retaining `90.05%` variance -> K-means `K = 3`) applied to all **6,500 unlabeled images** substantially outperforms size-matched Random Grouping across all three lecture metrics (`SSE`, `Davies-Bouldin`, `Dunn Index`). It cleanly separates the two source resolutions and stratifies `416x416` samples by background brightness, establishing a solid Stage 1 baseline for future feature upgrades and character recognition.

## References

- <a id="ref-1"></a>**[1]** Bi B Trng, *CAPTCHA 4 Characters (Version 4)*, Roboflow Universe (`416x416` source), License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). URL: https://universe.roboflow.com/bi-b-trng/captcha-4-characters
- <a id="ref-2"></a>**[2]** Testing, *Yolo Captcha Test (Version 7)*, Roboflow Universe (`288x288` source), License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). URL: https://universe.roboflow.com/testing-a8gzs/yolo-captcha-test
- <a id="ref-3"></a>**[3]** Dr. Nhat-Quang Doan, *Data Mining Lecture Slides (`DM 2 - Data Preparation and Analysis`, `DM 3 - Statistics and PCA`, `DM3 - Clustering`, `TD-Clustering`)*, USTH.
