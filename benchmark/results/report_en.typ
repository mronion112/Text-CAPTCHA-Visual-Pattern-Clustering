#set document(
  title: "Visual Pattern Clustering for Text CAPTCHAs (Stage 1 of OCR)",
  author: "Nguyễn Hoàng Anh, Vũ Minh Hoàng, Nguyễn Quang Vũ Hoàng, Nguyễn Văn Đức, Nguyễn Hoàng Minh, Trần Đức Minh, Phạm Tuấn Tùng Lâm",
)

#set page(
  paper: "a4",
  margin: (top: 1.30cm, bottom: 1.22cm, left: 1.4cm, right: 1.4cm),
  header-ascent: 28%,
  footer-descent: 25%,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.9pt, fill: rgb("#5D6D7E"))
      #grid(
        columns: (1fr, 1fr),
        align(left)[USTH | Data Mining | Text CAPTCHA Visual Clustering],
        align(right)[Stage 1 of OCR],
      )
      #v(2pt)
      #line(length: 100%, stroke: 0.5pt + rgb("#D0D7DE"))
    ]
  },
  footer: context {
    if counter(page).get().first() > 1 [
      #line(length: 100%, stroke: 0.5pt + rgb("#D0D7DE"))
      #v(2pt)
      #set text(size: 7.9pt, fill: rgb("#5D6D7E"))
      #grid(
        columns: (1fr, auto),
        align(left)[Branch: vmh/phase2-final-clean | Unsupervised clustering, no captcha_text],
        align(right)[Page #counter(page).display("1 / 1", both: true)],
      )
    ]
  },
)

#set text(
  font: ("Noto Serif", "DejaVu Serif"),
  size: 8.85pt,
  fill: rgb("#1F2937"),
  lang: "en",
)
#set par(leading: 0.44em, justify: true, spacing: 0.45em)

#show heading.where(level: 1): it => {
  v(0.26em)
  block(
    width: 100%,
    below: 0.24em,
    stroke: (bottom: 1.1pt + rgb("#1B365D")),
    inset: (bottom: 2.8pt),
  )[
    #set text(size: 11.6pt, weight: "bold", fill: rgb("#1B365D"))
    #it
  ]
}

#show heading.where(level: 2): it => {
  v(0.22em)
  block(below: 0.16em, sticky: true)[
    #set text(size: 9.9pt, weight: "bold", fill: rgb("#1B365D"))
    #it
  ]
}

#show math.equation.where(block: true): it => block(
  width: 100%,
  fill: rgb("#F8FAFC"),
  stroke: (left: 2pt + rgb("#2E86AB"), rest: 0.35pt + rgb("#E2E8F0")),
  radius: 2pt,
  inset: (x: 8pt, y: 5.5pt),
  above: 0.45em,
  below: 0.45em,
)[#align(center)[#it]]

#show table.cell: set text(size: 8.1pt)
#show table.cell.where(y: 0): set text(weight: "bold", fill: rgb("#1B365D"), size: 8.0pt)
#set table(
  stroke: (x, y) => (
    top: if y == 0 { 1.0pt + rgb("#1B365D") } else if y == 1 { 0.75pt + rgb("#1B365D") } else { 0.35pt + rgb("#E2E8F0") },
    bottom: 0.75pt + rgb("#1B365D"),
  ),
  fill: (x, y) => if y == 0 { rgb("#F4F6F9") } else if calc.odd(y) { white } else { rgb("#FAFBFD") },
  inset: (x: 3.6pt, y: 2.4pt),
)

#show figure: set block(above: 0.34em, below: 0.34em)
#show figure.caption: it => {
  set text(size: 7.95pt, fill: rgb("#4B5563"))
  it
}

#show link: it => text(fill: rgb("#1D4ED8"))[#it]

#let argmin = math.op("arg min", limits: true)

#let callout(title, body) = block(
  width: 100%,
  fill: rgb("#F4F6F9"),
  stroke: (left: 3pt + rgb("#1B365D"), rest: 0.5pt + rgb("#D0D7DE")),
  radius: 2pt,
  inset: 7.5pt,
)[
  #text(weight: "bold", fill: rgb("#1B365D"), size: 9.0pt)[#title]
  #v(2pt)
  #set text(size: 8.55pt)
  #body
]

#align(center)[
  #text(size: 9.0pt, weight: "semibold", tracking: 0.7pt, fill: rgb("#2E86AB"))[
    UNIVERSITY OF SCIENCE AND TECHNOLOGY OF HANOI (USTH)
  ]
  #v(2pt)
  #text(size: 8.8pt, fill: rgb("#4B5563"))[
    Course: Data Mining | Lecturer: Dr. Nhat-Quang Doan | Topic: Optical Character Recognition (OCR)
  ]
  #v(6pt)
  #text(size: 16.0pt, weight: "bold", fill: rgb("#1B365D"))[
    Visual Pattern Clustering for Text CAPTCHAs
  ]
  #v(2pt)
  #text(size: 10.2pt, fill: rgb("#374151"))[
    (Stage 1 of OCR: Preprocessing, PCA, and K-means Clustering)
  ]
  #v(5pt)
  #line(length: 48%, stroke: 1.2pt + rgb("#1B365D"))
  #v(4pt)
  #text(size: 8.0pt, fill: rgb("#1F2937"))[
    *Nguyễn Hoàng Anh* (2410064) | *Vũ Minh Hoàng* (2410325) | *Nguyễn Quang Vũ Hoàng* (2410313) | *Nguyễn Văn Đức* (2411150) \
    *Nguyễn Hoàng Minh* (2410601) | *Trần Đức Minh* (23BI14280) | *Phạm Tuấn Tùng Lâm* (2410566)
  ]
  #v(3pt)
  #text(size: 7.9pt, fill: rgb("#5D6D7E"))[
    Run date: `2026-12-28` | Ground-truth `captcha_text`: *not used* | Scope: *all 6,500 unlabeled images*
  ]
]

#v(5pt)
#callout("Executive Summary", [
  This report executes *Stage 1* of an OCR system strictly following the Data Mining textbook workflow on all *6,500 Text CAPTCHA images* (combined into one unlabeled dataset without a train/valid/test split): resize to `32x32` grayscale (`0-255`, *1,024 dimensions*), Standard score normalization, *PCA* retaining *90.05%* variance (*41 dimensions*), and *K-means (K = 3)*.
  - *Why 41D instead of 2D/3D?* `DM 3 - Statistics and PCA` (Slide 29) recommends keeping *80-90%* of variance; `2D` keeps only *72.8%* and is reserved for visualization.
  - *Why K = 3?* `K = 2` only splits the two source resolutions (`288x288` vs `416x416`), whereas `K = 3` marks the sharpest SSE elbow (dropping *352,601* from `K=2` to `3`, then slowing to *129,524* to `4`) and ties the top Dunn score (*0.2861*) among balanced `K >= 3` partitions.
  - *3 internal metrics from `DM3 - Clustering` (Slides 43-44):* *SSE = 1,387,562.4* (vs Random *5,992,144.0*), *Davies-Bouldin = 1.2905* (vs *102.92*), and *Dunn = 0.2861* (vs *0.0067*).
])

= 1. Problem Overview (Study the General Problem of OCR)

*Optical Character Recognition (OCR)* detects and transcribes characters from images into text. For *Text CAPTCHAs*, recognition is challenging because samples come from heterogeneous sources with varied visual styles: colored or white backgrounds, black letterbox borders, crossing lines, dot noise, blur, and geometric distortion.

*Project scope (aligned with Data Mining):* This report covers *Stage 1* of the OCR pipeline: *preprocessing $arrow.r$ PCA dimensionality reduction $arrow.r$ unsupervised Visual Pattern Clustering*. Grouping visually similar CAPTCHAs prepares the data for specialized downstream denoising and recognition. Character-level text transcription is outside Stage 1 and is discussed in Section 5.

= 2. Raw Data (Collect Raw Data)

- *Total images:* *6,500 RGB images* from two public Roboflow Universe datasets (CC BY 4.0 license, original pixels preserved):
  - `416x416` source #link(<ref-1>)[[1]]: *4,803 images* (color images on white or pastel backgrounds with line and dot noise).
  - `288x288` source #link(<ref-2>)[[2]]: *1,697 images* (grayscale images with top and bottom black letterbox borders).
- *Dataset usage:* All *6,500 images* across repository folders are pooled into *one unlabeled dataset* for preprocessing and clustering (matching `TD-Clustering` / `Labwork 2`). No `train/valid/test` split is applied because this stage trains no supervised classifier.
- *Zero label leakage:* the pipeline reads `.jpg` image files only and never reads `captcha_text` or any ground-truth annotation file.

= 3. Preprocessing & Dimensionality Reduction

1. *Resize `32x32` + Grayscale (`0-255`):* each image is converted to grayscale (`0-255`), resized to `32x32` via bilinear interpolation, and flattened into a *1,024-dimensional vector* (matching the `Semeion 16x16` digit representation in Labwork 2 #link(<ref-3>)[[3]]). Empirical verification on the same *6,500 images* shows that increasing resolution to `64x64` (`4,096D`, PCA `104D`) or `128x128` (`16,384D`, PCA `172D`, exceeding the $d approx 10^4$ limit noted on Slide 34 of `DM 3`) produces `99.43%` and `99.35%` partition agreement with `32x32`, while worsening `Davies-Bouldin` (`1.2905` $arrow.r$ `1.4853` $arrow.r$ `1.6279`), lowering `Dunn Index` (`0.2861` $arrow.r$ `0.2659` $arrow.r$ `0.2524`), and requiring `4-16x` more RAM.

2. *Standard score / Z-score normalization (`DM 2`, Slide 19):* every pixel column is centered to zero mean and scaled to unit standard deviation across all *6,500 images* so no pixel region dominates Euclidean distances:
$ f' = (f - mu) / sigma $

3. *Principal Component Analysis (`DM 3 - Statistics and PCA`, Slides 17, 27 & 29):* data are centered around the mean vector, eigenvectors of the covariance matrix $C$ are computed, and samples are projected onto the top $p$ eigenvectors:
$ X_"adj" = X - "mean"(X), quad C bold(v) = lambda bold(v), quad Y = V^T X_"adj"^T $
Following the *80-90% variance rule* on Slide 29, PCA compresses *1,024 $arrow.r$ 41 dimensions* (retaining *90.05%* total variance, which implies only *9.95%* squared projection loss). By comparison, `2D` (`PC1+PC2`) retains only *72.8%* variance and is used solely for visualization; the `80%` threshold requires *6 dimensions*.

#pagebreak()

#figure(
  image("fig0_full_pipeline_en.png", width: 100%),
  caption: [End-to-end preprocessing and clustering pipeline using two real CAPTCHA samples (`416x416` and `288x288`).],
)

#v(4pt)
#figure(
  image("fig1_pca_analysis.png", width: 92%),
  caption: [PCA analysis on all 6,500 images: (a) cumulative explained variance showing 80% (`6D`) and 90% (`41D`); (b) 2D projection clearly separating the `288x288` and `416x416` sources.],
)

#v(6pt)
= 4. Main Algorithm & Clustering Results

The main algorithm is *K-means* (`DM3 - Clustering`, Slide 28; `init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`). Similarity is measured by Euclidean distance (`DM 2`, Slide 20), alternating between nearest-centroid assignment and prototype updates:
$ D(bold(x)_1, bold(x)_2) = sqrt(sum_(i=1)^d (x_(1,i) - x_(2,i))^2) $
$ k = argmin_(k=1, dots, K) ||x_i - w_k||^2, quad w_k = 1 / n_k sum_(j=1)^(n_k) x_j $

Clustering quality is evaluated exclusively with the *3 internal validation metrics taught in `DM3 - Clustering` (Slides 43-44)*:

- *SSE (Sum of Squared Errors, Slides 28 & 43):* total squared distance from every point to its assigned centroid (*lower is better*; used for the Elbow method):
$ "SSE" = sum_(k=1)^K sum_(x_i in C_k) ||x_i - w_k||^2 $

- *Davies-Bouldin Index (DB, Slide 44):* average worst-case ratio of intra-cluster scatter to inter-centroid distance (*lower is better*; uses standard $1 / K$, correcting the $1 / N$ typo printed on the slide):
$ "DB" = 1 / K sum_(i=1)^K max_(j, i != j) (mu_i + mu_j) / d(w_i, w_j), quad mu_i = 1 / n_i sum_(j=1)^(n_i) d(w_i, x_j) $

- *Dunn Index (Slide 44):* ratio of minimum inter-centroid distance to maximum cluster diameter (*higher is better*):
$ "Dunn" = min_(i=1, dots, K) ( min_(j=1, dots, K; i != j) d(w_i, w_j) / (max_(l=1, dots, K) Delta(l)) ), quad Delta(l) = max_(x, y in C_l) d(x, y) $

#pagebreak()

== 4.1. Choosing the Number of Clusters `K` (all 6,500 images)

#v(3pt)
#figure(
  table(
    columns: (0.7fr, 1.35fr, 1.45fr, 1.3fr, 1.15fr),
    align: (center, right, right, right, center),
    [K], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)], [Min-Max],
    [2], [1,740,163.5], [0.4886], [0.9389], [1697-4803],
    [*3*], [*1,387,562.4*], [*1.2905*], [*0.2861*], [*1697-2444*],
    [4], [1,258,038.7], [1.2712], [0.2861], [792-2444],
    [5], [1,138,837.2], [1.3881], [0.2727], [753-2193],
    [6], [1,072,323.3], [1.6245], [0.1958], [704-1519],
    [7], [1,024,886.7], [1.6992], [0.1807], [459-1344],
    [8], [992,003.5], [1.8411], [0.1760], [387-1266],
  ),
  caption: [K-means sweep over `K = 2..8` on all 6,500 images in the PCA 41D space.],
)

#v(6pt)
#figure(
  image("fig2_k_selection.png", width: 99%),
  caption: [Three internal metrics from `DM3 - Clustering` for selecting `K`: SSE (Elbow), Davies-Bouldin, and Dunn Index.],
)

#v(4pt)
*Justification for `K = 3`:* `K = 2` only splits the two source resolutions (`288x288` vs `416x416`) without revealing sub-structure inside the larger `416x416` dataset. Among `K >= 3`, *`K = 3`* produces the sharpest SSE elbow (dropping *352,601* from `K=2` to `3`, then slowing sharply to *129,524* from `K=3` to `4`), ties the highest *Dunn Index (0.2861)* to four decimal places (whereas `K = 4` isolates a smaller 792-image cluster for only `-0.019` DB gain), keeps *Davies-Bouldin* low with balanced cluster sizes, and separates bright vs darker pastel backgrounds inside `416x416`.

#v(8pt)
== 4.2. Comparing Representations and Algorithms (`K = 3`, 6,500 images)

#v(3pt)
#figure(
  table(
    columns: (2.4fr, 0.75fr, 1.2fr, 1.25fr, 1.05fr),
    align: (left, right, right, right, right),
    [Method], [Dims], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)],
    [`Original 1024D (Z-score) + K-means`], [1024], [2,049,834.6], [1.5595], [0.2571],
    [`PCA 2D + K-means`], [2], [243,541.7], [0.4447], [0.4873],
    [*`PCA 41D (90%) + K-means`*], [*41*], [*1,387,562.4*], [*1.2905*], [*0.2861*],
    [`PCA 41D (90%) + AHC (Ward)`], [41], [1,450,302.4], [1.3466], [0.2784],
  ),
  caption: [Comparison of `Original 1024D`, `PCA 2D`, `PCA 41D (90%) + K-means`, and `PCA 41D (90%) + AHC (Ward)` at `K = 3`.],
)

#v(4pt)
*Interpretation:* `PCA 2D` appears numerically superior only because it *retains 72.8% variance* (discarding 27.2% of image variation and artificially shortening Euclidean distances; raw SSE magnitudes are not directly comparable across different dimensionalities). Following the *80-90%* rule (`DM 3`, Slide 29), *`PCA 41D (90%) + K-means`* clearly outperforms `1024D` on all three metrics while preserving full structure, and outperforms `AHC (Ward)` on the same `41D` space with faster runtime and lower memory footprint.

#pagebreak()

== 4.3. `PCA + K-means (K = 3)` vs `Random Grouping` (6,500 images)

#figure(
  table(
    columns: (1.1fr, 0.35fr, 1.45fr, 1.45fr, 1.25fr, 2.2fr),
    align: (left, center, right, right, right, left),
    [Method], [K], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)], [Notes],
    [`clustering`], [3], [1,387,562.4], [1.2905], [0.2861], [Z-score + PCA 41D + #box[K-means] on full dataset],
    [`random_grouping`], [3], [5,992,144.0 $plus.minus$ 776.8], [102.9202 $plus.minus$ 23.1395], [0.0067 $plus.minus$ 0.0018], [Mean of 20 random permutations (matched sizes)],
  ),
  caption: [Evaluation on all 6,500 images against a size-matched Random Grouping baseline.],
)

On all *6,500 images*, `PCA + K-means` reduces SSE from *5,992,144.0* to *1,387,562.4*, cuts Davies-Bouldin from *102.92* to *1.2905*, and raises Dunn Index from *0.0067* to *0.2861*, confirming genuine visual structure rather than chance partitioning.

#figure(
  image("fig3_clustering_vs_random.png", width: 63%),
  caption: [Comparison between `PCA + K-means (K = 3)` and `Random Grouping` (20 runs) on all 6,500 images.],
)

== 4.4. Summary of the 3 Discovered Clusters

#figure(
  table(
    columns: (0.68fr, 0.62fr, 0.55fr, 0.72fr, 0.72fr, 0.90fr, 3.1fr),
    align: (center, right, right, right, right, right, left),
    [Cluster], [Count], [Ratio], [288x288], [416x416], [Mean Gray], [Visual Description],
    [`00`], [2,444], [37.6%], [0], [2,444], [209.9], [Color 416x416 with darker pastel background],
    [`01`], [1,697], [26.1%], [1,697], [0], [90.6], [Grayscale 288x288 with top/bottom black borders, centered text on white strip],
    [`02`], [2,359], [36.3%], [0], [2,359], [234.0], [Color 416x416 with white or very bright pastel background],
  ),
  caption: [Cluster sizes, source-resolution composition, and mean grayscale intensity (0-255) across all 6,500 images.],
)

#figure(
  image("fig4_cluster_overview.png", width: 70%),
  caption: [Representative samples per cluster (blue border: nearest to centroid; orange border: random samples).],
)

= 5. Limitations & Proposed Improvements

*Observed limitations:* Inspecting Figure 5 (`fig4_cluster_overview.png`), `32x32` grayscale pixels *primarily separate letterbox borders and overall background brightness* (`K = 3`): inside the `416x416` clusters, heavy diagonal lines, horizontal strikes, sparse noise, and blurred glyphs remain mixed; inside the `288x288` cluster, bold dark strokes and faint hollow glyphs stay merged. Root cause: raw downsampled pixel comparisons are sensitive to glyph position, rotation, lighting, and point noise while discarding color cues.

*3 proposed improvements (outside the main run):*
1. *Deep visual embeddings:* Replace `32x32` pixels with *DINOv2 (`ViT-S/14`)* (`384`-dimensional feature vectors, not `583`) to capture glyph shape, stroke lines, and blur more invariantly to character position.
2. *Border cropping and color/texture features:* Remove excess top/bottom black borders on `288x288` images and combine color histograms or texture descriptors to describe noise styles better.
3. *End-to-end OCR text pipeline:* After obtaining stable style clusters, add character bounding boxes (or segmentation) and a supervised classifier per cluster to output full CAPTCHA text strings.

= 6. Conclusion

A textbook Data Mining pipeline (`32x32` grayscale `0-255` $arrow.r$ Standard score $arrow.r$ PCA `41D` retaining `90.05%` variance $arrow.r$ K-means `K = 3`) applied to all *6,500 unlabeled images* substantially outperforms size-matched Random Grouping across all three lecture metrics (`SSE`, `Davies-Bouldin`, `Dunn Index`). It cleanly separates the two source resolutions and stratifies `416x416` samples by background brightness, establishing a solid Stage 1 baseline for downstream feature upgrades and character recognition.

= References

#set par(leading: 0.38em, spacing: 0.28em)
#set text(size: 7.5pt)
#v(2pt)
#block(below: 3.5pt)[*[1]* Bi B Trng, _CAPTCHA 4 Characters (v4)_, Roboflow Universe (`416x416`), #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]: #link("https://universe.roboflow.com/bi-b-trng/captcha-4-characters")[https://universe.roboflow.com/bi-b-trng/captcha-4-characters]] <ref-1>
#block(below: 3.5pt)[*[2]* Testing, _Yolo Captcha Test (v7)_, Roboflow Universe (`288x288`), #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]: #link("https://universe.roboflow.com/testing-a8gzs/yolo-captcha-test")[https://universe.roboflow.com/testing-a8gzs/yolo-captcha-test]] <ref-2>
#block(below: 0pt)[*[3]* Dr. Nhat-Quang Doan, _Data Mining Lecture Slides_ (`DM 2`, `DM 3 - Statistics and PCA`, `DM3 - Clustering`, `TD-Clustering`), USTH.] <ref-3>
