#set document(
  title: "Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)",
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
        align(right)[Giai đoạn 1 của OCR],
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
        align(left)[Nhánh: vmh/phase2-final-clean | Phân cụm không giám sát, không dùng captcha_text],
        align(right)[Trang #counter(page).display("1 / 1", both: true)],
      )
    ]
  },
)

#set text(
  font: ("Noto Serif", "DejaVu Serif"),
  size: 8.85pt,
  fill: rgb("#1F2937"),
  lang: "vi",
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
    Môn học: Data Mining | Giảng viên: TS. Đoàn Nhật Quang | Đề tài: Optical Character Recognition (OCR)
  ]
  #v(6pt)
  #text(size: 16.0pt, weight: "bold", fill: rgb("#1B365D"))[
    Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA
  ]
  #v(2pt)
  #text(size: 10.2pt, fill: rgb("#374151"))[
    (Giai đoạn 1 của hệ thống OCR: Tiền xử lý, PCA và K-means)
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
    Ngày chạy: `2026-12-28` | Nhãn chữ `captcha_text`: *không sử dụng* | Phạm vi: *toàn bộ 6.500 ảnh không nhãn*
  ]
]

#v(5pt)
#callout("Tóm tắt ngắn gọn", [
  Báo cáo thực hiện *Giai đoạn 1* của hệ thống OCR theo đúng quy trình sách vở Data Mining trên toàn bộ *6.500 ảnh Text CAPTCHA* (gộp một tập không nhãn duy nhất, không chia train/valid/test): resize `32x32` ảnh xám (`0-255`, *1.024 chiều*), chuẩn hóa *Standard score*, giảm chiều *PCA* giữ *90,05%* phương sai (còn *41 chiều*), và phân cụm bằng *K-means (K = 3)*.
  - *Tại sao 41 chiều mà không phải 2D/3D?* Vì slide `DM 3 - Statistics and PCA` (Slide 29) yêu cầu giữ *80-90%* phương sai; 2D chỉ giữ *72,8%* nên chỉ dùng để vẽ biểu đồ minh họa.
  - *Tại sao K = 3?* Vì `K = 2` chỉ tách thô 2 kích thước ảnh nguồn (`288x288` và `416x416`), còn `K = 3` là điểm khuỷu tay SSE rõ nhất (giảm *352.601* từ `K=2` sang `3`, rồi giảm chậm lại còn *129.524* sang `4`) và đạt Dunn *0,2861* (cao nhất trong nhóm `K >= 3` cân đối cụm).
  - *3 chỉ số nội bộ đúng slide `DM3 - Clustering` (Slides 43-44):* *SSE = 1.387.562,4* (so với Random *5.992.144,0*), *Davies-Bouldin = 1,2905* (so với *102,92*), *Dunn = 0,2861* (so với *0,0067*).
])

= 1. Tổng quan bài toán (Study the General Problem of OCR)

*OCR (Optical Character Recognition)* là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với *Text CAPTCHA*, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang hoặc chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.

*Phạm vi của đồ án (đúng trọng tâm môn Data Mining):* Báo cáo này giải quyết *Giai đoạn 1* của hệ thống OCR, gồm *tiền xử lý $arrow.r$ giảm chiều PCA $arrow.r$ phân cụm không giám sát (Visual Pattern Clustering)* để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo *chưa thực hiện* bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).

= 2. Dữ liệu thô (Collect Raw Data)

- *Tổng số ảnh:* *6.500 ảnh RGB* từ 2 nguồn công khai trên Roboflow Universe (giấy phép CC BY 4.0, giữ nguyên pixel gốc):
  - Nguồn `416x416` #link(<ref-1>)[[1]]: *4.803 ảnh* (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).
  - Nguồn `288x288` #link(<ref-2>)[[2]]: *1.697 ảnh* (ảnh xám có 2 viền đen trên/dưới).
- *Cách dùng dữ liệu:* Gộp toàn bộ *6.500 ảnh* từ các thư mục có sẵn thành *một tập dữ liệu không nhãn duy nhất* để làm tiền xử lý và phân cụm (đúng `TD-Clustering` / `Labwork 2`). Không chia `train/valid/test` vì giai đoạn này không huấn luyện mô hình phân loại có nhãn.
- *Nguyên tắc không rò rỉ nhãn:* pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.

= 3. Tiền xử lý & Giảm chiều dữ liệu

1. *Resize `32x32` + Grayscale (`0-255`):* chuyển mỗi ảnh sang mức xám (`0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector *1.024 chiều* (cùng hướng biểu diễn ảnh chữ số `Semeion 16x16` trong Labwork 2 #link(<ref-3>)[[3]]). Kiểm chứng thực nghiệm trên cùng *6.500 ảnh* cho thấy tăng lên `64x64` (`4.096D`, PCA `104D`) hoặc `128x128` (`16.384D`, PCA `172D`, vượt mốc $d approx 10^4$ nêu ở Slide 34 `DM 3`) cho phân cụm trùng khớp `99,43%` và `99,35%` với `32x32`, nhưng `Davies-Bouldin` xấu dần (`1,2905` $arrow.r$ `1,4853` $arrow.r$ `1,6279`), `Dunn Index` giảm dần (`0,2861` $arrow.r$ `0,2659` $arrow.r$ `0,2524`), và RAM tăng gấp `4-16` lần.

2. *Chuẩn hóa Standard Score / Z-score (`DM 2`, Slide 19):* đưa từng chiều pixel về `mean = 0, std = 1` trên toàn bộ *6.500 ảnh* để không vùng pixel nào lấn át khoảng cách Euclidean:
$ f' = (f - mu) / sigma $

3. *Giảm chiều PCA (`DM 3 - Statistics and PCA`, Slides 17, 27 & 29):* đưa dữ liệu về tâm trung bình, tính vector riêng của ma trận hiệp phương sai $C$, rồi chiếu dữ liệu lên $p$ thành phần chính đầu tiên:
$ X_"adj" = X - "mean"(X), quad C bold(v) = lambda bold(v), quad Y = V^T X_"adj"^T $
Theo quy tắc *80-90%* phương sai ở Slide 29, PCA nén *1.024 $arrow.r$ 41 chiều* (giữ lại *90,05%* phương sai, tương đương sai số mất mát sau phép chiếu chỉ còn *9,95%*). Để so sánh: 2D (`PC1+PC2`) chỉ giữ *72,8%* phương sai nên chỉ dùng để vẽ biểu đồ minh họa; ngưỡng 80% cần *6 chiều*.

#pagebreak()

#figure(
  image("fig0_full_pipeline.png", width: 100%),
  caption: [Sơ đồ toàn bộ quy trình từ ảnh gốc qua tiền xử lý, Z-score, PCA 41D đến K-means (`K = 3`).],
)

#v(4pt)
#figure(
  image("fig1_pca_analysis.png", width: 92%),
  caption: [Phân tích PCA trên toàn bộ 6.500 ảnh: (a) phương sai tích lũy đánh dấu 80% (`6D`) và 90% (`41D`); (b) chiếu 2D tách rõ hai nguồn ảnh `288x288` và `416x416`.],
)

#v(6pt)
= 4. Thuật toán chính & Kết quả phân cụm

Thuật toán chính là *K-means* (`DM3 - Clustering`, Slide 28; `init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), dùng khoảng cách Euclidean (`DM 2`, Slide 20) để gán cụm và cập nhật tâm:
$ D(bold(x)_1, bold(x)_2) = sqrt(sum_(i=1)^d (x_(1,i) - x_(2,i))^2) $
$ k = argmin_(k=1, dots, K) ||x_i - w_k||^2, quad w_k = 1 / n_k sum_(j=1)^(n_k) x_j $

Chất lượng phân cụm được đánh giá bằng đúng *3 chỉ số nội bộ có trong slide `DM3 - Clustering` (Slides 43-44)*:

- *SSE (Sum of Squared Errors, Slides 28 & 43):* tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm (*càng thấp càng tốt*, dùng để tìm điểm khuỷu tay Elbow):
$ "SSE" = sum_(k=1)^K sum_(x_i in C_k) ||x_i - w_k||^2 $

- *Davies-Bouldin Index (DB, Slide 44):* tỷ lệ độ phân tán nội cụm trên khoảng cách giữa hai tâm cụm (*càng thấp càng tốt*; dùng hệ số chuẩn $1 / K$ thay cho lỗi in $1 / N$ trên slide):
$ "DB" = 1 / K sum_(i=1)^K max_(j, i != j) (mu_i + mu_j) / d(w_i, w_j), quad mu_i = 1 / n_i sum_(j=1)^(n_i) d(w_i, x_j) $

- *Dunn Index (Slide 44):* tỷ lệ giữa khoảng cách nhỏ nhất giữa hai tâm cụm và đường kính lớn nhất của một cụm (*càng cao càng tốt*):
$ "Dunn" = min_(i=1, dots, K) ( min_(j=1, dots, K; i != j) d(w_i, w_j) / (max_(l=1, dots, K) Delta(l)) ), quad Delta(l) = max_(x, y in C_l) d(x, y) $

#pagebreak()

== 4.1. Chọn số cụm `K` (trên toàn bộ 6.500 ảnh)

#v(3pt)
#figure(
  table(
    columns: (0.7fr, 1.35fr, 1.45fr, 1.3fr, 1.15fr),
    align: (center, right, right, right, center),
    [K], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)], [Min-Max],
    [2], [1.740.163,5], [0,4886], [0,9389], [1697-4803],
    [*3*], [*1.387.562,4*], [*1,2905*], [*0,2861*], [*1697-2444*],
    [4], [1.258.038,7], [1,2712], [0,2861], [792-2444],
    [5], [1.138.837,2], [1,3881], [0,2727], [753-2193],
    [6], [1.072.323,3], [1,6245], [0,1958], [704-1519],
    [7], [1.024.886,7], [1,6992], [0,1807], [459-1344],
    [8], [992.003,5], [1,8411], [0,1760], [387-1266],
  ),
  caption: [Kết quả quét `K = 2..8` bằng K-means trên toàn bộ 6.500 ảnh (không gian PCA 41D).],
)

#v(6pt)
#figure(
  image("fig2_k_selection.png", width: 99%),
  caption: [Ba tiêu chí nội bộ chọn `K` (theo slide `DM3 - Clustering`): SSE (Elbow), Davies-Bouldin và Dunn Index.],
)

#v(4pt)
*Lý do chọn `K = 3`:* `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` và `416x416`). Từ `K >= 3`, *`K = 3`* là điểm khuỷu tay (Elbow) rõ nhất trên đồ thị SSE (giảm *352.601* từ `K=2` sang `3`, rồi giảm chậm lại còn *129.524* từ `K=3` sang `4`), đạt *Dunn Index 0,2861* (ngang `K = 4` ở mức 4 chữ số thập phân nhưng `K = 4` bị tách lẻ thành cụm nhỏ 792 ảnh), giữ *Davies-Bouldin* ở mức thấp và kích thước 3 cụm cân đối, đồng thời tách thêm được nhóm nền sáng và nền pastel đậm bên trong nguồn `416x416`.

#v(8pt)
== 4.2. So sánh các cách biểu diễn và thuật toán (`K = 3`, 6.500 ảnh)

#v(3pt)
#figure(
  table(
    columns: (2.4fr, 0.75fr, 1.2fr, 1.25fr, 1.05fr),
    align: (left, right, right, right, right),
    [Phương pháp], [Số chiều], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)],
    [`Original 1024D (Z-score) + K-means`], [1024], [2.049.834,6], [1,5595], [0,2571],
    [`PCA 2D + K-means`], [2], [243.541,7], [0,4447], [0,4873],
    [*`PCA 41D (90%) + K-means`*], [*41*], [*1.387.562,4*], [*1,2905*], [*0,2861*],
    [`PCA 41D (90%) + AHC (Ward)`], [41], [1.450.302,4], [1,3466], [0,2784],
  ),
  caption: [Đối chiếu `Original 1024D`, `PCA 2D`, `PCA 41D (90%) + K-means` và `PCA 41D (90%) + AHC (Ward)` tại `K = 3`.],
)

#v(4pt)
*Nhận xét:* không gian `2D` (`PC1+PC2`) cho SSE/DB/Dunn đẹp hơn về mặt con số vì *chỉ giữ 72,8% phương sai* (đã lược bỏ 27,2% thông tin ảnh nên khoảng cách Euclidean ngắn lại; không nên so trực tiếp độ lớn SSE giữa các số chiều khác nhau). Theo quy tắc *80-90%* của slide `DM 3` (Slide 29), *`PCA 41D (90%) + K-means`* vừa giảm mạnh SSE, Davies-Bouldin và tăng Dunn rõ rệt so với chạy trực tiếp trên `1024D`, vừa giữ đủ thông tin ảnh; đồng thời cho kết quả tốt hơn `AHC (Ward)` trên cùng `41D` với tốc độ nhanh hơn và ít tốn RAM hơn.

#pagebreak()

== 4.3. So sánh `PCA + K-means (K = 3)` với `Random Grouping` (6.500 ảnh)

#figure(
  table(
    columns: (1.1fr, 0.35fr, 1.45fr, 1.45fr, 1.25fr, 2.2fr),
    align: (left, center, right, right, right, left),
    [Phương pháp], [K], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)], [Ghi chú],
    [`clustering`], [3], [1.387.562,4], [1,2905], [0,2861], [Fit Z-score + PCA 41D + #box[K-means] trên toàn bộ ảnh],
    [`random_grouping`], [3], [5.992.144,0 $plus.minus$ 776,8], [102,9202 $plus.minus$ 23,1395], [0,0067 $plus.minus$ 0,0018], [TB 20 lần chia ngẫu nhiên (cùng kích thước cụm)],
  ),
  caption: [Đánh giá trên toàn bộ 6.500 ảnh và đối chiếu baseline chia ngẫu nhiên cùng kích thước cụm.],
)

Trên toàn bộ *6.500 ảnh*, phân cụm `PCA + K-means` giảm SSE từ *5.992.144,0* xuống *1.387.562,4*, giảm Davies-Bouldin từ *102,92* xuống *1,2905*, và tăng Dunn Index từ *0,0067* lên *0,2861*, chứng tỏ thuật toán gom cụm thực sự tìm được cấu trúc chứ không chia ngẫu nhiên.

#figure(
  image("fig3_clustering_vs_random.png", width: 63%),
  caption: [So sánh hiệu quả tổ chức dữ liệu giữa `PCA + K-means (K = 3)` và `Random Grouping` (20 lần chạy) trên toàn bộ 6.500 ảnh.],
)

== 4.4. Tóm tắt 3 cụm phát hiện được

#figure(
  table(
    columns: (0.68fr, 0.62fr, 0.55fr, 0.72fr, 0.72fr, 0.90fr, 3.1fr),
    align: (center, right, right, right, right, right, left),
    [Cụm], [Tổng ảnh], [Tỷ lệ], [288x288], [416x416], [Độ sáng TB], [Mô tả trực quan],
    [`00`], [2.444], [37,6%], [0], [2.444], [209,9], [Ảnh màu 416x416 nền pastel đậm/tối hơn],
    [`01`], [1.697], [26,1%], [1.697], [0], [90,6], [Ảnh xám 288x288 có 2 viền đen trên/dưới, chữ và nền trắng ở giữa],
    [`02`], [2.359], [36,3%], [0], [2.359], [234,0], [Ảnh màu 416x416 nền trắng/pastel rất sáng (nhiều khoảng sáng)],
  ),
  caption: [Phân bố số lượng, độ phân giải nguồn và độ sáng trung bình (thang 0-255) của 3 cụm trên 6.500 ảnh.],
)

#figure(
  image("fig4_cluster_overview.png", width: 70%),
  caption: [Ảnh đại diện 3 cụm trên toàn bộ 6.500 ảnh (viền xanh: gần tâm cụm nhất; viền cam: mẫu ngẫu nhiên).],
)

= 5. Phân tích hạn chế & Hướng cải thiện

*Hạn chế thực tế:* Quan sát trực tiếp Hình 5 (`fig4_cluster_overview.png`), biểu diễn `pixel 32x32 grayscale` *chỉ tách được theo bố cục viền đen và độ sáng tổng thể của nền* (`K = 3`): trong các cụm `416x416`, đường gạch chéo đậm, đường gạch ngang, ít gạch và chữ bị mờ vẫn trộn lẫn; trong cụm `288x288`, chữ nét đậm và chữ nét rỗng mờ vẫn nằm chung một cụm. Nguyên nhân gốc: so sánh trực tiếp cường độ từng pixel sau khi thu nhỏ rất nhạy với vị trí chữ cái, góc xoay, độ sáng nền và nhiễu điểm, đồng thời bỏ mất thông tin màu sắc.

*3 hướng cải thiện đề xuất (ngoài phạm vi chạy chính):*
1. *Đặc trưng ảnh sâu:* Thay vector pixel `32x32` bằng *DINOv2 (`ViT-S/14`)* (`384` chiều, lưu ý không phải `583` chiều) để nắm bắt hình dạng chữ, đường gạch và độ mờ bất biến hơn với vị trí ký tự.
2. *Cắt viền letterbox và đặc trưng màu/texture:* Loại bỏ phần viền đen thừa trên/dưới ở nguồn `288x288` và kết hợp thêm histogram màu hoặc đặc trưng kết cấu để mô tả nhiễu tốt hơn.
3. *Hoàn thiện pipeline OCR đầu ra chuỗi text:* Sau khi có cụm phong cách ảnh ổn định, bổ sung tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (Classification) cho từng cụm để xuất chuỗi text hoàn chỉnh.

= 6. Kết luận

Quy trình Data Mining thuần sách vở (`32x32` grayscale `0-255` $arrow.r$ Standard score $arrow.r$ PCA `41D` giữ `90,05%` phương sai $arrow.r$ K-means `K = 3`) trên toàn bộ *6.500 ảnh không nhãn* vượt trội rõ rệt so với chia nhóm ngẫu nhiên trên cả 3 chỉ số trong slide (`SSE`, `Davies-Bouldin`, `Dunn Index`). Kết quả tách sạch 2 nguồn độ phân giải và phân tầng thêm độ sáng nền trong nguồn `416x416`, tạo nền tảng vững chắc cho Giai đoạn 2.

= Tài liệu tham khảo & Nguồn dữ liệu

#set par(leading: 0.38em, spacing: 0.28em)
#set text(size: 7.5pt)
#v(2pt)
#block(below: 3.5pt)[*[1]* Bi B Trng, _CAPTCHA 4 Characters (v4)_, Roboflow Universe (`416x416`), #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]: #link("https://universe.roboflow.com/bi-b-trng/captcha-4-characters")[https://universe.roboflow.com/bi-b-trng/captcha-4-characters]] <ref-1>
#block(below: 3.5pt)[*[2]* Testing, _Yolo Captcha Test (v7)_, Roboflow Universe (`288x288`), #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]: #link("https://universe.roboflow.com/testing-a8gzs/yolo-captcha-test")[https://universe.roboflow.com/testing-a8gzs/yolo-captcha-test]] <ref-2>
#block(below: 0pt)[*[3]* Dr. Nhat-Quang Doan, _Data Mining Lecture Slides_ (`DM 2`, `DM 3 - Statistics and PCA`, `DM3 - Clustering`, `TD-Clustering`), USTH.] <ref-3>
