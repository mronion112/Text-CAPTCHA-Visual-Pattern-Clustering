#set document(
  title: "Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)",
  author: "Vũ Minh Hoàng (2410325)",
)

#set page(
  paper: "a4",
  margin: (top: 1.45cm, bottom: 1.35cm, left: 1.5cm, right: 1.5cm),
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
        align(left)[Nhánh: vmh/phase2-final-clean | Không dùng DINOv2, không dùng captcha_text],
        align(right)[Trang #counter(page).display("1 / 1", both: true)],
      )
    ]
  },
)

#set text(
  font: ("Noto Serif", "DejaVu Serif"),
  size: 8.9pt,
  fill: rgb("#1F2937"),
  lang: "vi",
)
#set par(leading: 0.46em, justify: true, spacing: 0.52em)

#show heading.where(level: 1): it => {
  v(0.35em)
  block(
    width: 100%,
    below: 0.34em,
    stroke: (bottom: 1.1pt + rgb("#1B365D")),
    inset: (bottom: 2.8pt),
  )[
    #set text(size: 11.8pt, weight: "bold", fill: rgb("#1B365D"))
    #it
  ]
}

#show heading.where(level: 2): it => {
  v(0.28em)
  block(below: 0.22em, sticky: true)[
    #set text(size: 10.0pt, weight: "bold", fill: rgb("#1B365D"))
    #it
  ]
}

#show table.cell: set text(size: 8.0pt)
#show table.cell.where(y: 0): set text(weight: "bold", fill: rgb("#1B365D"), size: 7.9pt)
#set table(
  stroke: (x, y) => (
    top: if y == 0 { 1.0pt + rgb("#1B365D") } else if y == 1 { 0.75pt + rgb("#1B365D") } else { 0.35pt + rgb("#E2E8F0") },
    bottom: 0.75pt + rgb("#1B365D"),
  ),
  fill: (x, y) => if y == 0 { rgb("#F4F6F9") } else if calc.odd(y) { white } else { rgb("#FAFBFD") },
  inset: (x: 3.5pt, y: 2.9pt),
)

#show figure: set block(above: 0.5em, below: 0.5em)
#show figure.caption: it => {
  set text(size: 8.0pt, fill: rgb("#4B5563"))
  it
}

#let callout(title, body) = block(
  width: 100%,
  fill: rgb("#F4F6F9"),
  stroke: (left: 3pt + rgb("#1B365D"), rest: 0.5pt + rgb("#D0D7DE")),
  radius: 2pt,
  inset: 7.5pt,
)[
  #text(weight: "bold", fill: rgb("#1B365D"), size: 8.9pt)[#title]
  #v(2pt)
  #set text(size: 8.6pt)
  #body
]

#align(center)[
  #text(size: 9.2pt, weight: "semibold", tracking: 0.7pt, fill: rgb("#2E86AB"))[
    UNIVERSITY OF SCIENCE AND TECHNOLOGY OF HANOI (USTH)
  ]
  #v(2pt)
  #text(size: 9.0pt, fill: rgb("#4B5563"))[
    Môn học: Data Mining | Đề tài: Optical Character Recognition (OCR) | Giai đoạn 1
  ]
  #v(6pt)
  #text(size: 16.5pt, weight: "bold", fill: rgb("#1B365D"))[
    Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA
  ]
  #v(2pt)
  #text(size: 10.6pt, fill: rgb("#374151"))[
    (Giai đoạn 1 của hệ thống OCR: Tiền xử lý, PCA và K-means)
  ]
  #v(6pt)
  #line(length: 48%, stroke: 1.2pt + rgb("#1B365D"))
  #v(5pt)
  #text(size: 9.0pt, fill: rgb("#4B5563"))[
    Ngày chạy (UTC): `2026-12-26T16:20:05.001559+00:00` | Nhãn chữ `captcha_text`: *không sử dụng* | Fit Z-score, PCA & K-means: *chỉ trên `train` (5200 ảnh)*
  ]
]

#v(5pt)
#callout("Tóm tắt ngắn gọn", [
  Báo cáo trình bày quy trình Data Mining thuần sách vở cho *Giai đoạn 1* của bài toán OCR trên *6.500 ảnh Text CAPTCHA*: chuẩn hóa kích thước về *32x32 pixel*, chuyển ảnh xám (*0-255*, 1.024 chiều), chuẩn hóa *Z-score*, giảm chiều *PCA* giữ *90,08%* phương sai (còn *41 chiều*), và phân cụm bằng *K-means (K = 3)*. Trên tập `test` giữ riêng, mô hình đạt *SSE = 128.290,1*, *Davies-Bouldin = 1,2377*, *Silhouette = 0,3642*, vượt trội rõ rệt so với chia nhóm ngẫu nhiên (*SSE = 587.545,2*, *DB = 32,75*, *Silhouette = -0,0196*). Không chạy DINOv2 hay mô hình Deep Learning trong pipeline chính.
])

= 1. Tổng quan bài toán (Study the General Problem of OCR)

*OCR (Optical Character Recognition)* là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với *Text CAPTCHA*, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang hoặc chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.

*Phạm vi của đồ án (đúng trọng tâm môn Data Mining):* Báo cáo này giải quyết *Giai đoạn 1* của hệ thống OCR, gồm *tiền xử lý -> giảm chiều PCA -> phân cụm không giám sát (Visual Pattern Clustering)* để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo *chưa thực hiện* bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).

= 2. Dữ liệu thô (Collect Raw Data)

- *Tổng số ảnh:* *6.500 ảnh RGB* từ 2 nguồn công khai trên Roboflow Universe (giữ nguyên pixel gốc):
  - Nguồn `288x288`: *1.697 ảnh* (ảnh xám có 2 viền đen trên/dưới).
  - Nguồn `416x416`: *4.803 ảnh* (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).
- *Chia tập cố định:* `train = 5.200` (80%), `valid = 650` (10%), `test = 650` (10%).
- *Nguyên tắc không rò rỉ nhãn:* pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.

= 3. Tiền xử lý & Giảm chiều dữ liệu (Pre-process: Resize, Grayscale, Normalize, PCA)

1. *Resize `32x32` + Grayscale (`0-255`):* chuyển mỗi ảnh về mức xám (`L`, giá trị `0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector *1.024 chiều* (giống cách biểu diễn ảnh chữ số `Semeion` trong Labwork 2).
2. *Chuẩn hóa Z-score (`StandardScaler`):* đưa từng chiều pixel về `mean = 0, std = 1`, chỉ fit trên `train`.
3. *Giảm chiều PCA:* chọn số thành phần chính giữ *90%* phương sai (đúng gợi ý 80-90% trong slide `DM 3`), nén *1.024 -> 41 chiều* (tổng phương sai giữ lại: *90,08%*). Để tham chiếu: ngưỡng 80% cần *6 chiều*.

#figure(
  image("fig1_pca_analysis.png", width: 92%),
  caption: [Phân tích PCA trên tập `train`: (a) phương sai tích lũy theo số thành phần chính; (b) chiếu 2D tách rõ hai nguồn ảnh `288x288` và `416x416`.],
)

#pagebreak()

= 4. Thuật toán chính & Kết quả phân cụm (Main Algorithm & Results)

Thuật toán chính là *K-means* (`init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), đánh giá bằng *3 chỉ số cốt lõi dễ giải thích*:
- *SSE (Sum of Squared Errors):* tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm ($sum_i ||x_i - w_(c_i)||^2$), *càng thấp càng tốt* (dùng để xem điểm khuỷu tay Elbow).
- *Davies-Bouldin Index (DB):* mức chồng lấn giữa các cụm (có trong slide `DM3 - Clustering`), *càng thấp càng tốt*.
- *Silhouette Score:* mức gắn kết trong cụm so với cụm gần nhất (từ `-1` đến `1`), *càng cao càng tốt*.

== 4.1. Chọn số cụm `K` (trên tập `valid`, chưa đụng `test`)

#figure(
  table(
    columns: (0.7fr, 1.3fr, 1.5fr, 1.3fr, 1.1fr),
    align: (center, right, right, right, center),
    [K], [Valid SSE ($arrow.b$)], [Valid Davies-Bouldin ($arrow.b$)], [Valid Silhouette ($arrow.t$)], [Min-Max],
    [2], [178.793,2], [0,4909], [0,6472], [169-481],
    [*3*], [*141.322,8*], [*1,2651*], [*0,3568*], [*169-244*],
    [4], [128.947,8], [1,2443], [0,2981], [82-244],
    [5], [116.131,4], [1,3768], [0,2896], [82-205],
    [6], [109.758,5], [1,6047], [0,2250], [82-141],
    [7], [104.518,5], [1,6630], [0,2274], [50-126],
    [8], [101.114,7], [1,8108], [0,2179], [42-119],
  ),
  caption: [Kết quả quét `K = 2..8` bằng K-means trên tập `valid` (không gian PCA 41D).],
)

#figure(
  image("fig2_k_selection.png", width: 98%),
  caption: [Ba tiêu chí chọn `K` trên tập `valid`: SSE (Elbow), Davies-Bouldin và Silhouette.],
)

Lý do chọn *`K = 3`*: `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` và `416x416`). Từ `K >= 3`, *`K = 3`* đạt Silhouette cao nhất và Davies-Bouldin gần thấp nhất trong khi kích thước cụm vẫn cân đối, đồng thời tách thêm được nhóm nền sáng và nền pastel đậm bên trong nguồn `416x416`.

== 4.2. So sánh ngắn gọn trên tập `valid` (`K = 3`)

#figure(
  table(
    columns: (2.3fr, 0.8fr, 1.1fr, 1.0fr, 1.2fr),
    align: (left, right, right, right, right),
    [Phương pháp], [Số chiều], [Valid SSE ($arrow.b$)], [Valid DB ($arrow.b$)], [Valid Silhouette ($arrow.t$)],
    [`Original 1024D (Z-score) + K-means`], [1024], [210.931,4], [1,5299], [0,3032],
    [*`PCA 41D (90%) + K-means`*], [*41*], [*141.322,8*], [*1,2651*], [*0,3568*],
    [`PCA 41D (90%) + AHC (Ward)`], [41], [143.741,7], [1,2794], [0,3570],
  ),
  caption: [Đối chiếu trước/sau PCA và giữa K-means với AHC (Ward) tại `K = 3` trên tập `valid`.],
)

Nhận xét: sau khi giảm từ `1.024` xuống `41` chiều bằng PCA, K-means cải thiện rõ cả Davies-Bouldin lẫn Silhouette so với chạy trực tiếp trên `1024D`, và cho kết quả tương đương AHC (Ward) với tốc độ nhanh hơn.

#pagebreak()

== 4.3. Kết quả chính thức (`train` / `valid` / `test`) và so sánh `Random Grouping`

#figure(
  table(
    columns: (0.58fr, 1.15fr, 0.35fr, 1.48fr, 1.48fr, 1.38fr, 1.55fr),
    align: (center, left, center, right, right, right, left),
    [Split], [Phương pháp], [K], [SSE ($arrow.b$)], [DB ($arrow.b$)], [Silhouette ($arrow.t$)], [Ghi chú],
    [`train`], [`clustering`], [3], [1.114.004,4], [1,2964], [0,3512], [Fit chỉ trên train],
    [`valid`], [`clustering`], [3], [141.322,8], [1,2651], [0,3568], [Fit chỉ trên train],
    [`valid`], [`random_grouping`], [3], [603.099,2 $plus.minus$ 1.437,9], [29,5261 $plus.minus$ 5,9170], [-0,0190 $plus.minus$ 0,0057], [TB 20 lần ngẫu nhiên],
    [`test`], [`clustering`], [3], [128.290,1], [1,2377], [0,3642], [Fit chỉ trên train],
    [`test`], [`random_grouping`], [3], [587.545,2 $plus.minus$ 1.093,3], [32,7481 $plus.minus$ 6,9613], [-0,0196 $plus.minus$ 0,0095], [TB 20 lần ngẫu nhiên],
  ),
  caption: [Đánh giá chính thức trên cả 3 tập dữ liệu và đối chiếu baseline chia ngẫu nhiên cùng kích thước cụm (DB = Davies-Bouldin).],
)

Trên tập `test` giữ riêng, phân cụm `PCA + K-means` giảm SSE từ *587.545,2* xuống *128.290,1*, giảm Davies-Bouldin từ *32,75* xuống *1,2377*, và tăng Silhouette từ *-0,0196* lên *0,3642* (tương đồng với `valid`: Silhouette *0,3568* so với Random *-0,0190*).

#figure(
  image("fig3_clustering_vs_random.png", width: 73%),
  caption: [So sánh hiệu quả tổ chức dữ liệu giữa `PCA + K-means (K = 3)` và `Random Grouping` trên `valid` và `test`.],
)

== 4.4. Tóm tắt 3 cụm phát hiện được

#figure(
  table(
    columns: (0.44fr, 0.62fr, 0.52fr, 0.52fr, 0.48fr, 0.48fr, 0.66fr, 0.66fr, 0.88fr, 2.5fr),
    align: (center, right, right, right, right, right, right, right, right, left),
    [Cụm], [Tổng], [Tỷ lệ], [Train], [Valid], [Test], [288x288], [416x416], [Độ sáng], [Mô tả trực quan],
    [`00`], [2.445], [37,6%], [1.965], [237], [243], [0], [2.445], [209,9], [Ảnh màu 416x416 nền pastel đậm/tối hơn],
    [`01`], [1.697], [26,1%], [1.358], [169], [170], [1.697], [0], [90,6], [Ảnh xám 288x288 có 2 viền đen trên/dưới, chữ và nền trắng ở giữa],
    [`02`], [2.358], [36,3%], [1.877], [244], [237], [0], [2.358], [234,0], [Ảnh màu 416x416 nền trắng/pastel rất sáng (nhiều khoảng sáng)],
  ),
  caption: [Phân bố số lượng, độ phân giải nguồn và độ sáng trung bình (thang 0-255) của 3 cụm.],
)

#figure(
  image("fig4_cluster_overview.png", width: 76%),
  caption: [Ảnh đại diện 3 cụm trên tập `train` (viền xanh: gần tâm cụm nhất; viền cam: mẫu ngẫu nhiên).],
)

= 5. Phân tích hạn chế & Hướng cải thiện (Analyze Results & Propose to Improve)

== Hạn chế thực tế quan sát được từ ảnh kết quả

Quan sát trực tiếp Hình 4 (`fig4_cluster_overview.png`), biểu diễn `pixel 32x32 grayscale` *chỉ tách được theo bố cục viền đen và độ sáng tổng thể của nền* (`K = 3`):
- Bên trong các cụm ảnh `416x416`, vẫn còn trộn lẫn nhiều kiểu nhiễu khác nhau như đường gạch chéo đậm, đường gạch ngang, ảnh ít gạch, và chữ bị làm mờ (blur).
- Bên trong cụm ảnh `288x288`, chữ nét đậm và chữ nét rỗng mờ nhạt vẫn bị gộp chung vào một cụm.
- Nguyên nhân cốt lõi: so sánh trực tiếp cường độ từng điểm ảnh sau khi thu nhỏ về `32x32` rất nhạy với vị trí chữ cái, góc xoay, độ sáng nền và nhiễu điểm; đồng thời bỏ mất thông tin màu sắc.

== 3 hướng cải thiện đề xuất (ngoài phạm vi chạy chính)

1. *Thay vector pixel `32x32` bằng mô hình trích xuất đặc trưng ảnh sâu:* Ví dụ *DINOv2 (`ViT-S/14`)* mã hóa mỗi ảnh thành vector đặc trưng *384 chiều* (lưu ý: không phải `583` chiều), giúp nắm bắt hình dạng, đường gạch và độ mờ bất biến hơn với vị trí ký tự.
2. *Chuẩn hóa viền đen letterbox ở nguồn `288x288`:* Cắt bỏ phần viền đen thừa trên/dưới trước khi đưa vào trích xuất đặc trưng để thuật toán tập trung vào vùng chứa chữ.
3. *Hoàn thiện pipeline OCR đầu ra chuỗi text:* Sau khi có cụm phong cách ảnh ổn định, bổ sung dữ liệu tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (Classification) cho từng cụm để xuất ra chuỗi text CAPTCHA hoàn chỉnh.
