#set document(
  title: "Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)",
  author: "Vũ Minh Hoàng (2410325)",
)

#set page(
  paper: "a4",
  margin: (top: 1.4cm, bottom: 1.3cm, left: 1.45cm, right: 1.45cm),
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
  size: 8.75pt,
  fill: rgb("#1F2937"),
  lang: "vi",
)
#set par(leading: 0.44em, justify: true, spacing: 0.48em)

#show heading.where(level: 1): it => {
  v(0.3em)
  block(
    width: 100%,
    below: 0.3em,
    stroke: (bottom: 1.1pt + rgb("#1B365D")),
    inset: (bottom: 2.5pt),
  )[
    #set text(size: 11.4pt, weight: "bold", fill: rgb("#1B365D"))
    #it
  ]
}

#show heading.where(level: 2): it => {
  v(0.28em)
  block(below: 0.22em, sticky: true)[
    #set text(size: 9.8pt, weight: "bold", fill: rgb("#1B365D"))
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
  inset: (x: 3.8pt, y: 2.8pt),
)

#show figure: set block(above: 0.42em, below: 0.42em)
#show figure.caption: it => {
  set text(size: 7.85pt, fill: rgb("#4B5563"))
  it
}

#let callout(title, body) = block(
  width: 100%,
  fill: rgb("#F4F6F9"),
  stroke: (left: 3pt + rgb("#1B365D"), rest: 0.5pt + rgb("#D0D7DE")),
  radius: 2pt,
  inset: 7pt,
)[
  #text(weight: "bold", fill: rgb("#1B365D"), size: 8.8pt)[#title]
  #v(2pt)
  #set text(size: 8.4pt)
  #body
]

#align(center)[
  #text(size: 9.0pt, weight: "semibold", tracking: 0.7pt, fill: rgb("#2E86AB"))[
    UNIVERSITY OF SCIENCE AND TECHNOLOGY OF HANOI (USTH)
  ]
  #v(2pt)
  #text(size: 8.8pt, fill: rgb("#4B5563"))[
    Môn học: Data Mining | Đề tài: Optical Character Recognition (OCR) | Giai đoạn 1
  ]
  #v(5pt)
  #text(size: 16.0pt, weight: "bold", fill: rgb("#1B365D"))[
    Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA
  ]
  #v(2pt)
  #text(size: 10.3pt, fill: rgb("#374151"))[
    (Giai đoạn 1 của hệ thống OCR: Tiền xử lý, PCA và K-means)
  ]
  #v(5pt)
  #line(length: 48%, stroke: 1.2pt + rgb("#1B365D"))
  #v(4pt)
  #text(size: 8.1pt, fill: rgb("#4B5563"))[
    Ngày chạy: `2026-12-26 17:00 UTC` | Nhãn chữ `captcha_text`: *không sử dụng* | Phạm vi: *toàn bộ 6.500 ảnh không nhãn*
  ]
]

#v(4pt)
#callout("Tóm tắt ngắn gọn", [
  Báo cáo thực hiện *Giai đoạn 1* của hệ thống OCR theo đúng quy trình sách vở Data Mining trên toàn bộ *6.500 ảnh Text CAPTCHA* (gộp một tập không nhãn duy nhất, không chia train/valid/test): resize `32x32` ảnh xám (`0-255`, *1.024 chiều*), chuẩn hóa *Z-score*, giảm chiều *PCA* giữ *90,05%* phương sai (còn *41 chiều*), và phân cụm bằng *K-means (K = 3)*.
  - *Tại sao 41 chiều mà không phải 2D/3D?* Vì slide `DM 3 - Statistics and PCA` (Slide 29) yêu cầu giữ *80-90%* phương sai; 2D chỉ giữ *72,8%* nên chỉ dùng để vẽ biểu đồ minh họa.
  - *Tại sao K = 3?* Vì `K = 2` chỉ tách thô 2 kích thước ảnh nguồn (`288x288` và `416x416`), còn `K = 3` là điểm khuỷu tay SSE rõ nhất (giảm *352.601* từ `K=2` sang `3`, rồi giảm chậm lại còn *129.524* sang `4`) và đạt Dunn *0,2861* (cao nhất trong nhóm `K >= 3` cân đối cụm).
  - *3 chỉ số nội bộ đúng slide `DM3 - Clustering` (Slides 44-45):* *SSE = 1.387.562,4* (so với Random *5.992.144,0*), *Davies-Bouldin = 1,2905* (so với *102,92*), *Dunn = 0,2861* (so với *0,0067*).
])

= 1. Tổng quan bài toán (Study the General Problem of OCR)

*OCR (Optical Character Recognition)* là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với *Text CAPTCHA*, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang hoặc chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.

*Phạm vi của đồ án (đúng trọng tâm môn Data Mining):* Báo cáo này giải quyết *Giai đoạn 1* của hệ thống OCR, gồm *tiền xử lý $arrow.r$ giảm chiều PCA $arrow.r$ phân cụm không giám sát (Visual Pattern Clustering)* để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo *chưa thực hiện* bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).

= 2. Dữ liệu thô (Collect Raw Data)

- *Tổng số ảnh:* *6.500 ảnh RGB* từ 2 nguồn công khai trên Roboflow Universe (giữ nguyên pixel gốc):
  - Nguồn `288x288`: *1.697 ảnh* (ảnh xám có 2 viền đen trên/dưới).
  - Nguồn `416x416`: *4.803 ảnh* (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).
- *Cách dùng dữ liệu:* Gộp toàn bộ *6.500 ảnh* từ các thư mục có sẵn thành *một tập dữ liệu không nhãn duy nhất* để làm tiền xử lý và phân cụm (đúng `TD-Clustering` / `Labwork 2`). Không chia `train/valid/test` vì giai đoạn này không huấn luyện mô hình phân loại có nhãn.
- *Nguyên tắc không rò rỉ nhãn:* pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.

= 3. Tiền xử lý & Giảm chiều dữ liệu (Pre-process: Resize, Grayscale, Normalize, PCA)

1. *Resize `32x32` + Grayscale (`0-255`):* chuyển mỗi ảnh về mức xám (`L`, giá trị `0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector *1.024 chiều* (giống cách biểu diễn ảnh chữ số `Semeion` trong Labwork 2).
2. *Chuẩn hóa Z-score (`StandardScaler`):* đưa từng chiều pixel về `mean = 0, std = 1` trên toàn bộ *6.500 ảnh*.
3. *Giảm chiều PCA:* chọn số thành phần chính giữ *90%* phương sai (đúng quy tắc 80-90% trong `DM 3 - Statistics and PCA`, Slide 29), nén *1.024 $arrow.r$ 41 chiều* (tổng phương sai giữ lại: *90,05%*). Để so sánh: 2D (`PC1+PC2`) chỉ giữ *72,8%* phương sai nên chỉ phù hợp để vẽ biểu đồ 2D, ngưỡng 80% cần *6 chiều*.

#figure(
  image("fig0_full_pipeline.png", width: 100%),
  caption: [Sơ đồ toàn bộ quy trình từ ảnh gốc qua tiền xử lý, Z-score, PCA 41D đến K-means (`K = 3`).],
)

#pagebreak()

#figure(
  image("fig1_pca_analysis.png", width: 80%),
  caption: [Phân tích PCA trên toàn bộ 6.500 ảnh (thuộc mục 3): (a) phương sai tích lũy theo số thành phần chính; (b) chiếu 2D tách rõ hai nguồn ảnh `288x288` và `416x416`.],
)

= 4. Thuật toán chính & Kết quả phân cụm (Main Algorithm & Results)

Thuật toán chính là *K-means* (`init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), đánh giá bằng đúng *3 chỉ số nội bộ có trong slide `DM3 - Clustering` (Slides 44-45)*:
- *SSE (Sum of Squared Errors):* tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm ($sum_i ||x_i - w_(c_i)||^2$), *càng thấp càng tốt* (dùng để tìm điểm khuỷu tay Elbow).
- *Davies-Bouldin Index (DB):* tỷ lệ độ phân tán nội cụm trên khoảng cách giữa các tâm cụm, *càng thấp càng tốt*.
- *Dunn Index:* tỷ lệ khoảng cách nhỏ nhất giữa hai tâm cụm trên đường kính lớn nhất của một cụm ($(min_(i != j) ||w_i - w_j||) / (max_l max_(x, y in C_l) ||x - y||)$), *càng cao càng tốt*.

== 4.1. Chọn số cụm `K` (trên toàn bộ 6.500 ảnh)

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

#figure(
  image("fig2_k_selection.png", width: 92%),
  caption: [Ba tiêu chí nội bộ chọn `K` (theo slide `DM3 - Clustering`): SSE (Elbow), Davies-Bouldin và Dunn Index.],
)

Lý do chọn *`K = 3`*: `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` và `416x416`). Từ `K >= 3`, *`K = 3`* là điểm khuỷu tay (Elbow) rõ nhất trên đồ thị SSE (giảm *352.601* từ `K=2` sang `3`, rồi giảm chậm lại còn *129.524* từ `K=3` sang `4`), đạt *Dunn Index 0,2861* (ngang `K = 4` ở mức 4 chữ số thập phân nhưng `K = 4` bị tách lẻ thành cụm nhỏ 792 ảnh), giữ *Davies-Bouldin* ở mức thấp và kích thước 3 cụm cân đối, đồng thời tách thêm được nhóm nền sáng và nền pastel đậm bên trong nguồn `416x416`.

== 4.2. So sánh các cách biểu diễn và thuật toán (`K = 3`, 6.500 ảnh)

#figure(
  table(
    columns: (2.4fr, 0.75fr, 1.15fr, 1.2fr, 1.05fr),
    align: (left, right, right, right, right),
    [Phương pháp], [Số chiều], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)],
    [`Original 1024D (Z-score) + K-means`], [1024], [2.049.834,6], [1,5595], [0,2571],
    [`PCA 2D + K-means`], [2], [243.541,7], [0,4447], [0,4873],
    [*`PCA 41D (90%) + K-means`*], [*41*], [*1.387.562,4*], [*1,2905*], [*0,2861*],
    [`PCA 41D (90%) + AHC (Ward)`], [41], [1.450.302,4], [1,3466], [0,2784],
  ),
  caption: [Đối chiếu `Original 1024D`, `PCA 2D`, `PCA 41D (90%) + K-means` và `PCA 41D (90%) + AHC (Ward)` tại `K = 3`.],
)

Nhận xét: không gian `2D` (`PC1+PC2`) cho SSE/DB/Dunn đẹp hơn về mặt con số vì *chỉ giữ 72,8% phương sai* (đã lược bỏ 27,2% thông tin ảnh nên khoảng cách Euclidean ngắn lại; không nên so trực tiếp độ lớn SSE giữa các số chiều khác nhau). Theo quy tắc *80-90%* của slide `DM 3` (Slide 29), *`PCA 41D (90%) + K-means`* vừa giảm mạnh SSE, Davies-Bouldin và tăng Dunn rõ rệt so với chạy trực tiếp trên `1024D`, vừa giữ đủ thông tin ảnh; đồng thời cho kết quả tốt hơn `AHC (Ward)` trên cùng `41D` với tốc độ nhanh hơn.

#pagebreak()

== 4.3. So sánh `PCA + K-means (K = 3)` với `Random Grouping` (6.500 ảnh)

#figure(
  table(
    columns: (1.05fr, 0.35fr, 1.45fr, 1.45fr, 1.25fr, 2.25fr),
    align: (left, center, right, right, right, left),
    [Phương pháp], [K], [SSE ($arrow.b$)], [Davies-Bouldin ($arrow.b$)], [Dunn Index ($arrow.t$)], [Ghi chú],
    [`clustering`], [3], [1.387.562,4], [1,2905], [0,2861], [Fit Z-score + PCA 41D + #box[K-means] trên toàn bộ ảnh],
    [`random_grouping`], [3], [5.992.144,0 $plus.minus$ 776,8], [102,9202 $plus.minus$ 23,1395], [0,0067 $plus.minus$ 0,0018], [TB 20 lần chia ngẫu nhiên (cùng kích thước cụm)],
  ),
  caption: [Đánh giá trên toàn bộ 6.500 ảnh và đối chiếu baseline chia ngẫu nhiên cùng kích thước cụm.],
)

Trên toàn bộ *6.500 ảnh*, phân cụm `PCA + K-means` giảm SSE từ *5.992.144,0* xuống *1.387.562,4*, giảm Davies-Bouldin từ *102,92* xuống *1,2905*, và tăng Dunn Index từ *0,0067* lên *0,2861*, chứng tỏ thuật toán gom cụm thực sự tìm được cấu trúc chứ không chia ngẫu nhiên.

#figure(
  image("fig3_clustering_vs_random.png", width: 88%),
  caption: [So sánh hiệu quả tổ chức dữ liệu giữa `PCA + K-means (K = 3)` và `Random Grouping` (20 lần chạy) trên toàn bộ 6.500 ảnh.],
)

== 4.4. Tóm tắt 3 cụm phát hiện được

#figure(
  table(
    columns: (0.48fr, 0.72fr, 0.62fr, 0.78fr, 0.78fr, 1.05fr, 3.1fr),
    align: (center, right, right, right, right, right, left),
    [Cụm], [Tổng ảnh], [Tỷ lệ], [288x288], [416x416], [Độ sáng TB], [Mô tả trực quan],
    [`00`], [2.444], [37,6%], [0], [2.444], [209,9], [Ảnh màu 416x416 nền pastel đậm/tối hơn],
    [`01`], [1.697], [26,1%], [1.697], [0], [90,6], [Ảnh xám 288x288 có 2 viền đen trên/dưới, chữ và nền trắng ở giữa],
    [`02`], [2.359], [36,3%], [0], [2.359], [234,0], [Ảnh màu 416x416 nền trắng/pastel rất sáng (nhiều khoảng sáng)],
  ),
  caption: [Phân bố số lượng, độ phân giải nguồn và độ sáng trung bình (thang 0-255) của 3 cụm trên 6.500 ảnh.],
)

#figure(
  image("fig4_cluster_overview.png", width: 86%),
  caption: [Ảnh đại diện 3 cụm trên toàn bộ 6.500 ảnh (viền xanh: gần tâm cụm nhất; viền cam: mẫu ngẫu nhiên).],
)

= 5. Phân tích hạn chế & Hướng cải thiện (Analyze Results & Propose to Improve)

== Hạn chế thực tế quan sát được từ ảnh kết quả

Quan sát trực tiếp Hình 5 (`fig4_cluster_overview.png`), biểu diễn `pixel 32x32 grayscale` *chỉ tách được theo bố cục viền đen và độ sáng tổng thể của nền* (`K = 3`):
- Bên trong các cụm ảnh `416x416`, vẫn còn trộn lẫn nhiều kiểu nhiễu khác nhau như đường gạch chéo đậm, đường gạch ngang, ảnh ít gạch, và chữ bị làm mờ (blur).
- Bên trong cụm ảnh `288x288`, chữ nét đậm và chữ nét rỗng mờ nhạt vẫn bị gộp chung vào một cụm.
- Nguyên nhân cốt lõi: so sánh trực tiếp cường độ từng điểm ảnh sau khi thu nhỏ về `32x32` rất nhạy với vị trí chữ cái, góc xoay, độ sáng nền và nhiễu điểm; đồng thời bỏ mất thông tin màu sắc.

== 3 hướng cải thiện đề xuất (ngoài phạm vi chạy chính)

1. *Thay vector pixel `32x32` bằng mô hình trích xuất đặc trưng ảnh sâu:* Ví dụ *DINOv2 (`ViT-S/14`)* mã hóa mỗi ảnh thành vector đặc trưng *384 chiều* (lưu ý: không phải `583` chiều), giúp nắm bắt hình dạng, đường gạch và độ mờ bất biến hơn với vị trí ký tự.
2. *Chuẩn hóa viền đen letterbox và bổ sung đặc trưng màu/texture:* Cắt bỏ phần viền đen thừa trên/dưới ở nguồn `288x288` và kết hợp thêm histogram màu/đặc trưng kết cấu để mô tả nhiễu tốt hơn.
3. *Hoàn thiện pipeline OCR đầu ra chuỗi text:* Sau khi có cụm phong cách ảnh ổn định, bổ sung dữ liệu tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (Classification) cho từng cụm để xuất ra chuỗi text CAPTCHA hoàn chỉnh.
