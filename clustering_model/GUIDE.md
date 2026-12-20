# Hướng dẫn phân cụm đặc trưng thị giác — Phase 2

## Người phụ trách

- **Chính:** Phạm Tuấn Tùng Lâm (2410566) — lựa chọn feature/encoder, thuật toán phân cụm, khảo sát K và bàn giao assignment.
- **Phối hợp dữ liệu:** Trần Đức Minh (23BI14280) — canonical dataset, provenance và split.
- **Điều phối contract/đánh giá:** Nguyễn Hoàng Anh (2410064).

## Mục tiêu và phạm vi

Phân nhóm CAPTCHA bằng hình thức thị giác toàn ảnh để các ảnh trong cùng nhóm có phong cách tương đồng. Các dấu hiệu cần xem xét gồm font/hình dạng, độ nghiêng và biến dạng, màu/background, noise/đường gạch, khoảng cách/chồng lấn và bố cục.

Module này thuộc **Phase 2**. Nhóm chọn DINOv2 ViT-S/14 làm encoder ban đầu để tạo vector đặc trưng ảnh; đây là frozen pretrained encoder, không được fine-tune trong pipeline này. PCA, thuật toán clustering, pooling so sánh và số cluster vẫn cần được thử nghiệm. Việc chọn encoder không hàm ý đã có kết quả clustering.

Không dùng `captcha_text`, annotation ký tự, source filename chứa đáp án hay nhãn tham chiếu thủ công để tạo feature, fit encoder hoặc quyết định cluster.

## Phụ thuộc

- Canonical images/manifest đã được nghiệm thu theo [data/GUIDE.md](../data/GUIDE.md).
- Hợp đồng ID và provenance tại [common/GUIDE.md](../common/GUIDE.md).
- Giao thức đánh giá năm nhóm trong [benchmark/GUIDE.md](../benchmark/GUIDE.md).
- Config hiện có là khung cần rà soát; mọi encoder/algorithm setting phải được xác nhận sau khi kiểm tra dữ liệu và phần cứng thực tế.

## Input

- Ảnh canonical cùng `image_id`, `file_name`, `split` và provenance.
- `vision_inputs.csv` là danh sách cột thị giác tối thiểu; helper `encoder/vision_input.py` từ chối ground-truth columns và đường dẫn thoát canonical root. Helper này chưa phải encoder/feature pipeline hoàn chỉnh.
- Feature/embedding được tạo bằng phương pháp nhóm chọn ở Phase 2; cấu hình phải được lưu cùng phiên bản phần mềm và preprocessing.
- Tập ảnh tham chiếu được gán nhãn thủ công theo thuộc tính thị giác, nếu nhóm chọn đánh giá Purity/NMI/ARI. Tập nhãn này phải độc lập với feature và không được dùng trong quá trình tạo cluster.
- Kịch bản baseline Raw Dataset và Random Grouping dùng cùng tập ảnh.

## Output và contract

Artifacts Phase 2 dự kiến:

```text
data/clustering/
├── artifacts/                 # feature/encoder và clustering artifacts đã chốt
├── assignments.csv            # image_id, split, cluster_id
├── cluster_summary.csv        # số lượng, tỷ lệ và mô tả ngắn theo cluster
├── representative_images/     # ảnh đại diện để review, tham chiếu canonical
├── evaluation/                # metric theo từng tiêu chí và cấu hình run
└── report.md                  # kết luận, giới hạn và bằng chứng
```

`assignments.csv` phải giữ nguyên `image_id`, split và thứ tự/mapping đối chiếu với canonical manifest. Không ghi hoặc suy ra ground truth text trong output cluster. Không copy/di chuyển canonical source một cách không truy vết được.

## Quy trình Phase 2

1. Kiểm tra canonical input, split, duplicate group và ảnh có thể đọc; dừng nếu contract sai.
2. Trích xuất DINOv2 ViT-S/14 embeddings từ `vision_inputs.csv`. Ghi preprocessing, pooling, chiều feature, weight hash, phiên bản thư viện, thiết bị và tập ID trong metadata cạnh file embedding.
3. Chốt clustering algorithm và candidate K; PCA chỉ dùng nếu phù hợp với feature và phải được đánh giá như bước giảm chiều, không gọi là thuật toán clustering.
4. Lưu seed, effective config, phiên bản thư viện, train/valid/test IDs và mọi artifact đã fit. Với benchmark chính thức, fit transform/clustering trên train; validation dùng để xem xét lựa chọn, test giữ cho báo cáo cuối.
5. Tính cluster quality bằng Silhouette, Davies–Bouldin và Calinski–Harabasz; ghi feature space, distance, K, sampling và giới hạn diễn giải.
6. Đánh giá semantic consistency bằng nhãn tham chiếu thủ công độc lập, nếu có; báo cáo Purity, NMI và ARI theo protocol đã duyệt. Không dùng `captcha_text`.
7. Đánh giá stability qua nhiều seed và các lần subsample/bootstrap; so sánh phân hoạch trên tập ảnh giao bằng ARI/NMI.
8. Tạo cluster summaries và ảnh đại diện; reviewer độc lập mô tả đặc trưng quan sát được. Ghi quy tắc lấy ảnh, không chỉ chọn các ví dụ đẹp.
9. So sánh Raw Dataset, Random Grouping và Clustering trên cùng ảnh; giữ số lượng/quy mô nhóm và giao thức đánh giá tương đương.
10. Bàn giao assignments, artifacts, metric tables, visualization và report; ghi rõ cấu hình nào là exploratory và cấu hình nào được dùng cho kết luận.

## Năm nhóm tiêu chí

| Nhóm | Bằng chứng cần ghi |
|---|---|
| Cluster quality | Silhouette cao hơn tốt; Davies–Bouldin thấp hơn tốt; Calinski–Harabasz cao hơn tốt. Báo cáo đủ metric, không chọn K từ một metric đơn lẻ. |
| Semantic consistency | Nhãn thị giác độc lập cho distortion, background noise, ký tự gần/chồng, font/style, contrast/color và độ phức tạp nền; báo Purity/NMI/ARI. |
| Stability | Nhiều random seed và subsample/bootstrap; ARI/NMI giữa các lần trên ảnh chung. |
| Interpretability | Ảnh đại diện theo cluster, mô tả đặc trưng, review độc lập; Cohen’s Kappa nếu hai người gán nhãn. |
| Data organization | Raw vs Random vs Clustering trên cùng ảnh; so độ đồng nhất trong nhóm, khác biệt giữa nhóm, khả năng mô tả và stability. |

Định nghĩa chi tiết, cách lấy nhãn và báo cáo nằm trong [benchmark/GUIDE.md](../benchmark/GUIDE.md).

## Cấu trúc file

```text
clustering_model/
├── GUIDE.md
├── encoder/                   # Phase 2; model/feature choice chưa chốt
├── dimensionality_reduction/  # tùy chọn sau thí nghiệm
├── algorithms/                # thuật toán clustering sau khi được chọn
├── scripts/                   # entrypoint sẽ ghi sau khi có implementation
└── tests/                     # kiểm tra contract và pipeline khi được triển khai
```

## Trích xuất DINOv2 embeddings

## Cách chạy

Trích xuất embedding mới bằng lệnh bên dưới. Output mặc định là ma trận `float32` trong `dinov2_vits14_cls.npy` và danh sách `image_id` tương ứng trong `dinov2_vits14_cls.json`; hàng thứ `i` luôn khớp phần tử thứ `i`. Loader dùng memory mapping để mở nhanh. Chuyển file JSON cũ mà không chạy lại encoder bằng `python scripts/convert_dinov2_json.py`.

Cài dependencies (cài PyTorch có CUDA phù hợp nếu máy có GPU):

```powershell
pip install -e ".[research]"
```

Từ repository root, chạy:

```powershell
python -m clustering_model.encoder.extract_dinov2
```

Lệnh đọc duy nhất `data/canonical/vision_inputs.csv`, không mở manifest ground-truth hoặc annotation. Output mặc định là cặp `dinov2_vits14_cls.npy` (shape `(N, D)`) và `dinov2_vits14_cls.json` (chỉ chứa danh sách ID); metadata nằm trong file `_metadata.json` cạnh đó. ViT-S/14 với pooling `cls` tạo vector 384 chiều (không phải 580). Dùng `--output path.npz` nếu cần ma trận tương thích pipeline cũ. Có thể chọn `--pooling mean_patch` hoặc `--pooling cls_and_mean_patch` để so sánh.

Ví dụ chỉ định thiết bị, batch và phương án pooling:

```powershell
python -m clustering_model.encoder.extract_dinov2 --device cuda --batch-size 32 --precision auto --pooling cls
```

Lần chạy đầu tải mã nguồn và pretrained weights DINOv2 bằng `torch.hub`; cần kết nối internet. CUDA tự dùng FP16 và TF32 để tăng tốc; `--precision fp32` chọn độ chính xác đầy đủ. Script in tiến độ mỗi 10 batch và lưu SHA-256 weights cùng cấu hình trong metadata. Với khoảng 6.500 ảnh, batch 32 là điểm bắt đầu; nếu VRAM đủ có thể thử 64 hoặc 128, giảm batch nếu CUDA hết bộ nhớ. Script chỉ tạo embeddings, chưa chạy PCA hay clustering.

## Tiêu chí nghiệm thu

- Chỉ bắt đầu sau khi canonical dataset và split được nghiệm thu.
- Không dùng ground-truth text/annotation hoặc nhãn tham chiếu để tạo feature/cluster.
- Ghi đầy đủ feature/encoder/preprocessing/algorithm/K/seed/phiên bản và tập ID.
- Báo cáo đủ năm nhóm tiêu chí và có Raw/Random/Clustering comparison.
- Nhãn tham chiếu thị giác độc lập; reviewer không dùng cluster label để tự tạo ground truth.
- Test không dùng để chọn feature, K hay cấu hình.
- Assignments giữ nguyên IDs/provenance và có thể truy lại ảnh canonical.

## Lỗi thường gặp

- Dùng `captcha_text`, tên file chứa đáp án hoặc annotation nội dung để tạo cluster.
- Chọn K chỉ theo Silhouette hoặc chỉ vì số nhóm dễ dùng.
- Báo Purity/NMI/ARI bằng nhãn do chính clustering/feature pipeline tạo ra.
- So Random Grouping có quy mô khác với clustering.
- Chỉ đưa vài ảnh thuận lợi làm ví dụ diễn giải cluster.
- Ghi encoder/weights, command hoặc kết quả cũ như thể đã chạy trong scope hiện tại.

## Việc chưa chốt (TODO)

- **Trần Đức Minh:** canonical data, registry và split evidence đã được tạo; canonical images được chia sẻ công khai kèm attribution. Raw export và annotations không nằm trong Git.
- **Phạm Tuấn Tùng Lâm + Nguyễn Hoàng Anh:** chọn feature/encoder, preprocessing, clustering algorithm, candidate K và protocol fit/validation; cần kiểm tra trên canonical data.
- **Nhóm:** thiết kế taxonomy nhãn tham chiếu, cỡ mẫu, reviewer và quy tắc phân xử; cần hướng dẫn gán nhãn độc lập.
- **Nhóm:** chốt cách tạo Random Grouping baseline và quy mô nhóm tương đương; cần ghi seed/repetitions.
- **Phạm Tuấn Tùng Lâm:** xác nhận compute, dependencies và artifacts cần lưu sau khi method được chọn.

## DINO vectors and ground-truth sidecar

Run `python -m clustering_model.encoder.extract_dinov2` from the repository root. The encoder reads only `vision_inputs.csv` for image pixels and writes one JSON object mapping each `image_id` to its DINO vector by default. By default it also aligns `manifest.csv` by `image_id` and split, then writes a separate `<output_stem>_ground_truth.csv` with `image_id,split,captcha_text`. The sidecar is for checking and evaluation; `captcha_text` is content ground truth, not a visual-style label, and must not be added to DINO features or used to fit clustering. Use `--ground-truth-manifest PATH` to select another manifest or `--no-ground-truth-export` to disable the sidecar.
