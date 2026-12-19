# Pipeline dữ liệu và phân cụm — trạng thái theo phase

Tài liệu này ghi thứ tự công việc và trạng thái entrypoint. Các bước ở bảng là kế hoạch; hiện chưa có data preparation, encoder, clustering hoặc benchmark CLI nào được xác nhận chạy được.

## Phase 1 — Hiện tại

| Bước | Input | Output dự kiến | Trạng thái |
|---|---|---|---|
| Kiểm kê nguồn | Raw dataset, registry, license/attribution | Registry hoàn chỉnh và danh sách nguồn được phép sử dụng | Thực hiện thủ công; chưa có downloader |
| Audit ảnh | Ảnh nguồn | Hash, định dạng/kích thước, lỗi đọc, duplicate/near-duplicate report | Chưa có pipeline tự động |
| Chuẩn hóa canonical | Ảnh đã audit và metadata nguồn | Canonical images, manifest có ID/provenance/split, quality report | Converter chưa triển khai |
| Nghiệm thu handoff | Canonical outputs và split evidence | Quyết định Phase 1 pass/fix | Chưa có kết quả audit |

Chi tiết nằm trong [data/GUIDE.md](../data/GUIDE.md). `scripts/prepare_data.py` từng được gợi ý làm tên entrypoint; đây không phải file hiện có hay command chạy được.

## Phase 2 — Để sau

| Bước | Input | Output dự kiến | Trạng thái |
|---|---|---|---|
| Trích xuất embedding | Canonical images và `vision_inputs.csv` | DINOv2 vectors `.json` cùng metadata `_metadata.json` | Có CLI: `python -m clustering_model.encoder.extract_dinov2` |
| Fit clustering | Feature và split protocol | Cluster artifacts, `assignments.csv`, cluster summary | Chưa quyết định/chưa triển khai |
| Đánh giá năm nhóm | Assignments, independent visual labels, Raw/Random baselines | Metric tables, representative images, stability/interpretability report | Chưa có protocol chạy được hoặc kết quả |

Encoder DINOv2 ViT-S/14 đã được chọn để tạo embeddings ban đầu; clustering và benchmark vẫn là các bước riêng, cần được triển khai/đánh giá.

## Điều phối và tính toàn vẹn

- Từng bước phải ghi input version/hash, seed, effective config, output và trạng thái.
- Giữ nguyên `image_id` và provenance; không dùng thứ tự filesystem.
- Ground-truth text/annotation không được đưa vào feature hoặc clustering.
- Không denoise, crop, binarize, đổi màu hoặc tăng tương phản âm thầm.
- Dừng nếu schema, ID, split, license hoặc file integrity không hợp lệ; ghi lý do thay vì tự bỏ mẫu.
- Chỉ chạy Phase 2 sau khi Phase 1 được nghiệm thu; exploratory run phải được đánh dấu, không gọi là benchmark chính thức.
- Embeddings/checkpoints lưu trong `data/clustering/artifacts/` và được loại khỏi Git; canonical images được theo dõi cùng attribution trong repo.

The DINO extraction command also exports a separate aligned ground-truth CSV sidecar (`image_id,split,captcha_text`) next to the vector output; do not use its labels to construct embeddings or clusters.
