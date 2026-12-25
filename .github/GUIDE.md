# Hướng dẫn GitHub workflow và CI/CD

## Người phụ trách

- **Chính:** Nguyễn Quang Vũ Hoàng (2410313) — GitHub workflow, CI/CD và kiểm tra tự động nhẹ.
- Vai trò này không bao gồm phát triển model, preprocessing pipeline hoặc clustering metrics.

## Mục tiêu và phạm vi

CI kiểm tra cú pháp Python, lỗi tĩnh nhẹ và các contract/scaffold test bằng GitHub Actions mà không cần dataset CAPTCHA, GPU, model weights hoặc secret. Workflow chưa nghiệm thu data Phase 1, chưa chạy clustering/metric Phase 2 và chưa có bước deploy hoặc publish artifact.

Một số test/schema hiện có thuộc phạm vi nhận diện cũ (COCO character annotation, bbox, prediction text). Chúng được giữ nguyên trong source; cần đọc [tests/README.md](../tests/README.md) để phân biệt test cũ với tiêu chí dự án hiện tại.

## Phụ thuộc

- Workflow tại `.github/workflows/`.
- `pyproject.toml` và dependency `dev` nhẹ (`PyYAML`, `jsonschema`, `numpy`, `Pillow`).
- Các test hiện có trong `tests/`.
- Các GUIDE và schema được commit.
- GitHub Actions `actions/checkout@v7` và `actions/setup-python@v7`.

## Input

- Source code, config, schemas và test fixtures nhỏ trong repository.
- Không sử dụng raw/canonical dataset, ảnh, embedding, encoder, API key, GPU hoặc secret cho pull request thường.

## Output

- Trạng thái pass/fail cùng log GitHub Actions.
- Không tạo embedding, cluster assignment, model checkpoint, data quality report hoặc benchmark result.

## Cấu trúc file

```text
.github/
├── GUIDE.md
└── workflows/
    ├── ci.yml
    └── tests.yml
```

## Các bước thực hiện

1. `ci.yml` chạy trên `pull_request`, push lên `main`/`master` và khi kích hoạt thủ công bằng `workflow_dispatch`.
2. Job `syntax` biên dịch toàn bộ Python trong `common`, `data/canonical`, `scripts`, `tests`, `clustering_model`, `traditional_model`, `clustering_guided_model`, `benchmark` và chạy kiểm tra tĩnh nhẹ.
3. Kiểm tra tĩnh dùng `ruff==0.17.8` với `ruff check --select E9,F63,F7,F82 .`; không bật format hoặc đầy đủ quy tắc style.
4. Job `tests` gọi reusable workflow `tests.yml`, cài `pip install -e ".[dev]"`, chạy `pip check` và `python -m unittest discover -s tests -v`.
5. `tests.yml` chạy matrix Python `3.10` đến `3.15` với `fail-fast: false`; cache pip dùng `pyproject.toml` làm dependency path.
6. Workflow dùng `permissions: contents: read`, `concurrency` để hủy run cũ trên cùng ref, timeout theo job và checkout không lưu credentials.
7. Runner cố định `ubuntu-24.04`; GitHub Actions pin theo major tag (`@v7`) và được nâng cấp có chủ đích trong thay đổi riêng sau khi xem release note.
8. Đối chiếu ngày 2026-12-25: `actions/checkout` v7.0.1, `actions/setup-python` v7.1.0 và `ruff` 0.17.8 là bản mới nhất trên GitHub/PyPI. Python 3.10 đã hết hỗ trợ ngày 2026-10-01 nhưng vẫn nằm trong matrix vì `pyproject.toml` còn khai báo `requires-python = ">=3.10"`.
9. Không thêm bước tải dataset/weights, train model, chạy clustering, benchmark GPU hoặc yêu cầu secret vào CI thường.
10. Branch protection và required checks được cấu hình trong GitHub repository settings, không nằm trong file workflow.

## Cách chạy

- GitHub Actions chạy theo trigger trong `.github/workflows/ci.yml` và `.github/workflows/tests.yml`.
- Lệnh kiểm tra cục bộ từ repository root, sau khi cài `python -m pip install -e ".[dev]"`:

```bash
python -m compileall -q common data/canonical scripts tests clustering_model traditional_model clustering_guided_model benchmark
ruff check --select E9,F63,F7,F82 .
python -m unittest discover -s tests -v
```

- CI cài `ruff==0.17.8`; kiểm tra tĩnh chỉ bắt lỗi cú pháp, undefined name và lỗi tương đương, không kiểm tra style.

## Tiêu chí nghiệm thu

- CI chạy trên pull request, push lên nhánh chính và kích hoạt thủ công.
- Lỗi cú pháp, undefined name, dependency hoặc contract test trả trạng thái fail rõ ràng.
- Test cài đủ dependency `dev` (gồm Pillow, numpy phục vụ test) và chạy trên toàn bộ matrix Python đã khai báo.
- CI không cần dataset, GPU, model weights hoặc secret.
- Không chạy training, image clustering, profiling hay benchmark nặng trong PR workflow.
- Test cũ được nhận diện đúng là contract cũ; không tuyên bố đã kiểm tra Phase 1 data handoff.

## Lỗi thường gặp

- Chỉ cài `PyYAML`/`jsonschema` mà quên `Pillow`/`numpy` làm test import lỗi dù pass cục bộ.
- Thêm CI step tải ảnh/weights hoặc cần token riêng cho PR thường.
- Báo CI pass là bằng chứng data đã audit hoặc clustering đạt chất lượng.
- Nâng major version của action hoặc đổi runner mà không review thay đổi.
- Quên cấu hình required checks trong GitHub settings nên CI fail vẫn merge được.
- Parse workflow bằng PyYAML mặc định và hiểu nhầm khóa `on` thành boolean; GitHub Actions dùng cú pháp riêng.

## Việc chưa chốt

- **Nhóm:** bật branch protection và chọn required checks trong GitHub repository settings sau lần chạy CI đầu tiên.
- **Nguyễn Hoàng Anh + data owner:** xác định unit checks cho Phase 1 sau khi preprocessing contract được chốt.
- **Nhóm:** nâng Python tối thiểu khỏi 3.10 trong `pyproject.toml` khi chốt mức hỗ trợ; CI đang giữ 3.10 theo pin hiện tại.
- **Nhóm:** quyết định quy trình release/CD khi có môi trường phát hành; hiện chưa có deployment target.
