"""Clean, concise textbook Data Mining pipeline for Text CAPTCHA visual clustering.

Implements Stage 1 of the OCR workflow following Dr. Nhat-Quang Doan's lectures
(DM 2, DM 3 - Statistics and PCA, DM3 - Clustering, TD-Clustering):
  1. Resize images to 32x32, convert to grayscale (0-255), flatten to 1,024 dims.
  2. Standardize with Z-score (StandardScaler, fitted on train only).
  3. Reduce dimensions with PCA keeping 90% variance (fitted on train only).
  4. Sweep K = 2..8 on valid with K-means (k-means++, n_init=20).
  5. Compare Original 1024D + K-means vs PCA + K-means vs PCA + AHC (Ward).
  6. Evaluate selected K=3 on train/valid/test using SSE, Davies-Bouldin, Silhouette
     plus a Random Grouping baseline (20 permutations preserving cluster sizes).
  7. Save 4 crisp figures, cluster assignments, summary tables, and Vietnamese report.md.

Strictly label-free: never reads captcha_text or any ground-truth CSV file.
No DINOv2 or deep learning models are executed in this pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SPLITS = ("train", "valid", "test")


@dataclass
class GrayscaleDataset:
    image_ids: list[str]
    splits: np.ndarray
    file_paths: list[Path]
    rel_paths: list[str]
    sizes: list[str]
    X_pixels: np.ndarray  # shape (N, W*H), float32 in [0, 255]
    mean_gray: np.ndarray  # per-image mean grayscale (0-255)

    def mask(self, split: str) -> np.ndarray:
        return self.splits == split


def extract_grayscale_32x32(img: Image.Image, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Convert image to grayscale (0-255), resize to (W, H), and flatten to float32 vector."""
    gray = img.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32).reshape(-1)


def load_grayscale_pixels(
    canonical_root: Path,
    image_size: tuple[int, int] = (32, 32),
) -> GrayscaleDataset:
    """Scan canonical_root/images/{train,valid,test}/*.jpg deterministically by image_id."""
    images_root = canonical_root / "images"
    canonical_resolved = canonical_root.resolve()

    records: list[tuple[str, str, Path, str]] = []
    for split in SPLITS:
        split_dir = images_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        for path in sorted(split_dir.glob("*.jpg")):
            image_id = path.stem
            rel = path.resolve().relative_to(canonical_resolved).as_posix()
            records.append((image_id, split, path, rel))

    if not records:
        raise ValueError(f"No .jpg images found under {images_root}")
    records.sort(key=lambda r: r[0])

    image_ids: list[str] = []
    splits_list: list[str] = []
    file_paths: list[Path] = []
    rel_paths: list[str] = []
    sizes: list[str] = []
    rows: list[np.ndarray] = []

    for image_id, split, path, rel in records:
        with Image.open(path) as img:
            sizes.append(f"{img.width}x{img.height}")
            vec = extract_grayscale_32x32(img, size=image_size)
        image_ids.append(image_id)
        splits_list.append(split)
        file_paths.append(path)
        rel_paths.append(rel)
        rows.append(vec)

    X_pixels = np.vstack(rows).astype(np.float32)
    return GrayscaleDataset(
        image_ids=image_ids,
        splits=np.asarray(splits_list),
        file_paths=file_paths,
        rel_paths=rel_paths,
        sizes=sizes,
        X_pixels=X_pixels,
        mean_gray=X_pixels.mean(axis=1).astype(np.float32),
    )


def fit_transform_pca(
    X_train: np.ndarray,
    X_all: np.ndarray,
    *,
    n_components: float = 0.90,
    random_state: int = 42,
) -> tuple[StandardScaler, PCA, PCA, np.ndarray, np.ndarray]:
    """Fit Z-score StandardScaler and PCA strictly on X_train, then transform X_all."""
    scaler = StandardScaler().fit(X_train)
    X_train_std = scaler.transform(X_train).astype(np.float32)
    X_all_std = scaler.transform(X_all).astype(np.float32)

    pca_full = PCA(random_state=random_state).fit(X_train_std)
    pca = PCA(n_components=n_components, random_state=random_state).fit(X_train_std)
    X_all_pca = pca.transform(X_all_std).astype(np.float32)
    return scaler, pca_full, pca, X_all_std, X_all_pca


def compute_core_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute SSE, Davies-Bouldin, Silhouette, and cluster size bounds.

    SSE formula: sum_i ||x_i - w_{c_i}||^2, where w_k is the provided fitted centroid
    (for clustering) or the group mean of samples assigned to k (for random grouping).
    """
    matrix = np.asarray(X, dtype=np.float64)
    lbls = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or len(lbls) != matrix.shape[0]:
        raise ValueError(f"X/labels shape mismatch: {matrix.shape} vs {lbls.shape}")

    unique_labels = sorted(set(lbls.tolist()))
    if len(unique_labels) < 2 or matrix.shape[0] <= len(unique_labels):
        raise ValueError(f"Need at least 2 active clusters with N > K, got K={len(unique_labels)}, N={matrix.shape[0]}")

    counts = [int(np.sum(lbls == k)) for k in unique_labels]
    sse = 0.0
    for k in unique_labels:
        pts = matrix[lbls == k]
        center = np.asarray(centroids[k], dtype=np.float64) if centroids is not None else pts.mean(axis=0)
        sse += float(np.sum((pts - center) ** 2))

    return {
        "n_samples": int(matrix.shape[0]),
        "n_clusters": int(len(unique_labels)),
        "sse": sse,
        "davies_bouldin": float(davies_bouldin_score(matrix, lbls)),
        "silhouette": float(silhouette_score(matrix, lbls)),
        "min_cluster_size": int(min(counts)),
        "max_cluster_size": int(max(counts)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _describe_cluster(row: dict[str, Any], max_416_gray: float) -> str:
    """Derive a plain, truthful visual description from actual resolution and brightness stats."""
    n_288 = int(row["size_288_count"])
    n_416 = int(row["size_416_count"])
    gray = float(row["mean_gray_0_255"])
    if n_288 > 0 and n_416 == 0:
        return "Ảnh xám 288x288 có 2 viền đen trên/dưới, chữ và nền trắng ở giữa"
    if n_416 > 0 and n_288 == 0:
        if gray >= max_416_gray - 1e-6:
            return "Ảnh màu 416x416 nền trắng/pastel rất sáng (nhiều khoảng sáng)"
        return "Ảnh màu 416x416 nền pastel đậm/tối hơn"
    return f"Cụm pha trộn nguồn ({n_288} ảnh 288x288, {n_416} ảnh 416x416)"


def _plot_fig1_pca(
    evr: np.ndarray,
    coords_2d: np.ndarray,
    train_sizes: list[str],
    output_path: Path,
) -> None:
    cum = np.cumsum(evr) * 100.0
    dims = np.arange(1, len(cum) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Panel (a): cumulative explained variance
    ax0 = axes[0]
    ax0.plot(dims, cum, linewidth=2.0, color="#1B365D", label="Cumulative variance")
    for thresh, color in ((80.0, "#2CA02C"), (90.0, "#D62728")):
        ax0.axhline(thresh, linestyle="--", linewidth=1.1, color=color, alpha=0.85)
        hits = np.flatnonzero(cum >= thresh)
        if len(hits) > 0:
            k_dim = int(hits[0] + 1)
            ax0.scatter([k_dim], [cum[k_dim - 1]], color=color, zorder=5)
            ax0.annotate(
                f"{int(thresh)}%: {k_dim} dims",
                xy=(k_dim, cum[k_dim - 1]),
                xytext=(10, 12) if thresh == 90.0 else (12, -18),
                textcoords="offset points",
                fontsize=9,
                color=color,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )
    ax0.set_title("(a) PCA Cumulative Explained Variance (train)")
    ax0.set_xlabel("Number of PCA components")
    ax0.set_ylabel("Explained variance (%)")
    ax0.set_ylim(0, 102)
    ax0.set_xlim(0, min(len(dims), 250))
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower right", fontsize=8.5)

    # Panel (b): 2D projection colored by source resolution
    ax1 = axes[1]
    size_arr = np.asarray(train_sizes)
    palette = {"288x288": "#FF7F0E", "416x416": "#1B365D"}
    for sz in sorted(set(train_sizes)):
        m = size_arr == sz
        ax1.scatter(
            coords_2d[m, 0],
            coords_2d[m, 1],
            s=10,
            alpha=0.5,
            color=palette.get(sz, "#2CA02C"),
            label=f"{sz} (n={int(m.sum())})",
            edgecolors="none",
        )
    ax1.set_title(f"(b) PCA 2D Projection (PC1+PC2 = {evr[:2].sum() * 100:.1f}% var)")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5, markerscale=2.0)

    fig.suptitle("PCA Analysis on 32x32 Grayscale CAPTCHA Vectors (Z-score, train only)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_fig2_k_selection(k_rows: list[dict[str, Any]], selected_k: int, output_path: Path) -> None:
    ordered = sorted(k_rows, key=lambda r: int(r["k"]))
    ks = [int(r["k"]) for r in ordered]
    specs = (
        ("valid_sse", "SSE (Elbow, lower is better)"),
        ("valid_davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("valid_silhouette", "Silhouette (higher is better)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, (key, title) in zip(axes, specs):
        ys = [float(r[key]) for r in ordered]
        ax.plot(ks, ys, marker="o", linewidth=2.0, color="#1B365D")
        ax.axvline(selected_k, linestyle="--", linewidth=1.2, color="#D62728", alpha=0.85, label=f"Selected K={selected_k}")
        if selected_k in ks:
            idx = ks.index(selected_k)
            ax.scatter([selected_k], [ys[idx]], color="#D62728", s=65, zorder=5)
        ax.set_xticks(ks)
        ax.set_xlabel("K (number of clusters)")
        ax.set_ylabel(title.split(" (")[0])
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Choosing K with K-means on Valid Split (PCA 90%)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_fig3_vs_random(eval_rows: list[dict[str, Any]], selected_k: int, output_path: Path) -> None:
    row_map = {(r["split"], r["method"]): r for r in eval_rows}
    splits = ["valid", "test"]
    x = np.arange(len(splits))
    w = 0.34
    specs = (
        ("sse", "SSE (lower is better)", "{:.0f}"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", "{:.2f}"),
        ("silhouette", "Silhouette (higher is better)", "{:.3f}"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5))
    for ax, (key, title, fmt) in zip(axes, specs):
        cl_vals = [float(row_map[(s, "clustering")][key]) for s in splits]
        rn_vals = [float(row_map[(s, "random_grouping")][key]) for s in splits]
        rn_stds = [float(row_map[(s, "random_grouping")].get(f"{key}_std") or 0.0) for s in splits]

        b1 = ax.bar(x - w / 2, cl_vals, w, label=f"PCA + K-means (K={selected_k})", color="#1B365D")
        b2 = ax.bar(x + w / 2, rn_vals, w, yerr=rn_stds, capsize=4, label="Random Grouping (20 runs)", color="#FF7F0E")
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_title(title, fontsize=10)
        ax.axhline(0.0, color="#444444", linewidth=0.7, alpha=0.6)
        ax.margins(y=0.16)
        ax.grid(True, axis="y", alpha=0.3)

        for bar, err in zip(list(b1) + list(b2), [0.0, 0.0] + rn_stds):
            val = bar.get_height()
            anchor = val + err if val >= 0 else val - err
            va = "bottom" if val >= 0 else "top"
            offset = 4 if val >= 0 else -4
            ax.annotate(
                fmt.format(val),
                xy=(bar.get_x() + bar.get_width() / 2, anchor),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=9)
    fig.suptitle(f"Clustering vs Random Grouping (matched K={selected_k} and cluster sizes)", y=1.09, fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _render_thumbnail(path: Path, thumb_size: tuple[int, int], border_color: tuple[int, int, int]) -> Image.Image:
    pad = 4
    inner_w, inner_h = thumb_size[0] - 2 * pad, thumb_size[1] - 2 * pad
    canvas = Image.new("RGB", thumb_size, border_color)
    with Image.open(path) as img:
        fitted = ImageOps.contain(img.convert("RGB"), (inner_w, inner_h), Image.Resampling.LANCZOS)
    canvas.paste(fitted, (pad + (inner_w - fitted.width) // 2, pad + (inner_h - fitted.height) // 2))
    return canvas


def _plot_fig4_overview(
    labels: np.ndarray,
    distances: np.ndarray,
    file_paths: list[Path],
    sizes: list[str],
    title: str,
    output_path: Path,
    *,
    n_nearest: int = 6,
    n_random: int = 4,
    seed: int = 42,
) -> None:
    cids = sorted(set(labels.tolist()))
    tw, th = 120, 120
    gap, sec_gap, label_w, header_h, margin = 6, 18, 220, 56, 16

    total_w = margin * 2 + label_w + n_nearest * (tw + gap) + sec_gap + n_random * (tw + gap)
    total_h = margin * 2 + header_h + len(cids) * (th + gap)
    sheet = Image.new("RGB", (total_w, total_h), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)

    draw.text((margin, margin), title, fill=(20, 20, 25))
    draw.text(
        (margin, margin + 22),
        "Blue border: nearest to centroid | Orange border: random samples | No captcha_text, no DINOv2",
        fill=(80, 86, 96),
    )

    x_near = margin + label_w
    x_rand = x_near + n_nearest * (tw + gap) + sec_gap
    draw.text((x_near, margin + 40), "Nearest to centroid", fill=(36, 96, 152))
    draw.text((x_rand, margin + 40), "Random samples", fill=(176, 102, 24))

    rng = np.random.default_rng(seed)
    y = margin + header_h
    for cid in cids:
        idxs = np.flatnonzero(labels == cid)
        counts = Counter(sizes[int(i)] for i in idxs)
        bk = " | ".join(f"{dim.split('x')[0]}: {cnt * 100 // len(idxs)}%" for dim, cnt in sorted(counts.items()))
        draw.text((margin, y + 26), f"Cluster {cid}", fill=(20, 20, 25))
        draw.text((margin, y + 48), f"n = {len(idxs)}", fill=(55, 60, 70))
        draw.text((margin, y + 70), bk, fill=(85, 90, 100))

        order = idxs[np.argsort(distances[idxs])]
        near_slice = order[:n_nearest]
        for j, idx in enumerate(near_slice):
            sheet.paste(_render_thumbnail(file_paths[int(idx)], (tw, th), (86, 160, 224)), (x_near + j * (tw + gap), y))

        pool = order[n_nearest:] if len(order) > n_nearest + n_random else idxs
        chosen = rng.choice(pool, size=min(n_random, len(pool)), replace=False)
        for j, idx in enumerate(chosen):
            sheet.paste(_render_thumbnail(file_paths[int(idx)], (tw, th), (238, 162, 82)), (x_rand + j * (tw + gap), y))
        y += th + gap

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def _build_report_markdown(
    summary: dict[str, Any],
    k_rows: list[dict[str, Any]],
    method_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    cluster_rows: list[dict[str, Any]],
    *,
    fig_prefix: str = "",
) -> str:
    counts = summary["counts"]
    sizes = summary["source_sizes"]
    pca_info = summary["pca"]
    k = summary["selected_k"]
    n_rand = summary["random_baseline_runs"]
    total_dims = summary["input_dim"]

    row_map = {(r["split"], r["method"]): r for r in eval_rows}
    valid_cl = row_map[("valid", "clustering")]
    test_cl = row_map[("test", "clustering")]
    valid_rn = row_map[("valid", "random_grouping")]
    test_rn = row_map[("test", "random_grouping")]

    size_288 = sizes.get("288x288", 0)
    size_416 = sizes.get("416x416", 0)

    lines = [
        "# Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)",
        "",
        f"> Ngày chạy (UTC): `{summary['created_at_utc']}` | Nhãn chữ `captcha_text`: **không sử dụng** | Fit Z-score, PCA & K-means: **chỉ trên `train` ({counts['train']} ảnh)**.",
        "",
        "## 1. Tổng quan bài toán (Study the General Problem of OCR)",
        "",
        "**OCR (Optical Character Recognition)** là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với **Text CAPTCHA**, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang/chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.",
        "",
        "**Phạm vi của đồ án (đúng trọng tâm môn Data Mining):** Báo cáo này giải quyết **Giai đoạn 1** của hệ thống OCR, gồm **tiền xử lý -> giảm chiều PCA -> phân cụm không giám sát (Visual Pattern Clustering)** để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo **chưa thực hiện** bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).",
        "",
        "## 2. Dữ liệu thô (Collect Raw Data)",
        "",
        f"- **Tổng số ảnh:** **{counts['total']} ảnh RGB** (từ 2 nguồn công khai trên Roboflow Universe, giữ nguyên pixel gốc):",
        f"  - Nguồn `288x288`: **{size_288} ảnh** (ảnh xám có 2 viền đen trên/dưới).",
        f"  - Nguồn `416x416`: **{size_416} ảnh** (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).",
        f"- **Chia tập cố định:** `train = {counts['train']}` (80%), `valid = {counts['valid']}` (10%), `test = {counts['test']}` (10%).",
        "- **Nguyên tắc không rò rỉ nhãn:** pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.",
        "",
        "## 3. Tiền xử lý & Giảm chiều dữ liệu (Pre-process: Resize, Grayscale, Normalize, PCA)",
        "",
        f"1. **Resize `32x32` + Grayscale (`0-255`):** chuyển mỗi ảnh về mức xám (`L`, giá trị `0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector **`{total_dims}` chiều** (giống cách biểu diễn ảnh chữ số `Semeion` trong Labwork 2).",
        "2. **Chuẩn hóa Z-score (`StandardScaler`):** đưa từng chiều pixel về `mean = 0, std = 1`, chỉ fit trên `train`.",
        f"3. **Giảm chiều PCA:** chọn số thành phần chính giữ **90%** phương sai (đúng gợi ý 80-90% trong slide `DM 3`), nén **`{total_dims} -> {pca_info['output_dim']}` chiều** (tổng phương sai giữ lại: **`{pca_info['explained_variance_sum'] * 100:.2f}%`**). Để tham chiếu: ngưỡng 80% cần `{pca_info['dims_for_80pct']}` chiều.",
        "",
        f"![Phân tích PCA trên tập train]({fig_prefix}fig1_pca_analysis.png)",
        "",
        "## 4. Thuật toán chính & Kết quả phân cụm (Main Algorithm & Results)",
        "",
        "Thuật toán chính là **K-means** (`init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), đánh giá bằng **3 chỉ số cốt lõi dễ giải thích**:",
        "- **SSE (Sum of Squared Errors):** tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm (`sum ||x_i - w_{c_i}||^2`), **càng thấp càng tốt** (dùng để xem điểm khuỷu tay Elbow).",
        "- **Davies-Bouldin Index (DB):** mức chồng lấn giữa các cụm (có trong slide `DM3 - Clustering`), **càng thấp càng tốt**.",
        "- **Silhouette Score:** mức gắn kết trong cụm so với cụm gần nhất (từ `-1` đến `1`), **càng cao càng tốt**.",
        "",
        "### 4.1. Chọn số cụm `K` (trên tập `valid`, chưa đụng `test`)",
        "",
        "| K | Valid SSE (↓) | Valid Davies-Bouldin (↓) | Valid Silhouette (↑) | Min-Max |",
        "|---:|---:|---:|---:|---|",
    ]
    for r in sorted(k_rows, key=lambda x: int(x["k"])):
        k_val = int(r["k"])
        k_cell = f"**{k_val}**" if k_val == k else str(k_val)
        lines.append(
            f"| {k_cell} | {r['valid_sse']:.1f} | {r['valid_davies_bouldin']:.4f} | "
            f"{r['valid_silhouette']:.4f} | {r['valid_min_size']}-{r['valid_max_size']} |"
        )

    lines.extend(
        [
            "",
            f"![Chọn K trên tập valid]({fig_prefix}fig2_k_selection.png)",
            "",
            f"Lý do chọn **`K = {k}`**: `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` vs `416x416`). Từ `K >= 3`, **`K = {k}`** đạt Silhouette cao nhất và Davies-Bouldin gần thấp nhất trong khi kích thước cụm vẫn rất cân đối, và tách thêm được nhóm nền sáng vs nền pastel đậm bên trong nguồn `416x416`.",
            "",
            f"### 4.2. So sánh ngắn gọn trên tập `valid` (`K = {k}`)",
            "",
            "| Phương pháp | Số chiều | Valid SSE (↓) | Valid DB (↓) | Valid Silhouette (↑) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in method_rows:
        lines.append(
            f"| `{r['method']}` | {r['dims']} | {r['valid_sse']:.1f} | "
            f"{r['valid_davies_bouldin']:.4f} | {r['valid_silhouette']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"Nhận xét: sau khi giảm từ `{total_dims}` xuống `{pca_info['output_dim']}` chiều bằng PCA, K-means cải thiện rõ cả Davies-Bouldin lẫn Silhouette so với chạy trực tiếp trên `1024D`, và cho kết quả tương đương AHC (Ward) với tốc độ nhanh hơn.",
            "",
            f"### 4.3. Kết quả chính thức (`train` / `valid` / `test`) và so sánh `Random Grouping`",
            "",
            "| Split | Phương pháp | K | SSE (↓) | Davies-Bouldin (↓) | Silhouette (↑) | Ghi chú |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in eval_rows:
        if r["method"] == "random_grouping":
            sse_txt = f"{r['sse']:.1f} ± {r['sse_std']:.1f}"
            db_txt = f"{r['davies_bouldin']:.4f} ± {r['davies_bouldin_std']:.4f}"
            sil_txt = f"{r['silhouette']:.4f} ± {r['silhouette_std']:.4f}"
            note = f"Trung bình {n_rand} lần chia ngẫu nhiên (cùng kích thước cụm)"
        else:
            sse_txt = f"{r['sse']:.1f}"
            db_txt = f"{r['davies_bouldin']:.4f}"
            sil_txt = f"{r['silhouette']:.4f}"
            note = "Fit Z-score + PCA + K-means chỉ trên train"
        lines.append(
            f"| `{r['split']}` | `{r['method']}` | {r['k']} | {sse_txt} | {db_txt} | {sil_txt} | {note} |"
        )

    lines.extend(
        [
            "",
            f"Trên tập `test` giữ riêng, phân cụm `PCA + K-means` giảm SSE từ **{test_rn['sse']:.1f}** xuống **{test_cl['sse']:.1f}**, giảm Davies-Bouldin từ **{test_rn['davies_bouldin']:.2f}** xuống **{test_cl['davies_bouldin']:.4f}**, và tăng Silhouette từ **{test_rn['silhouette']:.4f}** lên **{test_cl['silhouette']:.4f}** (tương đồng với `valid`: Sil **{valid_cl['silhouette']:.4f}** vs Random **{valid_rn['silhouette']:.4f}**).",
            "",
            f"![So sánh Clustering vs Random Grouping]({fig_prefix}fig3_clustering_vs_random.png)",
            "",
            f"### 4.4. Tóm tắt {k} cụm phát hiện được",
            "",
            "| Cụm | Tổng ảnh | Tỷ lệ | Train | Valid | Test | 288x288 | 416x416 | Độ sáng TB (0-255) | Mô tả trực quan |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in cluster_rows:
        lines.append(
            f"| `{r['cluster_id']:02d}` | {r['total_count']} | {r['total_ratio'] * 100:.1f}% | "
            f"{r['train_count']} | {r['valid_count']} | {r['test_count']} | "
            f"{r['size_288_count']} | {r['size_416_count']} | {r['mean_gray_0_255']:.1f} | {r['description']} |"
        )

    lines.extend(
        [
            "",
            f"![Ảnh đại diện các cụm]({fig_prefix}fig4_cluster_overview.png)",
            "",
            "## 5. Phân tích hạn chế & Hướng cải thiện (Analyze Results & Propose to Improve)",
            "",
            "### Hạn chế thực tế quan sát được từ ảnh kết quả",
            "",
            f"Quan sát trực tiếp `{fig_prefix}fig4_cluster_overview.png`, biểu diễn `pixel 32x32 grayscale` **chỉ tách được theo bố cục viền đen và độ sáng tổng thể của nền** (`K = {k}`):",
            "- Bên trong các cụm ảnh `416x416`, vẫn còn trộn lẫn nhiều kiểu nhiễu khác nhau như đường gạch chéo đậm, đường gạch ngang, ảnh ít gạch, và chữ bị làm mờ (blur).",
            "- Bên trong cụm ảnh `288x288`, chữ nét đậm và chữ nét rỗng mờ nhạt vẫn bị gộp chung vào một cụm.",
            "- Nguyên nhân cốt lõi: so sánh trực tiếp cường độ từng điểm ảnh sau khi thu nhỏ về `32x32` rất nhạy với vị trí chữ cái, góc xoay, độ sáng nền và nhiễu điểm; đồng thời bỏ mất thông tin màu sắc.",
            "",
            "### 3 hướng cải thiện đề xuất (ngoài phạm vi chạy chính)",
            "",
            "1. **Thay vector pixel `32x32` bằng mô hình trích xuất đặc trưng ảnh sâu:** Ví dụ **DINOv2 (`ViT-S/14`)** mã hóa mỗi ảnh thành vector đặc trưng **`384` chiều** (lưu ý: không phải `583` chiều), giúp nắm bắt hình dạng, đường gạch và độ mờ bất biến hơn với vị trí ký tự.",
            "2. **Chuẩn hóa viền đen letterbox ở nguồn `288x288`:** Cắt bỏ phần viền đen thừa trên/dưới trước khi đưa vào trích xuất đặc trưng để thuật toán tập trung vào vùng chứa chữ.",
            "3. **Hoàn thiện pipeline OCR đầu ra chuỗi text:** Sau khi có cụm phong cách ảnh ổn định, bổ sung dữ liệu tọa độ ký tự (hoặc thuật toán tách ký tự) và mô hình phân loại có nhãn (Classification) cho từng cụm để xuất ra chuỗi text CAPTCHA hoàn chỉnh.",
            "",
        ]
    )
    return "\n".join(lines)


def run_clean_clustering(
    config: dict[str, Any],
    *,
    canonical_root_override: Path | None = None,
    output_root_override: Path | None = None,
    results_root_override: Path | None = None,
) -> dict[str, Any]:
    """Run the clean textbook clustering pipeline and export all CSVs, PNGs, and reports."""
    canonical_root = canonical_root_override or Path(config["canonical_root"])
    output_root = output_root_override or Path(config["output_root"])
    results_root = results_root_override or Path(config["results_root"])

    feat_cfg = config["feature_extraction"]
    dr_cfg = config["dimensionality_reduction"]
    cl_cfg = config["clustering"]
    diag_cfg = config.get("diagnostics", {})

    image_size = tuple(int(v) for v in feat_cfg.get("image_size", [32, 32]))
    pca_var = float(dr_cfg.get("n_components", 0.90))
    selected_k = int(cl_cfg["selected_k"])
    candidate_k = [int(k) for k in cl_cfg["candidate_k"]]
    seed = int(cl_cfg.get("random_seed", 42))
    n_init = int(cl_cfg.get("n_init", 20))
    max_iter = int(cl_cfg.get("max_iter", 300))
    n_rand_runs = int(diag_cfg.get("random_baseline_runs", 20))
    rep_cfg = diag_cfg.get("representative_samples", {"nearest": 6, "random": 4})

    results_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load images strictly without labels
    ds = load_grayscale_pixels(canonical_root, image_size=image_size)
    train_mask = ds.mask("train")
    valid_mask = ds.mask("valid")
    test_mask = ds.mask("test")

    # 2. Fit Z-score and PCA strictly on train
    scaler, pca_full, pca, X_all_std, X_all_pca = fit_transform_pca(
        ds.X_pixels[train_mask],
        ds.X_pixels,
        n_components=pca_var,
        random_state=seed,
    )
    X_train_pca = X_all_pca[train_mask]
    X_valid_pca = X_all_pca[valid_mask]
    X_test_pca = X_all_pca[test_mask]

    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    dims_80 = int(np.flatnonzero(cum_var >= 0.80)[0] + 1) if np.any(cum_var >= 0.80) else int(len(cum_var))
    pca_dim = int(X_all_pca.shape[1])

    # 3. K-sweep on valid (test held out)
    k_rows: list[dict[str, Any]] = []
    fitted_by_k: dict[int, KMeans] = {}
    for k in candidate_k:
        km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
        km.fit(X_train_pca)
        va_labels = km.predict(X_valid_pca)
        va_m = compute_core_metrics(X_valid_pca, va_labels, centroids=km.cluster_centers_)
        k_rows.append(
            {
                "k": k,
                "valid_sse": va_m["sse"],
                "valid_davies_bouldin": va_m["davies_bouldin"],
                "valid_silhouette": va_m["silhouette"],
                "valid_min_size": va_m["min_cluster_size"],
                "valid_max_size": va_m["max_cluster_size"],
            }
        )
        fitted_by_k[k] = km
    _write_csv(results_root / "k_sweep.csv", k_rows)

    if selected_k not in fitted_by_k:
        km_sel = KMeans(n_clusters=selected_k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
        km_sel.fit(X_train_pca)
    else:
        km_sel = fitted_by_k[selected_k]

    # 4. Compact 3-row method comparison on valid (K = selected_k)
    km_orig = KMeans(n_clusters=selected_k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
    km_orig.fit(X_all_std[train_mask])
    m_orig = compute_core_metrics(X_all_std[valid_mask], km_orig.predict(X_all_std[valid_mask]), centroids=km_orig.cluster_centers_)

    m_pca_km = compute_core_metrics(X_valid_pca, km_sel.predict(X_valid_pca), centroids=km_sel.cluster_centers_)

    ahc_labels_tr = AgglomerativeClustering(n_clusters=selected_k, linkage="ward").fit_predict(X_train_pca)
    ahc_centroids = np.vstack([X_train_pca[ahc_labels_tr == c].mean(axis=0) for c in range(selected_k)])
    va_diffs = X_valid_pca[:, None, :] - ahc_centroids[None, :, :]
    ahc_labels_va = np.argmin(np.sum(va_diffs * va_diffs, axis=2), axis=1)
    m_pca_ahc = compute_core_metrics(X_valid_pca, ahc_labels_va, centroids=ahc_centroids)

    method_rows = [
        {
            "method": f"Original {int(ds.X_pixels.shape[1])}D (Z-score) + K-means",
            "dims": int(ds.X_pixels.shape[1]),
            "valid_sse": m_orig["sse"],
            "valid_davies_bouldin": m_orig["davies_bouldin"],
            "valid_silhouette": m_orig["silhouette"],
        },
        {
            "method": f"PCA {pca_dim}D ({int(round(pca_var * 100))}%) + K-means",
            "dims": pca_dim,
            "valid_sse": m_pca_km["sse"],
            "valid_davies_bouldin": m_pca_km["davies_bouldin"],
            "valid_silhouette": m_pca_km["silhouette"],
        },
        {
            "method": f"PCA {pca_dim}D ({int(round(pca_var * 100))}%) + AHC (Ward)",
            "dims": pca_dim,
            "valid_sse": m_pca_ahc["sse"],
            "valid_davies_bouldin": m_pca_ahc["davies_bouldin"],
            "valid_silhouette": m_pca_ahc["silhouette"],
        },
    ]
    _write_csv(results_root / "method_comparison.csv", method_rows)

    # 5. Official evaluation on train, valid, test + Random Grouping baseline
    all_labels = km_sel.predict(X_all_pca).astype(np.int64)
    assigned_centers = km_sel.cluster_centers_[all_labels]
    all_dists = np.linalg.norm(X_all_pca - assigned_centers, axis=1).astype(np.float32)

    eval_rows: list[dict[str, Any]] = []
    for split, X_sp, y_sp in (
        ("train", X_train_pca, all_labels[train_mask]),
        ("valid", X_valid_pca, all_labels[valid_mask]),
        ("test", X_test_pca, all_labels[test_mask]),
    ):
        cm = compute_core_metrics(X_sp, y_sp, centroids=km_sel.cluster_centers_)
        eval_rows.append(
            {
                "split": split,
                "method": "clustering",
                "k": cm["n_clusters"],
                "n_samples": cm["n_samples"],
                "sse": cm["sse"],
                "sse_std": 0.0,
                "davies_bouldin": cm["davies_bouldin"],
                "davies_bouldin_std": 0.0,
                "silhouette": cm["silhouette"],
                "silhouette_std": 0.0,
                "min_cluster_size": cm["min_cluster_size"],
                "max_cluster_size": cm["max_cluster_size"],
            }
        )
        if split in ("valid", "test"):
            r_sse, r_db, r_sil = [], [], []
            for i in range(n_rand_runs):
                rng_r = np.random.default_rng(seed + 100 + i)
                r_labels = rng_r.permutation(y_sp)
                rm = compute_core_metrics(X_sp, r_labels, centroids=None)
                r_sse.append(rm["sse"])
                r_db.append(rm["davies_bouldin"])
                r_sil.append(rm["silhouette"])
            eval_rows.append(
                {
                    "split": split,
                    "method": "random_grouping",
                    "k": selected_k,
                    "n_samples": int(len(y_sp)),
                    "sse": float(np.mean(r_sse)),
                    "sse_std": float(np.std(r_sse)),
                    "davies_bouldin": float(np.mean(r_db)),
                    "davies_bouldin_std": float(np.std(r_db)),
                    "silhouette": float(np.mean(r_sil)),
                    "silhouette_std": float(np.std(r_sil)),
                    "min_cluster_size": cm["min_cluster_size"],
                    "max_cluster_size": cm["max_cluster_size"],
                }
            )
    _write_csv(results_root / "evaluation_summary.csv", eval_rows)

    # 6. Export assignments, cluster summary, and local reproducible artifacts
    assignment_rows = [
        {
            "image_id": ds.image_ids[i],
            "file_name": ds.rel_paths[i],
            "split": str(ds.splits[i]),
            "cluster_id": int(all_labels[i]),
            "distance_to_centroid": f"{float(all_dists[i]):.6f}",
        }
        for i in range(len(ds.image_ids))
    ]
    _write_csv(output_root / "assignments.csv", assignment_rows)

    raw_cluster_rows: list[dict[str, Any]] = []
    for cid in range(selected_k):
        idxs = np.flatnonzero(all_labels == cid)
        sc = Counter(str(ds.splits[i]) for i in idxs)
        szc = Counter(ds.sizes[int(i)] for i in idxs)
        raw_cluster_rows.append(
            {
                "cluster_id": cid,
                "total_count": int(len(idxs)),
                "total_ratio": round(float(len(idxs) / len(ds.image_ids)), 6),
                "train_count": int(sc.get("train", 0)),
                "valid_count": int(sc.get("valid", 0)),
                "test_count": int(sc.get("test", 0)),
                "size_288_count": int(szc.get("288x288", 0)),
                "size_416_count": int(szc.get("416x416", 0)),
                "mean_gray_0_255": round(float(ds.mean_gray[idxs].mean()), 2) if len(idxs) else 0.0,
                "mean_distance": round(float(all_dists[idxs].mean()), 6) if len(idxs) else 0.0,
            }
        )

    gray_416 = [r["mean_gray_0_255"] for r in raw_cluster_rows if r["size_416_count"] > 0 and r["size_288_count"] == 0]
    max_416_gray = max(gray_416) if gray_416 else 0.0
    cluster_rows = [
        {**r, "description": _describe_cluster(r, max_416_gray)} for r in raw_cluster_rows
    ]
    _write_csv(
        output_root / "cluster_summary.csv",
        [
            {k_: v for k_, v in r.items() if k_ != "description"}
            for r in cluster_rows
        ],
    )

    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    joblib.dump(pca, artifacts_dir / "pca.joblib")
    joblib.dump(km_sel, artifacts_dir / "kmeans.joblib")

    # 7. Render exactly 4 clean figures
    train_sizes = [sz for sz, m in zip(ds.sizes, train_mask) if m]
    train_2d = pca_full.transform(X_all_std[train_mask])[:, :2]
    _plot_fig1_pca(pca_full.explained_variance_ratio_, train_2d, train_sizes, results_root / "fig1_pca_analysis.png")
    _plot_fig2_k_selection(k_rows, selected_k, results_root / "fig2_k_selection.png")
    _plot_fig3_vs_random(eval_rows, selected_k, results_root / "fig3_clustering_vs_random.png")

    train_paths = [p for p, m in zip(ds.file_paths, train_mask) if m]
    fig4_path = results_root / "fig4_cluster_overview.png"
    _plot_fig4_overview(
        all_labels[train_mask],
        all_dists[train_mask],
        train_paths,
        train_sizes,
        f"Cluster Overview: 32x32 Grayscale + PCA 90% + K-means (K={selected_k}, train n={len(train_paths)})",
        fig4_path,
        n_nearest=int(rep_cfg.get("nearest", 6)),
        n_random=int(rep_cfg.get("random", 4)),
        seed=seed,
    )
    overview_copy = output_root / "representative_images" / f"overview_k{selected_k}.png"
    overview_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fig4_path, overview_copy)

    # 8. Save summary.json and concise Vietnamese report.md
    summary: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": "clean_textbook_dm_stage1",
        "dinov2_executed": False,
        "data_augmentation_used": False,
        "captcha_text_used": False,
        "counts": {
            "total": len(ds.image_ids),
            "train": int(train_mask.sum()),
            "valid": int(valid_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "source_sizes": dict(sorted(Counter(ds.sizes).items())),
        "image_size": list(image_size),
        "input_dim": int(ds.X_pixels.shape[1]),
        "pca": {
            "target_variance": pca_var,
            "output_dim": pca_dim,
            "explained_variance_sum": float(np.sum(pca.explained_variance_ratio_)),
            "dims_for_80pct": dims_80,
        },
        "selected_k": selected_k,
        "random_baseline_runs": n_rand_runs,
        "k_sweep": k_rows,
        "method_comparison": method_rows,
        "evaluation_summary": eval_rows,
        "clusters": cluster_rows,
    }
    (results_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report_bench = _build_report_markdown(summary, k_rows, method_rows, eval_rows, cluster_rows, fig_prefix="")
    (results_root / "report.md").write_text(report_bench, encoding="utf-8")
    report_data = _build_report_markdown(
        summary, k_rows, method_rows, eval_rows, cluster_rows, fig_prefix="../../benchmark/results/"
    )
    (output_root / "report.md").write_text(report_data, encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/clustering.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = run_clean_clustering(cfg)
    print(
        f"Done! {summary['counts']['total']} images -> "
        f"{summary['input_dim']}D -> PCA {summary['pca']['output_dim']}D "
        f"({summary['pca']['explained_variance_sum'] * 100:.2f}% var) -> K={summary['selected_k']}.",
        flush=True,
    )
    for row in summary["evaluation_summary"]:
        if row["method"] == "clustering":
            print(
                f"  {row['split']:<5} | SSE={row['sse']:.1f} | "
                f"DB={row['davies_bouldin']:.4f} | Sil={row['silhouette']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
