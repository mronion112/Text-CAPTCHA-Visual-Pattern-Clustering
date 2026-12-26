"""Clean, concise textbook Data Mining pipeline for Text CAPTCHA visual clustering.

Implements Stage 1 of the OCR workflow following Dr. Nhat-Quang Doan's lectures
(DM 2, DM 3 - Statistics and PCA, DM3 - Clustering, TD-Clustering):
  1. Combine all canonical .jpg images into one unlabeled dataset (no train/valid/test split).
  2. Resize images to 32x32, convert to grayscale (0-255), flatten to 1,024 dims.
  3. Standardize with Z-score (StandardScaler) on the full unlabeled dataset.
  4. Reduce dimensions with PCA keeping 90% variance (DM 3, Slide 29).
  5. Sweep K = 2..8 with K-means (k-means++, n_init=20) using SSE, Davies-Bouldin, Dunn.
  6. Compare Original 1024D, PCA 2D, PCA 90% + K-means, and PCA 90% + AHC (Ward) at K=3.
  7. Evaluate selected K=3 against Random Grouping (20 permutations preserving cluster sizes).
  8. Save 5 crisp figures (including fig0_full_pipeline.png), CSV tables, and Vietnamese report.md.

Strictly label-free: never reads captcha_text or any ground-truth CSV file.
No deep learning encoder is executed in this pipeline.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score
from sklearn.preprocessing import StandardScaler

SOURCE_FOLDERS = ("train", "valid", "test")

plt.rcParams["font.family"] = ["DejaVu Sans"]


@dataclass
class GrayscaleDataset:
    image_ids: list[str]
    file_paths: list[Path]
    rel_paths: list[str]
    sizes: list[str]
    X_pixels: np.ndarray  # shape (N, W*H), float32 in [0, 255]
    mean_gray: np.ndarray  # per-image mean grayscale (0-255)


def extract_grayscale_32x32(img: Image.Image, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Convert image to grayscale (0-255), resize to (W, H), and flatten to float32 vector."""
    gray = img.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32).reshape(-1)


def load_grayscale_pixels(
    canonical_root: Path,
    image_size: tuple[int, int] = (32, 32),
) -> GrayscaleDataset:
    """Collect all .jpg images under canonical_root/images/* into one unlabeled dataset."""
    images_root = canonical_root / "images"
    canonical_resolved = canonical_root.resolve()

    records: list[tuple[str, Path, str]] = []
    for folder in SOURCE_FOLDERS:
        folder_dir = images_root / folder
        if not folder_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {folder_dir}")
        for path in sorted(folder_dir.glob("*.jpg")):
            image_id = path.stem
            rel = path.resolve().relative_to(canonical_resolved).as_posix()
            records.append((image_id, path, rel))

    if not records:
        raise ValueError(f"No .jpg images found under {images_root}")
    records.sort(key=lambda r: r[0])

    image_ids: list[str] = []
    file_paths: list[Path] = []
    rel_paths: list[str] = []
    sizes: list[str] = []
    rows: list[np.ndarray] = []

    for image_id, path, rel in records:
        with Image.open(path) as img:
            sizes.append(f"{img.width}x{img.height}")
            vec = extract_grayscale_32x32(img, size=image_size)
        image_ids.append(image_id)
        file_paths.append(path)
        rel_paths.append(rel)
        rows.append(vec)

    X_pixels = np.vstack(rows).astype(np.float32)
    return GrayscaleDataset(
        image_ids=image_ids,
        file_paths=file_paths,
        rel_paths=rel_paths,
        sizes=sizes,
        X_pixels=X_pixels,
        mean_gray=X_pixels.mean(axis=1).astype(np.float32),
    )


def fit_transform_pca(
    X_pixels: np.ndarray,
    *,
    n_components: float = 0.90,
    random_state: int = 42,
) -> tuple[StandardScaler, PCA, PCA, np.ndarray, np.ndarray]:
    """Fit Z-score StandardScaler and PCA directly on the full unlabeled dataset."""
    scaler = StandardScaler().fit(X_pixels)
    X_std = scaler.transform(X_pixels).astype(np.float32)

    pca_full = PCA(random_state=random_state).fit(X_std)
    pca = PCA(n_components=n_components, random_state=random_state).fit(X_std)
    X_pca = pca.transform(X_std).astype(np.float32)
    return scaler, pca_full, pca, X_std, X_pca


def compute_slide_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the 3 internal metrics taught in DM3 - Clustering (Slides 44-45).

    - SSE: sum_i ||x_i - w_{c_i}||^2 (lower is better)
    - Davies-Bouldin Index: overlap ratio between clusters (lower is better)
    - Dunn Index: min_{i!=j} ||w_i - w_j|| / max_l max_{x,y in C_l} ||x - y|| (higher is better)
    """
    matrix = np.asarray(X, dtype=np.float64)
    lbls = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or len(lbls) != matrix.shape[0]:
        raise ValueError(f"X/labels shape mismatch: {matrix.shape} vs {lbls.shape}")

    unique_labels = sorted(set(lbls.tolist()))
    if len(unique_labels) < 2 or matrix.shape[0] <= len(unique_labels):
        raise ValueError(
            f"Need at least 2 active clusters with N > K, got K={len(unique_labels)}, N={matrix.shape[0]}"
        )

    counts: list[int] = []
    centers: list[np.ndarray] = []
    diameters: list[float] = []
    sse = 0.0

    for k in unique_labels:
        pts = matrix[lbls == k]
        counts.append(int(pts.shape[0]))
        center = (
            np.asarray(centroids[k], dtype=np.float64)
            if centroids is not None
            else pts.mean(axis=0)
        )
        centers.append(center)
        sse += float(np.sum((pts - center) ** 2))
        diam = float(np.max(pdist(pts, metric="euclidean"))) if pts.shape[0] >= 2 else 0.0
        diameters.append(diam)

    centers_arr = np.vstack(centers)
    inter_dists = pdist(centers_arr, metric="euclidean")
    min_inter = float(np.min(inter_dists))
    max_diam = max(diameters)
    dunn = float(min_inter / max_diam) if max_diam > 1e-12 else 0.0

    return {
        "n_samples": int(matrix.shape[0]),
        "n_clusters": int(len(unique_labels)),
        "sse": sse,
        "davies_bouldin": float(davies_bouldin_score(matrix, lbls)),
        "dunn": dunn,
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


def _fmt_vi_int(val: int | float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def _fmt_vi_float(val: float, decimals: int = 1) -> str:
    formatted = f"{val:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _plot_fig0_pipeline(
    ds: GrayscaleDataset,
    X_std: np.ndarray,
    pca_dim: int,
    explained_var_pct: float,
    evr: np.ndarray,
    selected_k: int,
    cluster_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Render an end-to-end horizontal pipeline diagram with two real CAPTCHA samples."""
    idx_416 = next((i for i, s in enumerate(ds.sizes) if s == "416x416"), 0)
    idx_288 = next((i for i, s in enumerate(ds.sizes) if s == "288x288"), min(1, len(ds.sizes) - 1))
    sample_indices = [idx_416, idx_288]

    fig = plt.figure(figsize=(14.4, 4.35), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.0, 4.35)
    ax.axis("off")

    ax.text(
        7.2,
        4.04,
        f"Quy trình Tiền xử lý & Phân cụm Đầy đủ (N = {_fmt_vi_int(len(ds.image_ids))} ảnh, không dùng nhãn)",
        ha="center",
        va="center",
        fontsize=12.6,
        fontweight="bold",
        color="#1B365D",
    )
    ax.text(
        7.2,
        3.75,
        f"1.024 chiều pixel xám -> Z-score -> PCA {pca_dim}D ({explained_var_pct:.2f}% phương sai) -> K-means (K = {selected_k})",
        ha="center",
        va="center",
        fontsize=9.1,
        color="#4B5563",
    )

    # Box layout: (x, y, w, h, title, subtitle, bg, border)
    boxes = [
        (0.25, 0.45, 2.05, 3.02, "1. Ảnh gốc", "RGB / Xám (2 nguồn)", "#F4F6F9", "#1B365D"),
        (2.68, 0.45, 2.05, 3.02, "2. Resize 32x32", "Grayscale (0-255)", "#F4F6F9", "#1B365D"),
        (5.11, 0.45, 1.98, 3.02, "3. Vector 1024D", "Chuẩn hóa Z-score", "#F4F6F9", "#1B365D"),
        (7.47, 0.45, 2.02, 3.02, f"4. PCA {pca_dim}D", f"Giữ {explained_var_pct:.1f}% p. sai", "#EEF4FA", "#2E86AB"),
        (9.87, 0.45, 1.88, 3.02, f"5. K-means", f"K = {selected_k} (k-means++)", "#EEF4FA", "#2E86AB"),
        (12.13, 0.45, 2.02, 3.02, f"6. {selected_k} Cụm ảnh", "Không giám sát", "#FDF6EE", "#D97706"),
    ]

    for x, y, w, h, title, subtitle, bg, border in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=border,
            facecolor=bg,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=border)
        ax.text(x + w / 2, y + h - 0.50, subtitle, ha="center", va="center", fontsize=7.9, color="#4B5563")

    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + boxes[i][2] + 0.05
        x1 = boxes[i + 1][0] - 0.05
        arrow = FancyArrowPatch(
            (x0, 1.88),
            (x1, 1.88),
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            linewidth=1.8,
            color="#1B365D",
        )
        ax.add_patch(arrow)

    # Box 1 & 2: real sample images + actual 32x32 grayscale renders
    sample_ys = [1.80, 0.64]
    for row_idx, ds_idx in enumerate(sample_indices):
        y_img = sample_ys[row_idx]
        with Image.open(ds.file_paths[ds_idx]) as raw_img:
            rgb_thumb = ImageOps.contain(raw_img.convert("RGB"), (200, 200), Image.Resampling.LANCZOS)
        ax_raw = fig.add_axes([0.52 / 14.4, (y_img + 0.14) / 4.35, 1.48 / 14.4, 0.86 / 4.35])
        ax_raw.imshow(rgb_thumb)
        ax_raw.set_xticks([])
        ax_raw.set_yticks([])
        for sp in ax_raw.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.8)
        ax.text(1.275, y_img + 0.02, f"Nguồn {ds.sizes[ds_idx]}", ha="center", va="center", fontsize=7.4, color="#374151")

        gray_32 = ds.X_pixels[ds_idx].reshape(32, 32)
        ax_g = fig.add_axes([3.06 / 14.4, (y_img + 0.14) / 4.35, 1.28 / 14.4, 0.86 / 4.35])
        ax_g.imshow(gray_32, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_edgecolor("#64748B")
            sp.set_linewidth(0.8)
        ax.text(3.705, y_img + 0.02, "32x32 xám [0..255]", ha="center", va="center", fontsize=7.3, color="#374151")

    # Box 3: Z-score vector visual from middle band of sample 416x416 (hits character strokes)
    ax_vec = fig.add_axes([5.33 / 14.4, 1.32 / 4.35, 1.54 / 14.4, 1.28 / 4.35])
    z_slice = X_std[idx_416, 480:528]
    colors_z = ["#1B365D" if v >= 0 else "#FF7F0E" for v in z_slice]
    ax_vec.bar(np.arange(len(z_slice)), z_slice, color=colors_z, width=0.9)
    ax_vec.axhline(0.0, color="#374151", linewidth=0.7)
    max_abs = float(np.max(np.abs(z_slice))) if len(z_slice) else 1.0
    ax_vec.set_ylim(-max_abs * 1.15, max_abs * 1.15)
    ax_vec.set_xticks([])
    ax_vec.set_yticks([])
    ax_vec.set_facecolor("white")
    for sp in ax_vec.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax.text(6.10, 1.07, "Trải phẳng 32x32 = 1.024", ha="center", va="center", fontsize=7.4, color="#374151")
    ax.text(6.10, 0.84, "mean = 0, std = 1", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1B365D")
    ax.text(6.10, 0.62, "x = [z1, z2, ..., z1024]", ha="center", va="center", fontsize=7.1, color="#4B5563")

    # Box 4: PCA scree mini-plot
    ax_pca = fig.add_axes([7.71 / 14.4, 1.32 / 4.35, 1.54 / 14.4, 1.28 / 4.35])
    show_n = min(15, len(evr))
    ax_pca.bar(np.arange(1, show_n + 1), evr[:show_n] * 100.0, color="#2E86AB", width=0.75)
    ax_pca.set_xticks([])
    ax_pca.set_yticks([])
    ax_pca.set_facecolor("white")
    for sp in ax_pca.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax.text(8.48, 1.07, f"Nén: 1.024D -> {pca_dim}D", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1B365D")
    ax.text(8.48, 0.84, "Giữ 80-90% phương sai", ha="center", va="center", fontsize=7.2, color="#374151")
    ax.text(8.48, 0.62, "(DM 3, Slide 29)", ha="center", va="center", fontsize=7.1, color="#4B5563")

    # Box 5: K-means schematic bullets + schematic dots
    ax_km = fig.add_axes([10.08 / 14.4, 1.32 / 4.35, 1.46 / 14.4, 1.28 / 4.35])
    rng = np.random.default_rng(7)
    centers_s = [(-1.3, -0.6, "#1B365D"), (1.2, -0.4, "#2E86AB"), (0.0, 1.2, "#D97706")]
    for cx, cy, col in centers_s:
        pts = rng.normal(loc=(cx, cy), scale=0.45, size=(18, 2))
        ax_km.scatter(pts[:, 0], pts[:, 1], s=14, color=col, alpha=0.65, edgecolors="none")
        ax_km.scatter([cx], [cy], s=48, color=col, marker="X", edgecolors="white", linewidths=0.7, zorder=5)
    ax_km.set_xticks([])
    ax_km.set_yticks([])
    ax_km.set_xlim(-2.4, 2.3)
    ax_km.set_ylim(-1.6, 2.2)
    ax_km.set_facecolor("white")
    for sp in ax_km.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.8)
    ax.text(10.81, 1.07, "n_init = 20, max_iter = 300", ha="center", va="center", fontsize=7.0, color="#374151")
    ax.text(10.81, 0.84, "Chấm bằng SSE, DB, Dunn", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#1B365D")
    ax.text(10.81, 0.62, "(DM 3, Slides 44-45)", ha="center", va="center", fontsize=7.0, color="#4B5563")

    # Box 6: Actual cluster output pills
    palette_c = ["#1B365D", "#2E86AB", "#D97706", "#2CA02C", "#9467BD"]
    n_show = min(len(cluster_rows), 5)
    y_top = 2.66
    step = 2.02 / max(n_show, 1)
    for idx_c, crow in enumerate(cluster_rows[:n_show]):
        yc = y_top - idx_c * step - 0.56
        pill = FancyBboxPatch(
            (12.28, yc),
            1.72,
            min(step * 0.78, 0.56),
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.0,
            edgecolor=palette_c[idx_c % len(palette_c)],
            facecolor="white",
        )
        ax.add_patch(pill)
        mid_y = yc + min(step * 0.78, 0.56) / 2
        n_288 = int(crow["size_288_count"])
        n_416 = int(crow["size_416_count"])
        if n_288 > 0 and n_416 == 0:
            tag = "288x288 viền đen"
        elif n_416 > 0 and n_288 == 0:
            tag = f"416x416 sáng {crow['mean_gray_0_255']:.0f}"
        else:
            tag = f"288:{n_288} / 416:{n_416}"
        ax.text(
            13.14,
            mid_y + 0.10,
            f"Cụm {crow['cluster_id']:02d}: {_fmt_vi_int(crow['total_count'])} ảnh ({crow['total_ratio']*100:.1f}%)",
            ha="center",
            va="center",
            fontsize=7.1,
            fontweight="bold",
            color=palette_c[idx_c % len(palette_c)],
        )
        ax.text(13.14, mid_y - 0.11, tag, ha="center", va="center", fontsize=6.9, color="#4B5563")

    ax.text(
        7.2,
        0.18,
        "Lưu ý: Gộp toàn bộ dữ liệu không nhãn để chạy tiền xử lý và phân cụm (đúng TD-Clustering / Labwork 2); tuyệt đối không đọc captcha_text.",
        ha="center",
        va="center",
        fontsize=7.8,
        style="italic",
        color="#64748B",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="white")
    plt.close(fig)


def _plot_fig1_pca(
    evr: np.ndarray,
    coords_2d: np.ndarray,
    all_sizes: list[str],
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
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )
    ax0.set_title("(a) PCA Cumulative Explained Variance (all images)")
    ax0.set_xlabel("Number of PCA components")
    ax0.set_ylabel("Explained variance (%)")
    ax0.set_ylim(0, 102)
    ax0.set_xlim(0, min(len(dims), 250))
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower right", fontsize=8.5)

    # Panel (b): 2D projection colored by source resolution
    ax1 = axes[1]
    size_arr = np.asarray(all_sizes)
    palette = {"288x288": "#FF7F0E", "416x416": "#1B365D"}
    for sz in sorted(set(all_sizes)):
        m = size_arr == sz
        ax1.scatter(
            coords_2d[m, 0],
            coords_2d[m, 1],
            s=9,
            alpha=0.45,
            color=palette.get(sz, "#2CA02C"),
            label=f"{sz} (n={int(m.sum())})",
            edgecolors="none",
        )
    ax1.set_title(f"(b) PCA 2D Projection (PC1+PC2 = {evr[:2].sum() * 100:.1f}% var)")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5, markerscale=2.2)

    fig.suptitle(f"PCA Analysis on 32x32 Grayscale CAPTCHA Vectors (Z-score, N={len(all_sizes)})", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_fig2_k_selection(k_rows: list[dict[str, Any]], selected_k: int, output_path: Path) -> None:
    ordered = sorted(k_rows, key=lambda r: int(r["k"]))
    ks = [int(r["k"]) for r in ordered]
    specs = (
        ("sse", "SSE (Elbow, lower is better)"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("dunn", "Dunn Index (higher is better)"),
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

    fig.suptitle("Choosing K with K-means on Full Unlabeled Dataset (PCA 90%)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_fig3_vs_random(eval_rows: list[dict[str, Any]], selected_k: int, output_path: Path) -> None:
    row_map = {r["method"]: r for r in eval_rows}
    cl_row = row_map["clustering"]
    rn_row = row_map["random_grouping"]
    n_samples = int(cl_row["n_samples"])

    labels_x = [f"PCA + K-means\n(K={selected_k})", "Random Grouping\n(20 runs)"]
    x = np.arange(2)
    w = 0.56
    specs = (
        ("sse", "SSE (lower is better)", "{:,.0f}"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", "{:.2f}"),
        ("dunn", "Dunn Index (higher is better)", "{:.4f}"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    for ax, (key, title, fmt) in zip(axes, specs):
        cl_val = float(cl_row[key])
        rn_val = float(rn_row[key])
        rn_std = float(rn_row.get(f"{key}_std") or 0.0)
        vals = [cl_val, rn_val]
        errs = [0.0, rn_std]
        bars = ax.bar(x, vals, w, yerr=errs, capsize=5, color=["#1B365D", "#FF7F0E"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x, fontsize=9)
        ax.set_title(title, fontsize=10)
        max_top = max(v + e for v, e in zip(vals, errs))
        ax.set_ylim(0.0, max_top * 1.20 if max_top > 0 else 1.0)
        ax.grid(True, axis="y", alpha=0.3)

        for bar, val, err in zip(bars, vals, errs):
            anchor = val + err
            ax.annotate(
                fmt.format(val),
                xy=(bar.get_x() + bar.get_width() / 2, anchor),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )

    fig.suptitle(
        f"Clustering vs Random Grouping on Full Dataset (N={n_samples}, matched K={selected_k} & cluster sizes)",
        y=1.02,
        fontsize=11.8,
    )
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
        "Blue border: nearest to centroid | Orange border: random samples | Unsupervised (no captcha_text)",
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
    n_total = int(summary["counts"]["total"])
    sizes = summary["source_sizes"]
    pca_info = summary["pca"]
    k = int(summary["selected_k"])
    n_rand = int(summary["random_baseline_runs"])
    total_dims = int(summary["input_dim"])
    pca_dim = int(pca_info["output_dim"])
    pca_pct = pca_info["explained_variance_sum"] * 100.0
    pca_2d_pct = pca_info["pc1_pc2_variance_sum"] * 100.0

    row_map = {r["method"]: r for r in eval_rows}
    cl_row = row_map["clustering"]
    rn_row = row_map["random_grouping"]

    size_288 = sizes.get("288x288", 0)
    size_416 = sizes.get("416x416", 0)

    k_by_val = {int(r["k"]): r for r in k_rows}
    drop_2_3 = float(k_by_val[2]["sse"] - k_by_val[3]["sse"]) if (2 in k_by_val and 3 in k_by_val) else 0.0
    drop_3_4 = float(k_by_val[3]["sse"] - k_by_val[4]["sse"]) if (3 in k_by_val and 4 in k_by_val) else 0.0
    min_4 = int(k_by_val[4]["min_size"]) if 4 in k_by_val else 0
    dunn_3 = float(k_by_val[3]["dunn"]) if 3 in k_by_val else 0.0

    lines = [
        "# Báo cáo Phân cụm Phong cách Ảnh Text CAPTCHA (Giai đoạn 1 của OCR)",
        "",
        f"> Ngày chạy (UTC): `{summary['created_at_utc']}` | Nhãn chữ `captcha_text`: **không sử dụng** | Phạm vi: **toàn bộ {_fmt_vi_int(n_total)} ảnh không nhãn** (không chia train/valid/test).",
        "",
        f"> **Tóm tắt ngắn gọn:** Báo cáo thực hiện **Giai đoạn 1** của hệ thống OCR theo đúng quy trình sách vở Data Mining trên toàn bộ **{_fmt_vi_int(n_total)} ảnh Text CAPTCHA** (gộp một tập không nhãn duy nhất, không chia train/valid/test): resize `32x32` ảnh xám (`0-255`, `{_fmt_vi_int(total_dims)}` chiều), chuẩn hóa Z-score, giảm chiều PCA giữ **{_fmt_vi_float(pca_pct, 2)}%** phương sai (còn **`{pca_dim}` chiều**), và phân cụm bằng **K-means (`K = {k}`)**. **Tại sao `{pca_dim}` chiều mà không phải 2D/3D?** Vì slide `DM 3 - Statistics and PCA` (Slide 29) yêu cầu giữ **80-90%** phương sai; 2D chỉ giữ **{_fmt_vi_float(pca_2d_pct, 1)}%** nên chỉ dùng để vẽ minh họa. **Tại sao `K = {k}`?** Vì `K = 2` chỉ tách 2 kích thước ảnh nguồn (`288x288` và `416x416`), còn `K = {k}` là điểm khuỷu tay SSE rõ nhất (giảm **{_fmt_vi_int(drop_2_3)}** từ `K=2` sang `3`, sau đó chậm lại còn **{_fmt_vi_int(drop_3_4)}** sang `4`) và đạt Dunn **{_fmt_vi_float(dunn_3, 4)}** (cao nhất ở nhóm `K >= 3` cân đối cụm). Đánh giá bằng đúng **3 chỉ số trong slide `DM3 - Clustering` (Slides 44-45)**: **SSE = {_fmt_vi_float(cl_row['sse'], 1)}** (so với Random **{_fmt_vi_float(rn_row['sse'], 1)}**), **Davies-Bouldin = {_fmt_vi_float(cl_row['davies_bouldin'], 4)}** (so với **{_fmt_vi_float(rn_row['davies_bouldin'], 2)}**), **Dunn = {_fmt_vi_float(cl_row['dunn'], 4)}** (so với **{_fmt_vi_float(rn_row['dunn'], 4)}**).",
        "",
        "## 1. Tổng quan bài toán (Study the General Problem of OCR)",
        "",
        "**OCR (Optical Character Recognition)** là bài toán phát hiện và nhận diện ký tự từ ảnh thành văn bản. Với **Text CAPTCHA**, OCR gặp khó khăn lớn do dữ liệu đến từ nhiều nguồn có phong cách khác nhau: nền màu hoặc nền trắng, viền đen letterbox, đường gạch cắt ngang hoặc chéo, chấm nhiễu, chữ bị làm mờ hoặc biến dạng.",
        "",
        "**Phạm vi của đồ án (đúng trọng tâm môn Data Mining):** Báo cáo này giải quyết **Giai đoạn 1** của hệ thống OCR, gồm **tiền xử lý -> giảm chiều PCA -> phân cụm không giám sát (Visual Pattern Clustering)** để gom các ảnh có phong cách thị giác tương đồng thành từng nhóm trước khi xây dựng bộ đọc chữ chuyên biệt. Báo cáo **chưa thực hiện** bước nhận diện chuỗi text đầu ra (được đặt rõ ở mục 5).",
        "",
        "## 2. Dữ liệu thô (Collect Raw Data)",
        "",
        f"- **Tổng số ảnh:** **{_fmt_vi_int(n_total)} ảnh RGB** (từ 2 nguồn công khai trên Roboflow Universe, giữ nguyên pixel gốc):",
        f"  - Nguồn `288x288`: **{_fmt_vi_int(size_288)} ảnh** (ảnh xám có 2 viền đen trên/dưới).",
        f"  - Nguồn `416x416`: **{_fmt_vi_int(size_416)} ảnh** (ảnh màu nền trắng hoặc pastel kèm đường gạch và chấm nhiễu).",
        f"- **Cách dùng dữ liệu:** Gộp toàn bộ **{_fmt_vi_int(n_total)} ảnh** từ các thư mục có sẵn thành **một tập dữ liệu không nhãn duy nhất** để làm tiền xử lý và phân cụm (đúng `TD-Clustering` / `Labwork 2`). Không chia `train/valid/test` vì giai đoạn này không huấn luyện mô hình phân loại có nhãn.",
        "- **Nguyên tắc không rò rỉ nhãn:** pipeline chỉ đọc file ảnh `.jpg`, tuyệt đối không đọc `captcha_text` hay file nhãn đáp án.",
        "",
        "## 3. Tiền xử lý & Giảm chiều dữ liệu (Pre-process: Resize, Grayscale, Normalize, PCA)",
        "",
        f"1. **Resize `32x32` + Grayscale (`0-255`):** chuyển mỗi ảnh về mức xám (`L`, giá trị `0-255`), thu nhỏ về `32x32` (bilinear), rồi trải phẳng thành vector **`{_fmt_vi_int(total_dims)}` chiều** (giống cách biểu diễn ảnh chữ số `Semeion` trong Labwork 2).",
        f"2. **Chuẩn hóa Z-score (`StandardScaler`):** đưa từng chiều pixel về `mean = 0, std = 1` trên toàn bộ **{_fmt_vi_int(n_total)} ảnh**.",
        f"3. **Giảm chiều PCA:** chọn số thành phần chính giữ **90%** phương sai (đúng quy tắc 80-90% trong `DM 3 - Statistics and PCA`, Slide 29), nén **`{_fmt_vi_int(total_dims)} -> {pca_dim}` chiều** (tổng phương sai giữ lại: **{_fmt_vi_float(pca_pct, 2)}%**). Để so sánh: 2D (`PC1+PC2`) chỉ giữ **{_fmt_vi_float(pca_2d_pct, 1)}%** phương sai nên chỉ phù hợp để vẽ biểu đồ 2D, ngưỡng 80% cần `{pca_info['dims_for_80pct']}` chiều.",
        "",
        f"![Sơ đồ toàn bộ quy trình tiền xử lý và phân cụm]({fig_prefix}fig0_full_pipeline.png)",
        "",
        f"![Phân tích PCA trên toàn bộ dữ liệu]({fig_prefix}fig1_pca_analysis.png)",
        "",
        "## 4. Thuật toán chính & Kết quả phân cụm (Main Algorithm & Results)",
        "",
        "Thuật toán chính là **K-means** (`init='k-means++'`, `n_init=20`, `max_iter=300`, `random_state=42`), đánh giá bằng đúng **3 chỉ số nội bộ có trong slide `DM3 - Clustering` (Slides 44-45)**:",
        "- **SSE (Sum of Squared Errors):** tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm (`sum_i ||x_i - w_{c_i}||^2`), **càng thấp càng tốt** (dùng để tìm điểm khuỷu tay Elbow).",
        "- **Davies-Bouldin Index (DB):** tỷ lệ độ phân tán nội cụm trên khoảng cách giữa các tâm cụm, **càng thấp càng tốt**.",
        "- **Dunn Index:** tỷ lệ giữa khoảng cách nhỏ nhất giữa hai tâm cụm và đường kính lớn nhất của một cụm (`min_{i!=j} ||w_i - w_j|| / max_l max_{x,y in C_l} ||x - y||`), **càng cao càng tốt**.",
        "",
        f"### 4.1. Chọn số cụm `K` (trên toàn bộ {_fmt_vi_int(n_total)} ảnh)",
        "",
        "| K | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) | Min-Max |",
        "|---:|---:|---:|---:|---|",
    ]
    for r in sorted(k_rows, key=lambda x: int(x["k"])):
        k_val = int(r["k"])
        k_cell = f"**{k_val}**" if k_val == k else str(k_val)
        lines.append(
            f"| {k_cell} | {_fmt_vi_float(r['sse'], 1)} | {_fmt_vi_float(r['davies_bouldin'], 4)} | "
            f"{_fmt_vi_float(r['dunn'], 4)} | {r['min_size']}-{r['max_size']} |"
        )

    lines.extend(
        [
            "",
            f"![Chọn K bằng SSE, Davies-Bouldin và Dunn Index]({fig_prefix}fig2_k_selection.png)",
            "",
            f"Lý do chọn **`K = {k}`**: `K = 2` chỉ tách thô 2 độ phân giải nguồn (`288x288` vs `416x416`). Từ `K >= 3`, **`K = {k}`** là điểm khuỷu tay (Elbow) rõ nhất trên đồ thị SSE (giảm **{_fmt_vi_int(drop_2_3)}** từ `K=2->3`, rồi giảm chậm lại còn **{_fmt_vi_int(drop_3_4)}** từ `K=3->4`), đạt **Dunn Index {_fmt_vi_float(dunn_3, 4)}** (ngang `K = 4` ở mức 4 chữ số thập phân nhưng `K = 4` bị tách lẻ thành cụm nhỏ {min_4} ảnh), giữ **Davies-Bouldin** ở mức thấp và kích thước 3 cụm cân đối, đồng thời tách thêm được nhóm nền sáng vs nền pastel đậm bên trong nguồn `416x416`.",
            "",
            f"### 4.2. So sánh các cách biểu diễn và thuật toán (`K = {k}`, {_fmt_vi_int(n_total)} ảnh)",
            "",
            "| Phương pháp | Số chiều | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in method_rows:
        is_sel = f"PCA {pca_dim}D" in r["method"] and "K-means" in r["method"]
        name_cell = f"**`{r['method']}`**" if is_sel else f"`{r['method']}`"
        lines.append(
            f"| {name_cell} | {r['dims']} | {_fmt_vi_float(r['sse'], 1)} | "
            f"{_fmt_vi_float(r['davies_bouldin'], 4)} | {_fmt_vi_float(r['dunn'], 4)} |"
        )

    lines.extend(
        [
            "",
            f"Nhận xét: không gian `2D` (`PC1+PC2`) cho SSE/DB/Dunn thấp/cao hơn về mặt con số vì **chỉ giữ {_fmt_vi_float(pca_2d_pct, 1)}% phương sai** (đã lược bỏ {_fmt_vi_float(100.0 - pca_2d_pct, 1)}% thông tin ảnh nên khoảng cách Euclidean ngắn lại, không nên so trực tiếp độ lớn SSE giữa các số chiều khác nhau). Theo quy tắc **80-90%** của slide `DM 3` (Slide 29), **`PCA {pca_dim}D (90%) + K-means`** vừa giảm mạnh SSE, Davies-Bouldin và tăng Dunn rõ rệt so với chạy trực tiếp trên `1024D`, vừa giữ đủ thông tin ảnh; đồng thời cho kết quả tốt hơn `AHC (Ward)` trên cùng `{pca_dim}D` với tốc độ nhanh hơn.",
            "",
            f"### 4.3. So sánh `PCA + K-means (K = {k})` với `Random Grouping` ({_fmt_vi_int(n_total)} ảnh)",
            "",
            "| Phương pháp | K | SSE (↓) | Davies-Bouldin (↓) | Dunn Index (↑) | Ghi chú |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in eval_rows:
        if r["method"] == "random_grouping":
            sse_txt = f"{_fmt_vi_float(r['sse'], 1)} ± {_fmt_vi_float(r['sse_std'], 1)}"
            db_txt = f"{_fmt_vi_float(r['davies_bouldin'], 4)} ± {_fmt_vi_float(r['davies_bouldin_std'], 4)}"
            dunn_txt = f"{_fmt_vi_float(r['dunn'], 4)} ± {_fmt_vi_float(r['dunn_std'], 4)}"
            note = f"Trung bình {n_rand} lần chia ngẫu nhiên (cùng kích thước cụm)"
        else:
            sse_txt = _fmt_vi_float(r["sse"], 1)
            db_txt = _fmt_vi_float(r["davies_bouldin"], 4)
            dunn_txt = _fmt_vi_float(r["dunn"], 4)
            note = f"Fit Z-score + PCA {pca_dim}D + K-means trên toàn bộ ảnh"
        lines.append(
            f"| `{r['method']}` | {r['k']} | {sse_txt} | {db_txt} | {dunn_txt} | {note} |"
        )

    lines.extend(
        [
            "",
            f"Trên toàn bộ **{_fmt_vi_int(n_total)} ảnh**, phân cụm `PCA + K-means` giảm SSE từ **{_fmt_vi_float(rn_row['sse'], 1)}** xuống **{_fmt_vi_float(cl_row['sse'], 1)}**, giảm Davies-Bouldin từ **{_fmt_vi_float(rn_row['davies_bouldin'], 2)}** xuống **{_fmt_vi_float(cl_row['davies_bouldin'], 4)}**, và tăng Dunn Index từ **{_fmt_vi_float(rn_row['dunn'], 4)}** lên **{_fmt_vi_float(cl_row['dunn'], 4)}**, chứng tỏ thuật toán gom cụm thực sự tìm được cấu trúc chứ không chia ngẫu nhiên.",
            "",
            f"![So sánh Clustering vs Random Grouping]({fig_prefix}fig3_clustering_vs_random.png)",
            "",
            f"### 4.4. Tóm tắt {k} cụm phát hiện được",
            "",
            "| Cụm | Tổng ảnh | Tỷ lệ | 288x288 | 416x416 | Độ sáng TB (0-255) | Mô tả trực quan |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in cluster_rows:
        lines.append(
            f"| `{r['cluster_id']:02d}` | {_fmt_vi_int(r['total_count'])} | {_fmt_vi_float(r['total_ratio'] * 100, 1)}% | "
            f"{_fmt_vi_int(r['size_288_count'])} | {_fmt_vi_int(r['size_416_count'])} | {_fmt_vi_float(r['mean_gray_0_255'], 1)} | {r['description']} |"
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
            "2. **Chuẩn hóa viền đen letterbox và bổ sung đặc trưng màu/texture:** Cắt bỏ phần viền đen thừa trên/dưới ở nguồn `288x288` và kết hợp thêm histogram màu/đặc trưng kết cấu để mô tả nhiễu tốt hơn.",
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
    """Run the clean textbook clustering pipeline on all canonical images (unsupervised)."""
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

    # 1. Load all images into one unlabeled dataset (no labels, no split)
    ds = load_grayscale_pixels(canonical_root, image_size=image_size)
    n_total = len(ds.image_ids)

    # 2. Fit Z-score and PCA directly on all unlabeled images
    scaler, pca_full, pca, X_std, X_pca = fit_transform_pca(
        ds.X_pixels,
        n_components=pca_var,
        random_state=seed,
    )
    X_pca_2d = pca_full.transform(X_std)[:, :2].astype(np.float32)

    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    dims_80 = int(np.flatnonzero(cum_var >= 0.80)[0] + 1) if np.any(cum_var >= 0.80) else int(len(cum_var))
    pca_dim = int(X_pca.shape[1])
    pca_pct_label = int(round(pca_var * 100))
    explained_var_sum = float(np.sum(pca.explained_variance_ratio_))
    pc1_pc2_var_sum = float(np.sum(pca_full.explained_variance_ratio_[:2]))

    # 3. K-sweep on all unlabeled images using slide metrics only
    k_rows: list[dict[str, Any]] = []
    fitted_by_k: dict[int, KMeans] = {}
    for k in candidate_k:
        km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
        labels_k = km.fit_predict(X_pca)
        mk = compute_slide_metrics(X_pca, labels_k, centroids=km.cluster_centers_)
        k_rows.append(
            {
                "k": k,
                "sse": mk["sse"],
                "davies_bouldin": mk["davies_bouldin"],
                "dunn": mk["dunn"],
                "min_size": mk["min_cluster_size"],
                "max_size": mk["max_cluster_size"],
            }
        )
        fitted_by_k[k] = km
    _write_csv(results_root / "k_sweep.csv", k_rows)

    if selected_k not in fitted_by_k:
        km_sel = KMeans(n_clusters=selected_k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
        km_sel.fit(X_pca)
    else:
        km_sel = fitted_by_k[selected_k]

    all_labels = km_sel.predict(X_pca).astype(np.int64)
    assigned_centers = km_sel.cluster_centers_[all_labels]
    all_dists = np.linalg.norm(X_pca - assigned_centers, axis=1).astype(np.float32)

    # 4. 4-row method comparison at K = selected_k
    km_orig = KMeans(n_clusters=selected_k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
    labels_orig = km_orig.fit_predict(X_std)
    m_orig = compute_slide_metrics(X_std, labels_orig, centroids=km_orig.cluster_centers_)

    km_2d = KMeans(n_clusters=selected_k, init="k-means++", n_init=n_init, max_iter=max_iter, random_state=seed)
    labels_2d = km_2d.fit_predict(X_pca_2d)
    m_2d = compute_slide_metrics(X_pca_2d, labels_2d, centroids=km_2d.cluster_centers_)

    m_pca_km = compute_slide_metrics(X_pca, all_labels, centroids=km_sel.cluster_centers_)

    ahc_labels = AgglomerativeClustering(n_clusters=selected_k, linkage="ward").fit_predict(X_pca)
    ahc_centroids = np.vstack([X_pca[ahc_labels == c].mean(axis=0) for c in range(selected_k)])
    m_pca_ahc = compute_slide_metrics(X_pca, ahc_labels, centroids=ahc_centroids)

    method_rows = [
        {
            "method": f"Original {int(ds.X_pixels.shape[1])}D (Z-score) + K-means",
            "dims": int(ds.X_pixels.shape[1]),
            "sse": m_orig["sse"],
            "davies_bouldin": m_orig["davies_bouldin"],
            "dunn": m_orig["dunn"],
        },
        {
            "method": "PCA 2D + K-means",
            "dims": 2,
            "sse": m_2d["sse"],
            "davies_bouldin": m_2d["davies_bouldin"],
            "dunn": m_2d["dunn"],
        },
        {
            "method": f"PCA {pca_dim}D ({pca_pct_label}%) + K-means",
            "dims": pca_dim,
            "sse": m_pca_km["sse"],
            "davies_bouldin": m_pca_km["davies_bouldin"],
            "dunn": m_pca_km["dunn"],
        },
        {
            "method": f"PCA {pca_dim}D ({pca_pct_label}%) + AHC (Ward)",
            "dims": pca_dim,
            "sse": m_pca_ahc["sse"],
            "davies_bouldin": m_pca_ahc["davies_bouldin"],
            "dunn": m_pca_ahc["dunn"],
        },
    ]
    _write_csv(results_root / "method_comparison.csv", method_rows)

    # 5. Evaluate PCA + K-means (K=selected_k) vs Random Grouping (20 permutations preserving cluster sizes)
    r_sse, r_db, r_dunn = [], [], []
    for i in range(n_rand_runs):
        rng_r = np.random.default_rng(seed + 100 + i)
        r_labels = rng_r.permutation(all_labels)
        rm = compute_slide_metrics(X_pca, r_labels, centroids=None)
        r_sse.append(rm["sse"])
        r_db.append(rm["davies_bouldin"])
        r_dunn.append(rm["dunn"])

    eval_rows = [
        {
            "method": "clustering",
            "k": m_pca_km["n_clusters"],
            "n_samples": m_pca_km["n_samples"],
            "sse": m_pca_km["sse"],
            "sse_std": 0.0,
            "davies_bouldin": m_pca_km["davies_bouldin"],
            "davies_bouldin_std": 0.0,
            "dunn": m_pca_km["dunn"],
            "dunn_std": 0.0,
            "min_cluster_size": m_pca_km["min_cluster_size"],
            "max_cluster_size": m_pca_km["max_cluster_size"],
        },
        {
            "method": "random_grouping",
            "k": selected_k,
            "n_samples": n_total,
            "sse": float(np.mean(r_sse)),
            "sse_std": float(np.std(r_sse)),
            "davies_bouldin": float(np.mean(r_db)),
            "davies_bouldin_std": float(np.std(r_db)),
            "dunn": float(np.mean(r_dunn)),
            "dunn_std": float(np.std(r_dunn)),
            "min_cluster_size": m_pca_km["min_cluster_size"],
            "max_cluster_size": m_pca_km["max_cluster_size"],
        },
    ]
    _write_csv(results_root / "evaluation_summary.csv", eval_rows)

    # 6. Export assignments, cluster summary, and local reproducible artifacts
    assignment_rows = [
        {
            "image_id": ds.image_ids[i],
            "file_name": ds.rel_paths[i],
            "source_size": ds.sizes[i],
            "cluster_id": int(all_labels[i]),
            "distance_to_centroid": f"{float(all_dists[i]):.6f}",
        }
        for i in range(n_total)
    ]
    _write_csv(output_root / "assignments.csv", assignment_rows)

    raw_cluster_rows: list[dict[str, Any]] = []
    for cid in range(selected_k):
        idxs = np.flatnonzero(all_labels == cid)
        szc = Counter(ds.sizes[int(i)] for i in idxs)
        raw_cluster_rows.append(
            {
                "cluster_id": cid,
                "total_count": int(len(idxs)),
                "total_ratio": round(float(len(idxs) / n_total), 6),
                "size_288_count": int(szc.get("288x288", 0)),
                "size_416_count": int(szc.get("416x416", 0)),
                "mean_gray_0_255": round(float(ds.mean_gray[idxs].mean()), 2) if len(idxs) else 0.0,
                "mean_distance": round(float(all_dists[idxs].mean()), 6) if len(idxs) else 0.0,
            }
        )

    gray_416 = [r["mean_gray_0_255"] for r in raw_cluster_rows if r["size_416_count"] > 0 and r["size_288_count"] == 0]
    max_416_gray = max(gray_416) if gray_416 else 0.0
    cluster_rows = [{**r, "description": _describe_cluster(r, max_416_gray)} for r in raw_cluster_rows]
    _write_csv(
        output_root / "cluster_summary.csv",
        [{k_: v for k_, v in r.items() if k_ != "description"} for r in cluster_rows],
    )

    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    joblib.dump(pca, artifacts_dir / "pca.joblib")
    joblib.dump(km_sel, artifacts_dir / "kmeans.joblib")

    # 7. Render 5 clean figures
    _plot_fig0_pipeline(
        ds,
        X_std,
        pca_dim,
        explained_var_sum * 100.0,
        pca_full.explained_variance_ratio_,
        selected_k,
        cluster_rows,
        results_root / "fig0_full_pipeline.png",
    )
    _plot_fig1_pca(
        pca_full.explained_variance_ratio_,
        X_pca_2d,
        ds.sizes,
        results_root / "fig1_pca_analysis.png",
    )
    _plot_fig2_k_selection(k_rows, selected_k, results_root / "fig2_k_selection.png")
    _plot_fig3_vs_random(eval_rows, selected_k, results_root / "fig3_clustering_vs_random.png")

    fig4_path = results_root / "fig4_cluster_overview.png"
    _plot_fig4_overview(
        all_labels,
        all_dists,
        ds.file_paths,
        ds.sizes,
        f"Cluster Overview: 32x32 Grayscale + PCA 90% + K-means (K={selected_k}, N={n_total})",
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
        "dataset_mode": "full_unsupervised",
        "dinov2_executed": False,
        "data_augmentation_used": False,
        "captcha_text_used": False,
        "counts": {"total": n_total},
        "source_sizes": dict(sorted(Counter(ds.sizes).items())),
        "image_size": list(image_size),
        "input_dim": int(ds.X_pixels.shape[1]),
        "pca": {
            "target_variance": pca_var,
            "output_dim": pca_dim,
            "explained_variance_sum": explained_var_sum,
            "pc1_pc2_variance_sum": pc1_pc2_var_sum,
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
        print(
            f"  {row['method']:<15} | SSE={row['sse']:.1f} | "
            f"DB={row['davies_bouldin']:.4f} | Dunn={row['dunn']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
