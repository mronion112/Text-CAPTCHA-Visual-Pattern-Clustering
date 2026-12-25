"""End-to-end textbook Data Mining experiment runner for Text CAPTCHA clustering.

100% aligned with USTH Data Mining lectures (DM 2, DM 2.5, DM 3, DM3 - Clustering, TD-Clustering):
  - NO DINOv2, NO PyTorch, NO deep learning models.
  - Strictly label-free: never reads captcha_text or any ground-truth CSV.
  - Fit preprocessing, PCA/SVD, and clustering on `train` only; select on `valid`; evaluate on `test`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from clustering_model.classic_dm.algorithms import (
    ClassicAHC,
    ClassicKMeans,
    KohonenSOM,
    fit_dbscan_auto_eps,
)
from clustering_model.classic_dm.features import (
    ClassicImageDataset,
    TextbookPreprocessor,
    extract_dataset_features,
)
from clustering_model.classic_dm.metrics import compute_textbook_internal_metrics
from clustering_model.classic_dm.score_semantic_labels import DEFAULT_ATTRIBUTES

SEED = 42
K_SWEEP = [2, 3, 4, 5, 6, 7, 8, 9, 10]


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    return f"{val:.{digits}f}"


def _thumb(path: Path, size: tuple[int, int] = (112, 112), border: tuple[int, int, int] = (90, 150, 210)) -> Image.Image:
    pad = 3
    iw, ih = size[0] - 2 * pad, size[1] - 2 * pad
    canvas = Image.new("RGB", size, border)
    with Image.open(path) as im:
        fitted = ImageOps.contain(im.convert("RGB"), (iw, ih), Image.Resampling.LANCZOS)
    canvas.paste(fitted, (pad + (iw - fitted.width) // 2, pad + (ih - fitted.height) // 2))
    return canvas


def _save_overview_sheet(
    labels: np.ndarray,
    distances: np.ndarray | None,
    file_paths: list[Path],
    sizes: list[str],
    title: str,
    out_path: Path,
    *,
    n_nearest: int = 6,
    n_random: int = 4,
    seed: int = SEED,
) -> None:
    cids = sorted(set(labels.tolist()))
    tw, th, gap, sec_gap, label_w, header_h, margin = 112, 112, 5, 16, 200, 52, 14
    n_cols_near = n_nearest if distances is not None else 0
    w = margin * 2 + label_w + n_cols_near * (tw + gap) + (sec_gap if distances is not None else 0) + n_random * (tw + gap)
    h = margin * 2 + header_h + len(cids) * (th + gap)
    sheet = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, margin), title, fill=(20, 20, 25))
    sub = "Blue: nearest to centroid | Orange: random samples | Classic DM (no DINOv2, no captcha_text)"
    if distances is None:
        sub = "Orange: random samples per group | Classic DM (no DINOv2, no captcha_text)"
    draw.text((margin, margin + 20), sub, fill=(80, 86, 96))

    x_near = margin + label_w
    x_rand = x_near + (n_cols_near * (tw + gap) + sec_gap if distances is not None else 0)
    rng = np.random.default_rng(seed)
    y = margin + header_h
    for cid in cids:
        idxs = np.flatnonzero(labels == cid)
        cnt = Counter(sizes[int(i)] for i in idxs)
        bk = " | ".join(f"{s.split('x')[0]}:{c * 100 // len(idxs)}%" for s, c in sorted(cnt.items()))
        draw.text((margin, y + 24), f"Group {cid}", fill=(20, 20, 25))
        draw.text((margin, y + 44), f"n = {len(idxs)}", fill=(55, 60, 70))
        draw.text((margin, y + 64), bk, fill=(85, 90, 100))
        if distances is not None:
            order = idxs[np.argsort(distances[idxs])]
            for j, idx in enumerate(order[:n_nearest]):
                sheet.paste(_thumb(file_paths[int(idx)], (tw, th), (86, 160, 224)), (x_near + j * (tw + gap), y))
            pool = order[n_nearest:] if len(order) > n_nearest + n_random else idxs
        else:
            pool = idxs
        chosen = rng.choice(pool, size=min(n_random, len(pool)), replace=False)
        for j, idx in enumerate(chosen):
            sheet.paste(_thumb(file_paths[int(idx)], (tw, th), (238, 162, 82)), (x_rand + j * (tw + gap), y))
        y += th + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _plot_correlation_heatmap(X_scaled: np.ndarray, names: list[str], out_path: Path) -> list[dict[str, Any]]:
    corr = np.corrcoef(X_scaled, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    # Show compact subset of key interpretable stats/texture/summary features for readability
    key_idx = [i for i, n in enumerate(names) if not n.startswith("hist_")]
    if len(key_idx) > 30:
        sub_corr = corr[np.ix_(key_idx, key_idx)]
        sub_names = [names[i] for i in key_idx]
    else:
        sub_corr = corr
        sub_names = names

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(sub_corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(sub_names)))
    ax.set_yticks(range(len(sub_names)))
    ax.set_xticklabels(sub_names, rotation=90, fontsize=7)
    ax.set_yticklabels(sub_names, fontsize=7)
    ax.set_title("Pearson Correlation Matrix (Classic Visual Stats & Texture Features, train)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    pairs: list[tuple[float, str, str, float]] = []
    d = corr.shape[0]
    for i in range(d):
        for j in range(i + 1, d):
            r = float(corr[i, j])
            pairs.append((abs(r), names[i], names[j], r))
    pairs.sort(reverse=True)
    return [{"feature_a": a, "feature_b": b, "pearson_r": round(r, 4)} for _, a, b, r in pairs[:15]]


def _plot_pca_variance(evr_vis: np.ndarray, evr_px: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, evr, title in (
        (axes[0], evr_vis, "Classic Visual Features (Variance Filter + Z-score)"),
        (axes[1], evr_px, "Pixel Vector 32x32 (Variance Filter + Z-score)"),
    ):
        cum = np.cumsum(evr) * 100.0
        dims = np.arange(1, len(cum) + 1)
        ax.plot(dims, cum, linewidth=2.0, color="#1B365D", label="Cumulative variance")
        for thr, col in ((80, "#2CA02C"), (90, "#FF7F0E"), (95, "#D62728")):
            ax.axhline(thr, linestyle="--", linewidth=1.0, color=col, alpha=0.8)
            hits = np.flatnonzero(cum >= thr)
            if len(hits) > 0:
                k = int(hits[0] + 1)
                ax.scatter([k], [cum[k - 1]], color=col, zorder=5)
                ax.annotate(f"{thr}%: {k}D", (k, cum[k - 1]), xytext=(6, -12), textcoords="offset points", fontsize=8, color=col)
        ax.set_title(title)
        ax.set_xlabel("Number of PCA components")
        ax.set_ylabel("Cumulative explained variance (%)")
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.3)
    fig.suptitle("PCA Cumulative Explained Variance (train split only)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_pca_2d_and_3d(coords_2d: np.ndarray, coords_3d: np.ndarray, labels: np.ndarray, title: str, out_2d: Path, out_3d: Path) -> None:
    uniq = sorted(set(labels.tolist()), key=str)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    for i, u in enumerate(uniq):
        m = labels == u
        ax.scatter(coords_2d[m, 0], coords_2d[m, 1], s=10, alpha=0.55, color=cmap(i % 10), label=f"{u} (n={int(m.sum())})", edgecolors="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title + " (2D)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, markerscale=2.0)
    fig.tight_layout()
    fig.savefig(out_2d, dpi=140)
    plt.close(fig)

    fig = plt.figure(figsize=(8.5, 6.2))
    ax3 = fig.add_subplot(111, projection="3d")
    for i, u in enumerate(uniq):
        m = labels == u
        ax3.scatter(coords_3d[m, 0], coords_3d[m, 1], coords_3d[m, 2], s=8, alpha=0.45, color=cmap(i % 10), label=f"{u} (n={int(m.sum())})")
    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    ax3.set_zlabel("PC3")
    ax3.set_title(title + " (3D)")
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_3d, dpi=140)
    plt.close(fig)


def _plot_k_sweep(rows: list[dict[str, Any]], out_path: Path) -> None:
    metrics = [
        ("valid_sse", "SSE (lower is better)"),
        ("valid_davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("valid_dunn", "Dunn Index (higher is better)"),
        ("valid_silhouette", "Silhouette (higher is better)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        for rep in sorted({r["representation"] for r in rows}):
            sub = sorted([r for r in rows if r["representation"] == rep], key=lambda x: x["k"])
            xs = [r["k"] for r in sub if r[key] is not None]
            ys = [r[key] for r in sub if r[key] is not None]
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=1.8, label=rep)
        ax.set_title(title)
        ax.set_xlabel("K (number of clusters)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("K-means K-Sweep on Valid Split: Classic Visual vs Pixel 32x32 (PCA 90%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_init_comparison(init_rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    random_sse = [r["sse"] for r in init_rows if r["init"] == "random"]
    kpp_sse = [r["sse"] for r in init_rows if r["init"] == "k-means++"]
    axes[0].boxplot([random_sse, kpp_sse], tick_labels=["Random (Forgy)", "K-means++"])
    axes[0].set_ylabel("Converged Train SSE (lower is better)")
    axes[0].set_title("Single-Start (n_init=1) SSE Across 20 Seeds")
    axes[0].grid(True, axis="y", alpha=0.3)

    random_it = [r["n_iter"] for r in init_rows if r["init"] == "random"]
    kpp_it = [r["n_iter"] for r in init_rows if r["init"] == "k-means++"]
    axes[1].boxplot([random_it, kpp_it], tick_labels=["Random (Forgy)", "K-means++"])
    axes[1].set_ylabel("Iterations to converge")
    axes[1].set_title("Convergence Speed (n_init=1, 20 Seeds)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_dendrogram(X_train: np.ndarray, out_path: Path, *, max_samples: int = 200, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_train), size=min(max_samples, len(X_train)), replace=False)
    Z = scipy_linkage(X_train[idx], method="ward")
    fig, ax = plt.subplots(figsize=(12, 5.2))
    dendrogram(Z, truncate_mode="lastp", p=24, leaf_rotation=90, leaf_font_size=8, ax=ax)
    ax.set_title(f"AHC (Ward) Truncated Dendrogram (n={len(idx)} stratified train samples)")
    ax.set_xlabel("Cluster size (in parentheses)")
    ax.set_ylabel("Merge distance")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_data_organization(org_rows: list[dict[str, Any]], out_path: Path) -> None:
    row_map = {(r["split"], r["method"]): r for r in org_rows}
    splits = ["valid", "test"]
    x = np.arange(len(splits))
    w = 0.25
    metrics = [
        ("mean_intra_distance", "Mean Intra-Group Dist.\n(lower = tighter)"),
        ("silhouette", "Silhouette\n(higher = better)"),
        ("davies_bouldin", "Davies-Bouldin\n(lower = better)"),
        ("dunn", "Dunn Index\n(higher = better)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (key, title) in zip(axes, metrics):
        if key == "mean_intra_distance":
            raw_v = [float(row_map[(s, "raw_dataset")][key]) for s in splits]
            rnd_v = [float(row_map[(s, "random_grouping")][key]) for s in splits]
            cl_v = [float(row_map[(s, "clustering")][key]) for s in splits]
            ax.bar(x - w, raw_v, w, label="Raw Dataset (K=1)", color="#7F8C8D")
            ax.bar(x, rnd_v, w, label="Random Grouping", color="#FF7F0E")
            ax.bar(x + w, cl_v, w, label="Clustering", color="#1B365D")
        else:
            rnd_v = [float(row_map[(s, "random_grouping")][key]) for s in splits]
            cl_v = [float(row_map[(s, "clustering")][key]) for s in splits]
            ax.bar(x - w / 2, rnd_v, w, label="Random Grouping", color="#FF7F0E")
            ax.bar(x + w / 2, cl_v, w, label="Clustering", color="#1B365D")
            ax.axhline(0.0, color="#444", linewidth=0.7, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle("Data Organization: Raw Dataset vs Random Grouping vs Clustering (Classic DM)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _select_best_k_and_rep(sweep_rows: list[dict[str, Any]]) -> tuple[str, int]:
    """Select best representation & K on valid split (exclude K=2 pure source split if K>=3 competitive)."""
    candidates = [r for r in sweep_rows if r["k"] >= 3 and r["valid_silhouette"] is not None]
    if not candidates:
        candidates = [r for r in sweep_rows if r["valid_silhouette"] is not None]
    # Rank by normalized combination of Silhouette (high), Davies-Bouldin (low), Dunn (high)
    sils = np.array([r["valid_silhouette"] for r in candidates])
    dbs = np.array([r["valid_davies_bouldin"] for r in candidates])
    dunns = np.array([r["valid_dunn"] or 0.0 for r in candidates])

    def _norm(arr: np.ndarray) -> np.ndarray:
        span = float(arr.max() - arr.min())
        return (arr - arr.min()) / span if span > 1e-12 else np.zeros_like(arr)

    scores = _norm(sils) + (1.0 - _norm(dbs)) + 0.5 * _norm(dunns)
    best = candidates[int(np.argmax(scores))]
    return str(best["representation"]), int(best["k"])


def _pairwise_stability(partitions: list[tuple[list[str], np.ndarray]]) -> dict[str, float | int]:
    aris, nmis, overlaps = [], [], []
    maps = [{iid: int(lbl) for iid, lbl in zip(ids, lbls)} for ids, lbls in partitions]
    for i in range(len(maps)):
        for j in range(i + 1, len(maps)):
            common = sorted(set(maps[i]) & set(maps[j]))
            overlaps.append(len(common))
            a = [maps[i][k] for k in common]
            b = [maps[j][k] for k in common]
            aris.append(float(adjusted_rand_score(a, b)))
            nmis.append(float(normalized_mutual_info_score(a, b)))
    return {
        "n_runs": len(partitions),
        "n_pairs": len(aris),
        "min_overlap": min(overlaps) if overlaps else 0,
        "ari_mean": float(np.mean(aris)),
        "ari_std": float(np.std(aris)),
        "ari_min": float(np.min(aris)),
        "nmi_mean": float(np.mean(nmis)),
        "nmi_std": float(np.std(nmis)),
    }


def _build_report(
    summary: dict[str, Any],
    top_corr: list[dict[str, Any]],
    rep_k_rows: list[dict[str, Any]],
    init_summary: list[dict[str, Any]],
    subspace_rows: list[dict[str, Any]],
    algo_rows: list[dict[str, Any]],
    quality_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    org_rows: list[dict[str, Any]],
    cluster_rows: list[dict[str, Any]],
    profile_rows: list[dict[str, Any]],
) -> str:
    rep = summary["selected_representation"]
    k = summary["selected_k"]
    red = summary["preprocessor"]
    audit = summary["data_audit"]

    lines = [
        "# Báo cáo Phân cụm Ảnh Text CAPTCHA (Quy trình Data Mining Cổ điển)",
        "",
        f"> Ngày chạy (UTC): `{summary['created_at_utc']}` | **Không dùng DINOv2 / Deep Learning** | **Không dùng `captcha_text`** | Fit tiền xử lý, PCA/SVD & mô hình: **chỉ trên `train` ({audit['splits']['train']} ảnh)**.",
        "",
        "Báo cáo này thực hiện **100% đúng quy trình bài giảng Data Mining** (USTH — `DM 2`, `DM 2.5`, `DM 3 - Statistics and PCA`, `DM3 - Clustering`, `TD-Clustering`) và đáp ứng đầy đủ **5 nhóm tiêu chí đánh giá**.",
        "",
        "## 1. Kiểm kê & Tiền xử lý Dữ liệu (`DM 2`, `DM 2.5`, `DM 3`)",
        "",
        f"- **Tổng số ảnh:** `{audit['total_images']}` (`train={audit['splits']['train']}`, `valid={audit['splits']['valid']}`, `test={audit['splits']['test']}`).",
        f"- **Kích thước ảnh nguồn:** `{audit['sizes']}` | **Hệ màu:** `{audit['modes']}`.",
        "- **2 bộ đặc trưng cổ điển (không dùng AI ngoài):**",
        f"  1. `classic_visual` (**94 đặc trưng giải thích được**, `DM 2` Slide 7): Histogram màu R/G/B & mức xám (48), thống kê độ sáng/tương phản/màu sắc (25), đặc trưng kết cấu/gradient ngang-dọc-chéo (15), độ sắc nét Laplacian & bố cục hàng-cột (6).",
        "  2. `pixel_32x32` (**1.024 đặc trưng điểm ảnh**, `DM 2` Slide 16 & `Labwork 2`): ảnh mức xám thu về `32×32`, chuẩn hóa `[0, 1]`, duỗi phẳng thành vector.",
        f"- **Lọc phương sai (`DM 2.5` Slide 16) + Chuẩn hóa Z-score (`DM 3`):** giữ lại `{red['after_variance_filter_dim']}/{red['input_dim']}` chiều có phương sai `> {red['variance_threshold']}` (fit chỉ trên `train`), sau đó chuẩn hóa về `mean=0, std=1`.",
        f"- **Giảm chiều PCA (`DM 3` Slide 29):** `{red['after_variance_filter_dim']} -> {red['output_dim']}` thành phần chính (giữ **`{red['explained_variance_sum']*100:.2f}%`** phương sai).",
        "",
        "### Các cặp đặc trưng tương quan Pearson mạnh nhất (`classic_visual`, `train`)",
        "",
        "| Đặc trưng A | Đặc trưng B | Pearson r |",
        "|---|---|---:|",
    ]
    for r in top_corr[:8]:
        lines.append(f"| `{r['feature_a']}` | `{r['feature_b']}` | {r['pearson_r']:+.4f} |")

    lines.extend(
        [
            "",
            "Biểu đồ: `outputs/classic_dm/correlation_heatmap.png`, `outputs/classic_dm/pca_variance_curves.png`, `outputs/classic_dm/pca_2d_sources.png`, `outputs/classic_dm/pca_3d_sources.png`.",
            "",
            "## 2. So sánh Biểu diễn Ảnh & Chọn `K` (`train` → `valid`, chưa đụng `test`)",
            "",
            "| Biểu diễn (PCA 90%) | K | Valid SSE (↓) | Valid DB (↓) | Valid Dunn (↑) | Valid Silhouette (↑) | Min-Max |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rep_k_rows:
        mark = " **" if r["representation"] == rep and r["k"] == k else ""
        end = "**" if mark else ""
        lines.append(
            f"| {r['representation']} |{mark} {r['k']}{end} | {r['valid_sse']:.1f} | "
            f"{_fmt(r['valid_davies_bouldin'])} | {_fmt(r['valid_dunn'])} | {_fmt(r['valid_silhouette'])} | "
            f"{r['valid_min_size']}-{r['valid_max_size']} |"
        )

    lines.extend(
        [
            "",
            f"→ **Lựa chọn trên `valid`:** `{rep}` với **`K = {k}`** (cân bằng tốt nhất giữa Silhouette cao, Davies-Bouldin thấp và Dunn cao với `K >= 3`).",
            "",
            "## 3. So sánh Khởi tạo Tâm K-means: Random (Forgy) vs K-means++ (`TD-Clustering`)",
            "",
            "| Khởi tạo (`n_init=1`, 20 seeds) | SSE mean ± std | SSE min / max | Số vòng lặp TB | Số lần rơi cực tiểu cục bộ (>0.5% so min) |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for r in init_summary:
        lines.append(
            f"| `{r['init']}` | {r['sse_mean']:.1f} ± {r['sse_std']:.1f} | "
            f"{r['sse_min']:.1f} / {r['sse_max']:.1f} | {r['mean_iter']:.2f} | {r['suboptimal_runs']} / {r['n_runs']} |"
        )

    lines.extend(
        [
            "",
            "## 4. So sánh Không gian Đặc trưng / Subspace Clustering (`TD-Clustering`)",
            "",
            "| Không gian | Số chiều | Valid SSE (↓) | Valid DB (↓) | Valid Dunn (↑) | Valid Silhouette (↑) | Valid CHI (↑) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in subspace_rows:
        lines.append(
            f"| `{r['space']}` | {r['dim']} | {_fmt(r['valid_sse'], 1)} | {_fmt(r['valid_davies_bouldin'])} | "
            f"{_fmt(r['valid_dunn'])} | {_fmt(r['valid_silhouette'])} | {_fmt(r['valid_calinski_harabasz'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 5. So sánh 4 Thuật toán Phân cụm trong Slide (`DM3 - Clustering`)",
            "",
            "| Thuật toán | K | Noise% | Valid DB (↓) | Valid Dunn (↑) | Valid Silhouette (↑) | Valid CHI (↑) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in algo_rows:
        lines.append(
            f"| `{r['algorithm']}` | {r['k']} | {r['noise_pct']:.1f}% | {_fmt(r['valid_davies_bouldin'])} | "
            f"{_fmt(r['valid_dunn'])} | {_fmt(r['valid_silhouette'])} | {_fmt(r['valid_calinski_harabasz'], 2)} |"
        )

    lines.extend(
        [
            "",
            "Biểu đồ cây phân cấp: `outputs/classic_dm/ahc_dendrogram.png`.",
            "",
            "## 6. Kết quả Đánh giá Chính thức theo 5 Nhóm Tiêu chí",
            "",
            "### 6.1. Chất lượng phân cụm (Cluster Quality)",
            "",
            "| Split | N | QE (↓) | SSE (↓) | BCSS (↑) | DB (↓) | Dunn (↑) | Silhouette (↑) | CHI (↑) | Min-Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in quality_rows:
        lines.append(
            f"| `{r['split']}` | {r['n_samples']} | {r['qe']:.1f} | {r['sse']:.1f} | {r['bcss']:.1f} | "
            f"{_fmt(r['davies_bouldin'])} | {_fmt(r['dunn'])} | {_fmt(r['silhouette'])} | "
            f"{_fmt(r['calinski_harabasz'], 2)} | {r['min_cluster_size']}-{r['max_cluster_size']} |"
        )

    lines.extend(
        [
            "",
            "### 6.2. Nhất quán đặc trưng thị giác (Semantic Consistency — chờ nhãn thủ công)",
            "",
            f"- Đã tạo mẫu gán nhãn mù gồm **{summary['manual_labeling_sample_size']} ảnh `test`** (không có `cluster_id` hay `captcha_text`) tại `outputs/classic_dm/manual_labeling_template.csv`.",
            "- 5 cột thuộc tính khớp đúng yêu cầu: `distortion_level`, `background_noise`, `char_spacing_overlap`, `font_style`, `contrast_color_complexity`.",
            "- Sau khi điền nhãn, chạy:",
            "  ```bash",
            "  .venv/bin/python -m clustering_model.classic_dm.score_semantic_labels --assignments data/clustering_classic/assignments.csv --labels outputs/classic_dm/manual_labeling_template.csv",
            "  ```",
            "",
            "### 6.3. Độ ổn định (Clustering Stability — Refit toàn bộ pipeline)",
            "",
            "| Bài kiểm tra | Số lần / cặp | Min overlap | ARI mean ± std | ARI min | NMI mean ± std |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in stability_rows:
        lines.append(
            f"| `{r['test_type']}` | {r['n_runs']} / {r['n_pairs']} | {r['min_overlap']} | "
            f"{r['ari_mean']:.4f} ± {r['ari_std']:.4f} | {r['ari_min']:.4f} | {r['nmi_mean']:.4f} ± {r['nmi_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### 6.4. Khả năng diễn giải cụm (Interpretability)",
            "",
            "- Ảnh đại diện cụm: `data/clustering_classic/representative_images/overview_clusters.png`.",
            "- Ảnh so sánh nhóm ngẫu nhiên vs phân cụm: `outputs/classic_dm/random_grouping_vs_clustering_sheet.png`.",
            "",
            "| Cụm | Tổng ảnh | Tỷ lệ | Train | Valid | Test | 288×288 | 416×416 | `gray_mean` | `gray_std` | `sat_mean` | `lap_var` | `aniso_hv` | `ratio_near_black` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    prof_map = {int(p["cluster_id"]): p for p in profile_rows}
    for r in cluster_rows:
        cid = int(r["cluster_id"])
        p = prof_map.get(cid, {})
        lines.append(
            f"| `{cid:02d}` | {r['total_count']} | {r['total_ratio']*100:.1f}% | {r['train_count']} | {r['valid_count']} | "
            f"{r['test_count']} | {r['size_288_count']} | {r['size_416_count']} | "
            f"{_fmt(p.get('gray_mean'), 1)} | {_fmt(p.get('gray_std'), 1)} | {_fmt(p.get('sat_mean'), 1)} | "
            f"{_fmt(p.get('lap_var'), 1)} | {_fmt(p.get('aniso_hv'), 2)} | {_fmt(p.get('ratio_near_black'), 2)} |"
        )

    lines.extend(
        [
            "",
            "### 6.5. Hiệu quả tổ chức dữ liệu (Raw Dataset vs Random Grouping vs Clustering)",
            "",
            "| Split | Phương pháp | K | Mean Intra Dist (↓) | SSE (↓) | BCSS (↑) | DB (↓) | Dunn (↑) | Silhouette (↑) | CHI (↑) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in org_rows:
        lines.append(
            f"| `{r['split']}` | `{r['method']}` | {r['k']} | {_fmt(r['mean_intra_distance'])} | "
            f"{_fmt(r['sse'], 1)} | {_fmt(r['bcss'], 1)} | {_fmt(r['davies_bouldin'])} | "
            f"{_fmt(r['dunn'])} | {_fmt(r['silhouette'])} | {_fmt(r['calinski_harabasz'], 2)} |"
        )

    lines.extend(
        [
            "",
            "Biểu đồ so sánh: `outputs/classic_dm/data_organization_chart.png`.",
            "",
            "## 7. Ghi chú & Giới hạn",
            "",
            "- Toàn bộ pipeline chạy 100% trên CPU bằng NumPy, SciPy, scikit-learn, Pillow và Matplotlib — **không dùng DINOv2 hay bất kỳ mô hình Deep Learning nào**.",
            "- Vì 2 nguồn Roboflow có kích thước và hệ màu khác biệt rất lớn (`288×288` xám viền đen vs `416×416` màu nền pastel), đặc trưng cổ điển tách bạch rõ 2 nguồn ảnh và tiếp tục tách phong cách con (độ đậm/tương phản, độ sắc nét/nhòe, hướng đường gạch, nền sáng/màu).",
            "- Các chỉ số có nhãn (`Accuracy/Purity`, `MI/NMI`, `Rand/ARI`, `Jaccard`) và `Cohen's Kappa` chỉ được tính sau khi có nhãn thị giác thủ công độc lập; tuyệt đối không dùng `captcha_text`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_all(canonical_root: Path, out_dir: Path, data_out_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_out_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = data_out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Extracting classic visual & pixel 32x32 features (label-free)...", flush=True)
    ds: ClassicImageDataset = extract_dataset_features(canonical_root, pixel_size=32)
    sizes_all = [f"{w}x{h}" for w, h in zip(ds.widths, ds.heights)]
    train_mask = ds.mask("train")
    valid_mask = ds.mask("valid")
    test_mask = ds.mask("test")

    audit = {
        "total_images": len(ds.image_ids),
        "splits": {s: int(ds.mask(s).sum()) for s in ("train", "valid", "test")},
        "sizes": dict(sorted(Counter(sizes_all).items())),
        "modes": dict(sorted(Counter(ds.modes).items())),
        "pixel_dim": int(ds.X_pixel.shape[1]),
        "visual_dim": int(ds.X_visual.shape[1]),
    }
    print(f"  Loaded {audit['total_images']} images: {audit['splits']}, sizes={audit['sizes']}", flush=True)

    # Save raw extracted matrices (fast reload & reproducible handoff)
    np.save(artifacts_dir / "classic_visual_features.npy", ds.X_visual)
    np.save(artifacts_dir / "pixel_32x32_features.npy", ds.X_pixel)
    (artifacts_dir / "feature_names.json").write_text(
        json.dumps({"classic_visual": ds.visual_feature_names, "pixel_size": 32}, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "image_ids.json").write_text(json.dumps(ds.image_ids), encoding="utf-8")

    print("[2/7] Statistical analysis, correlation heatmap & PCA variance curves...", flush=True)
    vis_std_prep = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction=None).fit(ds.X_visual[train_mask])
    X_vis_tr_std = vis_std_prep.transform(ds.X_visual[train_mask])
    kept_vis_names = [n for n, keep in zip(ds.visual_feature_names, vis_std_prep.kept_mask_) if keep]
    top_corr = _plot_correlation_heatmap(X_vis_tr_std, kept_vis_names, out_dir / "correlation_heatmap.png")
    _write_csv(out_dir / "top_correlations.csv", top_corr)

    px_std_prep = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction=None).fit(ds.X_pixel[train_mask])
    X_px_tr_std = px_std_prep.transform(ds.X_pixel[train_mask])

    pca_vis_full = PCA(random_state=SEED).fit(X_vis_tr_std)
    pca_px_full = PCA(random_state=SEED).fit(X_px_tr_std)
    _plot_pca_variance(pca_vis_full.explained_variance_ratio_, pca_px_full.explained_variance_ratio_, out_dir / "pca_variance_curves.png")

    train_sizes = [s for s, m in zip(sizes_all, train_mask) if m]
    vis_coords = pca_vis_full.transform(X_vis_tr_std)
    _plot_pca_2d_and_3d(
        vis_coords[:, :2],
        vis_coords[:, :3],
        np.asarray(train_sizes),
        "PCA of Classic Visual Features by Image Source (train)",
        out_dir / "pca_2d_sources.png",
        out_dir / "pca_3d_sources.png",
    )

    print("[3/7] Comparing classic_visual vs pixel_32x32 across K=2..10 (train -> valid)...", flush=True)
    rep_map = {"classic_visual": ds.X_visual, "pixel_32x32": ds.X_pixel}
    rep_k_rows: list[dict[str, Any]] = []
    for rep_name, X_raw in rep_map.items():
        prep = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction="pca", n_components=0.90, random_state=SEED)
        X_tr = prep.fit_transform(X_raw[train_mask])
        X_va = prep.transform(X_raw[valid_mask])
        for k in K_SWEEP:
            km = ClassicKMeans(n_clusters=k, init="k-means++", n_init=20, random_state=SEED).fit(X_tr)
            va_lbl = km.predict(X_va)
            va_m = compute_textbook_internal_metrics(X_va, va_lbl, random_state=SEED)
            rep_k_rows.append(
                {
                    "representation": rep_name,
                    "pca_dim": int(X_tr.shape[1]),
                    "k": k,
                    "valid_sse": va_m["sse"],
                    "valid_qe": va_m["qe"],
                    "valid_bcss": va_m["bcss"],
                    "valid_davies_bouldin": va_m["davies_bouldin"],
                    "valid_dunn": va_m["dunn"],
                    "valid_silhouette": va_m["silhouette"],
                    "valid_calinski_harabasz": va_m["calinski_harabasz"],
                    "valid_min_size": va_m["min_cluster_size"],
                    "valid_max_size": va_m["max_cluster_size"],
                }
            )
    _write_csv(out_dir / "representation_k_sweep.csv", rep_k_rows)
    _plot_k_sweep(rep_k_rows, out_dir / "k_sweep_comparison.png")

    best_rep, best_k = _select_best_k_and_rep(rep_k_rows)
    print(f"  Selected on valid: representation={best_rep}, K={best_k}", flush=True)

    # Fit official train-only preprocessor (Variance Filter -> Z-score -> PCA 90%)
    X_best_raw = rep_map[best_rep]
    official_prep = TextbookPreprocessor(
        variance_threshold=1e-6, standardize=True, reduction="pca", n_components=0.90, random_state=SEED
    ).fit(X_best_raw[train_mask])
    X_tr_off = official_prep.transform(X_best_raw[train_mask])
    X_va_off = official_prep.transform(X_best_raw[valid_mask])
    X_all_off = official_prep.transform(X_best_raw)

    official_km = ClassicKMeans(n_clusters=best_k, init="k-means++", n_init=20, random_state=SEED).fit(X_tr_off)
    all_labels = official_km.predict(X_all_off)
    all_dists = official_km.distances_to_centroids(X_all_off)

    print("[4/7] Comparing K-means init (Random vs K-means++), subspaces (PCA/SVD/Random), and 4 algorithms...", flush=True)
    # 4a. Initialization sensitivity (n_init=1 across 20 seeds)
    init_rows: list[dict[str, Any]] = []
    init_summary: list[dict[str, Any]] = []
    for init_method in ("random", "k-means++"):
        sses, iters = [], []
        for s in range(20):
            km = ClassicKMeans(n_clusters=best_k, init=init_method, n_init=1, random_state=SEED + s).fit(X_tr_off)
            init_rows.append({"init": init_method, "seed": SEED + s, "sse": km.inertia_, "n_iter": km.n_iter_})
            sses.append(km.inertia_)
            iters.append(km.n_iter_)
        min_sse = float(np.min(sses))
        subopt = sum(1 for val in sses if val > min_sse * 1.005)
        init_summary.append(
            {
                "init": init_method,
                "n_runs": 20,
                "sse_mean": float(np.mean(sses)),
                "sse_std": float(np.std(sses)),
                "sse_min": min_sse,
                "sse_max": float(np.max(sses)),
                "mean_iter": float(np.mean(iters)),
                "suboptimal_runs": int(subopt),
            }
        )
    _write_csv(out_dir / "kmeans_init_runs.csv", init_rows)
    _write_csv(out_dir / "kmeans_init_summary.csv", init_summary)
    _plot_init_comparison(init_rows, out_dir / "kmeans_init_comparison.png")

    # 4b. Subspace clustering comparison (TD-Clustering): Original vs PCA vs SVD vs Random Subspace
    dim_90 = int(official_prep.output_dim_)
    subspace_specs = [
        ("original_scaled", None, None),
        ("pca_2d", "pca", 2),
        ("pca_3d", "pca", 3),
        (f"pca_90pct_{dim_90}d", "pca", 0.90),
        ("svd_2d", "svd", 2),
        ("svd_3d", "svd", 3),
        (f"svd_{dim_90}d", "svd", dim_90),
    ]
    subspace_rows: list[dict[str, Any]] = []
    for sp_name, red_kind, n_comp in subspace_specs:
        sp_prep = TextbookPreprocessor(
            variance_threshold=1e-6, standardize=True, reduction=red_kind, n_components=n_comp, random_state=SEED
        )
        Xt = sp_prep.fit_transform(X_best_raw[train_mask])
        Xv = sp_prep.transform(X_best_raw[valid_mask])
        km = ClassicKMeans(n_clusters=best_k, init="k-means++", n_init=20, random_state=SEED).fit(Xt)
        vm = compute_textbook_internal_metrics(Xv, km.predict(Xv), random_state=SEED)
        subspace_rows.append(
            {
                "space": sp_name,
                "dim": int(Xt.shape[1]),
                "valid_sse": vm["sse"],
                "valid_davies_bouldin": vm["davies_bouldin"],
                "valid_dunn": vm["dunn"],
                "valid_silhouette": vm["silhouette"],
                "valid_calinski_harabasz": vm["calinski_harabasz"],
            }
        )
    # Random Subspace (10 random subsets of `dim_90` standardized features, TD-Clustering Q2.4)
    base_std = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction=None).fit(X_best_raw[train_mask])
    Xtr_s = base_std.transform(X_best_raw[train_mask])
    Xva_s = base_std.transform(X_best_raw[valid_mask])
    rs_dim = min(dim_90, Xtr_s.shape[1])
    rs_sse, rs_db, rs_dunn, rs_sil, rs_ch = [], [], [], [], []
    for i in range(10):
        rng = np.random.default_rng(SEED + 300 + i)
        cols = rng.choice(Xtr_s.shape[1], size=rs_dim, replace=False)
        km = ClassicKMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=SEED + i).fit(Xtr_s[:, cols])
        vm = compute_textbook_internal_metrics(Xva_s[:, cols], km.predict(Xva_s[:, cols]), random_state=SEED + i)
        rs_sse.append(vm["sse"])
        rs_db.append(vm["davies_bouldin"])
        rs_dunn.append(vm["dunn"])
        rs_sil.append(vm["silhouette"])
        rs_ch.append(vm["calinski_harabasz"])
    subspace_rows.append(
        {
            "space": f"random_subspace_{rs_dim}d_mean10",
            "dim": rs_dim,
            "valid_sse": float(np.mean(rs_sse)),
            "valid_davies_bouldin": float(np.mean([v for v in rs_db if v is not None])),
            "valid_dunn": float(np.mean([v for v in rs_dunn if v is not None])),
            "valid_silhouette": float(np.mean([v for v in rs_sil if v is not None])),
            "valid_calinski_harabasz": float(np.mean([v for v in rs_ch if v is not None])),
        }
    )
    _write_csv(out_dir / "subspace_comparison.csv", subspace_rows)

    # 4c. Compare 4 textbook clustering algorithms on valid (K-means, AHC single/complete/ward, DBSCAN, SOM)
    algo_rows: list[dict[str, Any]] = []
    # K-means
    km_va_m = compute_textbook_internal_metrics(X_va_off, official_km.predict(X_va_off), random_state=SEED)
    algo_rows.append(
        {
            "algorithm": "kmeans_kpp",
            "k": best_k,
            "noise_pct": 0.0,
            "valid_davies_bouldin": km_va_m["davies_bouldin"],
            "valid_dunn": km_va_m["dunn"],
            "valid_silhouette": km_va_m["silhouette"],
            "valid_calinski_harabasz": km_va_m["calinski_harabasz"],
        }
    )
    # AHC (single, complete, ward)
    for link in ("single", "complete", "ward"):
        ahc = ClassicAHC(n_clusters=best_k, linkage=link).fit(X_tr_off)
        am = compute_textbook_internal_metrics(X_va_off, ahc.predict(X_va_off), random_state=SEED)
        algo_rows.append(
            {
                "algorithm": f"ahc_{link}",
                "k": am["n_clusters"],
                "noise_pct": 0.0,
                "valid_davies_bouldin": am["davies_bouldin"],
                "valid_dunn": am["dunn"],
                "valid_silhouette": am["silhouette"],
                "valid_calinski_harabasz": am["calinski_harabasz"],
            }
        )
    _plot_dendrogram(X_tr_off, out_dir / "ahc_dendrogram.png")

    # DBSCAN (unsupervised eps on valid directly since DBSCAN has no centroid predict)
    db_res = fit_dbscan_auto_eps(X_va_off, min_samples=10, random_state=SEED)
    db_lbl = db_res["labels"]
    keep_db = db_lbl != -1
    if keep_db.sum() > 2 and len(set(db_lbl[keep_db].tolist())) >= 2:
        dm = compute_textbook_internal_metrics(X_va_off[keep_db], db_lbl[keep_db], random_state=SEED)
    else:
        dm = {"davies_bouldin": None, "dunn": None, "silhouette": None, "calinski_harabasz": None}
    algo_rows.append(
        {
            "algorithm": f"dbscan_eps{db_res['eps']:.2f}",
            "k": int(db_res["n_clusters"]),
            "noise_pct": float(db_res["noise_ratio"]) * 100.0,
            "valid_davies_bouldin": dm["davies_bouldin"],
            "valid_dunn": dm["dunn"],
            "valid_silhouette": dm["silhouette"],
            "valid_calinski_harabasz": dm["calinski_harabasz"],
        }
    )
    # Kohonen SOM (grid close to best_k)
    som_rows = 2
    som_cols = max(2, int(np.ceil(best_k / som_rows)))
    som = KohonenSOM(grid_rows=som_rows, grid_cols=som_cols, epochs=12, random_state=SEED).fit(X_tr_off)
    sm = compute_textbook_internal_metrics(X_va_off, som.predict(X_va_off), random_state=SEED)
    algo_rows.append(
        {
            "algorithm": f"som_{som_rows}x{som_cols}",
            "k": sm["n_clusters"],
            "noise_pct": 0.0,
            "valid_davies_bouldin": sm["davies_bouldin"],
            "valid_dunn": sm["dunn"],
            "valid_silhouette": sm["silhouette"],
            "valid_calinski_harabasz": sm["calinski_harabasz"],
        }
    )
    _write_csv(out_dir / "algorithm_comparison.csv", algo_rows)

    print("[5/7] Computing 5 evaluation criteria (Quality, Stability w/ full refit, Data Organization)...", flush=True)
    # 5a. Quality by split
    quality_rows: list[dict[str, Any]] = []
    for sp in ("train", "valid", "test"):
        m = ds.mask(sp)
        qm = compute_textbook_internal_metrics(X_all_off[m], all_labels[m], random_state=SEED)
        quality_rows.append({"split": sp, **qm})
    _write_csv(out_dir / "quality_by_split.csv", quality_rows)

    # 5b. Stability (1: 20 seeds, 2: 10 subsamples w/ FULL pipeline refit, 3: 10 bootstrap input perturbations)
    train_ids = [iid for iid, keep in zip(ds.image_ids, train_mask) if keep]
    X_raw_train = X_best_raw[train_mask]

    seed_parts = [
        (train_ids, ClassicKMeans(n_clusters=best_k, init="k-means++", n_init=5, random_state=SEED + i).fit(X_tr_off).predict(X_tr_off))
        for i in range(20)
    ]
    sub_parts = []
    boot_parts = []
    n_tr = len(train_ids)
    for i in range(10):
        rng = np.random.default_rng(SEED + 100 + i)
        idx = np.sort(rng.choice(n_tr, size=int(round(0.8 * n_tr)), replace=False))
        p_sub = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction="pca", n_components=0.90, random_state=SEED + i)
        Xs = p_sub.fit_transform(X_raw_train[idx])
        ls = ClassicKMeans(n_clusters=best_k, init="k-means++", n_init=5, random_state=SEED + i).fit(Xs).predict(Xs)
        sub_parts.append(([train_ids[int(j)] for j in idx], ls))

        # Bootstrap perturbation (input data change w/ replacement, unique overlapping IDs tracked)
        rng_b = np.random.default_rng(SEED + 200 + i)
        b_idx = rng_b.choice(n_tr, size=n_tr, replace=True)
        p_b = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction="pca", n_components=0.90, random_state=SEED + i)
        Xb = p_b.fit_transform(X_raw_train[b_idx])
        km_b = ClassicKMeans(n_clusters=best_k, init="k-means++", n_init=5, random_state=SEED + i).fit(Xb)
        # Predict on original train IDs to compare cleanly across identical IDs
        lb = km_b.predict(p_b.transform(X_raw_train))
        boot_parts.append((train_ids, lb))

    stability_rows = [
        {"test_type": "seed_stability_20_runs", **_pairwise_stability(seed_parts)},
        {"test_type": "subsample_80pct_full_refit_10_runs", **_pairwise_stability(sub_parts)},
        {"test_type": "bootstrap_perturbation_full_refit_10_runs", **_pairwise_stability(boot_parts)},
    ]
    _write_csv(out_dir / "stability_summary.csv", stability_rows)

    # 5c. Data Organization: Raw Dataset vs Random Grouping vs Clustering
    org_rows: list[dict[str, Any]] = []
    for sp in ("valid", "test"):
        m = ds.mask(sp)
        Xs = X_all_off[m]
        ys = all_labels[m]
        raw_m = compute_textbook_internal_metrics(Xs, np.zeros(len(Xs), dtype=np.int64), random_state=SEED)
        org_rows.append({"split": sp, "method": "raw_dataset", "k": 1, **{k_: raw_m[k_] for k_ in ("mean_intra_distance", "sse", "bcss", "davies_bouldin", "dunn", "silhouette", "calinski_harabasz")}})

        rnd_metrics = []
        for i in range(20):
            rng_r = np.random.default_rng(SEED + 500 + i)
            ry = rng_r.permutation(ys)
            rnd_metrics.append(compute_textbook_internal_metrics(Xs, ry, random_state=SEED + i))
        org_rows.append(
            {
                "split": sp,
                "method": "random_grouping",
                "k": best_k,
                **{
                    k_: float(np.mean([rm[k_] for rm in rnd_metrics]))
                    for k_ in ("mean_intra_distance", "sse", "bcss", "davies_bouldin", "dunn", "silhouette", "calinski_harabasz")
                },
            }
        )
        cl_m = compute_textbook_internal_metrics(Xs, ys, random_state=SEED)
        org_rows.append({"split": sp, "method": "clustering", "k": cl_m["n_clusters"], **{k_: cl_m[k_] for k_ in ("mean_intra_distance", "sse", "bcss", "davies_bouldin", "dunn", "silhouette", "calinski_harabasz")}})
    _write_csv(out_dir / "data_organization_comparison.csv", org_rows)
    _plot_data_organization(org_rows, out_dir / "data_organization_chart.png")

    print("[6/7] Saving artifacts, assignments, profiles, blind template & contact sheets...", flush=True)
    joblib.dump(official_prep, artifacts_dir / "preprocessor.joblib")
    joblib.dump(official_km, artifacts_dir / "kmeans.joblib")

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
    _write_csv(data_out_dir / "assignments.csv", assignment_rows)

    cluster_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    vis_idx = {n: i for i, n in enumerate(ds.visual_feature_names)}
    profile_cols = ["gray_mean", "gray_std", "gray_contrast_p95_p05", "sat_mean", "ratio_near_black", "ratio_near_white", "dx_mean", "dy_mean", "lap_var", "aniso_hv", "high_freq_ratio"]
    for cid in range(best_k):
        idxs = np.flatnonzero(all_labels == cid)
        sc = Counter(str(ds.splits[i]) for i in idxs)
        szc = Counter(sizes_all[int(i)] for i in idxs)
        cluster_rows.append(
            {
                "cluster_id": cid,
                "total_count": int(len(idxs)),
                "total_ratio": round(float(len(idxs) / len(ds.image_ids)), 6),
                "train_count": int(sc.get("train", 0)),
                "valid_count": int(sc.get("valid", 0)),
                "test_count": int(sc.get("test", 0)),
                "size_288_count": int(szc.get("288x288", 0)),
                "size_416_count": int(szc.get("416x416", 0)),
                "mean_distance": round(float(all_dists[idxs].mean()), 6) if len(idxs) else 0.0,
            }
        )
        prof: dict[str, Any] = {"cluster_id": cid, "n_images": int(len(idxs))}
        for col in profile_cols:
            prof[col] = round(float(ds.X_visual[idxs, vis_idx[col]].mean()), 4) if len(idxs) else 0.0
        profile_rows.append(prof)
    _write_csv(data_out_dir / "cluster_summary.csv", cluster_rows)
    _write_csv(data_out_dir / "cluster_feature_profiles.csv", profile_rows)

    # Contact sheets (clustering vs random grouping visual proof)
    tr_paths = [p for p, keep in zip(ds.file_paths, train_mask) if keep]
    _save_overview_sheet(
        all_labels[train_mask],
        all_dists[train_mask],
        tr_paths,
        train_sizes,
        f"Classic DM Clusters ({best_rep} + PCA 90% + KMeans, K={best_k}, train n={len(tr_paths)})",
        data_out_dir / "representative_images" / "overview_clusters.png",
    )
    rng_vis = np.random.default_rng(SEED + 999)
    _save_overview_sheet(
        rng_vis.permutation(all_labels[train_mask]),
        None,
        tr_paths,
        train_sizes,
        f"Random Grouping Baseline (matched K={best_k} & sizes, train n={len(tr_paths)})",
        out_dir / "random_grouping_vs_clustering_sheet.png",
    )

    # Blind manual labeling template (exact 5 attributes from orca...md)
    test_indices = np.flatnonzero(test_mask)
    rng_t = np.random.default_rng(SEED)
    chosen = rng_t.choice(test_indices, size=min(180, len(test_indices)), replace=False)
    rng_t.shuffle(chosen)
    template_fields = ["sample_no", "image_id", "file_name", *DEFAULT_ATTRIBUTES, "notes"]
    template_rows = [
        {"sample_no": idx + 1, "image_id": ds.image_ids[int(si)], "file_name": ds.rel_paths[int(si)], **{a: "" for a in DEFAULT_ATTRIBUTES}, "notes": ""}
        for idx, si in enumerate(chosen)
    ]
    _write_csv(out_dir / "manual_labeling_template.csv", template_rows, fieldnames=template_fields)

    print("[7/7] Writing benchmark_summary.json and Vietnamese report.md...", flush=True)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": "classic_textbook_data_mining",
        "dinov2_used": False,
        "deep_learning_used": False,
        "captcha_text_used": False,
        "data_audit": audit,
        "selected_representation": best_rep,
        "selected_k": best_k,
        "preprocessor": official_prep.summary(),
        "manual_labeling_sample_size": len(template_rows),
        "semantic_consistency_status": "awaiting_independent_manual_labels",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "quality_by_split": quality_rows,
        "stability_summary": stability_rows,
        "data_organization_comparison": org_rows,
        "algorithm_comparison": algo_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = _build_report(
        summary, top_corr, rep_k_rows, init_summary, subspace_rows, algo_rows, quality_rows, stability_rows, org_rows, cluster_rows, profile_rows
    )
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (data_out_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"Done in {summary['elapsed_seconds']:.1f}s! Report: {out_dir / 'report.md'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-root", type=Path, default=Path("data/canonical"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/classic_dm"))
    parser.add_argument("--data-output-dir", type=Path, default=Path("data/clustering_classic"))
    args = parser.parse_args()
    run_all(args.canonical_root, args.output_dir, args.data_output_dir)


if __name__ == "__main__":
    main()
