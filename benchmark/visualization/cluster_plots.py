"""Headless matplotlib charts and cluster overview contact sheets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    output_path: str | Path,
) -> None:
    """Plot cumulative explained variance with 80%, 90%, and 95% reference lines."""
    ratios = np.asarray(explained_variance_ratio, dtype=np.float64)
    cumulative = np.cumsum(ratios)
    dims = np.arange(1, len(cumulative) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(dims, cumulative * 100.0, linewidth=2.0, color="#1f77b4", label="Cumulative variance")
    for threshold, color in ((0.80, "#2ca02c"), (0.90, "#ff7f0e"), (0.95, "#d62728")):
        ax.axhline(threshold * 100.0, linestyle="--", linewidth=1.1, color=color, alpha=0.8)
        hits = np.flatnonzero(cumulative >= threshold)
        if len(hits) > 0:
            k_dim = int(hits[0] + 1)
            ax.scatter([k_dim], [cumulative[k_dim - 1] * 100.0], color=color, zorder=5)
            ax.annotate(
                f"{int(threshold * 100)}%: {k_dim} dims",
                xy=(k_dim, cumulative[k_dim - 1] * 100.0),
                xytext=(8, -14),
                textcoords="offset points",
                fontsize=9,
                color=color,
            )

    ax.set_title("PCA Cumulative Explained Variance (train embeddings)")
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Explained variance (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_k_sweep(
    rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    split_label: str = "valid",
    title: str | None = None,
) -> None:
    """Plot Silhouette, Davies-Bouldin, and Calinski-Harabasz vs K across configs."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["config"])].append(row)

    metrics = (
        (f"{split_label}_silhouette", "Silhouette (higher is better)"),
        (f"{split_label}_davies_bouldin", "Davies-Bouldin (lower is better)"),
        (f"{split_label}_calinski_harabasz", "Calinski-Harabasz (higher is better)"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (key, ylabel) in zip(axes, metrics):
        for config_name, config_rows in sorted(grouped.items()):
            ordered = sorted(config_rows, key=lambda item: int(item["k"]))
            xs = [int(item["k"]) for item in ordered if item.get(key) is not None]
            ys = [float(item[key]) for item in ordered if item.get(key) is not None]
            if not xs:
                continue
            linestyle = "--" if config_name.startswith("agg_") else "-"
            marker = "s" if config_name.startswith("agg_") else "o"
            ax.plot(xs, ys, linestyle=linestyle, marker=marker, markersize=4.5, linewidth=1.6, label=config_name)
        ax.set_xlabel("K (number of clusters)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" (")[0])
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=min(4, len(labels)), fontsize=8.5)
    fig.suptitle(title or f"Clustering quality sweep on {split_label} split", y=1.10, fontsize=12)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca_2d(
    X_2d: np.ndarray,
    labels: np.ndarray,
    title: str,
    output_path: str | Path,
    *,
    label_names: Mapping[Any, str] | None = None,
) -> None:
    """Scatter plot of 2D PCA projection colored by cluster or source group."""
    coords = np.asarray(X_2d, dtype=np.float32)
    label_array = np.asarray(labels)
    unique_labels = sorted(set(label_array.tolist()), key=lambda value: str(value))
    cmap = plt.get_cmap("tab20" if len(unique_labels) > 10 else "tab10")

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for idx, label in enumerate(unique_labels):
        mask = label_array == label
        display = label_names.get(label, str(label)) if label_names else f"Cluster {label}"
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=10,
            alpha=0.55,
            color=cmap(idx % cmap.N),
            label=f"{display} (n={int(mask.sum())})",
            edgecolors="none",
        )
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5, markerscale=2.0)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _render_thumbnail(path: Path, thumb_size: tuple[int, int], border_color: tuple[int, int, int]) -> Image.Image:
    pad = 4
    inner_w = max(8, thumb_size[0] - 2 * pad)
    inner_h = max(8, thumb_size[1] - 2 * pad)
    canvas = Image.new("RGB", thumb_size, border_color)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.contain(rgb, (inner_w, inner_h), Image.Resampling.LANCZOS)
    offset_x = pad + (inner_w - fitted.width) // 2
    offset_y = pad + (inner_h - fitted.height) // 2
    canvas.paste(fitted, (offset_x, offset_y))
    return canvas


def save_cluster_overview_sheet(
    cluster_images: Mapping[int, tuple[Sequence[Path], Sequence[Path], int, str]],
    title: str,
    output_path: str | Path,
    *,
    thumb_size: tuple[int, int] = (128, 128),
) -> None:
    """Save a contact sheet showing nearest-to-centroid and random samples per cluster."""
    ordered_ids = sorted(cluster_images.keys())
    if not ordered_ids:
        raise ValueError("cluster_images must not be empty")

    n_nearest = max(len(cluster_images[cid][0]) for cid in ordered_ids)
    n_random = max(len(cluster_images[cid][1]) for cid in ordered_ids)
    cell_w, cell_h = thumb_size
    gap = 6
    section_gap = 18
    label_w = 240
    header_h = 56
    margin = 16

    content_w = label_w + n_nearest * (cell_w + gap) + section_gap + n_random * (cell_w + gap)
    total_w = margin * 2 + content_w
    total_h = margin * 2 + header_h + len(ordered_ids) * (cell_h + gap)

    sheet = Image.new("RGB", (total_w, total_h), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)

    nearest_border = (86, 160, 224)
    random_border = (238, 162, 82)

    safe_title = title.replace("\u2014", "-").replace("\u2013", "-")
    draw.text((margin, margin), safe_title, fill=(25, 25, 30))
    draw.text(
        (margin, margin + 22),
        "Blue border: nearest to centroid | Orange border: random samples | No captcha_text used",
        fill=(80, 86, 96),
    )

    x_nearest_start = margin + label_w
    x_random_start = x_nearest_start + n_nearest * (cell_w + gap) + section_gap
    draw.text((x_nearest_start, margin + 40), "Nearest to centroid", fill=(36, 96, 152))
    draw.text((x_random_start, margin + 40), "Random samples", fill=(176, 102, 24))

    y = margin + header_h
    for cluster_id in ordered_ids:
        nearest_paths, random_paths, cluster_size, size_breakdown = cluster_images[cluster_id]
        draw.text((margin, y + 28), f"Cluster {cluster_id}", fill=(20, 20, 25))
        draw.text((margin, y + 50), f"n = {cluster_size}", fill=(55, 60, 70))
        draw.text((margin, y + 72), size_breakdown, fill=(85, 90, 100))

        for idx, path in enumerate(nearest_paths):
            thumb = _render_thumbnail(Path(path), thumb_size, nearest_border)
            sheet.paste(thumb, (x_nearest_start + idx * (cell_w + gap), y))
        for idx, path in enumerate(random_paths):
            thumb = _render_thumbnail(Path(path), thumb_size, random_border)
            sheet.paste(thumb, (x_random_start + idx * (cell_w + gap), y))
        y += cell_h + gap

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def save_single_cluster_sheet(
    cluster_id: int,
    nearest_paths: Sequence[Path],
    random_paths: Sequence[Path],
    cluster_size: int,
    size_breakdown: str,
    output_path: str | Path,
    *,
    thumb_size: tuple[int, int] = (128, 128),
) -> None:
    """Save a detailed contact sheet for one cluster (nearest rows + random row)."""
    nearest_list = list(nearest_paths)
    random_list = list(random_paths)
    cols = max(6, len(random_list))
    nearest_cols = min(cols, max(1, (len(nearest_list) + 1) // 2)) if len(nearest_list) > cols else cols
    nearest_rows = (len(nearest_list) + nearest_cols - 1) // nearest_cols if nearest_list else 0
    random_rows = (len(random_list) + cols - 1) // cols if random_list else 0

    cell_w, cell_h = thumb_size
    gap = 6
    margin = 16
    header_h = 56
    section_label_h = 20

    grid_cols = max(nearest_cols, cols)
    total_w = margin * 2 + grid_cols * (cell_w + gap)
    total_h = (
        margin * 2
        + header_h
        + (section_label_h + nearest_rows * (cell_h + gap) + 10 if nearest_rows else 0)
        + (section_label_h + random_rows * (cell_h + gap) if random_rows else 0)
    )

    sheet = Image.new("RGB", (total_w, total_h), (250, 250, 252))
    draw = ImageDraw.Draw(sheet)
    nearest_border = (86, 160, 224)
    random_border = (238, 162, 82)

    draw.text(
        (margin, margin),
        f"Cluster {cluster_id:02d} - n = {cluster_size} ({size_breakdown})",
        fill=(20, 20, 25),
    )
    draw.text(
        (margin, margin + 22),
        "Blue border: nearest to centroid | Orange border: random samples | No captcha_text used",
        fill=(80, 86, 96),
    )

    y = margin + header_h
    if nearest_list:
        draw.text((margin, y), f"Nearest to centroid ({len(nearest_list)})", fill=(36, 96, 152))
        y += section_label_h
        for idx, path in enumerate(nearest_list):
            row_i, col_i = divmod(idx, nearest_cols)
            thumb = _render_thumbnail(Path(path), thumb_size, nearest_border)
            sheet.paste(thumb, (margin + col_i * (cell_w + gap), y + row_i * (cell_h + gap)))
        y += nearest_rows * (cell_h + gap) + 10

    if random_list:
        draw.text((margin, y), f"Random samples ({len(random_list)})", fill=(176, 102, 24))
        y += section_label_h
        for idx, path in enumerate(random_list):
            row_i, col_i = divmod(idx, cols)
            thumb = _render_thumbnail(Path(path), thumb_size, random_border)
            sheet.paste(thumb, (margin + col_i * (cell_w + gap), y + row_i * (cell_h + gap)))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def plot_data_organization_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> None:
    """Bar chart comparing Clustering vs Random Grouping on valid and test splits."""
    filtered = [row for row in rows if row.get("method") in {"clustering", "random_grouping"}]
    splits = [split for split in ("valid", "test") if any(r["split"] == split for r in filtered)]
    if not splits:
        return

    metric_specs = (
        ("silhouette", "Silhouette\n(higher is better)"),
        ("davies_bouldin", "Davies-Bouldin\n(lower is better)"),
        ("calinski_harabasz", "Calinski-Harabasz\n(higher is better)"),
    )
    row_map = {(str(r["split"]), str(r["method"])): r for r in filtered}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    x = np.arange(len(splits))
    width = 0.34

    for ax, (metric_key, ylabel) in zip(axes, metric_specs):
        cluster_vals = [float(row_map[(s, "clustering")][metric_key]) for s in splits]
        random_vals = [float(row_map[(s, "random_grouping")][metric_key]) for s in splits]
        std_key = f"{metric_key}_std"
        random_errs = [
            float(row_map[(s, "random_grouping")].get(std_key) or 0.0) for s in splits
        ]

        b1 = ax.bar(x - width / 2, cluster_vals, width, label="Clustering (KMeans K=6)", color="#1f77b4")
        b2 = ax.bar(
            x + width / 2,
            random_vals,
            width,
            yerr=random_errs,
            capsize=4,
            label="Random Grouping (same sizes)",
            color="#ff7f0e",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split("\n")[0])
        ax.axhline(0.0, color="#444444", linewidth=0.7, alpha=0.6)
        ax.grid(True, axis="y", alpha=0.3)

        for bar in list(b1) + list(b2):
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            offset = 3 if val >= 0 else -3
            ax.annotate(
                f"{val:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=9)
    fig.suptitle("Data Organization: Clustering vs Random Grouping (matched cluster sizes)", y=1.10, fontsize=11.5)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
