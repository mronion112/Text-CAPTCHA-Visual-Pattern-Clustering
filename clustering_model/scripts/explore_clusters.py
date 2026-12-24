"""Explore feature preprocessing, PCA, algorithms, and K on train/valid splits.

Strictly label-free: never reads captcha_text or ground-truth CSV files.
Test split is intentionally untouched during exploration and K selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from benchmark.metrics.clustering_metrics import (
    compute_cluster_quality,
    compute_seed_stability,
    compute_subsample_stability,
    generate_random_grouping,
)
from benchmark.visualization.cluster_plots import (
    plot_k_sweep,
    plot_pca_2d,
    plot_pca_variance,
    save_cluster_overview_sheet,
)
from clustering_model.algorithms.clusterers import (
    AgglomerativeCentroidClusterer,
    KMeansClusterer,
)
from clustering_model.dimensionality_reduction.pca import FeatureReducer
from clustering_model.encoder.canonical_embeddings import load_canonical_embeddings


FEATURE_CONFIGS: dict[str, dict[str, Any]] = {
    "raw_384": {"l2_normalize_input": False, "n_components": None},
    "l2_384": {"l2_normalize_input": True, "n_components": None},
    "l2_pca95": {"l2_normalize_input": True, "n_components": 0.95},
    "l2_pca90": {"l2_normalize_input": True, "n_components": 0.90},
    "l2_pca50": {"l2_normalize_input": True, "n_components": 50},
    "raw_pca95": {"l2_normalize_input": False, "n_components": 0.95},
}

DEFAULT_K_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
STABILITY_TARGET_K = [2, 3, 4, 5, 6, 7, 8, 10]
OVERVIEW_TARGET_K = [2, 3, 4, 5, 6, 8]
PCA_2D_TARGET_K = [2, 3, 4, 5, 6]
PRIMARY_CONFIG = "l2_pca95"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("data/clustering/artifacts/dinov2_vits14_cls.npy"),
    )
    parser.add_argument("--canonical-root", type=Path, default=Path("data/canonical"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/exploration"))
    parser.add_argument("--k-values", type=int, nargs="+", default=DEFAULT_K_VALUES)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _read_image_sizes(paths: list[Path]) -> list[str]:
    sizes: list[str] = []
    for path in paths:
        with Image.open(path) as img:
            sizes.append(f"{img.width}x{img.height}")
    return sizes


def _size_breakdown_label(sizes: list[str]) -> str:
    if not sizes:
        return "empty"
    counts = Counter(sizes)
    parts = [f"{dim.split('x')[0]}: {count / len(sizes) * 100:.0f}%" for dim, count in sorted(counts.items())]
    return " | ".join(parts)


def _source_composition(labels: np.ndarray, size_tags: list[str]) -> dict[str, dict[str, Any]]:
    composition: dict[str, dict[str, Any]] = {}
    for cid in sorted(set(labels.tolist())):
        idxs = np.flatnonzero(labels == cid)
        counts = Counter(size_tags[int(i)] for i in idxs)
        composition[str(int(cid))] = {
            "count": int(len(idxs)),
            "sizes": {dim: int(cnt) for dim, cnt in sorted(counts.items())},
        }
    return composition


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_contact_sheet(
    labels: np.ndarray,
    distances: np.ndarray,
    file_paths: list[Path],
    size_tags: list[str],
    seed: int,
    n_nearest: int = 6,
    n_random: int = 4,
) -> dict[int, tuple[list[Path], list[Path], int, str]]:
    rng = np.random.default_rng(seed)
    cluster_images: dict[int, tuple[list[Path], list[Path], int, str]] = {}
    for cid in sorted(set(labels.tolist())):
        idxs = np.flatnonzero(labels == cid)
        nearest_order = idxs[np.argsort(distances[idxs])]
        nearest_paths = [file_paths[int(i)] for i in nearest_order[:n_nearest]]

        remaining = nearest_order[n_nearest:]
        pool = remaining if len(remaining) >= n_random else idxs
        chosen = rng.choice(pool, size=min(n_random, len(pool)), replace=False)
        random_paths = [file_paths[int(i)] for i in chosen]

        cluster_sizes = [size_tags[int(i)] for i in idxs]
        cluster_images[int(cid)] = (
            nearest_paths,
            random_paths,
            int(len(idxs)),
            _size_breakdown_label(cluster_sizes),
        )
    return cluster_images


def _fmt(value: float | None) -> str:
    return "n/a" if value is None or np.isnan(value) else f"{value:.4f}"


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = out_dir / "contact_sheets"
    contact_dir.mkdir(parents=True, exist_ok=True)

    print("Loading canonical embeddings (label-free)...", flush=True)
    dataset = load_canonical_embeddings(args.embeddings, args.canonical_root)
    train = dataset.subset("train")
    valid = dataset.subset("valid")
    # Note: test split is deliberately untouched during exploration and K selection.
    print(f"Loaded train={len(train.image_ids)}, valid={len(valid.image_ids)} (test held out)", flush=True)

    train_sizes = _read_image_sizes(train.file_paths)
    valid_sizes = _read_image_sizes(valid.file_paths)
    print(f"Train image sizes: {dict(sorted(Counter(train_sizes).items()))}", flush=True)
    print(f"Valid image sizes: {dict(sorted(Counter(valid_sizes).items()))}", flush=True)

    # Fit PCA variance curve on L2-normalized train embeddings for diagnostics.
    l2_full_reducer = FeatureReducer(l2_normalize_input=True, n_components=None, random_state=args.seed)
    X_train_l2_ref = l2_full_reducer.fit_transform(train.embeddings)
    X_valid_l2_ref = l2_full_reducer.transform(valid.embeddings)

    pca_full = PCA(random_state=args.seed).fit(X_train_l2_ref)
    plot_pca_variance(pca_full.explained_variance_ratio_, out_dir / "pca_variance_curve.png")
    pca_2d_coords = pca_full.transform(X_train_l2_ref)[:, :2]
    plot_pca_2d(
        pca_2d_coords,
        np.asarray(train_sizes),
        "PCA 2D of L2-normalized DINOv2 train embeddings by image size",
        out_dir / "pca_2d_sources.png",
        label_names={size: size for size in sorted(set(train_sizes))},
    )

    cumulative_var = np.cumsum(pca_full.explained_variance_ratio_)
    pca_dims_summary = {
        str(int(thresh * 100)): int(np.flatnonzero(cumulative_var >= thresh)[0] + 1)
        for thresh in (0.80, 0.90, 0.95, 0.99)
    }
    print(f"PCA dims on L2 train embeddings: {pca_dims_summary}", flush=True)

    # Fit all feature reducers on train only.
    reduced_features: dict[str, tuple[FeatureReducer, np.ndarray, np.ndarray]] = {}
    for name, cfg in FEATURE_CONFIGS.items():
        reducer = FeatureReducer(
            l2_normalize_input=cfg["l2_normalize_input"],
            n_components=cfg["n_components"],
            whiten=False,
            random_state=args.seed,
        )
        X_tr = reducer.fit_transform(train.embeddings)
        X_va = reducer.transform(valid.embeddings)
        reduced_features[name] = (reducer, X_tr, X_va)
        print(f"  Feature {name}: dim {reducer.input_dim_} -> {reducer.output_dim_}", flush=True)

    k_values = sorted(set(args.k_values))
    sweep_rows: list[dict[str, Any]] = []
    primary_labels_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    l2_384_labels_by_k: dict[int, np.ndarray] = {}

    print("Running KMeans sweep across 6 feature configs...", flush=True)
    for config_name, (reducer, X_tr, X_va) in reduced_features.items():
        for k in k_values:
            model = KMeansClusterer(n_clusters=k, random_state=args.seed, n_init=20, max_iter=300)
            model.fit(X_tr)
            tr_labels = model.predict(X_tr)
            va_labels = model.predict(X_va)

            tr_q = compute_cluster_quality(X_tr, tr_labels)
            va_q = compute_cluster_quality(X_va, va_labels)
            va_ref_q = compute_cluster_quality(X_valid_l2_ref, va_labels)

            sweep_rows.append(
                {
                    "config": config_name,
                    "algorithm": "kmeans",
                    "feature_dim": reducer.output_dim_,
                    "k": k,
                    "train_silhouette": tr_q["silhouette"],
                    "train_davies_bouldin": tr_q["davies_bouldin"],
                    "train_calinski_harabasz": tr_q["calinski_harabasz"],
                    "train_min_size": tr_q["min_cluster_size"],
                    "train_max_size": tr_q["max_cluster_size"],
                    "valid_silhouette": va_q["silhouette"],
                    "valid_davies_bouldin": va_q["davies_bouldin"],
                    "valid_calinski_harabasz": va_q["calinski_harabasz"],
                    "valid_ref_l2_384_silhouette": va_ref_q["silhouette"],
                    "valid_min_size": va_q["min_cluster_size"],
                    "valid_max_size": va_q["max_cluster_size"],
                }
            )
            if config_name == PRIMARY_CONFIG:
                tr_dists = model.distances_to_centroids(X_tr)
                primary_labels_by_k[k] = (tr_labels, tr_dists, va_labels)
            elif config_name == "l2_384":
                l2_384_labels_by_k[k] = tr_labels

    print("Running Agglomerative (Ward) comparison on l2_pca95 and l2_384...", flush=True)
    agg_ari_vs_kmeans: dict[str, dict[str, float]] = {}
    for base_name in ("l2_pca95", "l2_384"):
        reducer, X_tr, X_va = reduced_features[base_name]
        config_name = f"agg_{base_name}"
        agg_ari_vs_kmeans[config_name] = {}
        for k in k_values:
            model = AgglomerativeCentroidClusterer(n_clusters=k, linkage="ward")
            model.fit(X_tr)
            tr_labels = model.train_labels_
            assert tr_labels is not None
            va_labels = model.predict(X_va)

            tr_q = compute_cluster_quality(X_tr, tr_labels)
            va_q = compute_cluster_quality(X_va, va_labels)
            va_ref_q = compute_cluster_quality(X_valid_l2_ref, va_labels)

            sweep_rows.append(
                {
                    "config": config_name,
                    "algorithm": "agglomerative_ward",
                    "feature_dim": reducer.output_dim_,
                    "k": k,
                    "train_silhouette": tr_q["silhouette"],
                    "train_davies_bouldin": tr_q["davies_bouldin"],
                    "train_calinski_harabasz": tr_q["calinski_harabasz"],
                    "train_min_size": tr_q["min_cluster_size"],
                    "train_max_size": tr_q["max_cluster_size"],
                    "valid_silhouette": va_q["silhouette"],
                    "valid_davies_bouldin": va_q["davies_bouldin"],
                    "valid_calinski_harabasz": va_q["calinski_harabasz"],
                    "valid_ref_l2_384_silhouette": va_ref_q["silhouette"],
                    "valid_min_size": va_q["min_cluster_size"],
                    "valid_max_size": va_q["max_cluster_size"],
                }
            )
            ref_kmeans = primary_labels_by_k[k][0] if base_name == PRIMARY_CONFIG else l2_384_labels_by_k[k]
            agg_ari_vs_kmeans[config_name][str(k)] = float(adjusted_rand_score(ref_kmeans, tr_labels))

    _write_csv(out_dir / "sweep_results.csv", sweep_rows)
    plot_k_sweep(sweep_rows, out_dir / "k_sweep_valid.png", split_label="valid")
    plot_k_sweep(sweep_rows, out_dir / "k_sweep_train.png", split_label="train")

    # Agreement between l2_pca95 and l2_384 KMeans assignments on train.
    pca_vs_full_ari = {
        str(k): float(adjusted_rand_score(primary_labels_by_k[k][0], l2_384_labels_by_k[k]))
        for k in k_values
        if k in primary_labels_by_k and k in l2_384_labels_by_k
    }

    # Stability (10 seeds + 5 subsamples at 80%) and Random Grouping baseline (5 seeds).
    print("Computing seed/subsample stability and Random Grouping baselines...", flush=True)
    seed_list = [args.seed + i for i in range(10)]
    subsample_seeds = [args.seed + 100 + i for i in range(5)]
    random_seeds = [args.seed + 200 + i for i in range(5)]
    stability_k = [k for k in STABILITY_TARGET_K if k in k_values]

    stability_rows: list[dict[str, Any]] = []
    random_rows: list[dict[str, Any]] = []
    for config_name in ("l2_pca95", "l2_384"):
        _, X_tr, X_va = reduced_features[config_name]
        for k in stability_k:
            def _fit_pred(X_in: np.ndarray, run_seed: int, n_clusters: int = k) -> np.ndarray:
                km = KMeansClusterer(n_clusters=n_clusters, random_state=run_seed, n_init=5, max_iter=300)
                return km.fit(X_in).predict(X_in)

            seed_stats = compute_seed_stability(X_tr, _fit_pred, seed_list)
            sub_stats = compute_subsample_stability(
                X_tr, train.image_ids, _fit_pred, subsample_seeds, subsample_ratio=0.8
            )
            stability_rows.append(
                {
                    "config": config_name,
                    "k": k,
                    "seed_ari_mean": seed_stats["ari_mean"],
                    "seed_ari_std": seed_stats["ari_std"],
                    "seed_ari_min": seed_stats["ari_min"],
                    "seed_nmi_mean": seed_stats["nmi_mean"],
                    "seed_nmi_std": seed_stats["nmi_std"],
                    "subsample_ari_mean": sub_stats["ari_mean"],
                    "subsample_ari_std": sub_stats["ari_std"],
                    "subsample_ari_min": sub_stats["ari_min"],
                    "subsample_nmi_mean": sub_stats["nmi_mean"],
                    "subsample_nmi_std": sub_stats["nmi_std"],
                    "subsample_min_overlap": sub_stats["min_overlap"],
                }
            )

            # Random Grouping baseline on valid with exact same cluster sizes.
            km_main = KMeansClusterer(n_clusters=k, random_state=args.seed, n_init=20, max_iter=300).fit(X_tr)
            va_labels = km_main.predict(X_va)
            va_q = compute_cluster_quality(X_va, va_labels)

            rand_sils, rand_dbs, rand_chs = [], [], []
            for rseed in random_seeds:
                rlabels = generate_random_grouping(va_labels, rseed)
                rq = compute_cluster_quality(X_va, rlabels)
                rand_sils.append(rq["silhouette"])
                rand_dbs.append(rq["davies_bouldin"])
                rand_chs.append(rq["calinski_harabasz"])
            random_rows.append(
                {
                    "config": config_name,
                    "k": k,
                    "cluster_valid_silhouette": va_q["silhouette"],
                    "random_valid_silhouette_mean": float(np.mean(rand_sils)),
                    "random_valid_silhouette_std": float(np.std(rand_sils)),
                    "cluster_valid_davies_bouldin": va_q["davies_bouldin"],
                    "random_valid_davies_bouldin_mean": float(np.mean(rand_dbs)),
                    "cluster_valid_calinski_harabasz": va_q["calinski_harabasz"],
                    "random_valid_calinski_harabasz_mean": float(np.mean(rand_chs)),
                }
            )

    _write_csv(out_dir / "stability_results.csv", stability_rows)
    _write_csv(out_dir / "random_baseline_comparison.csv", random_rows)

    # Generate 2D PCA cluster scatter plots and contact sheets for primary config.
    print("Rendering 2D PCA plots and contact sheets for l2_pca95...", flush=True)
    for k in PCA_2D_TARGET_K:
        if k in primary_labels_by_k:
            tr_labels = primary_labels_by_k[k][0]
            plot_pca_2d(
                pca_2d_coords,
                tr_labels,
                f"PCA 2D — KMeans ({PRIMARY_CONFIG}, K={k}, train n={len(tr_labels)})",
                out_dir / f"pca_2d_k{k}.png",
            )

    compositions: dict[str, dict[str, Any]] = {}
    for k in OVERVIEW_TARGET_K:
        if k not in primary_labels_by_k:
            continue
        tr_labels, tr_dists, va_labels = primary_labels_by_k[k]
        sheet_data = _build_contact_sheet(
            tr_labels, tr_dists, train.file_paths, train_sizes, seed=args.seed + k
        )
        save_cluster_overview_sheet(
            sheet_data,
            f"Cluster Overview — KMeans ({PRIMARY_CONFIG}, K={k}, train n={len(tr_labels)})",
            contact_dir / f"overview_k{k}.png",
        )
        compositions[str(k)] = {
            "train": _source_composition(tr_labels, train_sizes),
            "valid": _source_composition(va_labels, valid_sizes),
        }

    diagnostics = {
        "embeddings": str(args.embeddings),
        "canonical_root": str(args.canonical_root),
        "seed": args.seed,
        "train_count": len(train.image_ids),
        "valid_count": len(valid.image_ids),
        "test_held_out": True,
        "train_image_sizes": dict(sorted(Counter(train_sizes).items())),
        "valid_image_sizes": dict(sorted(Counter(valid_sizes).items())),
        "pca_dims_l2_train": pca_dims_summary,
        "feature_configs": {
            name: reducer.summary() for name, (reducer, _, _) in reduced_features.items()
        },
        "kmeans_l2_pca95_vs_l2_384_train_ari": pca_vs_full_ari,
        "agglomerative_vs_kmeans_train_ari": agg_ari_vs_kmeans,
        "source_composition_l2_pca95": compositions,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (out_dir / "cluster_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )

    # Concise stdout summary.
    print("\n=== SUMMARY: KMeans l2_pca95 (train -> valid) ===", flush=True)
    print(f"{'K':>3} | {'Tr Sil':>7} | {'Va Sil':>7} | {'Va DB':>7} | {'Va CH':>8} | {'Seed ARI':>8} | {'Sub ARI':>8} | {'Va Sizes'}", flush=True)
    stab_map = {(r["config"], r["k"]): r for r in stability_rows}
    for row in sweep_rows:
        if row["config"] != PRIMARY_CONFIG:
            continue
        k = int(row["k"])
        st = stab_map.get((PRIMARY_CONFIG, k))
        seed_ari = _fmt(st["seed_ari_mean"]) if st else "n/a"
        sub_ari = _fmt(st["subsample_ari_mean"]) if st else "n/a"
        print(
            f"{k:>3} | {_fmt(row['train_silhouette']):>7} | {_fmt(row['valid_silhouette']):>7} | "
            f"{_fmt(row['valid_davies_bouldin']):>7} | {_fmt(row['valid_calinski_harabasz']):>8} | "
            f"{seed_ari:>8} | {sub_ari:>8} | min={row['valid_min_size']}, max={row['valid_max_size']}",
            flush=True,
        )

    print("\n=== Top 5 valid_ref_l2_384_silhouette across all configs/K ===", flush=True)
    ranked = sorted(sweep_rows, key=lambda r: float(r["valid_ref_l2_384_silhouette"] or -1), reverse=True)
    for row in ranked[:5]:
        print(
            f"  {row['config']:<14} K={row['k']:>2} | ref_va_sil={_fmt(row['valid_ref_l2_384_silhouette'])} "
            f"| native_va_sil={_fmt(row['valid_silhouette'])} | va_db={_fmt(row['valid_davies_bouldin'])}",
            flush=True,
        )

    print(f"\nDone in {diagnostics['elapsed_seconds']:.1f}s. Outputs saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
