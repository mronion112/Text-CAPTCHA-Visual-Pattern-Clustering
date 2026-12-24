"""Build final train-fitted PCA + KMeans clustering artifacts and assignments.

Strictly label-free: never reads captcha_text or ground-truth CSV files.
Fits PCA and KMeans on the train split only, then transforms/predicts valid and test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
import yaml
from PIL import Image

from benchmark.visualization.cluster_plots import (
    save_cluster_overview_sheet,
    save_single_cluster_sheet,
)
from clustering_model.algorithms.clusterers import KMeansClusterer
from clustering_model.dimensionality_reduction.pca import FeatureReducer
from clustering_model.encoder.canonical_embeddings import load_canonical_embeddings


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    return " | ".join(f"{dim.split('x')[0]}: {cnt / len(sizes) * 100:.0f}%" for dim, cnt in sorted(counts.items()))


def predict_from_artifacts(
    embeddings: np.ndarray,
    artifacts_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load fitted pca.joblib and kmeans.joblib and assign clusters to embeddings."""
    adir = Path(artifacts_dir)
    reducer: FeatureReducer = joblib.load(adir / "pca.joblib")
    clusterer: KMeansClusterer = joblib.load(adir / "kmeans.joblib")
    reduced = reducer.transform(embeddings)
    cluster_ids = clusterer.predict(reduced)
    distances = clusterer.distances_to_centroids(reduced)
    return cluster_ids, distances


def _load_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config must be a YAML mapping: {path}")
    return data


def _select_samples(
    indices: np.ndarray,
    distances: np.ndarray,
    file_paths: list[Path],
    rng: np.random.Generator,
    n_nearest: int,
    n_random: int,
) -> tuple[list[Path], list[Path]]:
    ordered = indices[np.argsort(distances[indices])]
    nearest_paths = [file_paths[int(i)] for i in ordered[:n_nearest]]
    remaining = ordered[n_nearest:]
    pool = remaining if len(remaining) >= n_random else indices
    chosen = rng.choice(pool, size=min(n_random, len(pool)), replace=False)
    random_paths = [file_paths[int(i)] for i in chosen]
    return nearest_paths, random_paths


def build_clusters(
    config: dict[str, Any],
    *,
    embeddings_override: Path | None = None,
    canonical_root_override: Path | None = None,
    output_root_override: Path | None = None,
    render_images: bool = True,
) -> dict[str, Any]:
    """Run train-only fit, export artifacts/assignments/summary/representative sheets."""
    embeddings_path = embeddings_override or Path(config["embeddings_path"])
    canonical_root = canonical_root_override or Path(config["canonical_root"])
    output_root = output_root_override or Path(config["output_root"])

    dr_cfg = config["dimensionality_reduction"]
    cl_cfg = config["clustering"]
    diag_cfg = config.get("diagnostics", {})

    if cl_cfg.get("method") != "KMeans":
        raise ValueError(f"unsupported clustering method: {cl_cfg.get('method')!r}")
    if cl_cfg.get("fit_splits") != ["train"]:
        raise ValueError(f"official benchmark requires fit_splits=['train'], got {cl_cfg.get('fit_splits')!r}")

    selected_k = int(cl_cfg["selected_k"])
    random_seed = int(cl_cfg["random_seed"])
    n_init = int(cl_cfg.get("n_init", 20))
    max_iter = int(cl_cfg.get("max_iter", 300))

    dataset = load_canonical_embeddings(embeddings_path, canonical_root)
    train = dataset.subset("train")
    valid = dataset.subset("valid")
    test = dataset.subset("test")

    reducer = FeatureReducer(
        l2_normalize_input=bool(dr_cfg.get("l2_normalize_input", True)),
        n_components=dr_cfg.get("n_components"),
        whiten=bool(dr_cfg.get("whiten", False)),
        l2_normalize_output=bool(dr_cfg.get("l2_normalize_output", False)),
        random_state=random_seed,
    )
    X_train_red = reducer.fit_transform(train.embeddings)
    clusterer = KMeansClusterer(
        n_clusters=selected_k,
        random_state=random_seed,
        n_init=n_init,
        max_iter=max_iter,
    ).fit(X_train_red)

    X_all_red = reducer.transform(dataset.embeddings)
    all_labels = clusterer.predict(X_all_red)
    all_distances = clusterer.distances_to_centroids(X_all_red)

    artifacts_dir = output_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    pca_path = artifacts_dir / "pca.joblib"
    kmeans_path = artifacts_dir / "kmeans.joblib"
    joblib.dump(reducer, pca_path)
    joblib.dump(clusterer, kmeans_path)

    effective_config = dict(config)
    effective_config["embeddings_path"] = str(embeddings_path)
    effective_config["canonical_root"] = str(canonical_root)
    effective_config["output_root"] = str(output_root)
    (artifacts_dir / "cluster_config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Sort assignments strictly by image_id for deterministic handoff.
    canonical_resolved = canonical_root.resolve()
    order = sorted(range(len(dataset.image_ids)), key=dataset.image_ids.__getitem__)
    assignment_rows: list[dict[str, Any]] = []
    size_tags_by_index = _read_image_sizes(dataset.file_paths)

    for idx in order:
        rel_path = dataset.file_paths[idx].resolve().relative_to(canonical_resolved).as_posix()
        assignment_rows.append(
            {
                "image_id": dataset.image_ids[idx],
                "file_name": rel_path,
                "split": str(dataset.splits[idx]),
                "cluster_id": int(all_labels[idx]),
                "distance_to_centroid": f"{float(all_distances[idx]):.6f}",
            }
        )

    assignments_path = output_root / "assignments.csv"
    assignments_path.parent.mkdir(parents=True, exist_ok=True)
    with assignments_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image_id", "file_name", "split", "cluster_id", "distance_to_centroid"],
        )
        writer.writeheader()
        writer.writerows(assignment_rows)

    total_n = len(dataset.image_ids)
    summary_rows: list[dict[str, Any]] = []
    for cid in range(selected_k):
        idxs = np.flatnonzero(all_labels == cid)
        split_counts = Counter(str(dataset.splits[i]) for i in idxs)
        size_counts = Counter(size_tags_by_index[int(i)] for i in idxs)
        dists = all_distances[idxs]
        summary_rows.append(
            {
                "cluster_id": cid,
                "total_count": int(len(idxs)),
                "total_ratio": round(float(len(idxs) / total_n), 6) if total_n else 0.0,
                "train_count": int(split_counts.get("train", 0)),
                "valid_count": int(split_counts.get("valid", 0)),
                "test_count": int(split_counts.get("test", 0)),
                "size_288_count": int(size_counts.get("288x288", 0)),
                "size_416_count": int(size_counts.get("416x416", 0)),
                "mean_distance": round(float(np.mean(dists)), 6) if len(dists) else 0.0,
                "median_distance": round(float(np.median(dists)), 6) if len(dists) else 0.0,
            }
        )

    summary_path = output_root / "cluster_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    if render_images:
        rep_dir = output_root / "representative_images"
        rep_dir.mkdir(parents=True, exist_ok=True)
        train_mask = dataset.splits == "train"
        train_labels = all_labels[train_mask]
        train_dists = all_distances[train_mask]
        train_paths = [p for p, keep in zip(dataset.file_paths, train_mask) if keep]
        train_sizes = [s for s, keep in zip(size_tags_by_index, train_mask) if keep]

        ov_cfg = diag_cfg.get("overview_samples", {"nearest": 6, "random": 4})
        rep_cfg = diag_cfg.get("representative_samples", {"nearest": 12, "random": 8})
        overview_data: dict[int, tuple[list[Path], list[Path], int, str]] = {}

        for cid in range(selected_k):
            idxs = np.flatnonzero(train_labels == cid)
            if len(idxs) == 0:
                continue
            breakdown = _size_breakdown_label([train_sizes[int(i)] for i in idxs])

            rng_ov = np.random.default_rng(random_seed + cid)
            ov_near, ov_rand = _select_samples(
                idxs, train_dists, train_paths, rng_ov, int(ov_cfg["nearest"]), int(ov_cfg["random"])
            )
            overview_data[cid] = (ov_near, ov_rand, int(len(idxs)), breakdown)

            rng_rep = np.random.default_rng(random_seed + 1000 + cid)
            rep_near, rep_rand = _select_samples(
                idxs, train_dists, train_paths, rng_rep, int(rep_cfg["nearest"]), int(rep_cfg["random"])
            )
            save_single_cluster_sheet(
                cid,
                rep_near,
                rep_rand,
                int(len(idxs)),
                breakdown,
                rep_dir / f"cluster_{cid:02d}.png",
            )

        if overview_data:
            save_cluster_overview_sheet(
                overview_data,
                f"Cluster Overview - KMeans (l2_pca95, K={selected_k}, train n={len(train.image_ids)})",
                rep_dir / f"overview_k{selected_k}.png",
            )

    ids_json_path = embeddings_path.with_suffix(".json")
    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "embeddings_path": str(embeddings_path),
        "embeddings_sha256": _sha256_file(embeddings_path) if embeddings_path.is_file() else None,
        "embedding_ids_path": str(ids_json_path),
        "embedding_ids_sha256": _sha256_file(ids_json_path) if ids_json_path.is_file() else None,
        "canonical_root": str(canonical_root),
        "fit_splits": ["train"],
        "transform_splits": ["valid", "test"],
        "counts": {
            "total": total_n,
            "train": len(train.image_ids),
            "valid": len(valid.image_ids),
            "test": len(test.image_ids),
        },
        "reducer": reducer.summary(),
        "clustering": {
            "method": "KMeans",
            "n_clusters": selected_k,
            "random_seed": random_seed,
            "n_init": n_init,
            "max_iter": max_iter,
        },
        "artifacts": {
            "pca_joblib": str(pca_path),
            "pca_sha256": _sha256_file(pca_path),
            "kmeans_joblib": str(kmeans_path),
            "kmeans_sha256": _sha256_file(kmeans_path),
            "assignments_csv": str(assignments_path),
            "assignments_sha256": _sha256_file(assignments_path),
            "cluster_summary_csv": str(summary_path),
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "label_free": True,
        "captcha_text_used": False,
    }
    (artifacts_dir / "artifact_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/clustering.yaml"))
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--canonical-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--no-images", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)
    metadata = build_clusters(
        config,
        embeddings_override=args.embeddings,
        canonical_root_override=args.canonical_root,
        output_root_override=args.output_root,
        render_images=not args.no_images,
    )
    print(
        f"Built K={metadata['clustering']['n_clusters']} clusters "
        f"(train={metadata['counts']['train']}, valid={metadata['counts']['valid']}, "
        f"test={metadata['counts']['test']}) -> {metadata['artifacts']['assignments_csv']}",
        flush=True,
    )
    print(
        f"PCA dims: {metadata['reducer']['input_dim']} -> {metadata['reducer']['output_dim']} "
        f"(explained variance={metadata['reducer']['explained_variance_sum']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
