"""Evaluation metrics for Phase 2 visual CAPTCHA clustering."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    cohen_kappa_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_cluster_quality(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    metric: str = "euclidean",
) -> dict[str, Any]:
    """Compute Silhouette, Davies-Bouldin, Calinski-Harabasz, and size stats."""
    matrix = np.asarray(X, dtype=np.float32)
    label_array = np.asarray(labels)
    if matrix.ndim != 2 or len(label_array) != matrix.shape[0]:
        raise ValueError(f"X/labels shape mismatch: {matrix.shape} vs {label_array.shape}")

    counts = {int(cluster): int(count) for cluster, count in sorted(Counter(label_array.tolist()).items())}
    n_active = len(counts)
    min_size = min(counts.values()) if counts else 0
    max_size = max(counts.values()) if counts else 0

    if n_active < 2 or matrix.shape[0] <= n_active:
        silhouette = None
        davies_bouldin = None
        calinski_harabasz = None
    else:
        silhouette = float(silhouette_score(matrix, label_array, metric=metric))
        davies_bouldin = float(davies_bouldin_score(matrix, label_array))
        calinski_harabasz = float(calinski_harabasz_score(matrix, label_array))

    return {
        "n_clusters_active": n_active,
        "cluster_counts": counts,
        "min_cluster_size": min_size,
        "max_cluster_size": max_size,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "calinski_harabasz": calinski_harabasz,
    }


def generate_random_grouping(labels: np.ndarray, seed: int) -> np.ndarray:
    """Create a random partition with the exact same cluster count and sizes."""
    rng = np.random.default_rng(seed)
    return np.asarray(rng.permutation(np.asarray(labels)))


def _pairwise_stats(ari_values: list[float], nmi_values: list[float]) -> dict[str, float | int]:
    if not ari_values:
        return {
            "n_pairs": 0,
            "ari_mean": float("nan"),
            "ari_std": float("nan"),
            "ari_min": float("nan"),
            "ari_max": float("nan"),
            "nmi_mean": float("nan"),
            "nmi_std": float("nan"),
            "nmi_min": float("nan"),
            "nmi_max": float("nan"),
        }
    ari = np.asarray(ari_values, dtype=np.float64)
    nmi = np.asarray(nmi_values, dtype=np.float64)
    return {
        "n_pairs": len(ari_values),
        "ari_mean": float(ari.mean()),
        "ari_std": float(ari.std()),
        "ari_min": float(ari.min()),
        "ari_max": float(ari.max()),
        "nmi_mean": float(nmi.mean()),
        "nmi_std": float(nmi.std()),
        "nmi_min": float(nmi.min()),
        "nmi_max": float(nmi.max()),
    }


def compute_seed_stability(
    X: np.ndarray,
    fit_predict_for_seed: Callable[[np.ndarray, int], np.ndarray],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Measure pairwise ARI/NMI across repeated runs with different random seeds."""
    partitions = [np.asarray(fit_predict_for_seed(X, int(seed))) for seed in seeds]
    ari_values: list[float] = []
    nmi_values: list[float] = []
    for i in range(len(partitions)):
        for j in range(i + 1, len(partitions)):
            ari_values.append(float(adjusted_rand_score(partitions[i], partitions[j])))
            nmi_values.append(float(normalized_mutual_info_score(partitions[i], partitions[j])))
    return _pairwise_stats(ari_values, nmi_values)


def compute_subsample_stability(
    X: np.ndarray,
    image_ids: Sequence[str],
    fit_predict_fn: Callable[[np.ndarray, int], np.ndarray],
    seeds: Sequence[int],
    *,
    subsample_ratio: float = 0.8,
) -> dict[str, Any]:
    """Measure pairwise ARI/NMI on overlapping IDs across subsampled runs."""
    matrix = np.asarray(X, dtype=np.float32)
    n_samples = matrix.shape[0]
    if len(image_ids) != n_samples:
        raise ValueError(f"X/image_ids mismatch: {n_samples} vs {len(image_ids)}")
    if not 0 < subsample_ratio <= 1:
        raise ValueError(f"subsample_ratio must be in (0, 1], got {subsample_ratio}")
    sample_size = max(2, int(round(n_samples * subsample_ratio)))

    runs: list[dict[str, int]] = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        chosen = np.sort(rng.choice(n_samples, size=sample_size, replace=False))
        labels = np.asarray(fit_predict_fn(matrix[chosen], int(seed)))
        runs.append({image_ids[int(idx)]: int(label) for idx, label in zip(chosen, labels)})

    ari_values: list[float] = []
    nmi_values: list[float] = []
    overlaps: list[int] = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            common_ids = sorted(set(runs[i]) & set(runs[j]))
            overlaps.append(len(common_ids))
            left = [runs[i][image_id] for image_id in common_ids]
            right = [runs[j][image_id] for image_id in common_ids]
            ari_values.append(float(adjusted_rand_score(left, right)))
            nmi_values.append(float(normalized_mutual_info_score(left, right)))

    stats = _pairwise_stats(ari_values, nmi_values)
    stats["subsample_ratio"] = subsample_ratio
    stats["min_overlap"] = min(overlaps) if overlaps else 0
    return stats


def compute_semantic_consistency(
    reference_labels: Sequence[Any],
    cluster_labels: Sequence[Any],
) -> dict[str, float]:
    """Compute size-weighted Purity, NMI, and ARI against independent visual labels."""
    ref = np.asarray(reference_labels)
    pred = np.asarray(cluster_labels)
    if ref.shape[0] != pred.shape[0] or ref.shape[0] == 0:
        raise ValueError(f"reference/cluster label length mismatch: {ref.shape} vs {pred.shape}")

    correct = 0
    for cluster_id in np.unique(pred):
        mask = pred == cluster_id
        counts = Counter(ref[mask].tolist())
        correct += counts.most_common(1)[0][1]
    purity = float(correct / len(ref))
    return {
        "purity": purity,
        "nmi": float(normalized_mutual_info_score(ref, pred)),
        "ari": float(adjusted_rand_score(ref, pred)),
    }


def compute_cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute inter-rater agreement (Cohen's Kappa) for visual annotations."""
    left = list(rater_a)
    right = list(rater_b)
    if len(left) != len(right) or not left:
        raise ValueError(f"rater label length mismatch: {len(left)} vs {len(right)}")
    if len(set(left)) == 1 and len(set(right)) == 1:
        return 1.0 if left[0] == right[0] else 0.0
    kappa = float(cohen_kappa_score(left, right))
    return 1.0 if np.isnan(kappa) and left == right else kappa
