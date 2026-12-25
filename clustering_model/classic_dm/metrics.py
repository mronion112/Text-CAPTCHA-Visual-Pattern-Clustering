"""Textbook clustering validation metrics (DM3 - Clustering Slides 44-53)
plus complementary evaluation criteria (Silhouette, CHI, ARI, Cohen's Kappa).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from math import comb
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


def compute_textbook_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    dunn_max_samples: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute all internal metrics from DM3 - Clustering + Silhouette & CHI.

    Handles K=1 (Raw Dataset) cleanly: QE, SSE, and mean_intra_distance are
    computed against the global centroid so Raw Dataset has real dispersion metrics,
    while multi-cluster separation metrics remain None.
    """
    matrix = np.asarray(X, dtype=np.float64)
    lbls = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or len(lbls) != matrix.shape[0]:
        raise ValueError(f"shape mismatch: {matrix.shape} vs {lbls.shape}")

    unique_labels = sorted(set(lbls.tolist()))
    n_active = len(unique_labels)
    global_mean = matrix.mean(axis=0)
    counts = {int(k): int(np.sum(lbls == k)) for k in unique_labels}

    centroids: dict[int, np.ndarray] = {}
    qe = 0.0
    sse = 0.0
    bcss = 0.0
    for k in unique_labels:
        pts = matrix[lbls == k]
        w_k = pts.mean(axis=0)
        centroids[k] = w_k
        dists = np.linalg.norm(pts - w_k, axis=1)
        qe += float(dists.sum())
        sse += float(np.sum(dists**2))
        bcss += float(len(pts) * np.sum((w_k - global_mean) ** 2))

    mean_intra_dist = float(qe / len(matrix)) if len(matrix) else 0.0

    result: dict[str, Any] = {
        "n_samples": int(len(matrix)),
        "n_clusters": int(n_active),
        "min_cluster_size": int(min(counts.values())) if counts else 0,
        "max_cluster_size": int(max(counts.values())) if counts else 0,
        "qe": qe,
        "sse": sse,
        "mean_intra_distance": mean_intra_dist,
        "bcss": bcss,
        "davies_bouldin": None,
        "dunn": None,
        "silhouette": None,
        "calinski_harabasz": None,
    }

    if n_active >= 2 and len(matrix) > n_active:
        result["davies_bouldin"] = float(davies_bouldin_score(matrix, lbls))
        result["silhouette"] = float(silhouette_score(matrix, lbls))
        result["calinski_harabasz"] = float(calinski_harabasz_score(matrix, lbls))

        # Dunn index (lecture slide definition: min centroid distance / max cluster diameter)
        rng = np.random.default_rng(random_state)
        max_diam = 0.0
        for k in unique_labels:
            pts = matrix[lbls == k]
            if len(pts) < 2:
                continue
            if len(pts) > dunn_max_samples:
                idx = rng.choice(len(pts), size=dunn_max_samples, replace=False)
                pts = pts[idx]
            # Fast approximate diameter via centroid + farthest pair on subsample
            sub_n = min(len(pts), 400)
            if len(pts) > sub_n:
                pts = pts[rng.choice(len(pts), size=sub_n, replace=False)]
            diff = pts[:, None, :] - pts[None, :, :]
            diam = float(np.sqrt(np.max(np.sum(diff * diff, axis=2))))
            if diam > max_diam:
                max_diam = diam

        min_inter = float("inf")
        keys = list(unique_labels)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                d_ij = float(np.linalg.norm(centroids[keys[i]] - centroids[keys[j]]))
                if d_ij < min_inter:
                    min_inter = d_ij
        result["dunn"] = float(min_inter / max_diam) if max_diam > 1e-12 else None

    return result


def compute_pair_counts(ref_labels: Sequence[Any], cluster_labels: Sequence[Any]) -> tuple[int, int, int, int]:
    """Compute (N11, N10, N01, N00) matching DM3 - Clustering Slide 48 exactly."""
    ref = np.asarray(ref_labels)
    pred = np.asarray(cluster_labels)
    if len(ref) != len(pred) or len(ref) < 2:
        raise ValueError("labels must have equal length >= 2")

    # Contingency table counts
    cont: dict[tuple[Any, Any], int] = Counter(zip(ref.tolist(), pred.tolist()))
    row_totals: dict[Any, int] = Counter(ref.tolist())
    col_totals: dict[Any, int] = Counter(pred.tolist())

    total_pairs = comb(len(ref), 2)
    n11 = sum(comb(c, 2) for c in cont.values())
    same_ref = sum(comb(c, 2) for c in row_totals.values())
    same_pred = sum(comb(c, 2) for c in col_totals.values())
    n10 = same_ref - n11
    n01 = same_pred - n11
    n00 = total_pairs - n11 - n10 - n01
    return int(n11), int(n10), int(n01), int(n00)


def compute_textbook_external_metrics(
    ref_labels: Sequence[Any],
    cluster_labels: Sequence[Any],
) -> dict[str, float]:
    """Compute Accuracy/Purity, MI, NMI, Rand, ARI, and Jaccard (DM3 Slides 47-53)."""
    ref = np.asarray(ref_labels)
    pred = np.asarray(cluster_labels)
    n = len(ref)
    if n != len(pred) or n == 0:
        raise ValueError(f"label length mismatch: {n} vs {len(pred)}")

    correct = 0
    for k in np.unique(pred):
        mask = pred == k
        correct += Counter(ref[mask].tolist()).most_common(1)[0][1]
    accuracy_purity = float(correct / n)

    # Raw Mutual Information (natural log, matching standard definition)
    ref_counts = Counter(ref.tolist())
    pred_counts = Counter(pred.tolist())
    joint_counts = Counter(zip(ref.tolist(), pred.tolist()))
    mi = 0.0
    for (r_val, p_val), n_rp in joint_counts.items():
        if n_rp > 0:
            mi += (n_rp / n) * float(np.log((n * n_rp) / (ref_counts[r_val] * pred_counts[p_val])))

    nmi = float(normalized_mutual_info_score(ref, pred))
    ari = float(adjusted_rand_score(ref, pred))

    if n >= 2:
        n11, n10, n01, n00 = compute_pair_counts(ref, pred)
        total = n11 + n10 + n01 + n00
        rand = float((n00 + n11) / total) if total else 0.0
        jaccard = float(n11 / (n11 + n10 + n01)) if (n11 + n10 + n01) else 0.0
    else:
        rand = 1.0
        jaccard = 1.0

    return {
        "accuracy_purity": accuracy_purity,
        "mi": float(mi),
        "nmi": nmi,
        "rand": rand,
        "ari": ari,
        "jaccard": jaccard,
    }


def compute_cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    left = list(rater_a)
    right = list(rater_b)
    if len(left) != len(right) or not left:
        raise ValueError("rater lengths must match and be non-empty")
    if len(set(left)) == 1 and len(set(right)) == 1:
        return 1.0 if left[0] == right[0] else 0.0
    kappa = float(cohen_kappa_score(left, right))
    return 1.0 if np.isnan(kappa) and left == right else kappa
