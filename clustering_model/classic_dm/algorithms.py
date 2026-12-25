"""Textbook clustering algorithms from USTH DM3 - Clustering.

Implements:
  - K-means (supporting Random/Forgy and K-means++ initialization)
  - AHC (Agglomerative Hierarchical Clustering: single, complete, ward)
  - DBSCAN (density-based clustering with unsupervised eps selection)
  - Kohonen Self-Organizing Map (SOM, winner-take-most update rule)
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


class ClassicKMeans:
    def __init__(
        self,
        n_clusters: int,
        *,
        init: str = "k-means++",
        n_init: int = 20,
        max_iter: int = 300,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.init = init
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.model_: KMeans | None = None

    def fit(self, X: np.ndarray) -> ClassicKMeans:
        matrix = np.asarray(X, dtype=np.float32)
        self.model_ = KMeans(
            n_clusters=self.n_clusters,
            init=self.init,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(matrix)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ClassicKMeans not fitted")
        return np.asarray(self.model_.predict(np.asarray(X, dtype=np.float32)), dtype=np.int64)

    @property
    def centroids_(self) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ClassicKMeans not fitted")
        return np.asarray(self.model_.cluster_centers_, dtype=np.float32)

    @property
    def inertia_(self) -> float:
        if self.model_ is None:
            raise RuntimeError("ClassicKMeans not fitted")
        return float(self.model_.inertia_)

    @property
    def n_iter_(self) -> int:
        if self.model_ is None:
            raise RuntimeError("ClassicKMeans not fitted")
        return int(self.model_.n_iter_)

    def distances_to_centroids(self, X: np.ndarray) -> np.ndarray:
        matrix = np.asarray(X, dtype=np.float32)
        labels = self.predict(matrix)
        return np.linalg.norm(matrix - self.centroids_[labels], axis=1).astype(np.float32)


class ClassicAHC:
    """Agglomerative Hierarchical Clustering with centroid assignment for held-out splits."""

    def __init__(self, n_clusters: int, *, linkage: str = "ward") -> None:
        self.n_clusters = int(n_clusters)
        self.linkage = linkage
        self.train_labels_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> ClassicAHC:
        matrix = np.asarray(X, dtype=np.float32)
        model = AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage)
        labels = np.asarray(model.fit_predict(matrix), dtype=np.int64)
        self.train_labels_ = labels
        self.centroids_ = np.vstack(
            [matrix[labels == k].mean(axis=0) for k in range(self.n_clusters)]
        ).astype(np.float32)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("ClassicAHC not fitted")
        matrix = np.asarray(X, dtype=np.float32)
        diff = matrix[:, None, :] - self.centroids_[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=2), axis=1).astype(np.int64)


class KohonenSOM:
    """Pure-NumPy 2D Kohonen Self-Organizing Map (DM3 - Clustering Slides 35-42).

    Winner-take-most update rule:
      w_bmu <- w_bmu + alpha * (x - w_bmu)
      w_r   <- w_r   + beta(d) * (x - w_r), where beta(d) = alpha * exp(-d^2 / (2*sigma^2))
    """

    def __init__(
        self,
        grid_rows: int = 2,
        grid_cols: int = 3,
        *,
        epochs: int = 15,
        alpha_start: float = 0.50,
        alpha_end: float = 0.02,
        sigma_start: float = 1.5,
        sigma_end: float = 0.3,
        random_state: int = 42,
    ) -> None:
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.n_neurons = self.grid_rows * self.grid_cols
        self.epochs = int(epochs)
        self.alpha_start = float(alpha_start)
        self.alpha_end = float(alpha_end)
        self.sigma_start = float(sigma_start)
        self.sigma_end = float(sigma_end)
        self.random_state = int(random_state)
        self.weights_: np.ndarray | None = None
        self.grid_coords_ = np.array(
            [(r, c) for r in range(self.grid_rows) for c in range(self.grid_cols)],
            dtype=np.float32,
        )
        self.grid_dist_sq_ = np.sum(
            (self.grid_coords_[:, None, :] - self.grid_coords_[None, :, :]) ** 2,
            axis=2,
        )

    def fit(self, X: np.ndarray) -> KohonenSOM:
        matrix = np.asarray(X, dtype=np.float32)
        n, _ = matrix.shape
        rng = np.random.default_rng(self.random_state)
        init_idx = rng.choice(n, size=self.n_neurons, replace=False)
        weights = matrix[init_idx].copy()

        total_steps = max(1, self.epochs * n)
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for idx in order:
                progress = step / total_steps
                alpha = self.alpha_start * ((self.alpha_end / self.alpha_start) ** progress)
                sigma = self.sigma_start * ((self.sigma_end / self.sigma_start) ** progress)

                x = matrix[idx]
                dists_sq = np.sum((weights - x) ** 2, axis=1)
                bmu = int(np.argmin(dists_sq))
                h = alpha * np.exp(-self.grid_dist_sq_[bmu] / (2.0 * sigma * sigma))
                weights += h[:, None] * (x[None, :] - weights)
                step += 1

        self.weights_ = weights.astype(np.float32)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("KohonenSOM not fitted")
        matrix = np.asarray(X, dtype=np.float32)
        diff = matrix[:, None, :] - self.weights_[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=2), axis=1).astype(np.int64)


def fit_dbscan_auto_eps(
    X: np.ndarray,
    *,
    min_samples: int = 10,
    max_noise_ratio: float = 0.70,
    sample_for_score: int = 1500,
    random_state: int = 42,
) -> dict[str, object]:
    """Select DBSCAN eps purely unsupervised via k-NN distance quantiles (Labwork 2 protocol)."""
    matrix = np.asarray(X, dtype=np.float32)
    nn = NearestNeighbors(n_neighbors=min_samples).fit(matrix)
    knn_dists = np.sort(nn.kneighbors(matrix)[0][:, -1])
    quantiles = np.linspace(0.15, 0.95, 17)
    candidates = sorted({float(np.quantile(knn_dists, q)) for q in quantiles if np.quantile(knn_dists, q) > 0})

    rng = np.random.default_rng(random_state)
    score_idx = (
        rng.choice(len(matrix), size=sample_for_score, replace=False)
        if len(matrix) > sample_for_score
        else np.arange(len(matrix))
    )

    best: dict[str, object] | None = None
    best_sil = -2.0
    for eps in candidates:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(matrix)
        noise_ratio = float(np.mean(labels == -1))
        non_noise = labels[labels != -1]
        n_clusters = int(len(set(non_noise.tolist())))
        if n_clusters < 2 or n_clusters > 40 or noise_ratio >= max_noise_ratio:
            continue
        sub_labels = labels[score_idx]
        keep = sub_labels != -1
        if keep.sum() <= n_clusters or len(set(sub_labels[keep].tolist())) < 2:
            continue
        sil = float(silhouette_score(matrix[score_idx][keep], sub_labels[keep]))
        if sil > best_sil:
            best_sil = sil
            best = {
                "eps": eps,
                "min_samples": min_samples,
                "labels": np.asarray(labels, dtype=np.int64),
                "n_clusters": n_clusters,
                "noise_ratio": noise_ratio,
                "silhouette_non_noise": sil,
            }

    if best is None:
        # Fallback to median k-NN distance so we report an honest degenerate result
        eps = float(np.median(knn_dists))
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(matrix)
        non_noise = labels[labels != -1]
        best = {
            "eps": eps,
            "min_samples": min_samples,
            "labels": np.asarray(labels, dtype=np.int64),
            "n_clusters": int(len(set(non_noise.tolist()))),
            "noise_ratio": float(np.mean(labels == -1)),
            "silhouette_non_noise": None,
        }
    return best
