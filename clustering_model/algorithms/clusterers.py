"""Clustering estimators supporting train-only fitting and held-out prediction."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans


class KMeansClusterer:
    """Wrapper around scikit-learn KMeans with centroid distance helper."""

    def __init__(
        self,
        n_clusters: int,
        *,
        random_state: int = 42,
        n_init: int = 20,
        max_iter: int = 300,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.model_: KMeans | None = None

    def fit(self, X_train: np.ndarray) -> KMeansClusterer:
        matrix = np.asarray(X_train, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"X_train must be 2D, got shape {matrix.shape}")
        self.model_ = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
            max_iter=self.max_iter,
        )
        self.model_.fit(matrix)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("KMeansClusterer must be fitted before calling predict()")
        matrix = np.asarray(X, dtype=np.float32)
        return np.asarray(self.model_.predict(matrix), dtype=np.int64)

    def distances_to_centroids(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("KMeansClusterer must be fitted before calling distances_to_centroids()")
        matrix = np.asarray(X, dtype=np.float32)
        labels = self.predict(matrix)
        centroids = self.model_.cluster_centers_[labels]
        return np.linalg.norm(matrix - centroids, axis=1).astype(np.float32)


class AgglomerativeCentroidClusterer:
    """Ward agglomerative clustering with train-centroid prediction for held-out splits."""

    def __init__(self, n_clusters: int, *, linkage: str = "ward") -> None:
        self.n_clusters = int(n_clusters)
        self.linkage = linkage
        self.model_: AgglomerativeClustering | None = None
        self.centroids_: np.ndarray | None = None
        self.train_labels_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> AgglomerativeCentroidClusterer:
        matrix = np.asarray(X_train, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"X_train must be 2D, got shape {matrix.shape}")
        self.model_ = AgglomerativeClustering(
            n_clusters=self.n_clusters,
            linkage=self.linkage,
        )
        labels = np.asarray(self.model_.fit_predict(matrix), dtype=np.int64)
        self.train_labels_ = labels
        self.centroids_ = np.vstack(
            [matrix[labels == cluster_id].mean(axis=0) for cluster_id in range(self.n_clusters)]
        ).astype(np.float32)
        return self

    def _squared_distances(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("AgglomerativeCentroidClusterer must be fitted first")
        matrix = np.asarray(X, dtype=np.float32)
        diff = matrix[:, None, :] - self.centroids_[None, :, :]
        return np.sum(diff * diff, axis=2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmin(self._squared_distances(X), axis=1).astype(np.int64)

    def distances_to_centroids(self, X: np.ndarray) -> np.ndarray:
        sq_dists = self._squared_distances(X)
        labels = np.argmin(sq_dists, axis=1)
        return np.sqrt(sq_dists[np.arange(len(labels)), labels]).astype(np.float32)
