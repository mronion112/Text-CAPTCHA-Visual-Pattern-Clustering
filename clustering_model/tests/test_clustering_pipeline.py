from __future__ import annotations

import unittest
from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_rand_score

from benchmark.metrics.clustering_metrics import (
    compute_cluster_quality,
    compute_cohens_kappa,
    compute_seed_stability,
    compute_semantic_consistency,
    compute_subsample_stability,
    generate_random_grouping,
)
from clustering_model.algorithms.clusterers import (
    AgglomerativeCentroidClusterer,
    KMeansClusterer,
)
from clustering_model.dimensionality_reduction.pca import FeatureReducer


def _make_blobs(n_per_cluster: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    xs, ys = [], []
    for label, center in enumerate(centers):
        xs.append(center + rng.normal(0.0, 0.25, size=(n_per_cluster, centers.shape[1])))
        ys.append(np.full(n_per_cluster, label, dtype=np.int64))
    return np.vstack(xs).astype(np.float32), np.concatenate(ys)


class ClusteringPipelineTests(unittest.TestCase):
    def test_feature_reducer_l2_and_pca(self) -> None:
        X_train, _ = _make_blobs(15, seed=1)
        X_valid, _ = _make_blobs(5, seed=2)

        reducer_l2 = FeatureReducer(l2_normalize_input=True, n_components=None)
        Z_tr = reducer_l2.fit_transform(X_train)
        Z_va = reducer_l2.transform(X_valid)
        self.assertEqual(Z_tr.shape, X_train.shape)
        self.assertEqual(Z_va.shape, X_valid.shape)
        np.testing.assert_allclose(np.linalg.norm(Z_tr, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(Z_va, axis=1), 1.0, atol=1e-5)

        reducer_pca = FeatureReducer(l2_normalize_input=True, n_components=2, random_state=42)
        P_tr = reducer_pca.fit_transform(X_train)
        P_va = reducer_pca.transform(X_valid)
        self.assertEqual((P_tr.shape[1], P_va.shape[1]), (2, 2))
        self.assertEqual(P_va.dtype, np.float32)
        summary = reducer_pca.summary()
        self.assertEqual(summary["input_dim"], 5)
        self.assertEqual(summary["output_dim"], 2)
        self.assertGreater(summary["explained_variance_sum"], 0.5)

    def test_kmeans_and_agglomerative_recover_synthetic_clusters(self) -> None:
        X_train, y_train = _make_blobs(20, seed=3)
        X_valid, y_valid = _make_blobs(6, seed=4)

        km = KMeansClusterer(n_clusters=3, random_state=42, n_init=10).fit(X_train)
        self.assertEqual(adjusted_rand_score(y_train, km.predict(X_train)), 1.0)
        self.assertEqual(adjusted_rand_score(y_valid, km.predict(X_valid)), 1.0)
        dists = km.distances_to_centroids(X_valid)
        self.assertEqual(dists.shape, (len(X_valid),))
        self.assertTrue((dists >= 0).all())

        agg = AgglomerativeCentroidClusterer(n_clusters=3, linkage="ward").fit(X_train)
        self.assertEqual(adjusted_rand_score(y_train, agg.train_labels_), 1.0)
        self.assertEqual(adjusted_rand_score(y_valid, agg.predict(X_valid)), 1.0)
        self.assertEqual(agg.distances_to_centroids(X_valid).shape, (len(X_valid),))

    def test_metrics_random_grouping_and_stability(self) -> None:
        X, y = _make_blobs(15, seed=5)
        image_ids = [f"img_{i}" for i in range(len(X))]

        quality = compute_cluster_quality(X, y)
        self.assertEqual(quality["n_clusters_active"], 3)
        self.assertGreater(quality["silhouette"], 0.7)
        self.assertLess(quality["davies_bouldin"], 0.5)
        self.assertGreater(quality["calinski_harabasz"], 50.0)

        single = compute_cluster_quality(X, np.zeros(len(X), dtype=np.int64))
        self.assertIsNone(single["silhouette"])
        self.assertIsNone(single["davies_bouldin"])
        self.assertIsNone(single["calinski_harabasz"])

        randomized = generate_random_grouping(y, seed=42)
        self.assertEqual(Counter(randomized.tolist()), Counter(y.tolist()))

        def _fit_pred(matrix: np.ndarray, seed: int) -> np.ndarray:
            return KMeansClusterer(n_clusters=3, random_state=seed, n_init=5).fit(matrix).predict(matrix)

        seed_stab = compute_seed_stability(X, _fit_pred, [1, 2, 3])
        self.assertEqual(seed_stab["n_pairs"], 3)
        self.assertAlmostEqual(seed_stab["ari_mean"], 1.0, places=5)

        sub_stab = compute_subsample_stability(X, image_ids, _fit_pred, [10, 11, 12], subsample_ratio=0.8)
        self.assertEqual(sub_stab["n_pairs"], 3)
        self.assertAlmostEqual(sub_stab["ari_mean"], 1.0, places=5)
        self.assertGreater(sub_stab["min_overlap"], 0)

        sem = compute_semantic_consistency(["a", "a", "b", "b"], [1, 1, 0, 0])
        self.assertEqual(sem, {"purity": 1.0, "nmi": 1.0, "ari": 1.0})

        self.assertAlmostEqual(compute_cohens_kappa(["x", "y", "x"], ["x", "y", "x"]), 1.0)
        self.assertEqual(compute_cohens_kappa(["x", "x"], ["x", "x"]), 1.0)
        self.assertEqual(compute_cohens_kappa(["x", "x"], ["y", "y"]), 0.0)


if __name__ == "__main__":
    unittest.main()
