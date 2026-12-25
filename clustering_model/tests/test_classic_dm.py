"""Unit tests for the textbook classic Data Mining pipeline (no DINOv2)."""

from __future__ import annotations

import math
import unittest

import numpy as np
from PIL import Image

from clustering_model.classic_dm.algorithms import ClassicAHC, ClassicKMeans, KohonenSOM, fit_dbscan_auto_eps
from clustering_model.classic_dm.features import (
    TextbookPreprocessor,
    extract_pixel_vector,
    extract_visual_features,
    get_visual_feature_names,
)
from clustering_model.classic_dm.metrics import (
    compute_cohens_kappa,
    compute_pair_counts,
    compute_textbook_external_metrics,
    compute_textbook_internal_metrics,
)


class TestTextbookMetrics(unittest.TestCase):
    def test_dm3_slide_49_to_53_worked_example(self) -> None:
        """Exact reproduction of Dr. Nhat-Quang Doan's DM3 - Clustering worked example."""
        y_true = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
        y_pred = [1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
        n11, n10, n01, n00 = compute_pair_counts(y_true, y_pred)
        self.assertEqual((n11, n10, n01, n00), (10, 11, 2, 22))

        ext = compute_textbook_external_metrics(y_true, y_pred)
        self.assertAlmostEqual(ext["accuracy_purity"], 0.9, places=6)
        self.assertAlmostEqual(ext["rand"], 32 / 45, places=6)
        self.assertAlmostEqual(ext["jaccard"], 10 / 23, places=6)
        self.assertTrue(0.0 <= ext["nmi"] <= 1.0)

    def test_raw_dataset_single_cluster_metrics(self) -> None:
        X = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]], dtype=np.float32)
        m = compute_textbook_internal_metrics(X, np.zeros(4, dtype=np.int64))
        self.assertEqual(m["n_clusters"], 1)
        self.assertGreater(m["qe"], 0.0)
        self.assertGreater(m["sse"], 0.0)
        self.assertAlmostEqual(m["bcss"], 0.0, places=6)
        self.assertIsNone(m["davies_bouldin"])
        self.assertIsNone(m["silhouette"])

    def test_cohens_kappa_perfect_agreement(self) -> None:
        self.assertAlmostEqual(compute_cohens_kappa(["low", "high", "low"], ["low", "high", "low"]), 1.0)


class TestClassicFeaturesAndAlgorithms(unittest.TestCase):
    def test_feature_shapes_and_finite(self) -> None:
        img = Image.new("RGB", (64, 64), (240, 230, 210))
        px = extract_pixel_vector(img, size=32)
        vis = extract_visual_features(img)
        self.assertEqual(px.shape, (1024,))
        self.assertEqual(vis.shape, (len(get_visual_feature_names()),))
        self.assertEqual(vis.shape, (94,))
        self.assertTrue(np.all(np.isfinite(px)))
        self.assertTrue(np.all(np.isfinite(vis)))

    def test_preprocessor_drops_constant_column(self) -> None:
        rng = np.random.default_rng(0)
        X_tr = np.hstack([rng.normal(size=(40, 5)), np.ones((40, 1))])
        X_te = np.hstack([rng.normal(size=(10, 5)), np.full((10, 1), 99.0)])
        prep = TextbookPreprocessor(variance_threshold=1e-6, standardize=True, reduction="pca", n_components=3).fit(X_tr)
        self.assertEqual(prep.after_filter_dim_, 5)
        self.assertEqual(prep.output_dim_, 3)
        out = prep.transform(X_te)
        self.assertEqual(out.shape, (10, 3))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_all_four_clustering_algorithms(self) -> None:
        rng = np.random.default_rng(42)
        X = np.vstack([rng.normal(-3.0, 0.4, (30, 4)), rng.normal(3.0, 0.4, (30, 4))]).astype(np.float32)

        km = ClassicKMeans(n_clusters=2, n_init=5, random_state=42).fit(X)
        self.assertEqual(len(set(km.predict(X).tolist())), 2)

        ahc = ClassicAHC(n_clusters=2, linkage="ward").fit(X)
        self.assertEqual(len(set(ahc.predict(X).tolist())), 2)

        som = KohonenSOM(grid_rows=1, grid_cols=2, epochs=5, random_state=42).fit(X)
        self.assertEqual(len(set(som.predict(X).tolist())), 2)

        db = fit_dbscan_auto_eps(X, min_samples=5, random_state=42)
        self.assertGreaterEqual(int(db["n_clusters"]), 2)
        self.assertTrue(math.isfinite(float(db["eps"])))


if __name__ == "__main__":
    unittest.main()
