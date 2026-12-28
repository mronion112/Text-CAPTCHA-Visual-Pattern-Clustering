"""Unit tests for the clean textbook clustering pipeline (slide metrics only, no labels)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from clustering_model.scripts.run_clean_clustering import (
    compute_slide_metrics,
    extract_grayscale_32x32,
    fit_transform_pca,
    run_clean_clustering,
)


class CleanClusteringTests(unittest.TestCase):
    def test_extract_grayscale_32x32_shape_and_range(self) -> None:
        img = Image.new("RGB", (64, 48), (10, 120, 240))
        vec = extract_grayscale_32x32(img, size=(32, 32))
        self.assertEqual(vec.shape, (1024,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertGreaterEqual(float(vec.min()), 0.0)
        self.assertLessEqual(float(vec.max()), 255.0)

    def test_fit_transform_pca_full_dataset_reduction(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.normal(size=(60, 4))
        mix = rng.normal(size=(4, 20))
        X = (base @ mix + 0.05 * rng.normal(size=(60, 20))).astype(np.float32)
        _, _, pca, X_std, X_pca = fit_transform_pca(X, n_components=0.90, random_state=42)
        self.assertEqual(X_std.shape, (60, 20))
        self.assertLess(X_pca.shape[1], 20)
        self.assertGreaterEqual(float(np.sum(pca.explained_variance_ratio_)), 0.90)
        self.assertTrue(np.all(np.isfinite(X_pca)))

    def test_compute_slide_metrics_valid_and_mismatch(self) -> None:
        rng = np.random.default_rng(42)
        X = np.vstack(
            [
                rng.normal(-4.0, 0.3, (15, 3)),
                rng.normal(0.0, 0.3, (15, 3)),
                rng.normal(4.0, 0.3, (15, 3)),
            ]
        )
        labels = np.array([0] * 15 + [1] * 15 + [2] * 15)
        metrics = compute_slide_metrics(X, labels)
        self.assertEqual(metrics["n_clusters"], 3)
        self.assertGreater(metrics["sse"], 0.0)
        self.assertLess(metrics["davies_bouldin"], 0.5)
        self.assertGreater(metrics["dunn"], 1.0)
        self.assertNotIn("silhouette", metrics)

        with self.assertRaises(ValueError):
            compute_slide_metrics(X, labels[:-1])

    def test_end_to_end_smoke_on_temp_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / "canonical"
            out_data = root / "clustering"
            out_res = root / "results"

            rng = np.random.default_rng(123)
            colors = [(20, 20, 20), (140, 140, 140), (240, 240, 240)]
            for folder, per_group in (("train", 6), ("valid", 2), ("test", 2)):
                sdir = canonical / "images" / folder
                sdir.mkdir(parents=True, exist_ok=True)
                for g_idx, color in enumerate(colors):
                    for i in range(per_group):
                        noise = rng.integers(-8, 9, size=(40, 40, 3), dtype=np.int16)
                        arr = np.clip(np.array(color, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
                        Image.fromarray(arr, mode="RGB").save(sdir / f"{folder}_g{g_idx}_{i}.jpg")

            cfg = {
                "canonical_root": str(canonical),
                "output_root": str(out_data),
                "results_root": str(out_res),
                "feature_extraction": {"image_size": [32, 32]},
                "dimensionality_reduction": {"n_components": 0.90},
                "clustering": {"selected_k": 3, "candidate_k": [2, 3, 4], "random_seed": 42, "n_init": 5, "max_iter": 100},
                "diagnostics": {"random_baseline_runs": 3, "representative_samples": {"nearest": 2, "random": 2}},
            }
            summary = run_clean_clustering(cfg)
            self.assertEqual(summary["counts"]["total"], 30)
            self.assertEqual(summary["dataset_mode"], "full_unsupervised")
            self.assertFalse(summary["dinov2_executed"])
            self.assertFalse(summary["captcha_text_used"])

            for fname in (
                "k_sweep.csv",
                "method_comparison.csv",
                "evaluation_summary.csv",
                "summary.json",
                "report.md",
                "report_en.md",
                "fig0_full_pipeline.png",
                "fig0_full_pipeline_en.png",
                "fig1_pca_analysis.png",
                "fig2_k_selection.png",
                "fig3_clustering_vs_random.png",
                "fig4_cluster_overview.png",
            ):
                self.assertTrue((out_res / fname).is_file(), fname)

            self.assertTrue((out_data / "assignments.csv").is_file())
            self.assertTrue((out_data / "cluster_summary.csv").is_file())
            self.assertTrue((out_data / "report.md").is_file())
            self.assertTrue((out_data / "report_en.md").is_file())

            with (out_data / "assignments.csv").open(encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                self.assertIn("source_size", reader.fieldnames or [])
                self.assertNotIn("split", reader.fieldnames or [])
            self.assertEqual(len(rows), 30)

            with (out_res / "method_comparison.csv").open(encoding="utf-8") as stream:
                mc_rows = list(csv.DictReader(stream))
            self.assertEqual(len(mc_rows), 4)

            for rname in ("report.md", "report_en.md"):
                report_text = (out_res / rname).read_text(encoding="utf-8")
                self.assertNotIn("\u2014", report_text)
                self.assertNotIn("silhouette", report_text.lower())
                self.assertNotIn("0.299", report_text)
                self.assertIn("universe.roboflow.com", report_text)
                before_sec5 = report_text.split("## 5.")[0]
                self.assertNotIn("dinov2", before_sec5.lower())

            for artifact in ("k_sweep.csv", "method_comparison.csv", "evaluation_summary.csv", "summary.json"):
                self.assertNotIn("silhouette", (out_res / artifact).read_text(encoding="utf-8").lower())


if __name__ == "__main__":
    unittest.main()
