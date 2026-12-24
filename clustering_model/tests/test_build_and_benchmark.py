from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark.evaluation.score_semantic_labels import score_semantic_labels
from clustering_model.encoder.embedding_store import save_embeddings
from clustering_model.scripts.build_clusters import build_clusters, predict_from_artifacts


class BuildAndBenchmarkTests(unittest.TestCase):
    def _create_synthetic_dataset(self, root: Path) -> dict:
        rng = np.random.default_rng(7)
        canonical = root / "canonical"
        centers = np.array(
            [
                [5.0, 0.0, 0.0, 0.0],
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 0.0],
            ],
            dtype=np.float32,
        )
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        counts = {"train": 10, "valid": 3, "test": 3}
        for split, per_cluster in counts.items():
            split_dir = canonical / "images" / split
            split_dir.mkdir(parents=True, exist_ok=True)
            for cluster_idx, center in enumerate(centers):
                for j in range(per_cluster):
                    image_id = f"{split}_c{cluster_idx}_{j:02d}"
                    ids.append(image_id)
                    vectors.append(center + rng.normal(0.0, 0.15, size=4).astype(np.float32))
                    Image.new("RGB", (16, 16), (cluster_idx * 80, 120, 180)).save(
                        split_dir / f"{image_id}.jpg"
                    )

        emb_path = root / "embeddings.npy"
        save_embeddings(np.vstack(vectors), ids, emb_path)
        return {
            "embeddings_path": str(emb_path),
            "canonical_root": str(canonical),
            "output_root": str(root / "clustering"),
            "dimensionality_reduction": {
                "l2_normalize_input": True,
                "method": "PCA",
                "n_components": 0.95,
                "whiten": False,
                "l2_normalize_output": False,
            },
            "clustering": {
                "method": "KMeans",
                "selected_k": 3,
                "random_seed": 42,
                "n_init": 10,
                "max_iter": 200,
                "fit_splits": ["train"],
                "transform_splits": ["valid", "test"],
            },
            "diagnostics": {
                "overview_samples": {"nearest": 2, "random": 2},
                "representative_samples": {"nearest": 3, "random": 2},
            },
        }

    def test_build_clusters_and_artifact_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = self._create_synthetic_dataset(root)
            metadata = build_clusters(cfg, render_images=True)

            out_root = Path(cfg["output_root"])
            self.assertEqual(metadata["counts"], {"total": 48, "train": 30, "valid": 9, "test": 9})
            self.assertTrue((out_root / "artifacts" / "pca.joblib").is_file())
            self.assertTrue((out_root / "artifacts" / "kmeans.joblib").is_file())
            self.assertTrue((out_root / "representative_images" / "overview_k3.png").is_file())
            self.assertTrue((out_root / "representative_images" / "cluster_00.png").is_file())

            with (out_root / "assignments.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 48)
            self.assertNotIn("captcha_text", rows[0])

            embeddings = np.load(cfg["embeddings_path"])
            reproduced_labels, reproduced_dists = predict_from_artifacts(
                embeddings, out_root / "artifacts"
            )
            self.assertEqual(len(reproduced_labels), 48)
            self.assertEqual(len(reproduced_dists), 48)

            import json

            emb_ids = json.loads(Path(cfg["embeddings_path"]).with_suffix(".json").read_text())
            by_id = {row["image_id"]: int(row["cluster_id"]) for row in rows}
            for image_id, label in zip(emb_ids, reproduced_labels):
                self.assertEqual(by_id[image_id], int(label))

    def test_score_semantic_labels_purity_nmi_ari_and_kappa(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assignments = root / "assignments.csv"
            rater1 = root / "r1.csv"
            rater2 = root / "r2.csv"

            assignments.write_text(
                "image_id,file_name,split,cluster_id,distance_to_centroid\n"
                "id1,images/test/id1.jpg,test,0,0.1\n"
                "id2,images/test/id2.jpg,test,0,0.2\n"
                "id3,images/test/id3.jpg,test,1,0.1\n"
                "id4,images/test/id4.jpg,test,1,0.2\n",
                encoding="utf-8",
            )
            rater1.write_text(
                "image_id,blur_level,line_type\n"
                "id1,low,none\n"
                "id2,low,none\n"
                "id3,high,horizontal\n"
                "id4,high,horizontal\n",
                encoding="utf-8",
            )
            rater2.write_text(
                "image_id,blur_level,line_type\n"
                "id1,low,none\n"
                "id2,low,none\n"
                "id3,high,horizontal\n"
                "id4,high,diagonal\n",
                encoding="utf-8",
            )

            res = score_semantic_labels(
                assignments, rater1, ["blur_level", "line_type"], second_labels_path=rater2
            )
            self.assertEqual(res["attributes"]["blur_level"]["consistency"], {"purity": 1.0, "nmi": 1.0, "ari": 1.0})
            self.assertEqual(res["attributes"]["blur_level"]["cohens_kappa"], 1.0)
            self.assertLess(res["attributes"]["line_type"]["cohens_kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
