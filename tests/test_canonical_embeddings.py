from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from clustering_model.encoder.canonical_embeddings import load_canonical_embeddings
from clustering_model.encoder.embedding_store import save_embeddings


class CanonicalEmbeddingsTests(unittest.TestCase):
    def _create_fixture(self, root: Path) -> tuple[Path, Path]:
        canonical = root / "canonical"
        for split, name in (("train", "id_a"), ("valid", "id_b"), ("test", "id_c")):
            split_dir = canonical / "images" / split
            split_dir.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (120, 130, 140)).save(split_dir / f"{name}.jpg")

        emb_path = root / "embeddings.npy"
        vectors = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        save_embeddings(vectors, ["id_a", "id_b", "id_c"], emb_path)
        return emb_path, canonical

    def test_loads_and_subsets_by_disk_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            emb_path, canonical = self._create_fixture(Path(temporary))
            dataset = load_canonical_embeddings(emb_path, canonical)

            self.assertEqual(dataset.image_ids, ["id_a", "id_b", "id_c"])
            self.assertEqual(dataset.splits.tolist(), ["train", "valid", "test"])

            train = dataset.subset("train")
            self.assertEqual(train.image_ids, ["id_a"])
            self.assertEqual(train.file_paths[0].parent.name, "train")
            np.testing.assert_array_equal(train.embeddings, np.array([[1.0, 2.0]], dtype=np.float32))

    def test_rejects_missing_disk_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            emb_path, canonical = self._create_fixture(Path(temporary))
            (canonical / "images" / "test" / "id_c.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "do not match canonical images"):
                load_canonical_embeddings(emb_path, canonical)

    def test_rejects_duplicate_id_across_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            emb_path, canonical = self._create_fixture(Path(temporary))
            Image.new("RGB", (8, 8), (0, 0, 0)).save(canonical / "images" / "valid" / "id_a.jpg")
            with self.assertRaisesRegex(ValueError, "duplicate image_id"):
                load_canonical_embeddings(emb_path, canonical)


if __name__ == "__main__":
    unittest.main()
