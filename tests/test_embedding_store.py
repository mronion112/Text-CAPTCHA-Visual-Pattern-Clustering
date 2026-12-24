from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from clustering_model.encoder.embedding_store import (
    load_embeddings,
    save_embeddings,
    sort_embedding_records,
)


class EmbeddingStoreTests(unittest.TestCase):
    def test_sort_embedding_records_aligns_ids_splits_and_vectors(self) -> None:
        image_ids = ["sample_c", "sample_a", "sample_b"]
        splits = ["test", "train", "valid"]
        embeddings = np.array(
            [[3.0, 3.5], [1.0, 1.5], [2.0, 2.5]],
            dtype=np.float32,
        )

        sorted_ids, sorted_splits, sorted_embeddings = sort_embedding_records(
            image_ids, splits, embeddings
        )

        self.assertEqual(sorted_ids, ["sample_a", "sample_b", "sample_c"])
        self.assertEqual(sorted_splits, ["train", "valid", "test"])
        self.assertEqual(sorted_embeddings.dtype, np.float32)
        np.testing.assert_array_equal(
            sorted_embeddings,
            np.array([[1.0, 1.5], [2.0, 2.5], [3.0, 3.5]], dtype=np.float32),
        )

    def test_sort_embedding_records_rejects_mismatched_lengths(self) -> None:
        embeddings = np.zeros((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            sort_embedding_records(["a", "b"], ["train"], embeddings)
        with self.assertRaises(ValueError):
            sort_embedding_records(["a", "b", "c"], ["train", "valid", "test"], embeddings)
        with self.assertRaises(ValueError):
            sort_embedding_records(["a", "b"], ["train", "valid"], np.zeros((2,), dtype=np.float32))

    def test_save_and_load_embeddings_round_trip(self) -> None:
        image_ids = ["sample_a", "sample_b"]
        embeddings = np.array([[0.25, -1.5, 2.0], [3.0, 4.25, -0.5]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary:
            output_npy = Path(temporary) / "vectors.npy"
            save_embeddings(embeddings, image_ids, output_npy)

            loaded_embeddings, loaded_ids = load_embeddings(output_npy)
            self.assertEqual(loaded_ids, image_ids)
            self.assertEqual(loaded_embeddings.shape, (2, 3))
            self.assertEqual(loaded_embeddings.dtype, np.float32)
            np.testing.assert_array_equal(loaded_embeddings, embeddings)


if __name__ == "__main__":
    unittest.main()
