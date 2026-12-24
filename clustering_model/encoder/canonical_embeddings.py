"""Label-free loader joining DINOv2 embeddings with canonical image splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clustering_model.encoder.embedding_store import load_embeddings

CANONICAL_SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class CanonicalEmbeddingDataset:
    """Aligned embeddings, stable IDs, splits, and image paths without text labels."""

    image_ids: list[str]
    splits: np.ndarray
    file_paths: list[Path]
    embeddings: np.ndarray

    def subset(self, split_name: str) -> CanonicalEmbeddingDataset:
        if split_name not in CANONICAL_SPLITS:
            raise ValueError(f"split_name must be one of {CANONICAL_SPLITS}, got {split_name!r}")
        indices = np.flatnonzero(self.splits == split_name)
        return CanonicalEmbeddingDataset(
            image_ids=[self.image_ids[i] for i in indices],
            splits=self.splits[indices].copy(),
            file_paths=[self.file_paths[i] for i in indices],
            embeddings=np.asarray(self.embeddings[indices], dtype=np.float32),
        )


def _index_canonical_images(canonical_root: Path) -> dict[str, tuple[str, Path]]:
    images_root = canonical_root / "images"
    index: dict[str, tuple[str, Path]] = {}
    for split in CANONICAL_SPLITS:
        split_dir = images_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"canonical split directory missing: {split_dir}")
        for path in sorted(split_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image_id = path.stem
            if image_id in index:
                prev_split, prev_path = index[image_id]
                raise ValueError(
                    f"duplicate image_id {image_id!r} found at {prev_path} ({prev_split}) "
                    f"and {path} ({split})"
                )
            index[image_id] = (split, path)
    return index


def load_canonical_embeddings(
    embeddings_path: str | Path = Path("data/clustering/artifacts/dinov2_vits14_cls.npy"),
    canonical_root: str | Path = Path("data/canonical"),
    *,
    paths_path: str | Path | None = None,
) -> CanonicalEmbeddingDataset:
    """Load embeddings and align each image_id strictly with disk splits/paths."""
    embeddings, image_ids = load_embeddings(embeddings_path, paths_path=paths_path, mmap=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings contain non-finite values (NaN or Inf)")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("embeddings ID list contains duplicate image_id values")

    disk_index = _index_canonical_images(Path(canonical_root))
    id_set = set(image_ids)
    disk_set = set(disk_index)
    missing_on_disk = sorted(id_set - disk_set)
    missing_in_embeddings = sorted(disk_set - id_set)
    if missing_on_disk or missing_in_embeddings:
        raise ValueError(
            "embedding IDs do not match canonical images on disk: "
            f"missing_on_disk={len(missing_on_disk)}, "
            f"missing_in_embeddings={len(missing_in_embeddings)}"
        )

    splits = np.asarray([disk_index[image_id][0] for image_id in image_ids], dtype=str)
    file_paths = [disk_index[image_id][1] for image_id in image_ids]
    return CanonicalEmbeddingDataset(
        image_ids=list(image_ids),
        splits=splits,
        file_paths=file_paths,
        embeddings=embeddings,
    )
