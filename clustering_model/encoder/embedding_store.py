"""Read and write aligned DINOv2 embedding matrices and image IDs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_embeddings(embeddings: np.ndarray, paths: list[str], output_base: str | Path) -> None:
    """Save vectors as ``<base>.npy`` and aligned IDs as ``<base>.json``."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape {matrix.shape}")
    ordered_paths = list(paths)
    assert len(ordered_paths) == matrix.shape[0]
    base = Path(output_base)
    if base.suffix in {".npy", ".json"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    np.save(base.with_suffix(".npy"), matrix)
    base.with_suffix(".json").write_text(json.dumps(ordered_paths), encoding="utf-8")


def load_embeddings(npy_path: str | Path, paths_path: str | Path | None = None, *, mmap: bool = True):
    """Return ``(embeddings, paths)`` after checking their row counts."""
    npy_path = Path(npy_path)
    paths_path = Path(paths_path) if paths_path else npy_path.with_suffix(".json")
    embeddings = np.load(npy_path, mmap_mode="r" if mmap else None, allow_pickle=False)
    paths = json.loads(paths_path.read_text(encoding="utf-8"))
    if embeddings.ndim != 2 or len(paths) != embeddings.shape[0]:
        raise ValueError(f"embedding/path count mismatch: {embeddings.shape} vs {len(paths)}")
    return embeddings, paths
