"""Convert a legacy DINOv2 ID-to-vector JSON file to an aligned NPY/JSON pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clustering_model.encoder.embedding_store import save_embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path("data/clustering/artifacts/dinov2_vits14_cls.json"))
    parser.add_argument("--output", type=Path, default=Path("data/clustering/artifacts/dinov2_vits14_cls.npy"))
    args = parser.parse_args()
    legacy = json.loads(args.source.read_text(encoding="utf-8"))
    if not isinstance(legacy, dict):
        raise ValueError("legacy JSON must be an object mapping image IDs to vectors")
    paths = list(legacy)
    embeddings = np.asarray([legacy[path] for path in paths], dtype=np.float32)
    save_embeddings(embeddings, paths, args.output)
    print(f"Converted {len(paths)} vectors to {args.output}")


if __name__ == "__main__":
    main()
