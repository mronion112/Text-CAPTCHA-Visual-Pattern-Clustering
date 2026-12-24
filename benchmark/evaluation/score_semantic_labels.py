"""Score cluster assignments against independent manual visual attribute labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from benchmark.metrics.clustering_metrics import (
    compute_cohens_kappa,
    compute_semantic_consistency,
)

DEFAULT_ATTRIBUTES = [
    "distortion_level",
    "background_noise",
    "line_type",
    "blur_level",
    "contrast_level",
]


def _load_indexed_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        image_id = (row.get("image_id") or "").strip()
        if not image_id:
            continue
        if image_id in indexed:
            raise ValueError(f"duplicate image_id {image_id!r} in {path}")
        indexed[image_id] = row
    return indexed


def score_semantic_labels(
    assignments_path: Path,
    labels_path: Path,
    attributes: list[str],
    *,
    second_labels_path: Path | None = None,
) -> dict[str, Any]:
    """Compute Purity, NMI, ARI (and optional Cohen's Kappa) joined strictly by image_id."""
    assignments = _load_indexed_csv(assignments_path)
    primary = _load_indexed_csv(labels_path)
    secondary = _load_indexed_csv(second_labels_path) if second_labels_path else None

    results: dict[str, Any] = {
        "assignments_path": str(assignments_path),
        "labels_path": str(labels_path),
        "second_labels_path": str(second_labels_path) if second_labels_path else None,
        "attributes": {},
    }

    for attr in attributes:
        paired_ref: list[str] = []
        paired_cluster: list[int] = []
        for image_id, row in sorted(primary.items()):
            value = (row.get(attr) or "").strip()
            if not value or image_id not in assignments:
                continue
            paired_ref.append(value)
            paired_cluster.append(int(assignments[image_id]["cluster_id"]))

        if not paired_ref:
            results["attributes"][attr] = {
                "n_labeled": 0,
                "consistency": None,
                "cohens_kappa": None,
            }
            continue

        entry: dict[str, Any] = {
            "n_labeled": len(paired_ref),
            "consistency": compute_semantic_consistency(paired_ref, paired_cluster),
            "cohens_kappa": None,
        }

        if secondary is not None:
            rater_a: list[str] = []
            rater_b: list[str] = []
            for image_id in sorted(set(primary) & set(secondary)):
                va = (primary[image_id].get(attr) or "").strip()
                vb = (secondary[image_id].get(attr) or "").strip()
                if va and vb:
                    rater_a.append(va)
                    rater_b.append(vb)
            entry["n_inter_rater"] = len(rater_a)
            entry["cohens_kappa"] = compute_cohens_kappa(rater_a, rater_b) if rater_a else None

        results["attributes"][attr] = entry

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=Path("data/clustering/assignments.csv"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--second-labels", type=Path, default=None)
    parser.add_argument("--attributes", nargs="+", default=DEFAULT_ATTRIBUTES)
    parser.add_argument("--output", type=Path, default=Path("benchmark/results/semantic_consistency.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = score_semantic_labels(
        args.assignments,
        args.labels,
        args.attributes,
        second_labels_path=args.second_labels,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved semantic consistency results to {args.output}")


if __name__ == "__main__":
    main()
