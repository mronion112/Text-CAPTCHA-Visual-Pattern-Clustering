"""Score cluster assignments against independent manual visual labels (classic DM pipeline).

Supports both textbook DM3 external metrics (Accuracy/Purity, MI, Rand, Jaccard)
and complementary criteria (NMI, ARI, Cohen's Kappa).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from clustering_model.classic_dm.metrics import (
    compute_cohens_kappa,
    compute_textbook_external_metrics,
)

DEFAULT_ATTRIBUTES = [
    "distortion_level",
    "background_noise",
    "char_spacing_overlap",
    "font_style",
    "contrast_color_complexity",
]


def _load_indexed(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        image_id = (row.get("image_id") or "").strip()
        if not image_id:
            continue
        if image_id in out:
            raise ValueError(f"duplicate image_id {image_id!r} in {path}")
        out[image_id] = row
    return out


def score_labels(
    assignments_path: Path,
    labels_path: Path,
    attributes: list[str],
    *,
    second_labels_path: Path | None = None,
) -> dict[str, Any]:
    assignments = _load_indexed(assignments_path)
    primary = _load_indexed(labels_path)
    secondary = _load_indexed(second_labels_path) if second_labels_path else None

    results: dict[str, Any] = {
        "assignments_path": str(assignments_path),
        "labels_path": str(labels_path),
        "second_labels_path": str(second_labels_path) if second_labels_path else None,
        "attributes": {},
    }

    for attr in attributes:
        ref_vals: list[str] = []
        pred_vals: list[int] = []
        for image_id, row in sorted(primary.items()):
            val = (row.get(attr) or "").strip()
            if val and image_id in assignments:
                ref_vals.append(val)
                pred_vals.append(int(assignments[image_id]["cluster_id"]))

        if not ref_vals:
            results["attributes"][attr] = {"n_labeled": 0, "metrics": None, "cohens_kappa": None}
            continue

        entry: dict[str, Any] = {
            "n_labeled": len(ref_vals),
            "metrics": compute_textbook_external_metrics(ref_vals, pred_vals),
            "cohens_kappa": None,
        }
        if secondary is not None:
            ra: list[str] = []
            rb: list[str] = []
            for image_id in sorted(set(primary) & set(secondary)):
                va = (primary[image_id].get(attr) or "").strip()
                vb = (secondary[image_id].get(attr) or "").strip()
                if va and vb:
                    ra.append(va)
                    rb.append(vb)
            entry["n_inter_rater"] = len(ra)
            entry["cohens_kappa"] = compute_cohens_kappa(ra, rb) if ra else None
        results["attributes"][attr] = entry

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, default=Path("data/clustering_classic/assignments.csv"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--second-labels", type=Path, default=None)
    parser.add_argument("--attributes", nargs="+", default=DEFAULT_ATTRIBUTES)
    parser.add_argument("--output", type=Path, default=Path("outputs/classic_dm/semantic_consistency.json"))
    args = parser.parse_args()

    res = score_labels(args.assignments, args.labels, args.attributes, second_labels_path=args.second_labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved semantic consistency results to {args.output}")


if __name__ == "__main__":
    main()
