"""Extract label-free DINOv2 image embeddings for visual clustering."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from clustering_model.encoder.vision_input import iter_vision_samples
from clustering_model.encoder.embedding_store import save_embeddings


MODEL_NAMES = ("dinov2_vits14", "dinov2_vitb14")
IMAGE_SIZE = 224
BATCH_SIZE = 32
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-inputs", type=Path, default=Path("data/canonical/vision_inputs.csv"))
    parser.add_argument("--canonical-root", type=Path, default=Path("data/canonical"))
    parser.add_argument(
        "--ground-truth-manifest",
        type=Path,
        default=Path("data/canonical/manifest.csv"),
        help="canonical manifest; captcha_text is exported separately for evaluation only",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/clustering/artifacts/dinov2_vits14_cls.npy"),
    )
    parser.add_argument("--model", choices=MODEL_NAMES, default="dinov2_vits14")
    parser.add_argument("--pooling", choices=("cls", "mean_patch", "cls_and_mean_patch"), default="cls")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device string")
    parser.add_argument(
        "--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
        help="inference precision; auto uses fp16 on CUDA and fp32 on CPU",
    )
    parser.add_argument(
        "--no-ground-truth-export",
        action="store_true",
        help="skip the separate image_id/split/captcha_text evaluation sidecar",
    )
    return parser.parse_args()


def export_ground_truth(manifest: Path, output: Path, image_ids: list[str], splits: list[str]) -> None:
    """Write aligned labels separately; they must never enter the embedding matrix."""
    labels: dict[str, tuple[str, str]] = {}
    with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "captcha_text", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"ground-truth manifest must contain {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            image_id = (row.get("image_id") or "").strip()
            if not image_id or image_id in labels:
                raise ValueError(f"empty or duplicate image_id in ground-truth manifest at line {line}")
            labels[image_id] = ((row.get("captcha_text") or "").strip(), (row.get("split") or "").strip())

    missing = [image_id for image_id in image_ids if image_id not in labels]
    mismatched = [
        image_id
        for image_id, split in zip(image_ids, splits)
        if image_id in labels and labels[image_id][1] != split
    ]
    if missing or mismatched:
        raise ValueError(
            f"ground-truth ID/split mismatch: missing={len(missing)}, "
            f"split_mismatch={len(mismatched)}"
        )
    sidecar = output.with_name(output.stem + "_ground_truth.csv")
    with sidecar.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "split", "captcha_text"])
        writer.writerows(
            (image_id, split, labels[image_id][0])
            for image_id, split in zip(image_ids, splits)
        )


def state_dict_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available")
    return device


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if not args.vision_inputs.is_file():
        raise FileNotFoundError(args.vision_inputs)
    if not args.no_ground_truth_export and not args.ground_truth_manifest.is_file():
        raise FileNotFoundError(args.ground_truth_manifest)

    device = select_device(args.device)
    # GitHub's unauthenticated API rate limit can block Hub's fork validation;
    # the repository is explicitly pinned here to the upstream owner/name.
    model = torch.hub.load(
        "facebookresearch/dinov2", args.model, trust_repo=True, skip_validation=True
    )
    model.eval().to(device)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    precision = args.precision
    if precision == "auto":
        precision = "fp16" if use_cuda else "fp32"
    if precision == "fp16" and not use_cuda:
        raise ValueError("fp16 inference is supported here only on CUDA; use --precision fp32")
    if precision == "bf16" and not use_cuda:
        raise ValueError("bf16 inference is supported here only on CUDA")
    autocast_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    weight_hash = state_dict_sha256(model)

    preprocess = transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )

    image_ids: list[str] = []
    splits: list[str] = []
    vectors: list[np.ndarray] = []
    pending_tensors: list[torch.Tensor] = []
    pending_samples: list[tuple[str, str]] = []
    started = time.monotonic()
    batch_count = 0

    def encode_pending() -> None:
        nonlocal batch_count
        if not pending_tensors:
            return
        batch = torch.stack(pending_tensors)
        if use_cuda:
            batch = batch.pin_memory()
        batch = batch.to(device, non_blocking=use_cuda)
        amp_context = torch.autocast(device_type="cuda", dtype=autocast_dtype) if autocast_dtype else nullcontext()
        with torch.inference_mode(), amp_context:
            features = model.forward_features(batch)
            cls = features["x_norm_clstoken"]
            patches = features["x_norm_patchtokens"].mean(dim=1)
            if args.pooling == "cls":
                embedding = cls
            elif args.pooling == "mean_patch":
                embedding = patches
            else:
                embedding = torch.cat((cls, patches), dim=1)
        vectors.extend(embedding.float().cpu().numpy())
        image_ids.extend(image_id for image_id, _ in pending_samples)
        splits.extend(split for _, split in pending_samples)
        pending_tensors.clear()
        pending_samples.clear()
        batch_count += 1
        if batch_count % 10 == 0:
            elapsed = max(time.monotonic() - started, 1e-6)
            print(f"Encoded {len(image_ids)} images ({len(image_ids) / elapsed:.1f} images/s)", flush=True)

    for sample in iter_vision_samples(args.vision_inputs, args.canonical_root):
        try:
            pending_tensors.append(preprocess(sample.image))
        finally:
            sample.image.close()
        pending_samples.append((sample.image_id, sample.split))
        if len(pending_tensors) == args.batch_size:
            encode_pending()
    encode_pending()

    if not vectors:
        raise ValueError("no images were found in the label-free vision input")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    embeddings = np.asarray(vectors, dtype=np.float32)
    if args.output.suffix.lower() in {".npy", ".json"}:
        ordered_ids = sorted(zip(image_ids, embeddings), key=lambda item: item[0])
        image_ids = [item[0] for item in ordered_ids]
        embeddings = np.asarray([item[1] for item in ordered_ids], dtype=np.float32)
        save_embeddings(embeddings, image_ids, args.output)
    elif args.output.suffix.lower() == ".npz":
        np.savez_compressed(
            args.output,
            image_ids=np.asarray(image_ids, dtype=np.str_),
            splits=np.asarray(splits, dtype=np.str_),
            embeddings=embeddings,
        )
    else:
        raise ValueError("--output must end in .json or .npz")
    metadata = {
        "model": args.model,
        "repository": "https://github.com/facebookresearch/dinov2",
        "weights_sha256": weight_hash,
        "pooling": args.pooling,
        "embedding_dimension": int(embeddings.shape[1]),
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "resize": "bicubic exact square resize; canonical source is preserved",
        "normalization_mean": MEAN,
        "normalization_std": STD,
        "batch_size": args.batch_size,
        "device": str(device),
        "precision": precision,
        "image_count": len(image_ids),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "vision_inputs": str(args.vision_inputs),
        "canonical_root": str(args.canonical_root),
        "output_order": "row i in embeddings matches image_ids[i] and splits[i]",
        "ground_truth_sidecar": (
            str(args.output.with_name(args.output.stem + "_ground_truth.csv"))
            if not args.no_ground_truth_export
            else None
        ),
        "ground_truth_usage": "evaluation only; never included in embeddings or clustering features",
    }
    metadata_path = args.output.with_name(args.output.stem + "_metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    if not args.no_ground_truth_export:
        export_ground_truth(args.ground_truth_manifest, args.output, image_ids, splits)
    print(f"Saved {len(image_ids)} embeddings ({embeddings.shape[1]} dimensions) to {args.output}")


if __name__ == "__main__":
    main()
