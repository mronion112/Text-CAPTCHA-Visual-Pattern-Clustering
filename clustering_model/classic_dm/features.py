"""Classic label-free image feature extraction and textbook preprocessing.

Implements two classic representations directly grounded in DM 2 (Slides 7, 10, 16):
  1. `pixel_32x32`: Grayscale 32x32 flattened vector (1,024 dims), matching Labwork 2 (Semeion).
  2. `classic_visual`: Interpretable color/grayscale histograms, brightness & contrast
     statistics, spatial gradient texture, sharpness/blur proxies, and layout stats (94 dims).

Also implements train-only textbook preprocessing (DM 2.5 & DM 3):
  - Variance Filter (drop near-constant features, DM 2.5 Slide 16)
  - Z-score Standardization (StandardScaler, DM 3)
  - Optional PCA or TruncatedSVD dimensionality reduction (DM 3 Slides 24-38)

Never reads captcha_text or any ground-truth annotation file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

SPLITS = ("train", "valid", "test")
HIST_BINS = 12


@dataclass
class ClassicImageDataset:
    image_ids: list[str]
    splits: np.ndarray
    file_paths: list[Path]
    rel_paths: list[str]
    widths: np.ndarray
    heights: np.ndarray
    modes: list[str]
    X_pixel: np.ndarray
    X_visual: np.ndarray
    visual_feature_names: list[str]

    def mask(self, split: str) -> np.ndarray:
        return self.splits == split


def _safe_skew_kurt(flat: np.ndarray) -> tuple[float, float]:
    mean = float(flat.mean())
    std = float(flat.std())
    if std < 1e-8:
        return 0.0, 0.0
    z = (flat - mean) / std
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4) - 3.0)
    return skew, kurt


def _normalized_hist(channel: np.ndarray, bins: int = HIST_BINS) -> np.ndarray:
    hist, _ = np.histogram(channel, bins=bins, range=(0.0, 255.0))
    total = float(hist.sum())
    if total <= 0:
        return np.zeros(bins, dtype=np.float32)
    return (hist / total).astype(np.float32)


def get_visual_feature_names() -> list[str]:
    names: list[str] = []
    for ch in ("r", "g", "b", "gray"):
        for b in range(HIST_BINS):
            names.append(f"hist_{ch}_{b:02d}")
    for ch in ("r", "g", "b"):
        names.extend([f"{ch}_mean", f"{ch}_std"])
    names.extend(
        [
            "gray_mean",
            "gray_std",
            "gray_min",
            "gray_max",
            "gray_p05",
            "gray_p25",
            "gray_p50",
            "gray_p75",
            "gray_p95",
            "gray_iqr",
            "gray_contrast_p95_p05",
            "gray_skew",
            "gray_kurt",
            "sat_mean",
            "sat_std",
            "sat_p95",
            "ratio_near_black",
            "ratio_near_white",
            "ratio_dark_ink",
            "dx_mean",
            "dx_std",
            "dx_p95",
            "dy_mean",
            "dy_std",
            "dy_p95",
            "d45_mean",
            "d45_std",
            "dm45_mean",
            "dm45_std",
            "grad_mean",
            "grad_std",
            "grad_p95",
            "aniso_hv",
            "aniso_diag",
            "lap_var",
            "lap_mean_abs",
            "lap_p95_abs",
            "high_freq_ratio",
            "row_proj_std",
            "col_proj_std",
        ]
    )
    return names


def extract_pixel_vector(img: Image.Image, size: int = 32) -> np.ndarray:
    gray = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    return arr.reshape(-1)


def extract_visual_features(img: Image.Image) -> np.ndarray:
    rgb_img = img.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.float32)
    gray = np.asarray(rgb_img.convert("L"), dtype=np.float32)

    feats: list[float] = []

    # 1. Color & grayscale histograms (48 features)
    for c in range(3):
        feats.extend(_normalized_hist(rgb[:, :, c]).tolist())
    feats.extend(_normalized_hist(gray).tolist())

    # 2. RGB mean/std (6 features)
    for c in range(3):
        ch = rgb[:, :, c]
        feats.append(float(ch.mean()))
        feats.append(float(ch.std()))

    # 3. Grayscale intensity & contrast stats (13 features)
    flat_g = gray.reshape(-1)
    p05, p25, p50, p75, p95 = np.percentile(flat_g, [5, 25, 50, 75, 95])
    skew, kurt = _safe_skew_kurt(flat_g)
    feats.extend(
        [
            float(flat_g.mean()),
            float(flat_g.std()),
            float(flat_g.min()),
            float(flat_g.max()),
            float(p05),
            float(p25),
            float(p50),
            float(p75),
            float(p95),
            float(p75 - p25),
            float(p95 - p05),
            skew,
            kurt,
        ]
    )

    # 4. Saturation proxy (max RGB - min RGB) (3 features)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    feats.extend([float(sat.mean()), float(sat.std()), float(np.percentile(sat, 95))])

    # 5. Pixel proportion ratios (3 features)
    feats.extend(
        [
            float(np.mean(flat_g < 15.0)),
            float(np.mean(flat_g > 235.0)),
            float(np.mean(flat_g < 100.0)),
        ]
    )

    # 6. Texture / Spatial gradients (15 features)
    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    d45 = np.abs(gray[:-1, 1:] - gray[1:, :-1])
    dm45 = np.abs(gray[1:, 1:] - gray[:-1, :-1])
    grad = np.sqrt(dx[:-1, :] ** 2 + dy[:, :-1] ** 2)

    dx_mean = float(dx.mean())
    dy_mean = float(dy.mean())
    d45_mean = float(d45.mean())
    dm45_mean = float(dm45.mean())

    feats.extend(
        [
            dx_mean,
            float(dx.std()),
            float(np.percentile(dx, 95)),
            dy_mean,
            float(dy.std()),
            float(np.percentile(dy, 95)),
            d45_mean,
            float(d45.std()),
            dm45_mean,
            float(dm45.std()),
            float(grad.mean()),
            float(grad.std()),
            float(np.percentile(grad, 95)),
            float(dx_mean / (dy_mean + 1e-6)),
            float(d45_mean / (dm45_mean + 1e-6)),
        ]
    )

    # 7. Sharpness / blur & projection layout proxies (6 features)
    center = gray[1:-1, 1:-1]
    lap = 4.0 * center - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    lap_abs = np.abs(lap)
    feats.extend(
        [
            float(lap.var()),
            float(lap_abs.mean()),
            float(np.percentile(lap_abs, 95)),
            float(np.mean(lap_abs > 40.0)),
            float(gray.mean(axis=1).std()),
            float(gray.mean(axis=0).std()),
        ]
    )

    return np.asarray(feats, dtype=np.float32)


def extract_dataset_features(
    canonical_root: Path,
    *,
    pixel_size: int = 32,
) -> ClassicImageDataset:
    """Scan data/canonical/images/{train,valid,test}/*.jpg and extract both feature sets."""
    images_root = canonical_root / "images"
    canonical_resolved = canonical_root.resolve()

    records: list[tuple[str, str, Path, str]] = []
    for split in SPLITS:
        split_dir = images_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"missing split directory: {split_dir}")
        for path in sorted(split_dir.glob("*.jpg")):
            image_id = path.stem
            rel = path.resolve().relative_to(canonical_resolved).as_posix()
            records.append((image_id, split, path, rel))

    # Deterministic order by image_id
    records.sort(key=lambda r: r[0])

    image_ids: list[str] = []
    splits_list: list[str] = []
    file_paths: list[Path] = []
    rel_paths: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    modes: list[str] = []
    pixel_rows: list[np.ndarray] = []
    visual_rows: list[np.ndarray] = []

    for image_id, split, path, rel in records:
        with Image.open(path) as img:
            w, h = img.size
            mode = img.mode
            px = extract_pixel_vector(img, size=pixel_size)
            vis = extract_visual_features(img)
        image_ids.append(image_id)
        splits_list.append(split)
        file_paths.append(path)
        rel_paths.append(rel)
        widths.append(w)
        heights.append(h)
        modes.append(mode)
        pixel_rows.append(px)
        visual_rows.append(vis)

    return ClassicImageDataset(
        image_ids=image_ids,
        splits=np.asarray(splits_list),
        file_paths=file_paths,
        rel_paths=rel_paths,
        widths=np.asarray(widths, dtype=np.int32),
        heights=np.asarray(heights, dtype=np.int32),
        modes=modes,
        X_pixel=np.vstack(pixel_rows).astype(np.float32),
        X_visual=np.vstack(visual_rows).astype(np.float32),
        visual_feature_names=get_visual_feature_names(),
    )


class TextbookPreprocessor:
    """Train-only Variance Filter -> Z-score Standardization -> optional PCA/SVD.

    Strictly fits on training data only to prevent data leakage.
    """

    def __init__(
        self,
        *,
        variance_threshold: float = 1e-6,
        standardize: bool = True,
        reduction: str | None = None,
        n_components: int | float | None = None,
        random_state: int = 42,
    ) -> None:
        if reduction not in (None, "pca", "svd"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        self.variance_threshold = variance_threshold
        self.standardize = standardize
        self.reduction = reduction
        self.n_components = n_components
        self.random_state = random_state

        self.var_filter_: VarianceThreshold | None = None
        self.scaler_: StandardScaler | None = None
        self.reducer_: PCA | TruncatedSVD | None = None
        self.input_dim_: int | None = None
        self.after_filter_dim_: int | None = None
        self.output_dim_: int | None = None
        self.kept_mask_: np.ndarray | None = None
        self._fitted = False

    def fit(self, X_train: np.ndarray) -> TextbookPreprocessor:
        X = np.asarray(X_train, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"expected 2D matrix, got {X.shape}")
        self.input_dim_ = int(X.shape[1])

        self.var_filter_ = VarianceThreshold(threshold=self.variance_threshold)
        X_filt = self.var_filter_.fit_transform(X)
        self.kept_mask_ = self.var_filter_.get_support()
        self.after_filter_dim_ = int(X_filt.shape[1])

        if self.standardize:
            self.scaler_ = StandardScaler()
            X_scaled = self.scaler_.fit_transform(X_filt)
        else:
            self.scaler_ = None
            X_scaled = X_filt

        if self.reduction == "pca" and self.n_components is not None:
            self.reducer_ = PCA(n_components=self.n_components, random_state=self.random_state)
            X_out = self.reducer_.fit_transform(X_scaled)
            self.output_dim_ = int(X_out.shape[1])
        elif self.reduction == "svd" and self.n_components is not None:
            if isinstance(self.n_components, float):
                raise ValueError("TruncatedSVD requires integer n_components")
            n_comp = min(int(self.n_components), X_scaled.shape[1] - 1)
            self.reducer_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            X_out = self.reducer_.fit_transform(X_scaled)
            self.output_dim_ = int(X_out.shape[1])
        else:
            self.reducer_ = None
            self.output_dim_ = self.after_filter_dim_

        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted or self.var_filter_ is None:
            raise RuntimeError("TextbookPreprocessor must be fitted before transform()")
        arr = np.asarray(X, dtype=np.float32)
        out = self.var_filter_.transform(arr)
        if self.scaler_ is not None:
            out = self.scaler_.transform(out)
        if self.reducer_ is not None:
            out = self.reducer_.transform(out)
        return np.asarray(out, dtype=np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def summary(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("TextbookPreprocessor must be fitted before summary()")
        evr_sum = None
        if self.reducer_ is not None and hasattr(self.reducer_, "explained_variance_ratio_"):
            evr_sum = float(np.sum(self.reducer_.explained_variance_ratio_))
        return {
            "variance_threshold": self.variance_threshold,
            "standardize": self.standardize,
            "reduction": self.reduction,
            "n_components": self.n_components,
            "input_dim": self.input_dim_,
            "after_variance_filter_dim": self.after_filter_dim_,
            "output_dim": self.output_dim_,
            "explained_variance_sum": evr_sum,
            "random_state": self.random_state,
        }
