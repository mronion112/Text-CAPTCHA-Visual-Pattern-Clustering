"""Train-only feature normalization and PCA dimensionality reduction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


class FeatureReducer:
    """Optional L2 normalization followed by optional train-fitted PCA."""

    def __init__(
        self,
        *,
        l2_normalize_input: bool = True,
        n_components: int | float | None = None,
        whiten: bool = False,
        l2_normalize_output: bool = False,
        random_state: int = 42,
    ) -> None:
        self.l2_normalize_input = l2_normalize_input
        self.n_components = n_components
        self.whiten = whiten
        self.l2_normalize_output = l2_normalize_output
        self.random_state = random_state
        self.pca_: PCA | None = None
        self.input_dim_: int | None = None
        self.output_dim_: int | None = None
        self._fitted = False

    def fit(self, X_train: np.ndarray) -> FeatureReducer:
        matrix = np.asarray(X_train, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"X_train must be 2D, got shape {matrix.shape}")
        self.input_dim_ = int(matrix.shape[1])
        processed = _l2_normalize(matrix) if self.l2_normalize_input else matrix
        if self.n_components is not None:
            self.pca_ = PCA(
                n_components=self.n_components,
                whiten=self.whiten,
                random_state=self.random_state,
            )
            transformed = self.pca_.fit_transform(processed)
            self.output_dim_ = int(transformed.shape[1])
        else:
            self.pca_ = None
            self.output_dim_ = self.input_dim_
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureReducer must be fitted before calling transform()")
        matrix = np.asarray(X, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.input_dim_:
            raise ValueError(f"expected 2D input with {self.input_dim_} features, got {matrix.shape}")
        processed = _l2_normalize(matrix) if self.l2_normalize_input else matrix
        if self.pca_ is not None:
            processed = self.pca_.transform(processed)
        if self.l2_normalize_output:
            processed = _l2_normalize(processed)
        return np.asarray(processed, dtype=np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def summary(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("FeatureReducer must be fitted before calling summary()")
        explained = (
            float(np.sum(self.pca_.explained_variance_ratio_))
            if self.pca_ is not None
            else None
        )
        return {
            "l2_normalize_input": self.l2_normalize_input,
            "n_components": self.n_components,
            "whiten": self.whiten,
            "l2_normalize_output": self.l2_normalize_output,
            "random_state": self.random_state,
            "input_dim": self.input_dim_,
            "output_dim": self.output_dim_,
            "explained_variance_sum": explained,
        }
