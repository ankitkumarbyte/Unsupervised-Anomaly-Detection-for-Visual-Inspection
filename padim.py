"""
PaDiM — A Patch Distribution Modeling Framework for Anomaly Detection
======================================================================
Implementation of PaDiM (Defard et al., ICPR 2021).

Core idea:
  Each spatial position (i,j) in the feature map has its own multivariate
  Gaussian distribution N(μ_ij, Σ_ij) fitted from normal training patches.
  Anomaly score = Mahalanobis distance of test patch from its position's distribution.

Key advantages:
  - No negative / anomalous samples needed
  - Per-position distribution captures spatial context
  - Fast inference — only matrix-vector products at test time

Reference:
  Defard, T., Setkov, A., Loesch, A., Audigier, R. (2021).
  PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization.
  ICPR 2021.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from .feature_extractor import FeatureExtractor

logger = logging.getLogger(__name__)


class PaDiM:
    """
    PaDiM anomaly detection model.

    Fits a per-position multivariate Gaussian to patch embeddings from normal
    images. At test time, computes the Mahalanobis distance at each position
    to produce a pixel-level anomaly map.

    Args:
        backbone:        Pretrained backbone identifier.
        layers:          Layers to extract features from.
        input_size:      Expected square input resolution.
        n_components:    Randomly selected channels (dimensionality reduction).
        device:          Compute device.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        layers: list[str] = ("layer1", "layer2", "layer3"),
        input_size: int = 224,
        n_components: int = 550,
        device: str = "auto",
    ) -> None:
        self.backbone = backbone
        self.layers = list(layers)
        self.input_size = input_size
        self.n_components = n_components
        self.device = self._resolve_device(device)

        self.feature_extractor = FeatureExtractor(
            backbone=backbone, layers=self.layers, device=self.device
        )

        # Fitted parameters — set after .fit()
        self._means: Optional[Tensor] = None          # (H, W, D)
        self._cov_inv: Optional[Tensor] = None        # (H, W, D, D)
        self._selected_channels: Optional[Tensor] = None
        self._patch_shape: Optional[tuple[int, int]] = None
        self._is_fitted: bool = False

        logger.info(
            "PaDiM | backbone=%s | layers=%s | components=%d | device=%s",
            backbone, layers, n_components, self.device,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def fit(self, dataloader) -> "PaDiM":
        """
        Fit per-position Gaussian distributions on normal training images.

        Steps:
          1. Extract multi-scale features for all training images.
          2. Randomly select n_components channels (dimensionality reduction).
          3. For each spatial position, compute sample mean and covariance.
          4. Pre-invert covariance matrices (+ regularisation) for fast inference.
        """
        logger.info("Fitting PaDiM on training data...")

        # Collect all embeddings: list of (B, D, H, W)
        all_embeddings: list[Tensor] = []

        for batch in tqdm(dataloader, desc="PaDiM feature extraction"):
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(self.device)

            embedding = self._extract_embedding(images)  # (B, D, H, W)
            all_embeddings.append(embedding.cpu())

        # Stack: (N, D, H, W)
        embeddings = torch.cat(all_embeddings, dim=0)
        N, D, H, W = embeddings.shape
        self._patch_shape = (H, W)

        # Random channel selection (reduces compute while preserving performance)
        if D > self.n_components:
            idx = torch.randperm(D)[: self.n_components]
            self._selected_channels = idx
            embeddings = embeddings[:, idx, :, :]
            D = self.n_components

        logger.info("Computing per-position statistics: %d positions, D=%d, N=%d", H * W, D, N)

        # Reshape → (H*W, N, D) for vectorised stat computation
        embeddings = embeddings.permute(2, 3, 0, 1).reshape(H * W, N, D)

        means  = embeddings.mean(dim=1)          # (H*W, D)
        centered = embeddings - means.unsqueeze(1)  # (H*W, N, D)

        # Covariance: (H*W, D, D)
        cov = torch.bmm(centered.transpose(1, 2), centered) / (N - 1)

        # Tikhonov regularisation for numerical stability
        eps = 0.01
        eye = torch.eye(D, device=cov.device).unsqueeze(0).expand(H * W, -1, -1)
        cov = cov + eps * eye

        # Pre-invert — done once here, reused every inference call
        cov_inv = torch.linalg.inv(cov)   # (H*W, D, D)

        self._means   = means.reshape(H, W, D)
        self._cov_inv = cov_inv.reshape(H, W, D, D)
        self._is_fitted = True

        logger.info("PaDiM fitting complete.")
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, image: Tensor) -> tuple[float, np.ndarray]:
        """
        Compute image-level anomaly score and pixel-level heatmap.

        Anomaly score at each position = Mahalanobis distance:
            d(x) = sqrt[ (x - μ)ᵀ Σ⁻¹ (x - μ) ]

        Returns:
            (anomaly_score, heatmap) — score is max over spatial positions.
        """
        self._check_fitted()
        image = image.to(self.device)

        embedding = self._extract_embedding(image)  # (1, D, H, W)
        _, D, H, W = embedding.shape

        if self._selected_channels is not None:
            embedding = embedding[:, self._selected_channels, :, :]

        # (H, W, D) → flat → (H*W, D)
        test_patches = embedding.squeeze(0).permute(1, 2, 0).reshape(H * W, -1)
        test_patches = test_patches.cpu()

        means   = self._means.reshape(H * W, -1)     # (H*W, D)
        cov_inv = self._cov_inv.reshape(H * W, -1, -1)  # (H*W, D, D)

        delta   = (test_patches - means).unsqueeze(2)   # (H*W, D, 1)
        # d² = δᵀ Σ⁻¹ δ
        dist_sq = torch.bmm(torch.bmm(delta.transpose(1, 2), cov_inv), delta)
        score_map = dist_sq.sqrt().squeeze().reshape(H, W).numpy()

        # Upsample to input resolution
        score_tensor = torch.tensor(score_map)[None, None]
        heatmap = F.interpolate(
            score_tensor,
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze().numpy()

        anomaly_score = float(heatmap.max())
        return anomaly_score, heatmap

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "means":             self._means,
            "cov_inv":           self._cov_inv,
            "selected_channels": self._selected_channels,
            "patch_shape":       self._patch_shape,
            "backbone":          self.backbone,
            "layers":            self.layers,
            "input_size":        self.input_size,
            "n_components":      self.n_components,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("PaDiM saved to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "PaDiM":
        with open(path, "rb") as f:
            state = pickle.load(f)
        model = cls(
            backbone=state["backbone"],
            layers=state["layers"],
            input_size=state["input_size"],
            n_components=state["n_components"],
            device=device,
        )
        model._means             = state["means"]
        model._cov_inv           = state["cov_inv"]
        model._selected_channels = state["selected_channels"]
        model._patch_shape       = state["patch_shape"]
        model._is_fitted         = True
        return model

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_embedding(self, images: Tensor) -> Tensor:
        """Multi-scale feature extraction with spatial alignment."""
        feature_maps = self.feature_extractor(images)   # dict[str, Tensor]
        ref_h, ref_w = feature_maps[self.layers[0]].shape[2:]

        aligned = []
        for key in self.layers:
            fmap = feature_maps[key]
            if fmap.shape[2:] != (ref_h, ref_w):
                fmap = F.interpolate(fmap, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
            aligned.append(fmap)

        return torch.cat(aligned, dim=1)  # (B, D_total, H, W)

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call .fit(dataloader) first.")

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device
