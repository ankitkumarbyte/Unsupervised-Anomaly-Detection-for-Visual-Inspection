"""
PatchCore — Towards Total Recall in Industrial Anomaly Detection
================================================================
Implementation of PatchCore (Roth et al., CVPR 2022).

Core idea:
  1. Extract locally-aware patch embeddings from mid-level CNN layers.
  2. Build a memory bank of normal patch features.
  3. Apply greedy coreset subsampling (Johnson-Lindenstrauss) to keep it tractable.
  4. At test time, score each patch by KNN distance to the memory bank.
  5. Aggregate patch scores into a pixel-level anomaly map.

Achieves 99.1% mean AUROC on MVTec AD — no defect labels required.

Reference:
  Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., Gehler, P. (2022).
  Towards Total Recall in Industrial Anomaly Detection. CVPR 2022.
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
from ..utils.coreset import greedy_coreset_subsampling

logger = logging.getLogger(__name__)


class PatchCore:
    """
    PatchCore anomaly detection model.

    Fits on a set of normal training images, then scores test images by
    measuring the maximum KNN distance from their patch features to the
    memory bank of normal patch features.

    Args:
        backbone:       Pretrained CNN backbone name.
        layers:         List of layer names to extract features from.
        input_size:     Input image size (square).
        coreset_ratio:  Fraction of patches to retain via coreset subsampling.
        knn_k:          Number of nearest neighbours for scoring.
        device:         Compute device ('auto', 'cuda', 'cpu').
        embedding_dim:  Target dimensionality after random projection.

    Usage:
        model = PatchCore(backbone="wide_resnet50_2", coreset_ratio=0.1)
        model.fit(train_dataloader)
        score, heatmap = model.predict(image_tensor)
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: list[str] = ("layer2", "layer3"),
        input_size: int = 224,
        coreset_ratio: float = 0.1,
        knn_k: int = 9,
        device: str = "auto",
        embedding_dim: int = 1024,
    ) -> None:
        self.backbone = backbone
        self.layers = list(layers)
        self.input_size = input_size
        self.coreset_ratio = coreset_ratio
        self.knn_k = knn_k
        self.embedding_dim = embedding_dim
        self.device = self._resolve_device(device)

        self.feature_extractor = FeatureExtractor(
            backbone=backbone, layers=self.layers, device=self.device
        )

        # Memory bank — set after fit()
        self._memory_bank: Optional[Tensor] = None
        self._patch_shape: Optional[tuple[int, int]] = None   # (H_patch, W_patch)
        self._is_fitted: bool = False

        logger.info(
            "PatchCore | backbone=%s | layers=%s | coreset=%.0f%% | k=%d | device=%s",
            backbone, layers, coreset_ratio * 100, knn_k, self.device,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def fit(self, dataloader) -> "PatchCore":
        """
        Build memory bank from normal training images.

        Args:
            dataloader: Yields (images,) or (images, _) with images ∈ [B, 3, H, W].

        Returns:
            self (for chaining)
        """
        logger.info("Building PatchCore memory bank from training data...")
        all_embeddings: list[Tensor] = []

        for batch in tqdm(dataloader, desc="Extracting features"):
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(self.device)

            embeddings = self._extract_patch_embeddings(images)  # (B*P, D)
            all_embeddings.append(embeddings.cpu())

        full_bank = torch.cat(all_embeddings, dim=0)  # (N_patches_total, D)
        logger.info("Raw memory bank: %s patches, dim=%d", full_bank.shape[0], full_bank.shape[1])

        # Coreset subsampling — keeps memory bank tractable
        n_keep = max(1, int(len(full_bank) * self.coreset_ratio))
        self._memory_bank = greedy_coreset_subsampling(full_bank, n_keep)
        logger.info("Coreset memory bank: %d patches (%.1f%% retained)",
                    len(self._memory_bank), self.coreset_ratio * 100)

        self._is_fitted = True
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, image: Tensor) -> tuple[float, np.ndarray]:
        """
        Compute anomaly score and pixel-level heatmap for one image.

        Args:
            image: Single image tensor of shape (1, 3, H, W), normalised.

        Returns:
            (anomaly_score, heatmap) where:
                anomaly_score: float — higher = more anomalous
                heatmap:       np.ndarray (H, W) float32, same spatial size as input
        """
        self._check_fitted()
        image = image.to(self.device)

        patch_embeddings = self._extract_patch_embeddings(image)   # (P, D)
        patch_scores     = self._knn_score(patch_embeddings)        # (P,)

        H_patch, W_patch = self._patch_shape
        score_map = patch_scores.reshape(H_patch, W_patch).cpu().numpy()

        # Upsample to original image resolution
        score_map_tensor = torch.tensor(score_map)[None, None]  # (1,1,H,W)
        heatmap = F.interpolate(
            score_map_tensor,
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze().numpy()

        anomaly_score = float(heatmap.max())
        return anomaly_score, heatmap

    @torch.no_grad()
    def predict_batch(self, images: Tensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Batch inference — returns scores and heatmaps for all images.

        Returns:
            scores:   (B,) float array
            heatmaps: (B, H, W) float array
        """
        self._check_fitted()
        scores, heatmaps = [], []
        for i in range(len(images)):
            score, hmap = self.predict(images[i : i + 1])
            scores.append(score)
            heatmaps.append(hmap)
        return np.array(scores), np.stack(heatmaps)

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Serialize the fitted memory bank and config to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "memory_bank":   self._memory_bank,
            "patch_shape":   self._patch_shape,
            "backbone":      self.backbone,
            "layers":        self.layers,
            "input_size":    self.input_size,
            "coreset_ratio": self.coreset_ratio,
            "knn_k":         self.knn_k,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "PatchCore":
        """Load a previously fitted PatchCore model."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        model = cls(
            backbone=state["backbone"],
            layers=state["layers"],
            input_size=state["input_size"],
            coreset_ratio=state["coreset_ratio"],
            knn_k=state["knn_k"],
            device=device,
        )
        model._memory_bank = state["memory_bank"]
        model._patch_shape = state["patch_shape"]
        model._is_fitted   = True
        logger.info("Model loaded from %s | memory_bank=%s", path, model._memory_bank.shape)
        return model

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_patch_embeddings(self, images: Tensor) -> Tensor:
        """
        Extract and concatenate multi-scale patch embeddings from CNN layers.

        1. Forward pass through backbone — collect feature maps at each layer.
        2. Upsample all maps to the same spatial resolution (layer2 size).
        3. Concatenate channel-wise → (B, D_total, H, W).
        4. Reshape to (B*H*W, D_total) — one vector per spatial patch.
        5. Apply random projection to target embedding_dim.
        """
        feature_maps: dict[str, Tensor] = self.feature_extractor(images)

        # Reference size = first layer's spatial resolution
        ref_key = self.layers[0]
        ref_h, ref_w = feature_maps[ref_key].shape[2:]

        aligned = []
        for key in self.layers:
            fmap = feature_maps[key]
            if fmap.shape[2:] != (ref_h, ref_w):
                fmap = F.interpolate(fmap, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
            aligned.append(fmap)

        # (B, D_total, H, W)
        combined = torch.cat(aligned, dim=1)
        B, D, H, W = combined.shape

        # Store patch grid shape for score map reconstruction
        self._patch_shape = (H, W)

        # Reshape → (B*H*W, D)
        patches = combined.permute(0, 2, 3, 1).reshape(-1, D)

        # Random projection to reduce dimensionality (Johnson-Lindenstrauss)
        if D != self.embedding_dim:
            patches = self._random_project(patches, D)

        return patches   # (B*H*W, embedding_dim)

    def _random_project(self, x: Tensor, in_dim: int) -> Tensor:
        """Lazy random projection matrix — created once, reused thereafter."""
        if not hasattr(self, "_proj_matrix") or self._proj_matrix.shape[0] != in_dim:
            self._proj_matrix = torch.randn(in_dim, self.embedding_dim, device=self.device)
            self._proj_matrix = F.normalize(self._proj_matrix, dim=0)
        return x @ self._proj_matrix

    def _knn_score(self, patch_embeddings: Tensor) -> Tensor:
        """
        Score each query patch by its distance to the k nearest memory bank entries.
        Uses max-of-k-distances as the anomaly score (as in original paper).

        Returns: (N_patches,) anomaly scores
        """
        bank = self._memory_bank.to(self.device)   # (M, D)
        query = patch_embeddings                   # (N, D)

        # Pairwise L2 distances — efficient via expanded dot product
        dist_matrix = torch.cdist(query, bank, p=2)   # (N, M)
        knn_dists, _ = dist_matrix.topk(self.knn_k, dim=1, largest=False)  # (N, k)

        # Anomaly score = distance to nearest normal patch (k=1 in final score)
        return knn_dists[:, 0]

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._memory_bank is None:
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
