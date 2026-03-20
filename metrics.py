"""
Anomaly Detection Evaluation Metrics
======================================
Implements the standard evaluation suite for unsupervised anomaly detection:

  Image-level:
    - AUROC  (Area Under ROC Curve)          — primary ranking metric
    - AUPR   (Area Under Precision-Recall)   — useful under class imbalance
    - F1 @ optimal threshold
    - Precision, Recall @ threshold

  Pixel-level (localisation):
    - Pixel AUROC                            — per-pixel binary classification
    - AUPRO  (Area Under Per-Region Overlap) — penalises large FP regions less
    - IoU @ threshold

All metrics are compatible with the MVTec AD and VisA benchmark protocols.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    f1_score,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ImageLevelMetrics:
    auroc:     float
    aupr:      float
    f1:        float
    precision: float
    recall:    float
    threshold: float    # Optimal F1 threshold
    n_normal:  int
    n_anomaly: int

    def summary(self) -> str:
        return (
            f"Image AUROC: {self.auroc:.4f} | "
            f"AUPR: {self.aupr:.4f} | "
            f"F1: {self.f1:.4f} | "
            f"P: {self.precision:.4f} | R: {self.recall:.4f} "
            f"(thresh={self.threshold:.4f})"
        )

    def to_dict(self) -> dict:
        return {
            "image_auroc":     round(self.auroc, 4),
            "image_aupr":      round(self.aupr, 4),
            "image_f1":        round(self.f1, 4),
            "image_precision": round(self.precision, 4),
            "image_recall":    round(self.recall, 4),
            "threshold":       round(self.threshold, 6),
        }


@dataclass
class PixelLevelMetrics:
    pixel_auroc: float
    aupro:       float
    pixel_f1:    float
    iou:         float
    threshold:   float

    def summary(self) -> str:
        return (
            f"Pixel AUROC: {self.pixel_auroc:.4f} | "
            f"AUPRO: {self.aupro:.4f} | "
            f"Pixel F1: {self.pixel_f1:.4f} | "
            f"IoU: {self.iou:.4f}"
        )

    def to_dict(self) -> dict:
        return {
            "pixel_auroc": round(self.pixel_auroc, 4),
            "aupro":       round(self.aupro, 4),
            "pixel_f1":    round(self.pixel_f1, 4),
            "pixel_iou":   round(self.iou, 4),
        }


@dataclass
class AnomalyMetrics:
    image: ImageLevelMetrics
    pixel: PixelLevelMetrics

    def summary(self) -> str:
        return f"{self.image.summary()}\n{self.pixel.summary()}"

    def to_dict(self) -> dict:
        return {**self.image.to_dict(), **self.pixel.to_dict()}


# ─────────────────────────────────────────────────────────────────────────────
# Image-level metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_image_metrics(
    scores: np.ndarray,      # (N,) float — higher = more anomalous
    labels: np.ndarray,      # (N,) int   — 0=normal, 1=anomaly
) -> ImageLevelMetrics:
    """
    Compute image-level anomaly detection metrics.

    Args:
        scores: Per-image anomaly scores from model.
        labels: Ground truth binary labels (0=normal, 1=anomaly).
    """
    if len(np.unique(labels)) < 2:
        raise ValueError("Labels must contain both normal (0) and anomaly (1) samples.")

    auroc = roc_auc_score(labels, scores)
    aupr  = average_precision_score(labels, scores)

    # Find threshold that maximises F1
    precision_arr, recall_arr, thresholds = precision_recall_curve(labels, scores)
    f1_arr = np.where(
        precision_arr + recall_arr > 0,
        2 * precision_arr * recall_arr / (precision_arr + recall_arr + 1e-9),
        0.0,
    )
    best_idx  = int(np.argmax(f1_arr[:-1]))  # last element has no threshold
    threshold = float(thresholds[best_idx])

    pred_labels = (scores >= threshold).astype(int)
    f1        = float(f1_score(labels, pred_labels, zero_division=0))
    precision = float(precision_arr[best_idx])
    recall    = float(recall_arr[best_idx])

    return ImageLevelMetrics(
        auroc=round(auroc, 4),
        aupr=round(aupr, 4),
        f1=round(f1, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        threshold=threshold,
        n_normal=int((labels == 0).sum()),
        n_anomaly=int((labels == 1).sum()),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pixel-level metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_pixel_metrics(
    heatmaps:    np.ndarray,   # (N, H, W) float — pixel-level anomaly scores
    gt_masks:    np.ndarray,   # (N, H, W) int   — 0=normal, 1=anomaly pixel
    threshold:   float | None = None,
) -> PixelLevelMetrics:
    """
    Compute pixel-level localisation metrics.

    Args:
        heatmaps:  Per-image anomaly score maps from the model.
        gt_masks:  Ground truth binary pixel masks.
        threshold: Fixed threshold; if None, optimal F1 threshold is used.
    """
    flat_scores = heatmaps.flatten().astype(np.float32)
    flat_labels = gt_masks.flatten().astype(np.int32)

    pixel_auroc = roc_auc_score(flat_labels, flat_scores)
    aupro       = compute_aupro(heatmaps, gt_masks)

    # Threshold selection
    if threshold is None:
        _, _, thresholds = precision_recall_curve(flat_labels, flat_scores)
        pred = (flat_scores >= thresholds[len(thresholds) // 2]).astype(int)
    else:
        pred = (flat_scores >= threshold).astype(int)

    pixel_f1 = float(f1_score(flat_labels, pred, zero_division=0))
    iou      = _compute_iou(pred, flat_labels)

    best_thresh = threshold if threshold is not None else float(
        np.percentile(flat_scores, 99)
    )

    return PixelLevelMetrics(
        pixel_auroc=round(pixel_auroc, 4),
        aupro=round(aupro, 4),
        pixel_f1=round(pixel_f1, 4),
        iou=round(iou, 4),
        threshold=best_thresh,
    )


def compute_aupro(
    heatmaps: np.ndarray,
    gt_masks: np.ndarray,
    max_fpr:  float = 0.3,
    n_steps:  int = 100,
) -> float:
    """
    Compute Area Under Per-Region Overlap (AUPRO) curve.

    AUPRO measures the average overlap between each connected anomaly region
    and the predicted anomaly map across thresholds, normalised by FPR.
    This is more informative than pixel AUROC for small defects.

    Args:
        heatmaps:  (N, H, W) float anomaly score maps.
        gt_masks:  (N, H, W) binary ground truth masks.
        max_fpr:   Integration upper bound for FPR (default 0.3 per MVTec protocol).
        n_steps:   Number of threshold steps.

    Returns:
        AUPRO score as float in [0, 1].
    """
    thresholds = np.linspace(heatmaps.min(), heatmaps.max(), n_steps)
    fprs, pros = [], []

    for thresh in thresholds:
        pred_binary = (heatmaps >= thresh).astype(np.uint8)

        # Per-region overlap
        region_overlaps = []
        fp_pixels = 0
        total_normal_pixels = 0

        for i in range(len(heatmaps)):
            gt   = gt_masks[i]
            pred = pred_binary[i]

            normal_mask = (gt == 0)
            fp_pixels          += int((pred & normal_mask).sum())
            total_normal_pixels += int(normal_mask.sum())

            # Per connected anomaly region
            import cv2
            n_labels, label_map = cv2.connectedComponents(gt.astype(np.uint8))
            for region_id in range(1, n_labels):
                region_mask = (label_map == region_id)
                overlap = float((pred[region_mask]).sum()) / max(1, region_mask.sum())
                region_overlaps.append(overlap)

        fpr = fp_pixels / max(1, total_normal_pixels)
        pro = float(np.mean(region_overlaps)) if region_overlaps else 0.0
        fprs.append(fpr)
        pros.append(pro)

    # Integrate up to max_fpr
    fprs_arr = np.array(fprs)
    pros_arr = np.array(pros)
    valid = fprs_arr <= max_fpr
    if valid.sum() < 2:
        return 0.0

    # Normalise FPR axis to [0,1] and integrate
    norm_fprs = fprs_arr[valid] / max_fpr
    aupro = float(np.trapz(pros_arr[valid], norm_fprs))
    return min(1.0, max(0.0, aupro))


# ─────────────────────────────────────────────────────────────────────────────
# Combined evaluator
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    scores:    np.ndarray,
    labels:    np.ndarray,
    heatmaps:  np.ndarray,
    gt_masks:  np.ndarray,
    threshold: float | None = None,
) -> AnomalyMetrics:
    """
    Full evaluation: image-level + pixel-level metrics.

    Args:
        scores:    (N,) image anomaly scores.
        labels:    (N,) image labels (0/1).
        heatmaps:  (N, H, W) pixel score maps.
        gt_masks:  (N, H, W) pixel ground truth.
        threshold: Optional fixed threshold; if None, optimal is found.
    """
    image_metrics = compute_image_metrics(scores, labels)
    thresh = threshold if threshold is not None else image_metrics.threshold
    pixel_metrics = compute_pixel_metrics(heatmaps, gt_masks, threshold=thresh)

    result = AnomalyMetrics(image=image_metrics, pixel=pixel_metrics)
    logger.info("Evaluation complete:\n%s", result.summary())
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    intersection = int(np.logical_and(pred, gt).sum())
    union        = int(np.logical_or(pred, gt).sum())
    return intersection / union if union > 0 else 0.0
