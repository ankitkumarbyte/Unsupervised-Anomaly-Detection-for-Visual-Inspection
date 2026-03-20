"""
Unit Tests — Anomaly Detection Metrics
========================================
Tests for image-level and pixel-level evaluation metrics.
"""

import numpy as np
import pytest
from src.evaluation.metrics import (
    compute_image_metrics,
    compute_pixel_metrics,
    compute_aupro,
    evaluate,
    _compute_iou,
)


class TestImageLevelMetrics:
    def test_perfect_separation(self):
        """Model perfectly separates normal and anomalous."""
        scores = np.array([0.1, 0.1, 0.9, 0.9])
        labels = np.array([0, 0, 1, 1])
        m = compute_image_metrics(scores, labels)
        assert m.auroc == pytest.approx(1.0)
        assert m.f1    == pytest.approx(1.0)
        assert m.aupr  == pytest.approx(1.0)

    def test_random_scores(self):
        """Random scores should yield AUROC ≈ 0.5."""
        rng = np.random.default_rng(42)
        scores = rng.uniform(0, 1, 200)
        labels = (rng.uniform(0, 1, 200) > 0.5).astype(int)
        m = compute_image_metrics(scores, labels)
        assert 0.35 < m.auroc < 0.65, f"Random AUROC should be ~0.5, got {m.auroc}"

    def test_inverse_scores(self):
        """Inverted scores should still work (AUROC accounts for direction)."""
        scores = np.array([0.9, 0.9, 0.1, 0.1])  # high = normal, low = anomaly
        labels = np.array([0, 0, 1, 1])
        m = compute_image_metrics(scores, labels)
        # AUROC = 0 means perfect but wrong direction
        assert m.auroc == pytest.approx(0.0)

    def test_requires_both_classes(self):
        """Should raise if only one class is present."""
        with pytest.raises(ValueError, match="both normal"):
            compute_image_metrics(np.array([0.5, 0.6, 0.7]), np.array([0, 0, 0]))

    def test_threshold_is_valid(self):
        scores = np.array([0.2, 0.8, 0.3, 0.9, 0.1, 0.95])
        labels = np.array([0, 1, 0, 1, 0, 1])
        m = compute_image_metrics(scores, labels)
        assert 0.0 <= m.threshold <= 1.0
        assert 0.0 <= m.precision <= 1.0
        assert 0.0 <= m.recall    <= 1.0

    def test_result_summary_is_string(self):
        scores = np.array([0.2, 0.8, 0.3, 0.9])
        labels = np.array([0, 1, 0, 1])
        m = compute_image_metrics(scores, labels)
        summary = m.summary()
        assert isinstance(summary, str)
        assert "AUROC" in summary

    def test_to_dict_keys(self):
        scores = np.array([0.2, 0.8, 0.3, 0.9])
        labels = np.array([0, 1, 0, 1])
        m = compute_image_metrics(scores, labels)
        d = m.to_dict()
        assert "image_auroc" in d
        assert "image_f1"    in d
        assert "threshold"   in d


class TestPixelLevelMetrics:
    def _make_data(self, n=4, h=32, w=32, seed=0):
        rng = np.random.default_rng(seed)
        heatmaps = rng.uniform(0, 1, (n, h, w)).astype(np.float32)
        gt_masks = (rng.uniform(0, 1, (n, h, w)) > 0.8).astype(np.int32)
        return heatmaps, gt_masks

    def test_perfect_heatmap(self):
        """Heatmap == gt_mask should give AUROC = 1."""
        gt = np.zeros((2, 16, 16), dtype=np.int32)
        gt[0, 4:8, 4:8] = 1
        heatmaps = gt.astype(np.float32)
        m = compute_pixel_metrics(heatmaps, gt)
        assert m.pixel_auroc == pytest.approx(1.0)

    def test_random_heatmap(self):
        heatmaps, gt_masks = self._make_data()
        m = compute_pixel_metrics(heatmaps, gt_masks)
        assert 0.0 <= m.pixel_auroc <= 1.0
        assert 0.0 <= m.aupro       <= 1.0
        assert 0.0 <= m.pixel_f1    <= 1.0
        assert 0.0 <= m.iou         <= 1.0

    def test_fixed_threshold(self):
        heatmaps, gt_masks = self._make_data()
        m = compute_pixel_metrics(heatmaps, gt_masks, threshold=0.5)
        assert m.threshold == pytest.approx(0.5)


class TestComputeIou:
    def test_perfect_overlap(self):
        pred = np.array([1, 1, 0, 0])
        gt   = np.array([1, 1, 0, 0])
        assert _compute_iou(pred, gt) == pytest.approx(1.0)

    def test_no_overlap(self):
        pred = np.array([1, 0, 0, 0])
        gt   = np.array([0, 1, 0, 0])
        assert _compute_iou(pred, gt) == pytest.approx(0.0)

    def test_partial_overlap(self):
        pred = np.array([1, 1, 0, 0])
        gt   = np.array([0, 1, 1, 0])
        # intersection=1, union=3
        assert _compute_iou(pred, gt) == pytest.approx(1 / 3, abs=1e-5)

    def test_all_zero(self):
        pred = np.zeros(10, dtype=int)
        gt   = np.zeros(10, dtype=int)
        assert _compute_iou(pred, gt) == pytest.approx(0.0)
