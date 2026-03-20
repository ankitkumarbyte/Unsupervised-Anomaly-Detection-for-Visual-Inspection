"""
Unit Tests — Coreset Subsampling
=================================
"""

import torch
import pytest
from src.utils.coreset import greedy_coreset_subsampling, random_projection_subsampling


class TestGreedyCoreset:
    def test_output_shape(self):
        embeddings = torch.randn(500, 128)
        result = greedy_coreset_subsampling(embeddings, n_samples=50)
        assert result.shape == (50, 128)

    def test_n_samples_gte_n_returns_all(self):
        embeddings = torch.randn(30, 64)
        result = greedy_coreset_subsampling(embeddings, n_samples=100)
        assert len(result) == 30

    def test_coreset_is_subset(self):
        """Every selected point must be in the original embeddings."""
        embeddings = torch.randn(200, 64)
        result = greedy_coreset_subsampling(embeddings, n_samples=20)
        for point in result:
            dists = torch.cdist(point.unsqueeze(0), embeddings)
            assert dists.min().item() < 1e-5, "Selected point not found in originals"

    def test_deterministic_with_seed(self):
        embeddings = torch.randn(300, 64)
        r1 = greedy_coreset_subsampling(embeddings, n_samples=30, seed=42)
        r2 = greedy_coreset_subsampling(embeddings, n_samples=30, seed=42)
        assert torch.allclose(r1, r2)

    def test_different_seeds_differ(self):
        embeddings = torch.randn(300, 64)
        r1 = greedy_coreset_subsampling(embeddings, n_samples=30, seed=1)
        r2 = greedy_coreset_subsampling(embeddings, n_samples=30, seed=2)
        assert not torch.allclose(r1, r2)

    def test_n_samples_one(self):
        embeddings = torch.randn(100, 32)
        result = greedy_coreset_subsampling(embeddings, n_samples=1)
        assert result.shape == (1, 32)


class TestRandomSubsampling:
    def test_output_shape(self):
        embeddings = torch.randn(500, 128)
        result = random_projection_subsampling(embeddings, n_samples=50)
        assert result.shape == (50, 128)

    def test_deterministic(self):
        embeddings = torch.randn(200, 64)
        r1 = random_projection_subsampling(embeddings, 40, seed=0)
        r2 = random_projection_subsampling(embeddings, 40, seed=0)
        assert torch.allclose(r1, r2)
