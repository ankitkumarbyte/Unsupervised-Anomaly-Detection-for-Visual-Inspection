"""
Greedy Coreset Subsampling
============================
Implements approximate greedy k-centre coreset subsampling for PatchCore's
memory bank compression.

Problem: Given N patch embeddings, select a representative subset of size k
         such that the maximum distance from any point to its nearest centre
         is minimised (k-centre problem).

Algorithm: Greedy farthest-point sampling
  1. Start with a random seed point.
  2. Iteratively add the point with the MAXIMUM distance to its nearest
     already-selected centre.
  3. Stop when k centres are selected.

This greedy approach guarantees a 2-approximation to the optimal k-centre.

Memory optimisation: Uses Johnson-Lindenstrauss random projection to reduce
dimensionality before distance computations, trading minor accuracy for
significant speed and memory savings on large feature banks.

Reference:
  Roth et al. (CVPR 2022), PatchCore — Appendix A.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


def greedy_coreset_subsampling(
    embeddings: Tensor,
    n_samples: int,
    projection_dim: int = 128,
    device: str = "cpu",
    seed: int = 0,
) -> Tensor:
    """
    Select a representative coreset of n_samples from the input embeddings.

    Args:
        embeddings:     (N, D) float tensor — full set of patch embeddings.
        n_samples:      Target coreset size k.
        projection_dim: Dimensionality for JL projection (used only during
                        centre selection, not in stored coreset).
        device:         Device for computation ('cpu' or 'cuda').
        seed:           Random seed for reproducibility.

    Returns:
        (k, D) coreset tensor — subset of the original embeddings.
    """
    N, D = embeddings.shape

    if n_samples >= N:
        logger.info("Coreset: n_samples=%d >= N=%d, returning all.", n_samples, N)
        return embeddings

    torch.manual_seed(seed)
    embeddings = embeddings.to(device)

    # Johnson-Lindenstrauss projection for efficient distance computation
    proj_dim = min(projection_dim, D)
    proj_matrix = torch.randn(D, proj_dim, device=device)
    proj_matrix = proj_matrix / proj_matrix.norm(dim=0, keepdim=True)

    projected = embeddings @ proj_matrix   # (N, proj_dim)

    # Greedy farthest-point sampling on projected embeddings
    selected_indices = _farthest_point_sampling(projected, n_samples, seed)

    logger.info(
        "Coreset subsampling: %d → %d patches (%.1f%% retained)",
        N, n_samples, 100 * n_samples / N,
    )

    # Return original (non-projected) embeddings at selected indices
    return embeddings[selected_indices].cpu()


def _farthest_point_sampling(
    points: Tensor,
    k: int,
    seed: int = 0,
) -> Tensor:
    """
    Greedy farthest-point sampling — O(N * k) time, O(N) memory.

    Args:
        points: (N, D) — candidate points.
        k:      Number of centres to select.
        seed:   Random seed for initial point selection.

    Returns:
        (k,) integer tensor of selected indices.
    """
    N = len(points)
    torch.manual_seed(seed)

    selected = torch.zeros(k, dtype=torch.long, device=points.device)
    selected[0] = torch.randint(0, N, (1,)).item()

    # min_distances[i] = distance from point i to its nearest centre
    min_distances = torch.full((N,), float("inf"), device=points.device)

    for i in range(1, k):
        latest_centre = points[selected[i - 1]].unsqueeze(0)  # (1, D)

        # Distances to latest centre
        dists = torch.cdist(points, latest_centre).squeeze(1)   # (N,)

        # Update running minimums
        min_distances = torch.minimum(min_distances, dists)

        # Next centre = point farthest from all existing centres
        selected[i] = torch.argmax(min_distances)

    return selected


def random_projection_subsampling(
    embeddings: Tensor,
    n_samples: int,
    seed: int = 0,
) -> Tensor:
    """
    Simpler alternative: random uniform subsampling.
    Faster but less representative than greedy coreset.
    Use for quick experimentation only.
    """
    torch.manual_seed(seed)
    idx = torch.randperm(len(embeddings))[:n_samples]
    return embeddings[idx]
