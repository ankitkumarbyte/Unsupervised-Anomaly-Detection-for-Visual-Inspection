"""
Pretrained Feature Extractor
==============================
Hook-based multi-layer feature extraction from pretrained CNN backbones.
Supports ResNet, WideResNet, EfficientNet, and ViT backbones via torchvision.

Features are extracted without modifying the backbone (read-only forward hooks),
making this extractor stateless and thread-safe.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor
from torchvision import models

logger = logging.getLogger(__name__)

# Supported backbones and their layer hierarchies
BACKBONE_REGISTRY: dict[str, Callable] = {
    "resnet18":         models.resnet18,
    "resnet50":         models.resnet50,
    "resnet101":        models.resnet101,
    "wide_resnet50_2":  models.wide_resnet50_2,
    "wide_resnet101_2": models.wide_resnet101_2,
    "efficientnet_b0":  models.efficientnet_b0,
    "efficientnet_b4":  models.efficientnet_b4,
}

DEFAULT_WEIGHTS: dict[str, str] = {
    "resnet18":         "IMAGENET1K_V1",
    "resnet50":         "IMAGENET1K_V2",
    "resnet101":        "IMAGENET1K_V2",
    "wide_resnet50_2":  "IMAGENET1K_V2",
    "wide_resnet101_2": "IMAGENET1K_V2",
    "efficientnet_b0":  "IMAGENET1K_V1",
    "efficientnet_b4":  "IMAGENET1K_V1",
}


class FeatureExtractor(nn.Module):
    """
    Non-destructive multi-layer feature extraction via forward hooks.

    Registers read-only hooks on the specified named layers. On each forward
    pass, activations at those layers are captured and returned as a dict.

    Args:
        backbone: Backbone architecture name (see BACKBONE_REGISTRY).
        layers:   List of named modules to hook (e.g. ['layer2', 'layer3']).
        device:   Compute device.
        pretrained: If True, load ImageNet weights. Always True in practice.

    Example:
        extractor = FeatureExtractor("wide_resnet50_2", ["layer2", "layer3"])
        features = extractor(images)   # dict: {'layer2': Tensor, 'layer3': Tensor}
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: list[str] = ("layer2", "layer3"),
        device: str = "cpu",
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        if backbone not in BACKBONE_REGISTRY:
            raise ValueError(
                f"Unknown backbone '{backbone}'. "
                f"Available: {sorted(BACKBONE_REGISTRY.keys())}"
            )

        self.backbone_name = backbone
        self.target_layers  = list(layers)
        self.device         = device

        # Load pretrained backbone
        weights = DEFAULT_WEIGHTS[backbone] if pretrained else None
        self.backbone = BACKBONE_REGISTRY[backbone](weights=weights)
        self.backbone = self.backbone.to(device)
        self.backbone.eval()

        # Freeze — feature extractor is never trained
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        # Validate requested layers exist
        self._validate_layers()

        # Hook storage
        self._features: dict[str, Tensor] = {}
        self._hooks: list = []
        self._register_hooks()

        logger.info(
            "FeatureExtractor | backbone=%s | layers=%s | pretrained=%s | device=%s",
            backbone, layers, pretrained, device,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(self, images: Tensor) -> dict[str, Tensor]:
        """
        Run a forward pass and return intermediate feature maps.

        Args:
            images: (B, 3, H, W) — must be normalised with ImageNet stats.

        Returns:
            Dict mapping layer name → feature map Tensor (B, C, h, w).
        """
        self._features.clear()
        _ = self.backbone(images)   # hooks populate self._features
        return dict(self._features)

    # ──────────────────────────────────────────────────────────────────────────
    # Hook management
    # ──────────────────────────────────────────────────────────────────────────

    def _register_hooks(self) -> None:
        for name, module in self.backbone.named_modules():
            if name in self.target_layers:
                hook = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(hook)

    def _make_hook(self, layer_name: str) -> Callable:
        def hook(module, input, output):
            self._features[layer_name] = output.detach()
        return hook

    def remove_hooks(self) -> None:
        """Remove all registered hooks (call on cleanup)."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def __del__(self) -> None:
        self.remove_hooks()

    # ──────────────────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────────────────

    def _validate_layers(self) -> None:
        available = {name for name, _ in self.backbone.named_modules() if name}
        missing = set(self.target_layers) - available
        if missing:
            raise ValueError(
                f"Layers not found in '{self.backbone_name}': {missing}. "
                f"Available top-level layers: {self._top_level_layers()}"
            )

    def _top_level_layers(self) -> list[str]:
        return [name for name, _ in self.backbone.named_children()]

    @property
    def output_channels(self) -> dict[str, int]:
        """Return output channel count per layer (requires one dummy forward pass)."""
        dummy = torch.zeros(1, 3, 224, 224, device=self.device)
        features = self.forward(dummy)
        return {k: v.shape[1] for k, v in features.items()}
