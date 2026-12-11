"""Shared image encoder for drone and satellite disks.

Backbone: DINOv2 ViT-S/14 (self-supervised, 22M parameters, strong on aerial texture and layout).
Only the last few transformer blocks are fine-tuned: it fits a 4 GB GPU and keeps the general
features that make the model work on regions it has never seen.

Descriptor: [CLS token, mean of patch tokens] -> linear projection -> L2-normalised vector, so
cosine similarity is a plain dot product (the same retrieval as a text RAG system).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FEAT_DIM = 384  # ViT-S token width


def load_backbone() -> nn.Module:
    """DINOv2 ViT-S/14 via torch.hub (downloads code + ~85 MB weights on first call, then cached)."""
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")


class GeoEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, out_dim: int | None = 256, trainable_blocks: int = 4):
        """`out_dim=None` keeps the raw 768-d descriptor (used for the untrained baseline)."""
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        for block in list(self.backbone.blocks)[len(self.backbone.blocks) - trainable_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
        for p in self.backbone.norm.parameters():
            p.requires_grad = trainable_blocks > 0
        self.head = nn.Linear(2 * FEAT_DIM, out_dim) if out_dim else nn.Identity()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: uint8 or [0,1] float images, (B, 3, H, W) with H, W multiples of 14."""
        if x.dtype == torch.uint8:
            x = x.float() / 255
        tokens = self.backbone.forward_features((x - self.mean) / self.std)
        feat = torch.cat([tokens["x_norm_clstoken"], tokens["x_norm_patchtokens"].mean(1)], dim=1)
        return F.normalize(self.head(feat), dim=-1)


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE: drone i must pick satellite i out of the batch, and vice versa.

    The temperature is learned (as in CLIP), starting at 0.07.
    """

    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

    def forward(self, drone: torch.Tensor, sat: torch.Tensor) -> torch.Tensor:
        logits = self.log_scale.clamp(max=4.6).exp() * drone @ sat.T  # scale capped at 100
        target = torch.arange(len(drone), device=drone.device)
        return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
