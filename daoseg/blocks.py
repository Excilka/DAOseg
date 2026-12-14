from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

EPS = 1e-7

BOUNDARY_COALESCE_THRESHOLD = 0.5

def _groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class Encoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 24) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.blocks = nn.ModuleList(
            [
                ConvBlock(in_channels, channels[0]),
                ConvBlock(channels[0], channels[1]),
                ConvBlock(channels[1], channels[2]),
                ConvBlock(channels[2], channels[3]),
            ]
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        f1 = self.blocks[0](x)
        f2 = self.blocks[1](self.pool(f1))
        f3 = self.blocks[2](self.pool(f2))
        bridge = self.blocks[3](self.pool(f3))
        return f1, f2, f3, bridge

class Decoder(nn.Module):
    def __init__(self, base_channels: int = 24) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ConvBlock(base_channels * 8 + base_channels * 4, base_channels * 4),
                ConvBlock(base_channels * 4 + base_channels * 2, base_channels * 2),
                ConvBlock(base_channels * 2 + base_channels, base_channels),
            ]
        )

    def forward(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        f1, f2, f3, x = features
        for block, skip in zip(self.blocks, (f3, f2, f1)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return x

def distribution_to_boundary(boundary_prob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

    height = boundary_prob.shape[2] - 1
    position_prob = boundary_prob[:, :, :height]
    existence = 1.0 - boundary_prob[:, :, height]
    conditional = position_prob / position_prob.sum(dim=2, keepdim=True).clamp_min(EPS)
    rows = torch.arange(height, device=boundary_prob.device, dtype=boundary_prob.dtype).view(1, 1, height, 1)
    coordinate = (conditional * rows).sum(dim=2)
    return coordinate, existence

def coalescing_boundaries(
    existence: torch.Tensor,
    threshold: float = BOUNDARY_COALESCE_THRESHOLD,
) -> torch.Tensor:

    return existence > threshold

def enforce_boundary_order(
    coordinate: torch.Tensor,
    existence: torch.Tensor | None = None,
) -> torch.Tensor:


    if existence is None:
        return torch.cummax(coordinate, dim=1).values
    present = coalescing_boundaries(existence)
    gated = torch.where(present, coordinate, torch.full_like(coordinate, float("-inf")))
    ordered = torch.cummax(gated, dim=1).values
    return torch.where(present, ordered, coordinate)

def render_structure(
    coordinate: torch.Tensor,
    existence: torch.Tensor,
    auxiliary_probability: torch.Tensor,
    height: int,
    tau: float = 2.0,
) -> torch.Tensor:
    coordinate = enforce_boundary_order(coordinate, existence)
    rows = torch.arange(height, device=coordinate.device, dtype=coordinate.dtype).view(1, 1, height, 1)
    upper = coordinate[:, :-1].unsqueeze(2)
    lower = coordinate[:, 1:].unsqueeze(2)
    layer = torch.sigmoid((rows - upper) / tau) * torch.sigmoid((lower - rows) / tau)
    layer = layer * (existence[:, :-1] * existence[:, 1:]).unsqueeze(2)


    layer = layer * (1.0 - auxiliary_probability).unsqueeze(1)
    auxiliary = auxiliary_probability.unsqueeze(1)
    foreground = torch.cat((layer, auxiliary), dim=1)
    background = (1.0 - foreground.sum(dim=1, keepdim=True)).clamp_min(EPS)
    probability = torch.cat((background, foreground.clamp_min(EPS)), dim=1)
    return probability / probability.sum(dim=1, keepdim=True).clamp_min(EPS)

def normalized_entropy(probability: torch.Tensor) -> torch.Tensor:
    classes = probability.shape[1]
    return -(probability.clamp_min(EPS).log() * probability).sum(dim=1) / math.log(classes)

def adaptive_fusion(semantic: torch.Tensor, structure: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    semantic_confidence = 1.0 - normalized_entropy(semantic)
    structure_confidence = 1.0 - normalized_entropy(structure)
    weight = (semantic_confidence + EPS) / (semantic_confidence + structure_confidence + 2 * EPS)
    fused = weight.unsqueeze(1) * semantic + (1.0 - weight.unsqueeze(1)) * structure
    return fused, weight

def js_divergence(first: torch.Tensor, second: torch.Tensor, dim: int = 1) -> torch.Tensor:
    midpoint = 0.5 * (first + second)
    first_term = first * (first.clamp_min(EPS).log() - midpoint.clamp_min(EPS).log())
    second_term = second * (second.clamp_min(EPS).log() - midpoint.clamp_min(EPS).log())
    return 0.5 * (first_term.sum(dim=dim) + second_term.sum(dim=dim))
