from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import IGNORE_INDEX
from .blocks import EPS

def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    weights = valid_mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)

def foreground_dice_loss(
    probability: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    valid = target != ignore_index
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    one_hot = F.one_hot(safe_target, probability.shape[1]).permute(0, 3, 1, 2)
    one_hot = one_hot.to(probability.dtype)
    pixel_weight = valid.unsqueeze(1).to(probability.dtype)
    predicted = probability[:, 1:] * pixel_weight
    expected = one_hot[:, 1:] * pixel_weight
    intersection = (predicted * expected).sum(dim=(0, 2, 3))
    denominator = (predicted + expected).sum(dim=(0, 2, 3))
    return 1.0 - ((2.0 * intersection + EPS) / (denominator + EPS)).mean()

def segmentation_loss(
    probability: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    negative_log_likelihood = F.nll_loss(
        probability.clamp_min(EPS).log(), target, ignore_index=ignore_index
    )
    return negative_log_likelihood + foreground_dice_loss(probability, target, ignore_index)

def binary_dice_loss(
    probability: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    valid = valid_mask.to(probability.dtype)
    predicted = probability * valid
    expected = target * valid
    intersection = (predicted * expected).sum(dim=(1, 2))
    denominator = (predicted + expected).sum(dim=(1, 2))
    return 1.0 - ((2.0 * intersection + EPS) / (denominator + EPS)).mean()
