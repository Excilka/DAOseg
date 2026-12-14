from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

from .data import IGNORE_INDEX

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class SegmentationMeter:


    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.detach().view(-1).cpu()
        target = target.detach().view(-1).cpu()
        valid = (target >= 0) & (target < self.num_classes)
        indices = self.num_classes * target[valid] + prediction[valid]
        self.confusion += torch.bincount(
            indices, minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, Any]:
        true_positive = self.confusion.diag()
        target_count = self.confusion.sum(dim=1)
        prediction_count = self.confusion.sum(dim=0)
        dice = 2 * true_positive / (target_count + prediction_count).clamp_min(1.0)
        iou = true_positive / (
            target_count + prediction_count - true_positive
        ).clamp_min(1.0)
        accuracy = true_positive / target_count.clamp_min(1.0)
        foreground_present = target_count[1:] > 0
        if foreground_present.any():
            mean_dice = dice[1:][foreground_present].mean()
            mean_iou = iou[1:][foreground_present].mean()
            mean_accuracy = accuracy[1:][foreground_present].mean()
        else:
            mean_dice = mean_iou = mean_accuracy = torch.tensor(0.0)
        return {
            "dice": float(mean_dice),
            "miou": float(mean_iou),
            "mpa": float(mean_accuracy),
            "class_dice": [float(value) for value in dice],
        }

def _surface(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    surface = mask & ~binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)
    safe_valid = binary_erosion(valid, structure=np.ones((3, 3)), border_value=0)
    restricted = surface & safe_valid
    return restricted if restricted.any() else surface & valid

def _symmetric_surface_distances(
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    prediction_surface = _surface(prediction & valid, valid)
    target_surface = _surface(target & valid, valid)
    if not prediction_surface.any() and not target_surface.any():
        return np.empty((0,), dtype=np.float64)
    if not prediction_surface.any() or not target_surface.any():
        height, width = prediction.shape
        return np.asarray([math.hypot(height, width)], dtype=np.float64)
    distance_to_target = distance_transform_edt(~target_surface)
    distance_to_prediction = distance_transform_edt(~prediction_surface)
    return np.concatenate(
        (distance_to_target[prediction_surface], distance_to_prediction[target_surface])
    ).astype(np.float64, copy=False)

class SegmentationEvaluator(SegmentationMeter):


    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.surface_distances: list[list[np.ndarray]] = [
            [] for _ in range(num_classes)
        ]

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        super().update(prediction, target)
        prediction_np = prediction.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        for sample_prediction, sample_target in zip(prediction_np, target_np):
            valid = sample_target != IGNORE_INDEX
            for class_index in range(1, self.num_classes):
                class_target = sample_target == class_index
                class_prediction = sample_prediction == class_index
                if not (class_target & valid).any() and not (class_prediction & valid).any():
                    continue
                distances = _symmetric_surface_distances(
                    class_prediction, class_target, valid
                )
                if distances.size:
                    self.surface_distances[class_index].append(distances)

    def compute(self) -> dict[str, Any]:
        metrics = super().compute()
        class_hd95: list[float | None] = [None] * self.num_classes
        class_assd: list[float | None] = [None] * self.num_classes
        for class_index in range(1, self.num_classes):
            if not self.surface_distances[class_index]:
                continue
            distances = np.concatenate(self.surface_distances[class_index])
            class_hd95[class_index] = float(np.percentile(distances, 95))
            class_assd[class_index] = float(distances.mean())
        valid_hd95 = [value for value in class_hd95[1:] if value is not None]
        valid_assd = [value for value in class_assd[1:] if value is not None]
        metrics.update(
            {
                "hd95": float(np.mean(valid_hd95)) if valid_hd95 else None,
                "mASSD": float(np.mean(valid_assd)) if valid_assd else None,
                "class_hd95": class_hd95,
                "class_assd": class_assd,
                "surface_distance_unit": "pixel",
            }
        )
        return metrics

class ExponentialMovingAverage:
    def __init__(self, decay: float) -> None:
        self.decay = decay

    @torch.no_grad()
    def update(self, teacher: torch.nn.Module, student: torch.nn.Module) -> None:
        for teacher_parameter, student_parameter in zip(
            teacher.parameters(), student.parameters()
        ):
            teacher_parameter.mul_(self.decay).add_(
                student_parameter.detach(), alpha=1.0 - self.decay
            )
        for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
            teacher_buffer.copy_(student_buffer)
