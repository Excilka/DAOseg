from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

IGNORE_INDEX = -100

def letterbox(
    image: Image.Image,
    size: int,
    *,
    is_mask: bool = False,
    fill_value: int = 0,
) -> Image.Image:
    width, height = image.size
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    resized = image.resize((new_width, new_height), interpolation)
    canvas = Image.new("L", (size, size), color=fill_value)
    canvas.paste(resized, ((size - new_width) // 2, (size - new_height) // 2))
    return canvas

def extract_boundary_targets(
    mask: torch.Tensor,
    num_layers: int,
    ignore_index: int = IGNORE_INDEX,
    coordinate_system: str = "pixel_center",
) -> tuple[torch.Tensor, torch.Tensor]:

    if mask.ndim != 2:
        raise ValueError(f"Expected [H,W] mask, got {tuple(mask.shape)}")
    height, width = mask.shape
    rows = torch.arange(height, device=mask.device).view(height, 1)
    column_valid = (mask != ignore_index).any(dim=0)
    top: list[torch.Tensor] = []
    bottom: list[torch.Tensor] = []
    exists: list[torch.Tensor] = []
    for class_index in range(1, num_layers + 1):
        class_mask = mask == class_index
        present = class_mask.any(dim=0) & column_valid
        class_top = torch.where(class_mask, rows, height).amin(dim=0)
        class_bottom = torch.where(class_mask, rows, -1).amax(dim=0)
        top.append(class_top)
        bottom.append(class_bottom)
        exists.append(present)

    if coordinate_system not in {"pixel_center", "half_pixel_interface"}:
        raise ValueError(f"Unknown boundary coordinate system: {coordinate_system}")
    interface = coordinate_system == "half_pixel_interface"
    if interface:
        top = [value.float() - 0.5 for value in top]
        bottom = [value.float() + 0.5 for value in bottom]
    boundaries = torch.zeros((num_layers + 1, width), dtype=torch.float32 if interface else torch.long, device=mask.device)
    valid = torch.zeros((num_layers + 1, width), dtype=torch.bool, device=mask.device)
    boundaries[0], valid[0] = top[0], exists[0]
    boundaries[-1], valid[-1] = bottom[-1], exists[-1]
    for index in range(1, num_layers):
        upper_exists, lower_exists = exists[index - 1], exists[index]
        both = upper_exists & lower_exists
        only_upper = upper_exists & ~lower_exists
        midpoint = (bottom[index - 1].float() + top[index].float()) / 2
        boundaries[index] = torch.where(
            both,
            midpoint if interface else torch.round(midpoint).long(),
            torch.where(only_upper, bottom[index - 1], top[index]),
        )
        valid[index] = (upper_exists | lower_exists) & column_valid
    if interface:
        boundaries = torch.where(valid, boundaries.clamp(-0.5, height - 0.5), torch.zeros_like(boundaries))
        return boundaries, valid.float()
    return boundaries.clamp_(0, height - 1), valid.float()

def _sample_geometry(size: int) -> tuple[bool, float, list[int]]:
    flip = bool(torch.rand(()) < 0.5)
    scale = float(torch.empty(()).uniform_(0.95, 1.05))
    max_shift = round(size * 0.04)
    translate = [int(torch.randint(-max_shift, max_shift + 1, (1,))) for _ in range(2)]
    return flip, scale, translate

def _random_geometry(
    image: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    mask_fill: int = 0,
    geometry: tuple[bool, float, list[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    flip, scale, translate = geometry if geometry is not None else _sample_geometry(image.shape[-1])
    if flip:
        image = TF.hflip(image)
        if mask is not None:
            mask = TF.hflip(mask)
    image = TF.affine(
        image,
        0.0,
        translate,
        scale,
        [0.0, 0.0],
        interpolation=InterpolationMode.BILINEAR,
        fill=0.0,
    )
    if mask is not None:
        mask = TF.affine(
            mask,
            0.0,
            translate,
            scale,
            [0.0, 0.0],
            interpolation=InterpolationMode.NEAREST,
            fill=mask_fill,
        )
    return image, mask

def _weak_view(image: torch.Tensor) -> torch.Tensor:
    return (image + torch.randn_like(image) * 0.01).clamp_(0.0, 1.0)

def _strong_view(image: torch.Tensor) -> torch.Tensor:
    gamma = float(torch.empty(()).uniform_(0.8, 1.2))
    contrast = float(torch.empty(()).uniform_(0.8, 1.2))
    bias = float(torch.empty(()).uniform_(-0.1, 0.1))
    noise_std = float(torch.empty(()).uniform_(0.0, 0.04))
    speckle_std = float(torch.empty(()).uniform_(0.0, 0.03))
    image = image.clamp_min(1e-6).pow(gamma)
    mean = image.mean(dim=(-2, -1), keepdim=True)
    image = (image - mean) * contrast + mean + bias
    image = image + torch.randn_like(image) * noise_std
    image = image + image * torch.randn_like(image) * speckle_std
    if torch.rand(()) < 0.5:
        image = TF.gaussian_blur(image, kernel_size=3, sigma=[0.1, 0.8])
    return image.clamp_(0.0, 1.0)

def _pil_to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(size, size)

def _load_image(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as source:
        image = letterbox(source.convert("L"), size)
    return _pil_to_tensor(image, size).unsqueeze(0).float().div_(255.0)


def transform_expert_boundaries(
    raw: np.ndarray,
    image_shape: tuple[int, int],
    num_boundaries: int,
    size: int,
    geometry: tuple[bool, float, list[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:


    height, width = image_shape
    if raw.shape != (num_boundaries, width):
        raise ValueError('Boundary coordinates must have shape (num_boundaries, image_width)')
    resize = min(size / width, size / height)
    nw, nh = max(1, round(width * resize)), max(1, round(height * resize))
    left, top = (size - nw) // 2, (size - nh) // 2
    sx, sy = nw / width, nh / height
    flip, scale, shift = geometry or (False, 1., [0, 0])
    center = (size - 1) / 2
    x = (np.arange(size, dtype=np.float64) - center - shift[0]) / scale + center
    if flip:
        x = size - 1 - x
    source_x = (x - left + .5) / sx - .5
    in_span = (source_x >= 0) & (source_x <= width - 1)
    x0 = np.floor(source_x).astype(np.int64).clip(0, width - 1)
    x1 = (x0 + 1).clip(0, width - 1)
    weight = np.clip(source_x - x0, 0., 1.)
    y0, y1 = raw[:, x0], raw[:, x1]
    good0 = np.isfinite(y0) & (y0 >= 0) & (y0 < height)
    good1 = np.isfinite(y1) & (y1 >= 0) & (y1 < height)
    known = good0 & (good1 | (weight == 0)) & in_span
    source_y = np.where(good0, y0, 0.) * (1 - weight) + np.where(good1, y1, 0.) * weight
    y = (source_y + .5) * sy - .5 + top
    y = (y - center) * scale + center + shift[1]
    known &= (y >= 0) & (y <= size - 1)

    return torch.tensor(np.where(known, y, 0.).tolist(), dtype=torch.float32), torch.tensor(known.tolist(), dtype=torch.bool)
