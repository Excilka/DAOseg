from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .data import (
    IGNORE_INDEX, _load_image, _pil_to_tensor, _random_geometry, _sample_geometry,
    _strong_view, _weak_view, extract_boundary_targets, letterbox,
    transform_expert_boundaries,
)


def discover_images(directory):
    images = sorted(directory.glob('*.png'))
    if not images:
        raise ValueError(f'No PNG images found in the {directory.name} folder')
    return images


def mask_tensor(path, size, shape):
    with Image.open(path) as source:
        if source.size != shape or source.mode not in ('L', 'P'):
            raise ValueError('Masks must be grayscale or indexed PNGs with the image dimensions')
        values = Image.fromarray(np.asarray(source))
        canvas = letterbox(values, size, is_mask=True)
    return _pil_to_tensor(canvas, size).long()


def valid_field(image, directory, shape, size):
    path = directory / image.name
    if directory.is_dir():
        if not path.is_file():
            raise ValueError('Every image must have a mask when a valid directory is supplied')
        return mask_tensor(path, size, shape).ne(0).unsqueeze(0)
    support = letterbox(Image.new('L', shape, 255), size, is_mask=True)
    return _pil_to_tensor(support, size).ne(0).unsqueeze(0)


class LabeledDataset(Dataset):
    def __init__(self, directory, size, num_layers, training):
        self.directory = directory
        self.images = discover_images(directory / 'images')
        self.size = size
        self.num_layers = num_layers
        self.training = training

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as source:
            shape = source.size
        image = _load_image(path, self.size)
        raw = mask_tensor(self.directory / 'masks' / path.name, self.size, shape).unsqueeze(0)
        if ((raw > self.num_layers + 1) & (raw != 255)).any():
            raise ValueError('Mask contains class indices outside the configured range')
        fov = valid_field(path, self.directory / 'valid', shape, self.size)
        geometry = _sample_geometry(self.size) if self.training else None
        if self.training:
            image, maps = _random_geometry(image, torch.cat((raw, fov.long())), geometry=geometry)
            raw, fov = maps[:1], maps[1:].bool()
            image = _strong_view(image)
        valid = fov[0] & raw[0].ne(255)
        mask = raw[0].masked_fill(~valid, IGNORE_INDEX)
        boundaries = self.directory / 'boundaries'
        if boundaries.is_dir():
            native = np.load(boundaries / (path.stem + '.npy'), allow_pickle=False)
            coordinates, known = transform_expert_boundaries(
                native, (shape[1], shape[0]), self.num_layers + 1, self.size, geometry
            )
            rows = coordinates.round().long().clamp(0, self.size - 1)
            supervised = known & valid.gather(0, rows)
            exists = supervised.float()
        else:
            coordinates, exists = extract_boundary_targets(mask, self.num_layers)
            rows = coordinates.round().long().clamp(0, self.size - 1)
            supervised = valid.any(0).unsqueeze(0).expand_as(coordinates)
        coordinates = ((coordinates + .5) / self.size).masked_fill(~exists.bool(), 0.)
        return {
            'image': image, 'mask': mask, 'valid_mask': valid,
            'boundary_coordinates': coordinates, 'boundary_rows': rows,
            'boundary_valid': exists, 'boundary_supervision_mask': supervised,
        }


class UnlabeledDataset(Dataset):
    def __init__(self, directory, size):
        self.directory = directory
        self.images = discover_images(directory / 'images')
        self.size = size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as source:
            shape = source.size
        image = _load_image(path, self.size)
        support = valid_field(path, self.directory / 'valid', shape, self.size)
        image, valid = _random_geometry(image, support.long())
        return {'weak': _weak_view(image), 'strong': _strong_view(image), 'valid_mask': valid[0].bool()}


def labeled_dataset(config, split, training=False):
    data = config['data']
    return LabeledDataset(Path(data['root']) / split, data['image_size'], data['num_layers'], training)


def build_loaders(config):
    data = config['data']
    seed = config['seed']
    workers = data['num_workers']
    common = dict(batch_size=2, num_workers=workers, persistent_workers=workers > 0,
                  pin_memory=torch.cuda.is_available())
    labeled = labeled_dataset(config, 'labeled', training=True)
    unlabeled = UnlabeledDataset(Path(data['root']) / 'unlabeled', data['image_size'])
    return (
        DataLoader(labeled, shuffle=True, generator=torch.Generator().manual_seed(seed), **common),
        DataLoader(unlabeled, shuffle=True, generator=torch.Generator().manual_seed(seed + 1), **common),
        DataLoader(labeled_dataset(config, 'val'), shuffle=False, **common),
    )
