import torch
from torch import nn

from .blocks import Decoder, Encoder, adaptive_fusion, distribution_to_boundary, enforce_boundary_order, render_structure

def normalized_rows(height, reference):
    return (torch.arange(height, device=reference.device, dtype=torch.float32) + .5) / height


class SADM(nn.Module):


    def __init__(self, channels, num_classes, num_boundaries, render_tau):
        super().__init__()
        self.semantic_decoder = Decoder(channels)
        self.anatomy_decoder = Decoder(channels)
        self.semantic_head = nn.Conv2d(channels, num_classes, 1)
        self.boundary_position_head = nn.Conv2d(channels, num_boundaries, 1)
        self.boundary_null_head = nn.Conv2d(channels, num_boundaries, 1)
        self.auxiliary_head = nn.Conv2d(channels, 1, 1)
        self.render_tau = render_tau

    def semantic_logits(self, features):
        return self.semantic_head(self.semantic_decoder(features)).float()

    def forward(self, features):
        semantic_logits = self.semantic_logits(features)
        semantic = semantic_logits.softmax(dim=1)
        anatomy = self.anatomy_decoder(features)
        position_logits = self.boundary_position_head(anatomy).float()
        null_logits = self.boundary_null_head(anatomy).float().mean(dim=2, keepdim=True)
        boundary_logits = torch.cat((position_logits, null_logits), dim=2)
        boundary_probability = boundary_logits.softmax(dim=2)
        raw_pixel, existence = distribution_to_boundary(boundary_probability)
        pixel = enforce_boundary_order(raw_pixel, existence)
        auxiliary_logits = self.auxiliary_head(anatomy).squeeze(1).float()
        auxiliary = auxiliary_logits.sigmoid()
        height = position_logits.shape[2]
        structure = render_structure(pixel, existence, auxiliary, height, self.render_tau)
        fused, weight = adaptive_fusion(semantic, structure)

        existence_logits = position_logits.logsumexp(dim=2) - null_logits.squeeze(2)
        return {
            'semantic_logits': semantic_logits, 'semantic_probability': semantic,
            'boundary_logits': boundary_logits, 'boundary_probability': boundary_probability,
            'boundary_coordinate': (pixel + .5) / height,
            'raw_boundary_coordinate': (raw_pixel + .5) / height,
            'boundary_existence': existence, 'boundary_exist_logits': existence_logits,
            'boundary_distribution': position_logits.softmax(dim=2),
            'auxiliary_logits': auxiliary_logits, 'auxiliary_probability': auxiliary,
            'structure_probability': structure, 'fused_probability': fused, 'fusion_weight': weight,
        }

class DAOseg(nn.Module):
    def __init__(self, config):
        super().__init__()
        model = config['model']
        channels = model['base_channels']
        self.encoder = Encoder(model['in_channels'], channels)
        self.sadm = SADM(channels, model['num_classes'], model['num_boundaries'], model['render_tau'])

    def forward(self, image):
        return self.sadm(self.encoder(image))


def build_model(config):
    return DAOseg(config)
