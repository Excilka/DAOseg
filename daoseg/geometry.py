import torch
import torch.nn.functional as F

from .blocks import EPS


def weighted_mean(value, weights):
    return (value * weights).sum() / weights.sum().clamp_min(1)


def geometry_loss(student, teacher, reliability, valid, distribution=False, local=False):
    with torch.no_grad():
        tissue = teacher['fused_probability'][:, 1:-1].sum(dim=1) * valid
        reliability = reliability * valid
        column_weight = (tissue * reliability).sum(dim=1) / tissue.sum(dim=1).clamp_min(EPS)
        existence = teacher['boundary_existence'].detach()
        location_quality = column_weight[:, None]
        if local:
            location_quality = (teacher['boundary_distribution'] * reliability[:, None]).sum(dim=2)
        location_weight = location_quality * existence
        existence_weight = column_weight[:, None].expand_as(existence)
        boundary = teacher['boundary_coordinate'].detach()
        auxiliary = teacher['auxiliary_probability'].detach()
    if distribution:
        student_cdf = student['boundary_distribution'].cumsum(dim=2)
        teacher_cdf = teacher['boundary_distribution'].detach().cumsum(dim=2)
        coord = (student_cdf - teacher_cdf).abs().mean(dim=2)
    else:
        coord = (student['boundary_coordinate'] - boundary).abs()
    v = F.binary_cross_entropy_with_logits(student['boundary_exist_logits'], existence, reduction='none')
    u = F.binary_cross_entropy_with_logits(student['auxiliary_logits'], auxiliary, reduction='none')
    return (weighted_mean(coord, location_weight) + weighted_mean(v, existence_weight)
            + weighted_mean(u, reliability))
