import math

import torch
import torch.nn.functional as F

from .losses import binary_dice_loss, segmentation_loss
from .blocks import EPS, js_divergence

from .ois import interval_loss, targets
from .geometry import geometry_loss, weighted_mean
from .model import normalized_rows
from .cir import cir_loss


def labeled_loss(outputs, batch, auxiliary_class, distribution=False, fused_supervision=True):
    mask = batch['mask']
    valid = batch['valid_mask']
    supervised = batch['boundary_supervision_mask'] & valid.any(dim=1)[:, None]
    present = batch['boundary_valid'].bool()
    auxiliary = mask.eq(auxiliary_class).float()
    u_logits = outputs['auxiliary_logits']
    u = weighted_mean(F.binary_cross_entropy_with_logits(u_logits, auxiliary, reduction='none'), valid)
    u = u + binary_dice_loss(outputs['auxiliary_probability'], auxiliary, valid)
    semantic = outputs['semantic_probability']
    structure = segmentation_loss(outputs['structure_probability'], mask)
    fused = segmentation_loss(outputs['fused_probability'], mask) if fused_supervision else structure.new_zeros(())

    if 'boundary_logits' in outputs:
        logits = outputs['boundary_logits']
        null_index = logits.shape[2] - 1
        state_target = torch.where(present, batch['boundary_rows'], null_index)
        state_error = F.cross_entropy(logits.transpose(1, 2), state_target, reduction='none')
        state = weighted_mean(state_error, supervised)
        dual = weighted_mean(js_divergence(semantic, outputs['structure_probability']), valid)
        return fused + .5 * (structure + state + u) + .2 * dual

    boundary_target = batch['boundary_coordinates']
    if distribution:
        location = outputs['boundary_distribution']
        rows = normalized_rows(location.shape[2], location)
        distance = (rows[None, None, :, None] - boundary_target[:, :, None, :]).abs()
        boundary_error = (location * distance).sum(dim=2)
    else:
        boundary_error = (outputs['boundary_coordinate'] - boundary_target).abs()
    b = weighted_mean(boundary_error, supervised & present)
    v_logits = outputs['boundary_exist_logits']
    v = weighted_mean(F.binary_cross_entropy_with_logits(v_logits, present.float(), reduction='none'), supervised)
    return fused + segmentation_loss(semantic, mask) + .5 * (structure + b + v + u)


@torch.no_grad()
def pixel_reliability(teacher, valid, confidence_branch='fused'):
    confidence = teacher[f'{confidence_branch}_probability'].amax(dim=1)
    disagreement = js_divergence(teacher['semantic_probability'], teacher['structure_probability'])
    agreement = (1 - disagreement / math.log(2)).clamp(0, 1)
    return confidence * agreement * valid


def unlabeled_losses(student, teacher, valid, params):
    reliability = pixel_reliability(teacher, valid, params.get('reliability_confidence', 'fused'))
    threshold = params['reliability_threshold']
    weights = reliability * (reliability >= threshold) * valid
    semantic = -(teacher['semantic_probability'].detach()
                 * student['semantic_probability'].clamp_min(EPS).log()).sum(dim=1)
    soft = (weights * semantic).sum() / valid.sum().clamp_min(1)
    geometry = geometry_loss(student, teacher, reliability, valid,
                             params.get('geometry_distribution', False), params.get('geometry_local', False))
    partial = targets(teacher['fused_probability'], reliability, valid,
                      threshold, params['interval_confidence'], params.get('ois_joint_mass', False))
    logits = student['semantic_logits']
    interval = interval_loss(logits, partial)
    ranking = cir_loss(logits, partial, teacher, params['cir_window'], params['cir_margin'],
                       params.get('cir_probability', False))
    return soft, geometry, interval, ranking
