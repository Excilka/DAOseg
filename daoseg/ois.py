import torch

from .blocks import EPS


def shortest_interval(conditional, confidence):
    count = conditional.shape[1]
    prefix = torch.cat((torch.zeros_like(conditional[:, :1]), conditional.cumsum(dim=1)), dim=1)
    low = torch.ones_like(conditional[:, 0], dtype=torch.long)
    high = torch.full_like(low, count)
    for width in range(count - 1, 0, -1):
        mass, first = (prefix[:, width:] - prefix[:, :-width]).max(dim=1)
        low = torch.where(mass >= confidence, first + 1, low)
        high = torch.where(mass >= confidence, first + width, high)
    return low, high


@torch.no_grad()
def targets(probability, reliability, valid, reliability_threshold, confidence, joint_mass=False):
    layers = probability[:, 1:-1].float()
    count = layers.shape[1]
    mass = layers.sum(dim=1)
    conditional = layers / mass[:, None].clamp_min(EPS)
    if joint_mass:
        low, high = shortest_interval(conditional, confidence)
    else:
        tails = conditional.flip((1,)).cumsum(dim=1).flip((1,))[:, 1:]
        cut = torch.arange(2, count + 1, device=probability.device)[None, :, None, None]
        low = torch.where(tails >= confidence, cut, 1).amax(dim=1)
        high = torch.where(tails <= 1 - confidence, cut - 1, count).amin(dim=1)
    width = high - low + 1
    gate = valid & (reliability < reliability_threshold) & (mass >= confidence) & (width >= 2) & (width < count)
    return {'low': low, 'high': high, 'gate': gate}


def interval_loss(logits, partial):
    layer_logits = logits[:, 1:-1].float()
    classes = torch.arange(1, layer_logits.shape[1] + 1, device=logits.device)[None, :, None, None]
    inside = (classes >= partial['low'][:, None]) & (classes <= partial['high'][:, None])

    full = layer_logits.logsumexp(dim=1)
    interval = layer_logits.masked_fill(~inside, -torch.inf).logsumexp(dim=1)
    valid = partial['gate']
    return torch.where(valid, full - interval, 0.).sum() / valid.sum().clamp_min(1)
