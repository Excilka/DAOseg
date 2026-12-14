import torch

from .model import normalized_rows


def cir_loss(logits, partial, teacher, window, margin, probabilistic=False):
    lower = partial['low']
    valid = partial['gate'] & (partial['high'] == lower + 1)

    shallow = logits.gather(1, lower[:, None]).squeeze(1)
    deep = logits.gather(1, (lower + 1)[:, None]).squeeze(1)
    score = (deep - shallow).float().sigmoid()
    with torch.no_grad():
        index = lower[:, None]
        shape = (-1, -1, lower.shape[1], -1)
        if probabilistic:
            cdf = teacher['boundary_distribution'].cumsum(dim=2).gather(1, index).squeeze(1)
        else:
            boundary = teacher['boundary_coordinate'][:, :, None, :].expand(shape).gather(1, index).squeeze(1)
        existence = teacher['boundary_existence'][:, :, None, :].expand(shape).gather(1, index).squeeze(1)
    y = normalized_rows(lower.shape[1], logits)[None, :, None]
    numerator = score.new_zeros(())
    denominator = score.new_zeros(())
    for gap in range(1, min(window, lower.shape[1] - 1) + 1):
        same_pair = valid[:, :-gap] & valid[:, gap:] & (lower[:, :-gap] == lower[:, gap:])
        if probabilistic:
            strength = existence[:, :-gap] * (cdf[:, gap:] - cdf[:, :-gap]).clamp(0, 1)
            weights = same_pair
        else:
            strength = (y[:, :-gap] <= boundary[:, :-gap]) & (boundary[:, :-gap] <= y[:, gap:])
            weights = (1 + existence[:, :-gap] * strength) * same_pair
        hinge = (score[:, :-gap] - score[:, gap:] + margin * strength).relu()
        numerator = numerator + (weights * hinge).sum()
        denominator = denominator + weights.sum()
    return numerator / denominator.clamp_min(1)
