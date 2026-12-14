import argparse
import copy
import json
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast

from daoseg.config import load_config
from daoseg.utils import ExponentialMovingAverage, SegmentationMeter, set_seed
from daoseg.model import build_model
from daoseg.objective import labeled_loss, unlabeled_losses
from daoseg.datasets import build_loaders


def repeat_loader(loader):
    while True:
        yield from loader


def unlabeled_weight(epoch, params):
    return min(1., max(0., (epoch - params['warmup_epochs']) / params['ramp_epochs']))


def learning_rate_schedule(optimizer, epochs, minimum_lr):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs - 1), eta_min=minimum_lr)


@torch.inference_mode()
def validate(teacher, loader, classes, device):
    teacher.eval()
    meter = SegmentationMeter(classes)
    for batch in loader:
        with autocast(device.type, enabled=device.type == 'cuda'):
            probabilities = teacher(batch['image'].to(device))['fused_probability']
        meter.update(probabilities.argmax(dim=1).cpu(), batch['mask'])
    return meter.compute()['dice']


def train(config, device):
    params = config['daoseg']
    settings = config['training']
    epochs = settings['epochs']
    warmup = params['warmup_epochs']
    if not 0 <= warmup < warmup + params['ramp_epochs'] <= epochs:
        raise ValueError('Training must reach full unlabeled weight within the configured epochs')
    selection_start = settings.get('selection_start_epoch', max(1, warmup))
    if not 1 <= selection_start <= epochs:
        raise ValueError('The first checkpoint selection epoch must be within the configured epochs')
    destination = Path(config['output']['dir'])
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / 'best.pth'
    if checkpoint.exists():
        raise FileExistsError('The output directory already contains a checkpoint')
    set_seed(config['seed'])
    torch.backends.cudnn.benchmark = device.type == 'cuda'
    labeled, unlabeled, validation = build_loaders(config)
    student = build_model(config).to(device)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=settings['learning_rate'],
                                  weight_decay=settings['weight_decay'])
    scheduler = learning_rate_schedule(optimizer, epochs, settings['learning_rate'] * settings['minimum_lr_ratio'])
    scaler = GradScaler(device.type, enabled=device.type == 'cuda')
    ema = ExponentialMovingAverage(settings['ema_decay'])
    classes = config['model']['num_classes']
    auxiliary = classes - 1
    best = None
    for epoch in range(1, epochs + 1):
        student.train()
        ramp = unlabeled_weight(epoch, params)
        steps = max(len(labeled), len(unlabeled)) if ramp else len(labeled)
        labeled_batches = repeat_loader(labeled)
        unlabeled_batches = repeat_loader(unlabeled)
        totals = torch.zeros(5, device=device)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            batch = {key: value.to(device, non_blocking=True) for key, value in next(labeled_batches).items()}
            with autocast(device.type, enabled=device.type == 'cuda'):
                supervised = labeled_loss(student(batch['image']), batch, auxiliary)
                soft = geometry = interval = ranking = supervised.new_zeros(())
                if ramp:
                    views = next(unlabeled_batches)
                    with torch.no_grad():
                        weak = teacher(views['weak'].to(device, non_blocking=True))
                    strong = student(views['strong'].to(device, non_blocking=True))
                    valid = views['valid_mask'].to(device, non_blocking=True)
                    soft, geometry, interval, ranking = unlabeled_losses(strong, weak, valid, params)
                loss = supervised + ramp * (soft + params['geometry_weight'] * geometry
                                            + params['ordinal_weight'] * (interval + ranking))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training objective')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), settings['gradient_clip_norm'])
            scaler.step(optimizer)
            scaler.update()
            ema.update(teacher, student)
            totals += torch.stack([term.detach() for term in (supervised, soft, geometry, interval, ranking)])

        dice = validate(teacher, validation, classes, device)
        if epoch >= selection_start and (best is None or dice > best[0]):
            best = dice, epoch, {key: value.detach().cpu().clone() for key, value in teacher.state_dict().items()}
        names = ('supervised', 'soft', 'geometry', 'ois', 'cir')
        print(json.dumps({'epoch': epoch, 'learning_rate': optimizer.param_groups[0]['lr'],
                          'unlabeled_weight': ramp, 'validation_dice': dice,
                          **dict(zip(names, (totals / steps).tolist()))}), flush=True)
        if epoch < epochs:
            scheduler.step()

    best_dice, best_epoch, best_state = best
    temporary = checkpoint.with_suffix('.tmp')
    torch.save({'epoch': best_epoch, 'validation_dice': best_dice,
                'model': config['model'], 'teacher': best_state}, temporary)
    temporary.replace(checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    train(load_config(args.config), torch.device(args.device))


if __name__ == '__main__':
    main()
