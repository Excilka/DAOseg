import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from daoseg.config import load_config
from daoseg.utils import SegmentationEvaluator
from daoseg.model import build_model
from daoseg.datasets import labeled_dataset


class PaperMetrics:

    def __init__(self, layers):
        self.k = layers
        self.pairs = self.correct = self.other = 0
        self.bands = {r: np.zeros((3, layers), dtype=np.int64)
                      for r in (5, 10, 20)} if layers == 9 else {}

    def update(self, prediction, target, valid):
        if prediction.shape != target.shape or valid.shape != target.shape or target.ndim != 3:
            raise ValueError("Expected matching [B,H,W] arrays")
        valid = valid.astype(bool) & (target >= 0) & (target <= self.k + 1)
        for pred, gt, ok in zip(prediction, target, valid):
            j, x = np.nonzero(ok[:-1] & ok[1:] & (gt[:-1] >= 1)
                              & (gt[:-1] < self.k) & (gt[1:] == gt[:-1] + 1))
            c = gt[j, x]
            for d in range(3):
                inside = (j >= d) & (j + 1 + d < gt.shape[0])
                j, x, c = j[inside], x[inside], c[inside]
                a, b = j - d, j + 1 + d
                keep = ok[a, x] & ok[b, x] & (gt[a, x] == c) & (gt[b, x] == c + 1)
                j, x, c = j[keep], x[keep], c[keep]
                top, bottom = pred[j - d, x], pred[j + 1 + d, x]
                self.pairs += int(c.size)
                self.correct += int(((top == c) & (bottom == c + 1)).sum())
                for endpoint in (top, bottom):
                    self.other += int(((endpoint >= 1) & (endpoint <= self.k)
                                       & (endpoint != c) & (endpoint != c + 1)).sum())

            if not self.bands:
                continue
            disc = np.flatnonzero(((gt == self.k + 1) & ok).any(axis=0))
            if not disc.size:
                continue
            present = sum(((gt == i) & ok).any(axis=0).astype(np.int16)
                          for i in range(1, self.k + 1))
            columns = np.arange(gt.shape[1])
            distance = np.maximum(disc[0] - columns, columns - disc[-1])
            for width, counts in self.bands.items():
                cols = (distance >= 1) & (distance <= width) & (present > 0) & (present < self.k)
                mask = ok & cols[None, :]
                g, p = gt[mask], pred[mask]
                for arr, values in zip(counts, (g, p, g[g == p])):
                    arr += np.bincount(values.astype(np.int64), minlength=self.k + 2)[1:self.k + 1]

    def compute(self):
        n = self.pairs
        result = {'interface_pairs': {
            'pairs': n, 'other_layer_endpoints': self.other, 'correct_pairs': self.correct,
            'other_layer_error_pct': 100.0 * self.other / (2 * n) if n else None,
            'two_sided_accuracy_pct': 100.0 * self.correct / n if n else None,
        }}
        if self.bands:
            result['partial_layer_mdice_pct'] = {}
            for width, (gt, pred, tp) in self.bands.items():
                seen = gt > 0
                result['partial_layer_mdice_pct'][str(width)] = (
                    float((200.0 * tp[seen] / (gt[seen] + pred[seen])).mean())
                    if seen.any() else None)
        return result


def binary(counts, prediction, target, valid):
    counts += np.array([int((prediction & target & valid).sum()),int((prediction & ~target & valid).sum()),
                        int((~prediction & target & valid).sum())])


def binary_result(counts):
    tp,fp,fn = (int(i) for i in counts)
    return {'tp':tp,'fp':fp,'fn':fn,'dice':2*tp/max(2*tp+fp+fn,1),'recall':tp/max(tp+fn,1)}


@torch.inference_mode()
def evaluate(config, split, model, device):
    layer_count = config['data']['num_layers']
    loader = DataLoader(labeled_dataset(config, split), batch_size=2, shuffle=False)
    meters = {k:SegmentationEvaluator(layer_count + 2) for k in ('fused','semantic','structure')}
    exists_count, u_count = np.zeros(3,np.int64), np.zeros(3,np.int64)
    boundary_errors = []
    thickness_counts = torch.zeros((3, layer_count), dtype=torch.long)
    adjacent = np.zeros((layer_count-1,3),np.int64)
    reverse, vertical_pairs = {}, {}
    paper = PaperMetrics(layer_count)
    offset = 0
    for batch in loader:
        with autocast(device.type, enabled=device.type == 'cuda'):
            outputs = model(batch['image'].to(device))
        truth = batch['mask']
        valid = batch['valid_mask']
        predictions_by_branch = {k:outputs[k+'_probability'].argmax(1).cpu() for k in meters}
        prediction = predictions_by_branch['fused']
        paper.update(prediction.numpy(), truth.numpy(), valid.numpy())
        for key, p in predictions_by_branch.items():
            meters[key].update(p,truth)
            tissue = valid & (p>=1) & (p<=layer_count)
            pairs_valid = tissue[:,:-1] & tissue[:,1:]
            reverse[key] = reverse.get(key,0)+int((pairs_valid & (p[:,:-1]>p[:,1:])).sum())
            vertical_pairs[key] = vertical_pairs.get(key,0)+int(pairs_valid.sum())
        gt_exists = batch['boundary_valid'].bool()
        supervised = batch['boundary_supervision_mask']
        binary(exists_count,outputs['boundary_existence'].cpu()>.5,gt_exists,supervised)
        binary(u_count,outputs['auxiliary_probability'].cpu()>.5,truth==(layer_count + 1),valid)
        boundary = outputs['boundary_coordinate'].cpu()
        raw_boundary = outputs['raw_boundary_coordinate'].cpu()
        target_boundary = batch['boundary_coordinates']
        height = truth.shape[-2]
        errors = (boundary - target_boundary).abs() * height
        boundary_errors.append(errors[gt_exists & supervised].numpy())
        known = gt_exists & supervised
        layer_present = torch.stack([truth.eq(c).any(dim=1) for c in range(1, layer_count + 1)], dim=1)
        thin = .5 / height
        eligible = known[:, :-1] & known[:, 1:] & layer_present & (target_boundary.diff(dim=1) > thin)
        thickness_counts += torch.stack((
            eligible.sum(dim=(0, 2)),
            (eligible & (boundary.diff(dim=1) <= thin)).sum(dim=(0, 2)),
            (eligible & (raw_boundary.diff(dim=1) < 0)).sum(dim=(0, 2)),
        ))
        logit = outputs['semantic_logits'].cpu()
        for i in range(1,layer_count):
            lo,hi = truth==i,truth==i+1
            pick_hi = logit[:,i+1]>logit[:,i]
            adjacent[i-1] += [int((lo|hi).sum()),int(((lo&~pick_hi)|(hi&pick_hi)).sum()),
                              int(((lo&(prediction==i+1))|(hi&(prediction==i))).sum())]
        offset += len(prediction)
    branches = {k:meter.compute() for k,meter in meters.items()}
    for name, meter in meters.items():
        target_count = meter.confusion.sum(dim=1)
        branches[name]['class_recall'] = (meter.confusion.diag() / target_count.clamp_min(1)).tolist()
    e = np.concatenate(boundary_errors)
    n,c,m = (int(i) for i in adjacent.sum(0))
    layer_columns, collapsed, reversed_before_projection = thickness_counts.tolist()
    total_columns = sum(layer_columns)
    return {'images':offset, **branches['fused'], 'branches':branches, 'diagnostics':{
        **paper.compute(),
        'B':{'nodes':len(e),'mae_px':float(e.mean()) if len(e) else None,
             'p95_px':float(np.quantile(e,.95)) if len(e) else None},
        'V':binary_result(exists_count), 'U':binary_result(u_count),
        'layer_thickness': {
            'threshold_px': .5,
            'eligible_columns_per_layer': layer_columns,
            'collapsed_columns_per_layer': collapsed,
            'raw_reversed_columns_per_layer': reversed_before_projection,
            'collapse_rate': sum(collapsed) / total_columns if total_columns else None,
            'raw_reversal_rate': sum(reversed_before_projection) / total_columns if total_columns else None,
        },
        'adjacent':{'semantic_pair_accuracy':c/max(n,1),'fused_adjacent_error_rate':m/max(n,1),
                    'pairs_eligible_semantic_correct_fused_confused':adjacent.tolist()},
        'vertical_tissue_order':{k:{'adjacent_tissue_pairs':vertical_pairs[k],'reversals':reverse[k],
                                    'rate':reverse[k]/max(vertical_pairs[k],1)} for k in meters},
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    destination = Path(config['output']['dir'])
    checkpoint = args.checkpoint or destination / 'best.pth'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['model'] != config['model']:
        raise ValueError('Checkpoint and configuration describe different models')
    model = build_model(config).to(device).eval()
    weights = state['teacher']
    if any(key.startswith('dsdm.') for key in weights):
        migrated = {
            ('sadm.' + key[5:] if key.startswith('dsdm.') else key): value
            for key, value in weights.items()
        }
        if len(migrated) != len(weights):
            raise ValueError('Checkpoint contains mixed model namespaces')
        weights = migrated
    model.load_state_dict(weights)
    metrics = evaluate(config, args.split, model, device)
    metrics['selected_epoch'] = state['epoch']
    destination.mkdir(parents=True, exist_ok=True)
    (destination / (args.split + '_metrics.json')).write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
