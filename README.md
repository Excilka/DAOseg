# DAOseg

DAOseg is a semi-supervised method for ordered OCT layer segmentation. It combines semantic and anatomical predictions, ordinal interval supervision, and anatomy-anchored ranking. The default settings train for 100 epochs and select the EMA teacher checkpoint with the highest foreground Dice on fused validation predictions from epochs 20–100, inclusive. The unlabeled loss starts increasing at epoch 21 and reaches full weight at epoch 40. The checkpoint selection start can be configured independently of this ramp using `training.selection_start_epoch`.

Use Python 3.10 or later and install the packages in `requirements.txt`. Run these commands from the repository root after configuring your local data.

```sh
python -m pip install -r requirements.txt
python train.py --config configs/default.yaml
python evaluate.py --config configs/default.yaml --split test
```

Use `configs/default.yaml` for seven-layer Duke DME masks. For nine-layer ONH masks, use `configs/onh.yaml`:

```sh
python train.py --config configs/onh.yaml
python evaluate.py --config configs/onh.yaml --split test
```

Training and evaluation default to CUDA. Use `--device cpu` for a small local check. Set `data.root` to your local dataset directory. Paths in the configuration are resolved relative to the YAML file. Organize inputs under the data root as follows.

```text
labeled/images/
labeled/masks/
unlabeled/images/
val/images/
val/masks/
test/images/
test/masks/
```

Provide grayscale PNG images and same-named grayscale or indexed PNG masks with matching dimensions. Mask values are 0 for background, 1 through K for layers ordered from top to bottom, K+1 for the auxiliary class, and 255 for ignored pixels. An optional `valid/` directory inside each split can supply same-named PNGs whose nonzero pixels mark valid image support.

A labeled split can supply optional `boundaries/` files as same-stem NumPy arrays with shape `(K+1, image_width)`. Use zero-based row coordinates in the original image, with NaN for unknown values. Without these arrays, boundary targets are derived from the segmentation mask.

Checkpoint files and evaluation metrics are saved in the configured output directory.

## Source layout

| Path | Role |
| --- | --- |
| `train.py` | Training, EMA updates, and checkpoint selection |
| `evaluate.py` | Checkpoint loading and segmentation evaluation |
| `daoseg/model.py` | DAOseg network and SADM head |
| `daoseg/objective.py` | Labeled and unlabeled training objectives |
| `daoseg/ois.py`, `daoseg/cir.py` | Ordinal interval supervision and intra-column ranking |
| `daoseg/datasets.py` | Input data, masks, and aligned views |

## License

MIT No Attribution (MIT-0). See [LICENSE](LICENSE).
