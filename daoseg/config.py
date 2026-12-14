from pathlib import Path

import yaml


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError('Expected a YAML configuration mapping')
    data = config['data']
    layers = data['num_layers']
    if not isinstance(layers, int) or not 2 <= layers <= 253:
        raise ValueError('data.num_layers must be an integer from 2 to 253')
    if data['image_size'] < 16 or data['image_size'] % 8:
        raise ValueError('data.image_size must be at least 16 and divisible by 8')
    if data['num_workers'] < 0:
        raise ValueError('data.num_workers must be nonnegative')
    if not 0 <= config['seed'] < 2**32:
        raise ValueError('seed must be in [0, 2**32)')
    model = config['model']
    model.update(in_channels=1, num_classes=layers + 2, num_boundaries=layers + 1)
    if model['base_channels'] <= 0 or model['render_tau'] <= 0:
        raise ValueError('Model width and rendering temperature must be positive')
    for section, key in [('data', 'root'), ('output', 'dir')]:
        config[section][key] = str((path.parent / Path(config[section][key]).expanduser()).resolve())
    return config
