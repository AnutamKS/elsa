"""Sequential baseline runs with device- and seed-specific output directories."""
import argparse
import json
from pathlib import Path

import yaml

from looped.model_adapter import resolve_device
from looped.trainer import VARIANTS, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'])
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        config['device'] = args.device
    config['device'] = str(resolve_device(config['device']))
    for variant in VARIANTS:
        path = Path(config['output_dir']) / f"{variant}-{config['seed']}-{config['device']}"
        summary = path / 'summary.json'
        if summary.exists() and (path / 'export.pt').exists() and json.loads((path / 'config.json').read_text()) == config:
            print(f'Skipping completed {variant} at {path}')
            continue
        run(config, variant)


if __name__ == '__main__':
    main()
