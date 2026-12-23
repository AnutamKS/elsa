"""Initial matched ELSA baseline smoke runner; synthetic debugging data only."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import time

import torch
import yaml

from looped.adapters.tiny import TinyLM
from looped.elsa_bridge import make_optimizer
from looped.losses import next_token_nll
from looped.masks import feasible_24
from looped.model_adapter import eligible_weights, resolve_device

VARIANTS = ('dense', 'elsa_shared', 'elsa_unshared')


@torch.no_grad()
def evaluate(model, tokens):
    nll, count = next_token_nll(model(tokens), tokens)
    average = float(nll / count)
    return {'nll': average, 'ppl': math.exp(average), 'predicted_tokens': int(count)}


def run(config, variant):
    if config['model'] != 'tiny':
        raise ValueError('Scientific checkpoint training is pending upstream parity and memory validation')
    if variant not in VARIANTS:
        raise ValueError(f'Unsupported initial baseline: {variant}')
    seed = config['seed']
    torch.manual_seed(seed)
    device = resolve_device(config['device'])
    model = TinyLM(config['width'], config['vocab'], config['depth']).eval()
    if variant == 'elsa_unshared':
        model = model.unroll()
    model.to(device)
    gen = torch.Generator().manual_seed(seed + 1)
    data = torch.randint(0, config['vocab'], (config['steps'] + 1, config['batch_size'], config['seq_len']), generator=gen)
    data = data.to(device)
    selected = eligible_weights(model, model.enumerate_physical_layers(), config['pruning_scope'])
    initial = evaluate(model, data[-1])
    metrics = []
    started = time.perf_counter()
    if variant != 'dense':
        opt, selected = make_optimizer(model, scope=config['pruning_scope'], lr=config['lr'], rho=config['rho'],
                                       interval=config['interval'], steps=config['steps'], projection_mode=config['projection_mode'])
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0., 1. - step / config['steps']))
        for step, tokens in enumerate(data[:-1], 1):
            opt.zero_grad(set_to_none=True)
            nll, count = next_token_nll(model(tokens), tokens)
            loss = nll / count
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(selected.values()), 1.)
            opt.step()
            schedule.step()
            metrics.append({'step': step, 'train_nll': float(loss.detach()), 'grad_norm': float(norm),
                            'lr': schedule.get_last_lr()[0], 'mask_metrics': opt.get_mask_metrics()})
        opt.final_projection()
        assert all(feasible_24(p) for p in selected.values())
    final = evaluate(model, data[-1])
    total = sum(p.numel() for p in model.parameters())
    eligible = sum(p.numel() for p in selected.values())
    zeros = sum(p.numel() - int(p.count_nonzero()) for p in selected.values())
    result = {'variant': variant, 'synthetic': True, 'seed': seed, 'device': str(device),
              'torch': torch.__version__, 'platform': platform.machine(), 'initial': initial, 'final': final,
              'distinct_parameters': total, 'eligible_parameters': eligible, 'eligible_zeros': zeros,
              'eligible_sparsity': zeros / eligible, 'optimizer_membership': list(selected) if variant != 'dense' else [],
              'stages': [asdict(s) for s in model.stage_plan()], 'seconds': time.perf_counter() - started,
              'mps_allocated_bytes_at_end': torch.mps.current_allocated_memory() if device.type == 'mps' else None}
    path = Path(config['output_dir']) / f'{variant}-{seed}-{device}'
    path.mkdir(parents=True, exist_ok=True)
    (path / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (path / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in metrics))
    torch.save({'model': {name: p.detach().cpu() for name, p in model.state_dict().items()},
                'masks': {name: p.detach().cpu().ne(0) for name, p in selected.items()}, 'config': config}, path / 'export.pt')
    (path / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'])
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        config['device'] = args.device
    run(config, args.variant)


if __name__ == '__main__':
    main()
