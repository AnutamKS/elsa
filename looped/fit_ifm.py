"""Mac-first matched ELSA and affine-LQR recovery pilot on the pinned IFM release."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm
import yaml

from looped.model_loading import load_research_model, model_revision, check_ouro_training_budget
from looped.controller import Controller, FixedLoopController
from looped.elsa_bridge import make_optimizer
from looped.evaluate import DATASET_REVISION, load_chunks
from looped.losses import next_token_nll
from looped.masks import feasible_24
from looped.model_adapter import active_stages, eligible_weights, resolve_device

VARIANTS = ('elsa_shared', 'elsa_unshared', 'lqr_loop', 'lqr_all', 'lqr_loop_fixed')
TRAIN_SHA256 = 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'


def train_chunks(path, tokenizer, length, count):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRAIN_SHA256:
        raise ValueError('Unexpected training split checksum')
    rows = pq.read_table(path, columns=['text'])['text'].to_pylist()
    # Tokenize an expanding prefix rather than materializing millions of tokens.
    end = min(len(rows), max(64, count * length // 20))
    while True:
        ids = tokenizer.encode('\n\n'.join(rows[:end]), add_special_tokens=False).ids
        if len(ids) >= count * length:
            return torch.tensor(ids[:length * count]).reshape(count, length)
        if end == len(rows):
            raise ValueError('Not enough training tokens')
        end = min(len(rows), end * 2)


def memory(device):
    if device.type == 'mps':
        return torch.mps.driver_allocated_memory() / 2**30
    if device.type == 'cuda':
        return torch.cuda.memory_reserved(device) / 2**30
    return 0.


def guard(device, limit):
    used = memory(device)
    if used > limit and device.type == 'mps':
        # The driver figure includes cached allocator blocks. Release only
        # unused cache, then enforce the configured live device budget.
        torch.mps.synchronize()
        torch.mps.empty_cache()
        used=memory(device)
    elif used > limit and device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        used=memory(device)
    if used > limit:
        raise RuntimeError(f'Device allocation {used:.2f} GiB exceeds configured budget {limit} GiB')
    return used


def log_row(path, row):
    with path.open('a') as file:
        file.write(json.dumps(row) + '\n')


def save_weights(path, selected, controller=None):
    record = {'weights': {name: p.detach().cpu() for name, p in selected.items()}}
    if controller is not None:
        record['controller'] = {name: p.detach().cpu() for name, p in controller.state_dict().items()}
    tmp = path.with_suffix('.tmp')
    torch.save(record, tmp)
    tmp.replace(path)


def load_weights(path, model):
    record = torch.load(path, map_location='cpu', weights_only=True)
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in record['weights'].items():
            named[name].copy_(value)
    return record


@torch.no_grad()
def validation(model, tokens, device, seed, controller=None):
    total, count = 0., 0
    for i, row in enumerate(tqdm(tokens, desc='Validation', unit='seq', leave=False)):
        batch = row[None].to(device)
        intervene = controller.rollout()[0] if controller is not None else None
        loss, n = next_token_nll(model(batch, intervene=intervene, example_ids=[i], seed=seed), batch)
        total += float(loss)
        count += int(n)
    return {'nll': total / count, 'perplexity': math.exp(total / count), 'predicted_tokens': count}


def transfer_state(value, device):
    """Move structured model-specific teacher state without dropping histories."""
    if isinstance(value,torch.Tensor):return value.detach().to(device)
    if isinstance(value,dict):return {k:transfer_state(v,device) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(transfer_state(v,device) for v in value)
    return value

def teacher_cache(config, train, model, device, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(tqdm(train, desc='Caching dense teacher states', unit='seq')):
        states, outputs, anchors = [], [], []
        def capture(stage, before, after, anchor):
            states.append(before.detach().cpu())
            outputs.append(after.detach().cpu())
            anchors.append(transfer_state(anchor,'cpu'))
        with torch.no_grad():
            model(row[None].to(device), capture=capture, example_ids=[i], seed=config['seed'])
        torch.save({'states': states, 'outputs': outputs, 'anchors': anchors}, directory / f'{i:05d}.pt')


def cache_record(directory, i, device):
    record = torch.load(directory / f'{i:05d}.pt', map_location='cpu', weights_only=True)
    return transfer_state(record,device)


def next_boundary(model, stage, output, record, example, seed):
    if hasattr(model,"next_boundary"):
        return model.next_boundary(stage,output,record,example,seed)
    plan = model.stage_plan()
    if stage.index == len(plan) - 1:
        return output
    following = plan[stage.index + 1]
    if following.region == 'core' and following.physical_id == 1:
        if following.pass_index == 0:
            anchor = output
            state = model.initial_state(anchor, [example], seed)
        else:
            anchor = record['anchors'][stage.index]
            state = output
        return model.input_injection.adapter(torch.cat((state, anchor), dim=-1))
    return output


def stage_map(model, stage, hidden, record, example, seed):
    if hasattr(model,'teacher_transition'):
        return model.teacher_transition(stage,hidden,record)
    return next_boundary(model, stage, model.transition(stage, hidden), record, example, seed)


@torch.no_grad()
def residuals(model, record, example, seed):
    result = []
    for stage in model.stage_plan():
        s = stage.index
        target = record['states'][s + 1] if s + 1 < len(record['states']) else record['outputs'][s]
        result.append(target.float() - stage_map(model, stage, record['states'][s], record, example, seed).float())
    return result


@torch.no_grad()
def calibrate(model, config, directory, device, basis=None):
    rank = config['rank']
    samples = min(config['calibration_sequences'], config['steps'])
    records = [cache_record(directory, i, device) for i in range(samples)]
    if basis is None:
        rows=[]
        for i,record in enumerate(records):
            for x in residuals(model,record,i,config['seed']):
                flat=x.reshape(-1,model.width)
                n=min(len(flat),config.get('svd_tokens_per_stage',len(flat)))
                rows.append(flat[torch.linspace(0,len(flat)-1,n,device=flat.device).long()].cpu())
        data=torch.cat(rows)
        _, singular, vectors = torch.linalg.svd(data, full_matrices=False)
        basis = vectors[:rank].T.contiguous().to(device)
        energy = float(singular[:rank].square().sum() / singular.square().sum().clamp_min(1e-12))
    else:
        energy = None
    dynamics = []
    eps = config['fd_epsilon']
    for stage in tqdm(model.stage_plan(), desc='Calibrating finite-difference dynamics', leave=False):
        columns = []
        for k in range(rank):
            values = []
            for i, record in enumerate(records):
                h = record['states'][stage.index]
                tangent = basis[:, k] * eps
                plus = stage_map(model, stage, (h.float() + tangent).to(h.dtype), record, i, config['seed']).float()
                minus = stage_map(model, stage, (h.float() - tangent).to(h.dtype), record, i, config['seed']).float()
                values.append(((plus - minus) @ basis / (2 * eps)).mean(dim=(0,1)))
            columns.append(torch.stack(values).mean(0))
        dynamics.append(torch.stack(columns, dim=1))
    return basis, torch.stack(dynamics), energy


def controller_loss(model, controller, batch, record, targets, index, config):
    intervene, traces = controller.rollout()
    logits = model(batch, intervene=intervene, example_ids=[index], seed=config['seed'])
    nll, n = next_token_nll(logits, batch)
    forecast_error, estimate_error, effort = [], [], []
    for s, (forecast, estimate, u, hidden) in enumerate(traces):
        valid_horizon = min(forecast.shape[-2], targets.shape[-2] - s)
        forecast_error.append((forecast[..., :valid_horizon, :] - targets[..., s:s + valid_horizon, :]).square().mean())
        estimate_error.append((estimate - ((record['states'][s].float() - hidden.detach().float()) @ controller.V)).square().mean())
        effort.append(u.square().mean())
    d, e, u = (torch.stack(x).mean() for x in (forecast_error, estimate_error, effort))
    cost_reg = sum((x - torch.eye(controller.V.shape[1], device=batch.device)).square().mean() for x in controller.costs())
    ce = nll / n
    loss = ce + config['lambda_d'] * d + config['lambda_e'] * e + config['lambda_u'] * u + config['lambda_c'] * cost_reg
    return loss, {'ce': float(ce.detach()), 'forecast_mse': float(d.detach()), 'estimate_mse': float(e.detach()), 'control_mse': float(u.detach())}


def run(config, variant):
    torch.manual_seed(config['seed'])
    device = resolve_device(config['device'])
    root = Path(config['output_dir'])
    out = root / variant
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        previous = json.loads((out / 'config.json').read_text())
        if previous == config:
            print(f'Skipping completed {variant}')
            return
        raise ValueError(f'{out} exists under a different config; set a new output_dir')
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    log = out / 'metrics.jsonl'
    log.write_text('')
    model, tokenizer = load_research_model(config,device)
    estimate=check_ouro_training_budget(model,config,unshared=variant=='elsa_unshared',steering=variant.startswith('lqr_'))
    # Use identical train chunks across all arms. The steering arms add a
    # recovery phase initialized from the completed shared ELSA checkpoint.
    train = train_chunks(config['train_data'], tokenizer, config['seq_len'], config['steps'])
    val = load_chunks(config['validation_data'], tokenizer, config['seq_len'], config['validation_sequences'])
    steering = variant.startswith('lqr_')
    cache = root / 'teacher_cache'
    if steering:
        shared = root / 'elsa_shared' / 'weights.pt'
        if not shared.exists():
            raise ValueError('Run elsa_shared first')
        # Cache the frozen original teacher before loading sparse weights.
        cache_marker = cache / 'config.json'
        if not cache_marker.exists() or json.loads(cache_marker.read_text()) != config:
            teacher_cache(config, train, model, device, cache)
            cache_marker.write_text(json.dumps(config))
        load_weights(shared, model)
    elif variant == 'elsa_unshared':
        model = model.unroll()
    model.checkpoint_blocks = config['checkpoint_blocks']
    selected = eligible_weights(model, model.enumerate_physical_layers(), 'core')
    start = time.perf_counter()
    controller = None
    initial = validation(model, val, device, config['seed'])
    opt, selected = make_optimizer(model, lr=config['lr'], rho=config['rho'], interval=config['admm_interval'],
                                   steps=config['steps'], projection_mode=config['projection_mode'])
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0., 1 - step / config['steps']))
    if steering:
        basis, dynamics, energy = calibrate(model, config, cache, device)
        active = set(active_stages(model.stage_plan(), 'all' if variant == 'lqr_all' else 'loop'))
        if variant == 'lqr_loop_fixed':
            controller = FixedLoopController(basis, dynamics, model.stage_plan(),precompute_offsets=config.get('precompute_offsets',False))
        else:
            controller = Controller(basis, dynamics, [s.index in active for s in model.stage_plan()],precompute_offsets=config.get('precompute_offsets',False))
        control_opt = torch.optim.Adam(controller.parameters(), lr=config['controller_lr'])
        print(f'Basis energy on calibration: {energy:.4f}; active stages: {sorted(active)}')
    bar = tqdm(range(config['steps']), desc=variant, unit='step')
    for i in bar:
        batch = train[i:i+1].to(device)
        opt.zero_grad(set_to_none=True)
        if steering:
            record = cache_record(cache, i, device)
            # Cache target on actual feasible split from the previous update.
            if i and i % config['refresh_interval'] == 0:
                with torch.no_grad():
                    primal = [p.detach().clone() for p in selected.values()]
                    for p in selected.values(): p.copy_(opt.state[p]['split'])
                    _, updated, _ = calibrate(model, config, cache, device, controller.V)
                    controller.A.copy_(updated)
                    for p, w in zip(selected.values(), primal): p.copy_(w)
                    del primal
            with torch.no_grad():
                primal = [p.detach().clone() for p in selected.values()]
                if i:
                    for p in selected.values(): p.copy_(opt.state[p]['split'])
                target = torch.stack(residuals(model, record, i, config['seed']), dim=-2) @ controller.V
                for p, w in zip(selected.values(), primal): p.copy_(w)
                del primal
            controller.requires_grad_(False)
            loss, components = controller_loss(model, controller, batch, record, target, i, config)
        else:
            nll, n = next_token_nll(model(batch, example_ids=[i], seed=config['seed']), batch)
            loss = nll / n
            components = {'ce': float(loss.detach())}
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {i}')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(selected.values()), 1.)
        guard(device, config['max_device_gib'])
        opt.step()
        schedule.step()
        opt.zero_grad(set_to_none=True)
        if steering:
            # Alternate fresh controller gradient on the feasible ADMM split Z.
            with torch.no_grad():
                primal = [p.detach().clone() for p in selected.values()]
                for p in selected.values(): p.copy_(opt.state[p]['split'])
                target = torch.stack(residuals(model, record, i, config['seed']), dim=-2) @ controller.V
            model.requires_grad_(False)
            controller.requires_grad_(True)
            control_opt.zero_grad(set_to_none=True)
            loss_controller, components = controller_loss(model, controller, batch, record, target, i, config)
            loss_controller.backward()
            torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.)
            control_opt.step()
            with torch.no_grad():
                for p, w in zip(selected.values(), primal): p.copy_(w)
            del primal
            for p in selected.values(): p.requires_grad_(True)
        used = guard(device, config['max_device_gib'])
        log_row(log, {'step': i + 1, 'loss': float(loss.detach()), 'grad_norm': float(grad), 'device_gib': used, **components})
        bar.set_postfix(ce=f"{components['ce']:.3f}", GiB=f'{used:.2f}')
    opt.final_projection()
    del opt, schedule
    if controller is not None:
        _, updated, _ = calibrate(model, config, cache, device, controller.V)
        controller.A.copy_(updated)
    assert all(feasible_24(p) for p in selected.values())
    final = validation(model, val, device, config['seed'], controller)
    save_weights(out / 'weights.pt', selected, controller)
    count = sum(p.numel() for p in selected.values())
    zeros = sum(p.numel() - int(p.count_nonzero()) for p in selected.values())
    summary = {'variant': variant, 'initial': initial, 'final': final, 'sparsity': zeros / count,
               'eligible_weights': count, 'distinct_parameters': sum(p.numel() for p in model.parameters()),
               'seconds': time.perf_counter() - start, 'model_revision': model_revision(config), 'dataset_revision': DATASET_REVISION,
               'upstream_parity': 'pending CUDA', 'steering_recovery_extra_steps': config['steps'] if steering else 0,
               'controller_parameters': sum(p.numel() for p in controller.parameters()) if controller is not None else 0,
               'memory_estimate_gib':estimate, 'prune_physical_layers':config.get('prune_physical_layers')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot_ifm.yaml')
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if min(config['steps'], config['rank'], config['calibration_sequences'], config['refresh_interval']) < 1:
        raise ValueError('Positive training and calibration settings required')
    run(config, args.variant)


if __name__ == '__main__':
    main()
