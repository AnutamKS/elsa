"""Matched recovery and optimization-budget studies for the fixed IFM pilot."""
import argparse
import hashlib
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import torch
from tqdm.auto import tqdm
import yaml

from looped.model_loading import load_research_model, model_revision, check_ouro_training_budget
from looped.controller import Controller, FixedLoopController
from looped.elsa_bridge import make_optimizer
from looped.evaluate import DATASET_REVISION, load_chunks
from looped.fit_ifm import (cache_record, calibrate, controller_loss, guard, load_weights,
                            log_row, residuals, save_weights, stage_map, teacher_cache, train_chunks, validation)
from looped.interventions import DirectIntervention
from looped.losses import next_token_nll
from looped.masks import feasible_24, project_24
from looped.model_adapter import active_stages, eligible_weights, resolve_device
from looped.sparse_control import SparseController
from looped.pgd import MasterPGD

DIRECT = ('actadd_shared', 'actadd_loop', 'adapter_shared', 'adapter_loop',
          'adapter_shared_full', 'adapter_loop_full')
LQR = ('lqr_projected_k', 'lqr_controller_only', 'lqr_fixed_mask', 'lqr_joint', 'lqr_fixed_costs',
       'lqr_no_disturbance', 'lqr_static_residuals', 'lqr_fixed_dynamics',
       'lqr_diagonal_costs', 'lqr_loop_costs', 'lqr_identity_costs', 'lqr_perp')
PGD = ('pgd_shared_init', 'pgd_unshared_init', 'pgd_plant', 'pgd_dense',
       'pgd_fixed_loop', 'pgd_adapter_shared', 'pgd_projected_k', 'pgd_sparse_h',
       'pgd_sparse_consistent')
FROM_DENSE = ('elsa_from_dense', 'lqr_from_dense')
ARMS = (*FROM_DENSE, 'elsa_recovery', 'shared_to_unshared', 'elsa_shared_budget', 'elsa_unshared_budget', *DIRECT, *LQR, *PGD)


@contextmanager
def projected(optimizer, selected, *, initialized):
    if not initialized:
        yield
        return
    with torch.no_grad():
        primal = [p.detach().clone() for p in selected.values()]
        for p in selected.values():
            p.copy_(optimizer.state[p]['split'])
    try:
        yield
    finally:
        with torch.no_grad():
            for p, w in zip(selected.values(), primal):
                p.copy_(w)


def set_plant_trainability(model, selected, trainable):
    model.requires_grad_(False)
    for p in selected.values():
        p.requires_grad_(trainable)


def set_controller_trainability(controller, trainable, fixed_costs):
    if controller is not None:
        controller.requires_grad_(trainable)
        if fixed_costs:
            controller.costs.requires_grad_(False)


def objective(model, intervention, batch, index, config, record=None, target=None):
    if isinstance(intervention, (Controller,FixedLoopController)):
        loss, metrics = controller_loss(model, intervention, batch, record, target, index, config)
        if isinstance(intervention, SparseController):
            gap = intervention.consistency()
            loss = loss + intervention.mu * gap
            metrics['feedback_gap_half_squared'] = float(gap.detach())
        return loss, metrics
    callback, trace = intervention.rollout() if intervention is not None else (None, [])
    logits = model(batch, intervene=callback, example_ids=[index], seed=config['seed'])
    total, n = next_token_nll(logits, batch)
    ce = total / n
    # LQR includes zero effort for unactuated stages, so divide by all stages.
    effort = torch.stack(trace).sum() / len(model.stage_plan()) if trace else ce.new_zeros(())
    return ce + config['lambda_u'] * effort, {'ce': float(ce.detach()), 'control_mse': float(effort.detach())}


@torch.no_grad()
def check_unstructured(selected, sparsity):
    for name, weight in selected.items():
        zeros = weight.numel() - int(weight.count_nonzero())
        if abs(zeros - int(weight.numel() * sparsity)) > weight.numel() * 1e-4:
            raise RuntimeError(f'{name}: unexpected zero count {zeros}/{weight.numel()}')


@torch.no_grad()
def residual_stats(opt, selected, previous):
    primal, dual, count = 0., 0., 0
    for name, p in selected.items():
        st = opt.state[p]
        z = st['split']
        primal += float((p - z).square().sum())
        if previous is not None:
            dual += float(((z - previous[name]) * st['lmda']).square().sum())
        count += p.numel()
    return {'admm_primal_rms': math.sqrt(primal / count),
            'admm_dual_rms': math.sqrt(dual / count) if previous is not None else None}


def run(config, arm, *, steps=None, output_root=None, source_root=None):
    if arm not in ARMS:
        raise ValueError(f'Unknown arm: {arm}')
    config = dict(config)
    if steps is not None:
        config['steps'] = steps
    config.update(study_arm=arm, source_root=str(source_root or config['output_dir']),
                  study_output_root=str(output_root or 'runs/mechanism'), validation_interval=config.get('validation_interval', 10))
    root = Path(config['study_output_root'])
    source = Path(config['source_root'])
    run_suffix = f'-r{config.get("r_scale",1.)}' if arm == 'lqr_identity_costs' else ''
    if arm == 'pgd_sparse_consistent':
        run_suffix = f'-mu{config.get("mu",.1)}'
    out = root / f'{arm}-{config["steps"]}steps-seed{config["seed"]}{run_suffix}'
    if (out / 'summary.json').exists():
        if json.loads((out / 'config.json').read_text()) != config:
            raise ValueError(f'Existing {out} has different settings')
        print(f'Skipping completed {out}')
        return json.loads((out / 'summary.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    metrics = out / 'metrics.jsonl'
    metrics.write_text('')
    torch.manual_seed(config['seed'])
    device = resolve_device(config['device'])
    model, tokenizer = load_research_model(config,device)
    train = train_chunks(config['train_data'], tokenizer, config['seq_len'], config['steps'])
    val = load_chunks(config['validation_data'], tokenizer, config['seq_len'], config['validation_sequences'])
    pgd = arm in PGD
    pattern = config.get("pattern", "2:4")
    sparsity = config.get("sparsity", .5)
    if pattern != "2:4" and arm not in FROM_DENSE and not arm.endswith("_budget"):
        raise ValueError("Unstructured sweep currently supports dense-initialized ELSA budget arms")
    learning_lqr = arm == 'lqr_from_dense' or arm in LQR or (pgd and arm not in ('pgd_plant','pgd_shared_init','pgd_unshared_init','pgd_adapter_shared'))
    direct = arm in DIRECT or arm=='pgd_adapter_shared'
    controller_only = arm == 'lqr_controller_only'
    fixed_mask = arm == 'lqr_fixed_mask'
    fixed_costs = arm in ('lqr_fixed_costs', 'lqr_identity_costs')
    budget = arm.endswith('_budget')
    unshared = arm in ('elsa_unshared_budget', 'shared_to_unshared','pgd_unshared_init')
    estimate=check_ouro_training_budget(model,config,unshared=unshared,optimizer='pgd' if pgd else 'admm',steering=learning_lqr or direct)
    shared_checkpoint = source / config.get('shared_init_variant','elsa_shared') / 'weights.pt'
    source_sha = None
    cache = root / f'teacher-{config["steps"]}steps-seed{config["seed"]}'
    if learning_lqr or direct:
        # Reuse the original teacher cache only for identical tokenization, depth, and seed.
        cache_fields=('artifact','train_data','seed','depth','seq_len','steps','model_type','dtype')
        cache_fields=tuple(key for key in cache_fields if key in config)
        candidates=[source/'teacher_cache',source/f'teacher-{config["steps"]}steps-seed{config["seed"]}']
        original=next((p for p in candidates if (p/'config.json').exists() and all(json.loads((p/'config.json').read_text()).get(k)==config[k] for k in cache_fields)),None)
        if original is not None:
            cache=original
        else:
            marker = cache / 'config.json'
            if not marker.exists() or any(json.loads(marker.read_text()).get(k) != config[k] for k in cache_fields):
                teacher_cache(config, train, model, device, cache)
                marker.write_text(json.dumps(config))
    if not budget and arm not in FROM_DENSE and arm not in ('pgd_shared_init','pgd_unshared_init'):
        if not shared_checkpoint.exists():
            raise FileNotFoundError(shared_checkpoint)
        source_config = json.loads((shared_checkpoint.parent / 'config.json').read_text())
        for key in ('artifact', 'seed', 'depth', 'seq_len', 'train_data', 'validation_data', 'validation_sequences', 'model_type', 'dtype', 'prune_physical_layers'):
            if key not in config:continue
            if source_config[key] != config[key]:
                raise ValueError(f'Shared checkpoint config mismatch: {key}')
        digest=hashlib.sha256()
        with shared_checkpoint.open('rb') as file:
            for chunk in iter(lambda:file.read(1024*1024),b''):
                digest.update(chunk)
        source_sha = digest.hexdigest()
        load_weights(shared_checkpoint, model)
    initial_shared = validation(model, val, device, config['seed'])
    if unshared:
        model = model.unroll()
    model.checkpoint_blocks = config['checkpoint_blocks']
    selected = eligible_weights(model, model.enumerate_physical_layers(), 'core')
    clone_initial=validation(model,val,device,config['seed']) if unshared else initial_shared
    if unshared and abs(clone_initial['nll']-initial_shared['nll'])>1e-5:raise RuntimeError('Dense or sparse clone parity failed')
    if arm in ('pgd_shared_init','pgd_unshared_init'):
        from looped.ouro_projection import project_fast_24
        with torch.no_grad():
            for p in selected.values():p.copy_(project_fast_24(p)[0])
        initial=validation(model,val,device,config['seed'])
    else:
        initial=clone_initial
    intervention = None
    phase_steps = config['steps']
    if arm in FROM_DENSE:
        if phase_steps % 2 or phase_steps < 2 or pattern not in ('2:4', 'unstructured'):
            raise ValueError('Matched dense runs require two equal phases')
        phase_steps //= 2
    if learning_lqr or direct:
        if arm == 'lqr_from_dense':
            # Dense teacher and student coincide. Measure pruning residuals on
            # a temporary projection, then restore dense weights before step 0.
            from looped.ouro_projection import elsa_fast_projection
            with torch.no_grad():
                original = [p.detach().cpu().clone() for p in selected.values()]
                try:
                    for p in selected.values():
                        n, m = (2, 4) if pattern == '2:4' else (0, 0)
                        p.copy_(elsa_fast_projection([p], sparsity, n, m)[0])
                    basis, dynamics, energy = calibrate(model, config, cache, device)
                finally:
                    for p, value in zip(selected.values(), original):
                        p.copy_(value)
                    del original
        else:
            basis, dynamics, energy = calibrate(model, config, cache, device)
        if learning_lqr:
            active = set(active_stages(model.stage_plan(), 'loop'))
            if arm=='pgd_fixed_loop':
                intervention=FixedLoopController(basis,dynamics,model.stage_plan(),precompute_offsets=config.get('precompute_offsets',False))
            elif arm in ('lqr_projected_k','pgd_projected_k','pgd_sparse_h','pgd_sparse_consistent'):
                intervention = SparseController(basis,dynamics,[s.index in active for s in model.stage_plan()],
                                                mode='ste' if arm in ('pgd_projected_k','lqr_projected_k') else 'independent',
                                                mu=config.get('mu',.1) if arm=='pgd_sparse_consistent' else 0.,precompute_offsets=config.get('precompute_offsets',False))
            else:
                intervention = Controller(basis, dynamics, [s.index in active for s in model.stage_plan()],
                                      compensate=arm != 'lqr_no_disturbance',
                                      cost_mode={'lqr_diagonal_costs':'diagonal','lqr_loop_costs':'loop','lqr_identity_costs':'identity'}.get(arm,'full'),
                                      r_scale=config.get('r_scale',1.),precompute_offsets=config.get('precompute_offsets',False))
        else:
            intervention = DirectIntervention(basis, model.stage_plan(), shared='_shared' in arm,
                                              static=arm.startswith('actadd'), full_basis=arm.endswith('_full'))
        print(f'Calibration basis energy: {energy:.4f}')
        set_controller_trainability(intervention, True, fixed_costs)
        H = getattr(intervention,'H',None)
        control_opt = torch.optim.Adam([p for p in intervention.parameters() if p.requires_grad and p is not H], lr=config['controller_lr'])
        h_opt = torch.optim.SGD([H],lr=config.get('gain_lr',config['controller_lr'])) if H is not None else None
    masks = {name: p.detach().ne(0) for name, p in selected.items()} if fixed_mask else {}
    admm = not (controller_only or fixed_mask or pgd)
    if admm:
        opt, selected = make_optimizer(model, lr=config['lr'], rho=config['rho'], interval=config['admm_interval'],
                                       steps=phase_steps, projection_mode=config['projection_mode'], sparsity=sparsity, pattern=pattern)
    elif fixed_mask or pgd:
        set_plant_trainability(model, selected, True)
        if pgd:
            opt=MasterPGD(selected.values(),lr=config.get('pgd_lr',config['lr'])) if config.get('model_type') in ('ouro','arloop') else torch.optim.SGD(selected.values(),lr=config.get('pgd_lr',config['lr']))
        else:
            opt=torch.optim.Adam(selected.values(),lr=config['lr'],betas=(.9,.95),foreach=False)
    else:
        set_plant_trainability(model, selected, False)
        opt = None
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0., 1-step/phase_steps)) if opt else None
    static_targets = {}
    if arm == 'lqr_static_residuals':
        for i in tqdm(range(config['steps']), desc='Static residuals'):
            record = cache_record(cache, i, device)
            static_targets[i] = (torch.stack(residuals(model, record, i, config['seed']), dim=-2) @ intervention.V).cpu()
    start = time.perf_counter()
    bar = tqdm(range(config['steps']), desc=arm, unit='step')
    for i in bar:
        phase_step = i % phase_steps
        if i == phase_steps:
            opt.final_projection()
            del schedule, opt
            if pattern == 'unstructured':
                check_unstructured(selected, sparsity)
            elif not all(feasible_24(p) for p in selected.values()):
                raise RuntimeError('Invalid midpoint projection')
            save_weights(out / 'midpoint.pt', selected, intervention)
            opt, selected = make_optimizer(model, lr=config['lr'], rho=config['rho'],
                interval=config['admm_interval'], steps=phase_steps,
                projection_mode=config['projection_mode'], sparsity=sparsity, pattern=pattern)
            schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0., 1-step/phase_steps))
            if intervention is not None:
                control_opt.state.clear()
            print(f'Restarted optimizers after {i} updates', flush=True)
        batch = train[i:i+1].to(device)
        record = cache_record(cache, i, device) if learning_lqr else None
        phase = {}
        if opt is not None:
            set_plant_trainability(model, selected, True)
            set_controller_trainability(intervention, False, fixed_costs)
            opt.zero_grad(set_to_none=True)
            if learning_lqr:
                with projected(opt, selected, initialized=admm and phase_step > 0):
                    if i and i % config['refresh_interval'] == 0 and arm != 'lqr_fixed_dynamics':
                        _, dynamics, _ = calibrate(model, config, cache, device, intervention.V)
                        intervention.A.copy_(dynamics)
                    target = static_targets[i].to(device) if static_targets else torch.stack(residuals(model, record, i, config['seed']), dim=-2) @ intervention.V
            else:
                target = None
            loss, phase = objective(model, intervention, batch, i, config, record, target)
            if arm == 'lqr_perp':
                errors=[]
                for stage in model.stage_plan():
                    s=stage.index
                    truth=record['states'][s+1] if s+1<len(model.stage_plan()) else record['outputs'][s]
                    delta=truth.float()-stage_map(model,stage,record['states'][s],record,i,config['seed']).float()
                    orthogonal=delta-(delta@intervention.V)@intervention.V.T
                    errors.append(orthogonal.square().mean())
                perpendicular=torch.stack(errors).mean()
                loss=loss+config.get('lambda_perp',.1)*perpendicular
                phase['perpendicular_mse']=float(perpendicular.detach())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite plant loss at {i}')
            loss.backward()
            phase['plant_grad_norm'] = float(torch.nn.utils.clip_grad_norm_(list(selected.values()), float("inf") if pgd else 1., error_if_nonfinite=True))
            guard(device, config['max_device_gib'])
            projecting = admm and phase_step % config['admm_interval'] == 0
            previous = {name: opt.state[p]['split'].clone() for name, p in selected.items()} if projecting and phase_step else None
            opt.step()
            if projecting:
                phase.update(residual_stats(opt, selected, previous))
            del previous
            if fixed_mask or (pgd and not isinstance(opt,MasterPGD)):
                with torch.no_grad():
                    for name, p in selected.items():
                        if pgd:
                            p.copy_(project_24(p)[0])
                        else:
                            p.masked_fill_(~masks[name], 0)
            schedule.step()
            opt.zero_grad(set_to_none=True)
        if intervention is not None:
            set_plant_trainability(model, selected, False)
            set_controller_trainability(intervention, True, fixed_costs)
            control_opt.zero_grad(set_to_none=True)
            with projected(opt, selected, initialized=admm):
                target = (static_targets[i].to(device) if static_targets else torch.stack(residuals(model, record, i, config['seed']), dim=-2) @ intervention.V) if learning_lqr else None
                if h_opt is not None:
                    intervention.requires_grad_(False)
                    H.requires_grad_(True)
                    h_opt.zero_grad(set_to_none=True)
                    gain_loss,_ = objective(model,intervention,batch,i,config,record,target)
                    gain_loss.backward()
                    h_opt.step()
                    h_opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        H.copy_(project_24(H)[0])
                    set_controller_trainability(intervention,True,fixed_costs)
                    H.requires_grad_(False)
                control_loss, control_metrics = objective(model, intervention, batch, i, config, record, target)
                if not torch.isfinite(control_loss):
                    raise RuntimeError(f'Nonfinite controller loss at {i}')
                control_loss.backward()
                control_metrics['controller_grad_norm'] = float(torch.nn.utils.clip_grad_norm_(intervention.parameters(), 1., error_if_nonfinite=True))
                control_opt.step()
                if h_opt is not None:
                    H.requires_grad_(True)
            phase.update(control_metrics)
        used = guard(device, config['max_device_gib'])
        if (i + 1) % config['validation_interval'] == 0 or i + 1 == config['steps']:
            with projected(opt, selected, initialized=admm):
                phase['projected_validation'] = validation(model, val, device, config['seed'], intervention)
        log_row(metrics, {'step': i+1, 'device_gib': used, **phase})
        bar.set_postfix(ce=f'{phase["ce"]:.3f}', GiB=f'{used:.2f}')
    if admm:
        opt.final_projection()
    del opt, schedule
    if learning_lqr and arm != 'lqr_fixed_dynamics':
        _, dynamics, _ = calibrate(model, config, cache, device, intervention.V)
        intervention.A.copy_(dynamics)
    if arm in FROM_DENSE and pattern == 'unstructured':
        check_unstructured(selected, sparsity)
    if pattern == "2:4" and not all(feasible_24(p) for p in selected.values()):
        raise RuntimeError("Final plant violates 2:4")
    if isinstance(intervention,SparseController):
        with torch.no_grad():
            gain=intervention.feedback()[-1]
            if not feasible_24(gain):
                raise RuntimeError('Sparse feedback feasibility failed')
    projected_final = validation(model, val, device, config['seed'], intervention)
    # Budget sweep reports both original ELSA final projection and an explicit
    # fixed-mask recovery phase, with the original weights retained in the export.
    save_weights(out / 'weights.pt', selected, intervention)
    final = projected_final
    if pgd and config.get('fixed_mask_recovery_steps',0):
        if isinstance(intervention,SparseController): intervention.freeze_support()
        recovery=MasterPGD(selected.values(),lr=config.get('pgd_lr',config['lr'])) if config.get('model_type') in ('ouro','arloop') else torch.optim.SGD(selected.values(),lr=config.get('pgd_lr',config['lr']))
        if isinstance(recovery,MasterPGD):
            recovery.freeze_support()
            masks={}
        else:
            masks={name:project_24(p)[1] for name,p in selected.items()}
        for n in tqdm(range(config['fixed_mask_recovery_steps']),desc='PGD fixed-support recovery'):
            i=n%len(train);batch=train[i:i+1].to(device)
            record=cache_record(cache,i,device) if learning_lqr else None
            target=torch.stack(residuals(model,record,i,config['seed']),dim=-2)@intervention.V if learning_lqr else None
            set_plant_trainability(model,selected,True)
            set_controller_trainability(intervention,False,False)
            recovery.zero_grad(set_to_none=True)
            loss,phase=objective(model,intervention,batch,i,config,record,target)
            loss.backward();recovery.step()
            with torch.no_grad():
                for name,mask in masks.items():selected[name].masked_fill_(~mask,0)
            if intervention is not None:
                set_plant_trainability(model,selected,False)
                target=torch.stack(residuals(model,record,i,config['seed']),dim=-2)@intervention.V if learning_lqr else None
                if h_opt is not None:
                    intervention.requires_grad_(False);H.requires_grad_(True)
                    h_opt.zero_grad(set_to_none=True)
                    h_loss,_=objective(model,intervention,batch,i,config,record,target)
                    h_loss.backward();h_opt.step();h_opt.zero_grad(set_to_none=True)
                    with torch.no_grad():H.masked_fill_(~intervention.fixed_gain_mask,0)
                set_controller_trainability(intervention,True,False)
                if h_opt is not None:H.requires_grad_(False)
                control_opt.zero_grad(set_to_none=True)
                loss,phase=objective(model,intervention,batch,i,config,record,target)
                loss.backward();control_opt.step()
            log_row(metrics,{'recovery_step':n+1,**phase})
        if learning_lqr:
            _,updated,_=calibrate(model,config,cache,device,intervention.V);intervention.A.copy_(updated)
        if not all(feasible_24(p) for p in selected.values()):raise RuntimeError('PGD recovery violated 2:4')
        if isinstance(intervention,SparseController) and not feasible_24(intervention.feedback()[-1]):raise RuntimeError('PGD gain recovery violated 2:4')
        final=validation(model,val,device,config['seed'],intervention)
        save_weights(out/'recovered_weights.pt',selected,intervention)
    if budget and config.get('fixed_mask_recovery_steps', 0):
        masks = {name: p.detach().ne(0) for name,p in selected.items()}
        set_plant_trainability(model, selected, True)
        recovery = torch.optim.Adam(selected.values(), lr=config['lr'], betas=(.9,.95), foreach=False)
        for i in tqdm(range(config['fixed_mask_recovery_steps']), desc='Fixed-mask recovery'):
            recovery.zero_grad(set_to_none=True)
            loss, phase = objective(model, None, train[i % len(train):i % len(train)+1].to(device), i % len(train), config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(selected.values()), 1., error_if_nonfinite=True)
            recovery.step()
            with torch.no_grad():
                for name,p in selected.items(): p.masked_fill_(~masks[name],0)
            log_row(metrics, {'recovery_step': i+1, **phase})
        final = validation(model, val, device, config['seed'])
        save_weights(out / 'recovered_weights.pt', selected)
    disabled = validation(model, val, device, config['seed']) if intervention is not None else final
    summary = {'variant': arm, 'initial': initial, 'initial_shared': initial_shared,'preprojection_clone_initial':clone_initial, 'after_projection': projected_final,
               'final': final, 'controller_disabled': disabled, 'steps': config['steps'], 'seed': config['seed'],
               'plant_updates': 0 if controller_only else config['steps'] + (config.get('fixed_mask_recovery_steps',0) if pgd or budget else 0),
               'controller_updates': config['steps'] + (config.get('fixed_mask_recovery_steps',0) if pgd else 0) if intervention is not None else 0,
               'fixed_support_recovery_steps':config.get('fixed_mask_recovery_steps',0) if pgd or budget else 0,
               'controller_parameters': sum(p.numel() for p in intervention.parameters()) if intervention is not None else 0,
               'eligible_weights': sum(p.numel() for p in selected.values()), 'sparsity': 1 - sum(int(p.count_nonzero()) for p in selected.values())/sum(p.numel() for p in selected.values()),
               'seconds': time.perf_counter()-start, 'model_revision': model_revision(config), 'dataset_revision': DATASET_REVISION,
               'depth': config['depth'], 'memory_estimate_gib':estimate,'prune_physical_layers':config.get('prune_physical_layers'),'source_checkpoint_sha256':source_sha, 'pattern':pattern, 'target_sparsity':sparsity, 'upstream_parity': 'pending CUDA'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot_ifm.yaml')
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--r-scale', type=float)
    parser.add_argument('--mu', type=float)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--calibration-sequences', type=int)
    parser.add_argument('--sparsity', type=float)
    parser.add_argument('--pattern', choices=['2:4','unstructured'])
    parser.add_argument('--fixed-mask-recovery-steps', type=int)
    parser.add_argument('--refresh-interval', type=int)
    parser.add_argument('--output-root', default='runs/mechanism')
    parser.add_argument('--source-root', default='runs/pilot_ifm')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.r_scale is not None:
        config['r_scale'] = args.r_scale
    if args.mu is not None:
        config['mu'] = args.mu
    for key in ('rank','calibration_sequences','sparsity','pattern','fixed_mask_recovery_steps','refresh_interval'):
        value=getattr(args,key)
        if value is not None: config[key]=value
    run(config, args.arm, steps=args.steps, output_root=args.output_root, source_root=args.source_root)


if __name__ == '__main__':
    main()
