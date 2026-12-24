"""Held-out mask, activation and depth diagnostics for completed experiment exports."""
import argparse
import csv
import os
from dataclasses import replace
import json
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/.matplotlib").resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from looped.model_loading import load_research_model, check_ouro_training_budget
from looped.controller import Controller, FixedLoopController
from looped.evaluate import load_chunks
from looped.fit_ifm import load_weights, residuals, validation, transfer_state
from looped.interventions import DirectIntervention
from looped.model_adapter import resolve_device


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def mask_jaccard(path, output, depth):
    weights = torch.load(path, map_location='cpu', weights_only=True)['weights']
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for physical in (1, 2):
        for family, names in (('attention', ('wq','wk','wv','wo')), ('nffn', ('fc1','fc2','fc3'))):
            fig, axes = plt.subplots(1, len(names), figsize=(3.4*len(names), 3.3), layout='constrained')
            for axis, name in zip(axes, names):
                masks = [weights[f'layers.{physical}.{family}.{name}.weight'].ne(0)]
                masks += [weights[f'clones.{t-1}.{physical-1}.{family}.{name}.weight'].ne(0) for t in range(1, depth)]
                scores = np.zeros((depth,depth))
                for i in range(depth):
                    for j in range(depth):
                        score = float((masks[i] & masks[j]).sum() / (masks[i] | masks[j]).sum().clamp_min(1))
                        scores[i,j] = score
                        rows.append({'physical_layer': physical, 'family': family, 'matrix': name, 'pass_i': i, 'pass_j': j, 'jaccard': score})
                        axis.text(j,i,f'{score:.2f}',ha='center',va='center',color='white' if score<.65 else 'black')
                image = axis.imshow(scores, vmin=0, vmax=1, cmap='viridis')
                axis.set(title=name, xlabel='Pass', ylabel='Pass', xticks=range(depth), yticks=range(depth))
            fig.colorbar(image, ax=axes, shrink=.75, label='Jaccard')
            fig.suptitle(f'Physical recurrent layer {physical} — {family}')
            fig.savefig(output/f'masks-layer{physical}-{family}.png', dpi=170)
            plt.close(fig)
    write_csv(output/'mask_jaccard.csv', rows)
    return rows


def restore_policy(state, variant, plan, device, precompute_offsets=False):
    if state is None:
        return None
    if variant.startswith('adapter') or variant.startswith('actadd') or variant=='pgd_adapter_shared':
        controller = DirectIntervention(state['V'].to(device), plan, shared='_shared' in variant,
                                        static=variant.startswith('actadd'), full_basis=variant.endswith('_full'))
    elif variant in ('lqr_loop_fixed','pgd_fixed_loop'):
        controller = FixedLoopController(state['V'].to(device), state['A'].to(device), plan,precompute_offsets=precompute_offsets)
    else:
        if variant in ('lqr_projected_k','pgd_projected_k','pgd_sparse_h','pgd_sparse_consistent'):
            from looped.sparse_control import SparseController
            controller=SparseController(state['V'].to(device),state['A'].to(device),state['active'].tolist(), mode='ste' if variant in ('pgd_projected_k','lqr_projected_k') else 'independent',precompute_offsets=precompute_offsets)
            controller.fixed_gain_mask=state['fixed_gain_mask'].to(device)
        else:
            mode={'lqr_loop_costs':'loop','lqr_diagonal_costs':'diagonal','lqr_identity_costs':'identity'}.get(variant,'full')
            controller = Controller(state['V'].to(device), state['A'].to(device), state['active'].tolist(), compensate=variant != 'lqr_no_disturbance',cost_mode=mode,precompute_offsets=precompute_offsets)
    controller.load_state_dict(state, strict=True)
    return controller.eval().requires_grad_(False)


def load_variant(config, path, variant, device, depth=None):
    model, tokenizer = load_research_model(config,device,depth=depth)
    if 'unshared' in variant:
        if depth is not None and depth != config['depth']:
            raise ValueError('Unshared plant has no defined unseen-depth policy')
        check_ouro_training_budget(model,config,unshared=True,optimizer='none')
        model = model.unroll()
    record = load_weights(path, model) if path else {}
    trained_plan = model.stage_plan() if depth is None or depth == config['depth'] else None
    if trained_plan is None:
        from looped.model_adapter import stage_plan
        trained_plan = stage_plan(config['depth'],0,model.core_layers,0) if config.get('model_type')=='ouro' else stage_plan(config['depth'],1,2,1)
    controller = restore_policy(record.get('controller'), variant, trained_plan, device,config.get('precompute_offsets',False))
    return model, tokenizer, controller


@torch.no_grad()
def capture_states(model, batch, example, seed, controller=None, scale=1.):
    record = {'states': [], 'outputs': [], 'anchors': []}
    def capture(stage, before, after, anchor):
        record['states'].append(before.detach().cpu())
        record['outputs'].append(after.detach().cpu())
        record['anchors'].append(transfer_state(anchor,'cpu'))
    callback, traces = controller.rollout() if controller is not None else (None, [])
    if callback is not None:
        def scaled(stage, hidden):
            return callback(stage, hidden) * scale
    else:
        scaled = None
    model(batch, intervene=scaled, capture=capture, example_ids=[example], seed=seed)
    return record, traces


def on_device(record, device):
    return transfer_state(record,device)


def spectrum(data, rank):
    # Exact sample Gram eigendecomposition preserves the observed spectrum.
    covariance = data @ data.T
    eig, left = torch.linalg.eigh(covariance)
    eig = eig.flip(0).clamp_min(0.)
    left = left.flip(1)
    nonzero = int((eig > eig[0] * 1e-7).sum()) if eig.numel() else 0
    r = min(rank, nonzero)
    basis = data.T @ left[:, :r] / eig[:r].sqrt().clamp_min(1e-12)
    energy = eig.cumsum(0) / eig.sum().clamp_min(1e-12)
    return eig, energy, basis


@torch.no_grad()
def activations(config, paths, output, device, sequences):
    output.mkdir(parents=True, exist_ok=True)
    dense, tokenizer = load_research_model(config,device)
    samples = load_chunks(config['validation_data'], tokenizer, config['seq_len'], sequences)
    teacher = [capture_states(dense, row[None].to(device), i, config['seed'])[0] for i,row in enumerate(tqdm(samples, desc='Held-out dense states'))]
    del dense
    tracking, spectral, angles, linear = [], [], [], []
    for variant, path in paths.items():
        model, _, policy = load_variant(config, path, variant, device)
        plan = model.stage_plan()
        blocks = [[] for _ in plan]
        errors = [[] for _ in plan]
        linear_errors = [[] for _ in plan]
        for i,row in enumerate(tqdm(samples, desc=f'Activation diagnostics: {variant}')):
            record = on_device(teacher[i], device)
            student, traces = capture_states(model, row[None].to(device), i, config['seed'], policy)
            student = on_device(student, device)
            forcing = residuals(model, record, i, config['seed']) if isinstance(policy, (Controller, FixedLoopController)) else None
            for s in plan:
                j = s.index
                teacher_output=model.teacher_transition(s,record['states'][j],record) if hasattr(model,'teacher_transition') else model.transition(s,record['states'][j])
                delta = record['outputs'][j].float() - teacher_output.float()
                blocks[j].append(delta.flatten(0,1).cpu())
                e = record['states'][j].float() - student['states'][j].float()
                errors[j].append(float(e.square().sum()/record['states'][j].square().sum().clamp_min(1e-12)))
                if forcing is not None:
                    V = policy.V
                    target_error = (record['states'][j+1]-student['states'][j+1] if j+1<len(plan) else record['outputs'][j]-student['outputs'][j]).float() @ V
                    a = policy.A[j]
                    u = traces[j][2]
                    b = -a if s.region == 'core' or variant == 'lqr_all' else torch.zeros_like(a)
                    predicted = (e @ V) @ a.T + u @ b.T + forcing[j] @ V
                    linear_errors[j].append(float((target_error-predicted).square().mean()))
        bases = {}
        for s in plan:
            j = s.index
            eig, energy, basis = spectrum(torch.cat(blocks[j]), max(config['rank'], 16))
            bases[j] = basis[:, :config['rank']]
            tracking.append({'variant': variant, 'stage': j, 'region': s.region, 'pass': s.pass_index, 'physical_layer': s.physical_id, 'relative_error': float(np.mean(errors[j]))})
            for k in range(min(len(eig), 128)):
                spectral.append({'variant': variant, 'stage': j, 'region': s.region, 'pass': s.pass_index, 'physical_layer': s.physical_id, 'rank': k+1, 'singular_value': float(eig[k].sqrt()), 'cumulative_energy': float(energy[k])})
            if linear_errors[j]:
                linear.append({'variant': variant, 'stage': j, 'region': s.region, 'pass': s.pass_index, 'physical_layer': s.physical_id, 'linear_error_mse': float(np.mean(linear_errors[j]))})
        for s in plan:
            for t in plan:
                if s.region != 'core' or t.physical_id != s.physical_id or s.index >= t.index:
                    continue
                singular = torch.linalg.svdvals(bases[s.index].T @ bases[t.index]).clamp(0,1)
                for k,theta in enumerate(singular.acos()*180/torch.pi):
                    angles.append({'variant':variant,'physical_layer':s.physical_id,'pass_i':s.pass_index,'pass_j':t.pass_index,'angle_index':k,'degrees':float(theta)})
        del model, policy
    write_csv(output/'tracking.csv',tracking)
    write_csv(output/'spectra.csv',spectral)
    write_csv(output/'principal_angles.csv',angles)
    write_csv(output/'linear_error.csv',linear)
    fig, axis = plt.subplots(figsize=(8,4.5),layout='constrained')
    for variant in paths:
        data = [r for r in tracking if r['variant']==variant]
        axis.plot([r['stage'] for r in data],[r['relative_error'] for r in data],marker='o',label=variant)
    axis.set(xlabel='Logical transformer stage',ylabel='Relative squared tracking error', title='Held-out activation error propagation')
    axis.legend(fontsize=8)
    fig.savefig(output/'tracking.png',dpi=170);plt.close(fig)
    fig, axes = plt.subplots(2,config['depth'],figsize=(4*config['depth'],6),layout='constrained',squeeze=False)
    for physical in (1,2):
        for t in range(config['depth']):
            axis = axes[physical-1,t]
            for variant in paths:
                data=[r for r in spectral if r['variant']==variant and r['physical_layer']==physical and r['pass']==t]
                axis.plot([r['rank'] for r in data],[r['cumulative_energy'] for r in data],label=variant)
            axis.set(title=f'Layer {physical}, pass {t}',xlabel='Rank',ylabel='Cumulative energy',xscale='log',ylim=(0,1.03))
    axes[0,0].legend(fontsize=7)
    fig.savefig(output/'spectra.png',dpi=170);plt.close(fig)
    if linear:
        fig,axis=plt.subplots(figsize=(8,4),layout='constrained')
        for variant in dict.fromkeys(row['variant'] for row in linear):
            data=[r for r in linear if r['variant']==variant]
            axis.plot([r['stage'] for r in data],[r['linear_error_mse'] for r in data],marker='o',label=variant)
        axis.set(xlabel='Logical stage',ylabel='Reduced linear prediction MSE',title='Held-out reduced dynamics prediction error')
        axis.legend(fontsize=8);fig.savefig(output/'linear_error.png',dpi=170);plt.close(fig)
    if angles:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for physical,axis in zip((1,2),axes):
            for variant in paths:
                data=[r for r in angles if r['variant']==variant and r['physical_layer']==physical]
                if not data:continue
                by_angle={k:[r['degrees'] for r in data if r['angle_index']==k] for k in sorted({r['angle_index'] for r in data})}
                axis.plot([k+1 for k in by_angle],[np.mean(v) for v in by_angle.values()],marker='o',label=variant)
            axis.set(title=f'Physical layer {physical}',xlabel='Principal angle index',ylabel='Mean angle (degrees)')
        axes[0].legend(fontsize=7);fig.savefig(output/'principal_angles.png',dpi=170);plt.close(fig)
    (output/'config.json').write_text(json.dumps({'config':config,'sequences':sequences,'paths':{k:str(v) for k,v in paths.items()},'split':'validation'},indent=2))


class DepthMappedPolicy:
    """Use trained terminal physical-block policy for additional passes."""
    def __init__(self, controller, training_depth):
        self.controller, self.training_depth = controller, training_depth

    def rollout(self):
        callback, trace = self.controller.rollout()
        def intervention(stage, hidden):
            if stage.region == 'core':
                t = min(stage.pass_index, self.training_depth-1)
                index = 1+2*t+stage.physical_id-1
            elif stage.region == 'coda':
                index = 1+2*self.training_depth
            else:
                index = 0
            return callback(replace(stage,index=index),hidden)
        return intervention, trace


def depth_sweep(config, paths, depths, output, device):
    output.mkdir(parents=True, exist_ok=True)
    rows=[]
    for variant,path in paths.items():
        for depth in depths:
            model, tokenizer, policy = load_variant(config,path,variant,device,depth=depth)
            chunks=load_chunks(config['validation_data'],tokenizer,config['seq_len'],config['validation_sequences'])
            if policy is not None and depth!=config['depth']:
                policy=DepthMappedPolicy(policy,config['depth'])
            result=validation(model,chunks,device,config['seed'],policy)
            rows.append({'variant':variant,'train_depth':config['depth'],'eval_depth':depth,**result})
            del model,policy
    write_csv(output/'depth_sweep.csv',rows)
    (output/'depth_policy.json').write_text(json.dumps({'unseen_pass':'reuse final trained physical-block stage index; preserve trained policy horizon','shorter_depth':'use prefix and trained coda index; preserve trained policy horizon','config':config},indent=2))
    fig,axis=plt.subplots(figsize=(7,4),layout='constrained')
    for variant in paths:
        data=[r for r in rows if r['variant']==variant]
        axis.plot([r['eval_depth'] for r in data],[r['perplexity'] for r in data],marker='o',label=variant)
    axis.set(xlabel='Evaluation recurrent depth',ylabel='Perplexity',title='Recurrent-depth generalization');axis.legend(fontsize=8)
    fig.savefig(output/'depth_sweep.png',dpi=170);plt.close(fig)



@torch.no_grad()
def verify(config, root, variants, output, device):
    output.mkdir(parents=True, exist_ok=True)
    rows=[]
    for variant in variants:
        folder=root/variant
        saved=json.loads((folder/'config.json').read_text())
        for key in ('artifact','depth','seed','seq_len','validation_data','validation_sequences'):
            if saved[key]!=config[key]:
                raise ValueError(f'{variant}: config mismatch: {key}')
        model, tokenizer, policy=load_variant(config,folder/'weights.pt',variant,device)
        chunks=load_chunks(config['validation_data'],tokenizer,config['seq_len'],config['validation_sequences'])
        result=validation(model,chunks,device,config['seed'],policy)
        expected=json.loads((folder/'summary.json').read_text())['final']['nll']
        no_control=validation(model,chunks,device,config['seed']) if policy is not None else result
        from looped.masks import feasible_24
        from looped.model_adapter import eligible_weights
        selected=eligible_weights(model,model.enumerate_physical_layers(),'core')
        feasible=all(feasible_24(p) for p in selected.values())
        if not feasible or abs(result['nll']-expected)>0.005:
            raise RuntimeError(f'{variant}: checkpoint verification failed')
        rows.append({'variant':variant,'recorded_nll':expected,'reloaded_nll':result['nll'],'ppl':result['perplexity'],
                     'controller_disabled_nll':no_control['nll'],'controller_disabled_ppl':no_control['perplexity'],
                     'feasible_24':feasible,'controller_parameters':sum(p.numel() for p in policy.parameters()) if policy is not None else 0})
        del model,policy
    write_csv(output/'checkpoint_verification.csv',rows)
    print(json.dumps(rows,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis',choices=['masks','activations','depth','verify'])
    parser.add_argument('--config',default='configs/pilot_ifm.yaml')
    parser.add_argument('--source-root',default='runs/pilot_ifm')
    parser.add_argument('--study-root',default='runs/mechanism')
    parser.add_argument('--output',default='runs/mechanism_diagnostics')
    parser.add_argument('--sequences',type=int,default=8)
    parser.add_argument('--depths',type=int,nargs='+',default=[1,2,3,4,5])
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text());output=Path(args.output);root=Path(args.source_root)
    if args.analysis=='masks':
        mask_jaccard(root/'elsa_unshared'/'weights.pt',output,config['depth'])
    else:
        device=resolve_device(config['device'])
        variants=['elsa_shared','lqr_loop_fixed','lqr_loop','lqr_all']
        if args.analysis=='verify':
            variants.insert(1,'elsa_unshared')
            verify(config, root, variants, output, device)
        elif args.analysis=='activations':
            variants.insert(1,'elsa_unshared')
            paths={k:root/k/'weights.pt' for k in variants}
            for name in ('lqr_controller_only','lqr_fixed_mask','elsa_recovery','adapter_loop'):
                path=Path(args.study_root)/f'{name}-{config["steps"]}steps-seed{config["seed"]}'/'weights.pt'
                if path.exists(): paths[name]=path
            activations(config,paths,output,device,args.sequences)
        else:
            paths={'dense':None,**{k:root/k/'weights.pt' for k in variants}}
            adapter=Path(args.study_root)/f'adapter_loop-{config["steps"]}steps-seed{config["seed"]}'/'weights.pt'
            if adapter.exists(): paths['adapter_loop']=adapter
            depth_sweep(config,paths,args.depths,output,device)


if __name__=='__main__':
    main()
