"""Ouro launch/measurement wrapper around the existing ELSA and study trainers."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import yaml

from looped import fit_ifm, study
from looped.adapters.ouro import REVISION
from looped.diagnostics import load_variant
from looped.evaluate import load_chunks,DATASET_REVISION
from looped.model_loading import load_research_model, model_revision
from looped.model_adapter import resolve_device
from looped.ouro_smoke import MemoryMonitor,synchronize

BASE=('dense','elsa_shared','elsa_unshared','lqr_loop','lqr_loop_fixed','lqr_all')
RECOVERY=('pgd_shared_init','pgd_unshared_init','pgd_adapter_shared','pgd_fixed_loop','elsa_recovery','lqr_joint','adapter_shared','pgd_plant','pgd_dense','pgd_projected_k','pgd_sparse_h','pgd_sparse_consistent')


def require_feasibility(config):
    gate=Path(config.get('dense_gate','runs/ouro_smoke/summary.json'))
    if not gate.exists():
        model=config.get('model_type','ouro')
        raise RuntimeError(f'Dense feasibility report missing: {gate}. Run ./scripts/run_{model}.sh dense-smoke first.')
    result=json.loads(gate.read_text())
    if (result['status']!='passed' or not result['native_logit_parity'] or not result['full_core_backward_finite']
        or result['revision']!=model_revision(config) or result['depth']!=config['depth'] or result['dtype']!=config['dtype'] or result['device']!=str(resolve_device(config['device']))):
        raise RuntimeError('Dense feasibility test differs from requested depth/dtype; rerun smoke')
    if result['peak_sampled_driver_or_reserved_gib']>config['max_device_gib']:
        raise RuntimeError('Dense smoke exceeded configured memory budget')


def study_folder(config,arm):
    suffix=f'-mu{config.get("mu",.1)}' if arm=='pgd_sparse_consistent' else ''
    return Path(config['study_output_root'])/f'{arm}-{config["steps"]}steps-seed{config["seed"]}{suffix}'


@torch.no_grad()
def overhead(config,checkpoint,arm,device):
    model,tokenizer,policy=load_variant(config,checkpoint,arm,device)
    tokens=load_chunks(config['validation_data'],tokenizer,config['seq_len'],1).to(device)
    times={'without_controller':[],'with_controller':[]}
    for i in range(5):
        for enabled in (False,True) if policy is not None else (False,):
            synchronize(device);start=time.perf_counter()
            callback=policy.rollout()[0] if enabled else None
            model(tokens,intervene=callback,example_ids=[0],seed=config['seed'])
            synchronize(device)
            if i>=2:times['with_controller' if enabled else 'without_controller'].append(time.perf_counter()-start)
    base=statistics.median(times['without_controller'])
    ctrl=statistics.median(times['with_controller']) if times['with_controller'] else base
    return {'without_controller_median_s':base,'with_controller_median_s':ctrl,
            'controller_overhead_s':ctrl-base,'controller_overhead_percent':100*(ctrl/base-1),
            'timed_sequences':3,'context':config['seq_len'],'timing_includes_policy_synthesis':True}


def run(config,arm):
    config=dict(config)
    if arm.startswith('pgd_') and arm not in ('pgd_shared_init','pgd_unshared_init'):
        config['fixed_mask_recovery_steps']=config.get('recovery_fixed_support_steps',config.get('fixed_mask_recovery_steps',0))
    require_feasibility(config)
    device=resolve_device(config['device'])
    root=Path(config['output_dir']);folder=root/arm if arm in BASE else study_folder(config,arm)
    summary=folder/'summary.json'
    if arm=='lqr_all':
        prior=root/'lqr_loop'/'summary.json'
        if not prior.exists():raise RuntimeError('Run lqr_loop first')
        folder.mkdir(parents=True,exist_ok=True)
        record=json.loads(prior.read_text())
        record.update(variant='lqr_all',equivalent_to='lqr_loop',independent_run=False,
                      explanation='All 24 physical transformer layers recur; the loop and all-layer intervention sets coincide.')
        summary.write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2));return
    if summary.exists():
        record=json.loads(summary.read_text())
        if 'memory_measurement' in record:
            saved=json.loads((folder/'config.json').read_text())
            if any(saved.get(k,0 if k=='fixed_mask_recovery_steps' else None)!=v for k,v in config.items()):
                raise ValueError(f'Completed {folder} has a different configuration; use a new output directory')
            print(f'Skipping completed {folder}');return
        raise RuntimeError(f'{folder} has an incomplete measurement record; use a new directory or finish the audit')
    if arm!='dense' and not config.get('smoke',False):
        smoke=Path(config['training_gate'])
        names=config.get('training_gate_arms',['elsa_shared','elsa_unshared','lqr_loop'])
        for name in names:
            path=smoke/name/'summary.json'
            if not path.exists() or abs(json.loads(path.read_text()).get('sparsity',0)-.5)>1e-3:
                raise RuntimeError(f'Complete optimizer smoke arm {name} before the pilot')
    folder.mkdir(parents=True,exist_ok=True)
    with MemoryMonitor(device) as monitor:
        started=time.perf_counter()
        if arm=='dense':
            model,tokenizer=load_research_model(config,device)
            chunks=load_chunks(config['validation_data'],tokenizer,config['seq_len'],config['validation_sequences'])
            score=fit_ifm.validation(model,chunks,device,config['seed'])
            del model
            record={'variant':'dense','final':score,'initial':score,'steps':0,'sparsity':0.,'seconds':time.perf_counter()-started,
                    'model_revision':model_revision(config),'dataset_revision':DATASET_REVISION}
            (folder/'config.json').write_text(json.dumps(config,indent=2))
            summary.write_text(json.dumps(record,indent=2))
        elif arm in BASE:
            fit_ifm.run(config,arm)
        else:
            study.run(config,arm,output_root=config['study_output_root'],source_root=config['output_dir'])
        synchronize(device)
    record=json.loads(summary.read_text());record['memory_measurement']=monitor.peak()
    record['measured_wall_seconds']=time.perf_counter()-started
    dense_path=root/'dense'/'summary.json';shared_path=root/config.get('shared_init_variant','elsa_shared')/'summary.json'
    if dense_path.exists() and shared_path.exists():
        dense=json.loads(dense_path.read_text())['final']['nll'];shared=json.loads(shared_path.read_text())['final']['nll']
        record['nll_recovered_percent']=100*(shared-record['final']['nll'])/(shared-dense) if shared>dense else None
    # Fair-comparison telemetry: measure same trained plant with and without policy.
    checkpoint=folder/'recovered_weights.pt' if (folder/'recovered_weights.pt').exists() else folder/'weights.pt'
    if arm.startswith('lqr_') or arm.startswith('adapter_') or arm.startswith('pgd_') and arm not in ('pgd_plant','pgd_shared_init','pgd_unshared_init'):
        if device.type=='mps':torch.mps.empty_cache()
        elif device.type=='cuda':torch.cuda.empty_cache()
        record['inference_timing']=overhead(config,checkpoint,arm,device)
    record['pruning_scope_note']='Uncompressed dense reference' if arm=='dense' else ('50% of eligible recurrent Linear weights across all physical blocks' if config.get('prune_physical_layers') is None else '50% of eligible matrices only; nonselected physical layers are frozen and shared')
    record['upstream_parity']='official fixed-exit MPS parity passed at smoke depth and context' if config.get('model_type')=='ouro' else 'see ARLoop dense smoke parity report'
    if arm in ('elsa_unshared','pgd_unshared_init') and dense_path.exists():
        dense=json.loads(dense_path.read_text())['final']['nll']
        clone_score=record.get('preprojection_clone_initial',record['initial'])
        if abs(clone_score['nll']-dense)>5e-3:raise RuntimeError('Dense/unshared parity failed')
        record['dense_unshared_initial_parity']=True
    summary.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/pilot_ouro.yaml')
    p.add_argument('--arm',required=True,choices=BASE+RECOVERY)
    args=p.parse_args();config=yaml.safe_load(Path(args.config).read_text())
    if config.get('model_type') not in ('ouro','arloop'):raise ValueError('Scaling model config required')
    run(config,args.arm)

if __name__=='__main__':main()
