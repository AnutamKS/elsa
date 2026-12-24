"""Paired, inference-only comparisons on validation chunks beyond the ARLoop pilot."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from looped.diagnostics import load_variant
from looped.evaluate import load_chunks
from looped.losses import next_token_nll
from looped.model_adapter import resolve_device
from looped.ouro_train import study_folder

ARMS = ('dense','pgd_shared_init','pgd_plant','pgd_adapter_shared','pgd_fixed_loop',
        'pgd_dense','pgd_sparse_h','pgd_sparse_consistent','pgd_projected_k')


def paired_delta(scores, baseline, draws):
    delta = scores - baseline
    ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    return {'mean_delta_nll': float(delta.mean()), 'paired_95pct_interval': ci.tolist()}


@torch.no_grad()
def run(config, sequences, device):
    root = Path(config['study_output_root'])
    start = config['validation_sequences']
    out = root / f'paired-validation-{start}-{start+sequences}'
    out.mkdir(parents=True,exist_ok=True)
    elsa = config.get('shared_init_variant') == 'elsa_shared'
    arms = ('elsa_shared','elsa_recovery','adapter_shared','lqr_projected_k','lqr_joint') if elsa else ARMS
    baseline = 'elsa_recovery' if elsa else 'pgd_plant'
    feedback = 'lqr_joint' if elsa else 'pgd_dense'
    joint = config.get('joint_from_dense', False)
    if joint:
        arms = ('elsa_from_dense', 'lqr_from_dense')
        baseline, feedback = arms
    scores = {}
    chunks = None
    source_hash = None
    for arm in arms:
        folder = root/arm if arm in ('dense','elsa_shared') else study_folder(config,arm)
        summary = json.loads((folder/'summary.json').read_text())
        saved = json.loads((folder/'config.json').read_text())
        for key in ('artifact','depth','seq_len','seed','validation_data','validation_sequences','model_type','rank'):
            if saved[key] != config[key]:
                raise ValueError(f'{arm}: inconsistent {key}')
        if joint:
            if summary['source_checkpoint_sha256'] or summary['plant_updates'] != config['steps']:
                raise ValueError('Expected a full dense-initialized run')
            if arm == feedback and summary['initial_shared'] != initial:
                raise ValueError('Dense initial scores differ')
            initial = summary['initial_shared']
        elif arm not in ('dense','pgd_shared_init','elsa_shared'):
            source_hash = source_hash or summary['source_checkpoint_sha256']
            if not source_hash or summary['source_checkpoint_sha256'] != source_hash:
                raise ValueError(f'{arm}: different starting checkpoint')
        checkpoint = folder/'recovered_weights.pt' if (folder/'recovered_weights.pt').exists() else folder/'weights.pt'
        model, tokenizer, policy = load_variant(config, None if arm=='dense' else checkpoint, arm, device)
        if chunks is None:
            chunks = load_chunks(config['validation_data'],tokenizer,config['seq_len'],start+sequences)[start:]
        scores[arm] = []
        if policy is not None:
            scores[arm+'_off'] = []
        for i, row in enumerate(tqdm(chunks,desc=arm,unit='seq')):
            batch = row[None].to(device)
            for enabled in ((True,False) if policy is not None else (False,)):
                hook = policy.rollout()[0] if enabled else None
                logits = model(batch,intervene=hook,example_ids=[start+i],seed=config['seed'])
                nll, n = next_token_nll(logits,batch)
                assert int(n)==config['seq_len']-1 and torch.isfinite(nll)
                key = arm+'_off' if policy is not None and not enabled else arm
                scores[key].append(float(nll)/int(n))
        del model,policy,logits,hook
        if device.type=='mps': torch.mps.empty_cache()
        if device.type=='cuda': torch.cuda.empty_cache()
        (out/'sequence_nll.json').write_text(json.dumps(scores,indent=2))
    scores = {name:np.array(values) for name,values in scores.items()}
    draws = np.random.default_rng(config['seed']).integers(0,sequences,size=(10000,sequences))
    rows = []
    for arm in arms:
        nll = float(scores[arm].mean())
        off = scores.get(arm+'_off')
        row = {'arm':arm,'nll':nll,'ppl':math.exp(nll),'off_ppl':math.exp(float(off.mean())) if off is not None else None,
               'vs_plant':paired_delta(scores[arm],scores[baseline],draws),
               'vs_dense_feedback':paired_delta(scores[arm],scores[feedback],draws),
               'on_minus_off':paired_delta(scores[arm],off,draws) if off is not None else None}
        if joint and off is not None:
            row['off_vs_plant'] = paired_delta(off, scores[baseline], draws)
        rows.append(row)
    report = {'split':'validation','first_sequence':start,'sequences':sequences,'context':config['seq_len'],
              'predicted_tokens':sequences*(config['seq_len']-1),'source_sha256':source_hash,
              'uncertainty':'Paired sequence bootstrap; 10,000 resamples, one training seed. Adjacent chunks may be correlated.',
              'results':rows}
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/pilot_arloop.yaml')
    parser.add_argument('--sequences',type=int,default=64)
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    if config['model_type']!='arloop' or args.sequences<2:raise ValueError('Use ARLoop with at least two sequences')
    run(config,args.sequences,resolve_device(config['device']))
