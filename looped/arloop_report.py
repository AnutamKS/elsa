"""Summarize paired ARLoop validation and pilot results without retraining."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

from looped.arloop_followup import paired_delta
from looped.ouro_train import study_folder

LABELS = {
    'dense':'Dense reference', 'pgd_shared_init':'Shared start', 'pgd_plant':'PGD recovery',
    'pgd_adapter_shared':'Shared adapter','pgd_fixed_loop':'Fixed-loop LQR',
    'pgd_dense':'Loop-specific LQR','pgd_projected_k':'Projected K',
    'pgd_sparse_h':'Learned H','pgd_sparse_consistent':'Learned H, μ = 0.1',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/pilot_arloop.yaml')
    parser.add_argument('--sequences',type=int,default=64)
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    root=Path(cfg['study_output_root'])
    start=cfg['validation_sequences']
    out=root/f'paired-validation-{start}-{start+args.sequences}'
    report=json.loads((out/'summary.json').read_text())
    scores={k:np.array(v) for k,v in json.loads((out/'sequence_nll.json').read_text()).items()}
    if any(len(v)!=args.sequences for v in scores.values()):raise ValueError('Incomplete validation scores')
    rows=[]
    for r in report['results']:
        arm=r['arm']
        folder=root/'dense' if arm=='dense' else study_folder(cfg,arm)
        pilot=json.loads((folder/'summary.json').read_text())
        rows.append({'arm':arm,'pilot_ppl':pilot['final']['perplexity'],'fresh_ppl':r['ppl'],
                     'fresh_off_ppl':r['off_ppl'],'fresh_nll':r['nll'],
                     'pilot_overhead_percent':pilot.get('inference_timing',{}).get('controller_overhead_percent')})
    with (out/'comparison.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for r in rows: print(r)
    rng=np.random.default_rng(cfg['seed'])
    draws=rng.integers(0,args.sequences,size=(10000,args.sequences))
    pairs=[('pgd_sparse_consistent','pgd_dense'),('pgd_sparse_consistent','pgd_sparse_h'),
           ('pgd_dense','pgd_fixed_loop'),('pgd_dense','pgd_adapter_shared'),
           ('pgd_dense','pgd_plant'),('pgd_sparse_consistent','pgd_plant')]
    pairs.extend((row['arm'],row['arm']+'_off') for row in rows if row['fresh_off_ppl'] is not None)
    paired=[]
    for first,second in pairs:
        delta=paired_delta(scores[first],scores[second],draws)
        paired.append({'first':first,'second':second,**delta,'ppl_change_percent':100*math.expm1(delta['mean_delta_nll'])})
    (out/'paired_differences.json').write_text(json.dumps(paired,indent=2))
    print(json.dumps(paired,indent=2))
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for i,row in enumerate(rows):
        on,off=row['fresh_ppl'],row['fresh_off_ppl']
        if off is not None:
            ax.plot([on,off],[i,i],color='#bfc7cf',linewidth=2)
            ax.scatter(off,i,color='#ad6040',s=46,label='Steering disabled' if i==3 else None,zorder=3)
        ax.scatter(on,i,color='#145c8c',s=46,label='As deployed' if i==0 else None,zorder=3)
        ax.annotate(f'{on:.2f}',(on,i),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set_yticks(range(len(rows)),[LABELS[row['arm']] for row in rows])
    ax.set_ylim(len(rows)-.45,-.7)
    ax.margins(x=.1)
    ax.set_title(f'ARLoop-0.6B · {report["predicted_tokens"]:,} fresh validation predictions · seed {cfg["seed"]}')
    ax.set_xlabel('Perplexity (lower is better)')
    ax.legend(loc='upper right');fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
