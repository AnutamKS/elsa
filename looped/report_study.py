"""Aggregate completed matched experiments and plot their training/validation curves."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/.matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-root',default='runs/pilot_ifm')
    parser.add_argument('--study-root',default='runs/mechanism')
    parser.add_argument('--output',default='runs/mechanism_report')
    parser.add_argument('--verification',default='runs/mechanism_diagnostics/verify/checkpoint_verification.csv')
    args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    pilot=Path(args.pilot_root);study=Path(args.study_root)
    verified={}
    if Path(args.verification).exists():
        with Path(args.verification).open() as file: verified={r['variant']:r for r in csv.DictReader(file)}
    dense=json.loads((pilot/'elsa_shared'/'summary.json').read_text())['initial']
    shared=json.loads((pilot/'elsa_shared'/'summary.json').read_text())['final']
    rows=[{'variant':'dense','nll':dense['nll'],'perplexity':dense['perplexity'],'nll_recovered':None,'disabled_ppl':None,'steps':0,'total_plant_updates':0,'controller_parameters':0}]
    fig,axes=plt.subplots(2,1,figsize=(10,8),layout='constrained')
    for path in list(sorted(pilot.glob('*/summary.json')))+list(sorted(study.glob('*/summary.json'))):
        result=json.loads(path.read_text());variant=result['variant'];final=result['final'];disabled=result.get('controller_disabled',{})
        rows.append({'variant':variant,'nll':final['nll'],'perplexity':final['perplexity'],
                     'nll_recovered':(shared['nll']-final['nll'])/(shared['nll']-dense['nll']),
                     'disabled_ppl':disabled.get('perplexity',float(verified[variant]['controller_disabled_ppl']) if variant in verified else None),'steps':result.get('steps',50),
                     'total_plant_updates':(50+result['plant_updates']) if 'plant_updates' in result else 50+result.get('steering_recovery_extra_steps',0),
                     'controller_parameters':result.get('controller_parameters',int(verified[variant]['controller_parameters']) if variant in verified else None)})
        logfile=path.parent/'metrics.jsonl'
        if not logfile.exists():continue
        logs=[json.loads(l) for l in logfile.read_text().splitlines() if l.strip()]
        ce=[(r['step'],r.get('ce',r.get('train_nll'))) for r in logs if 'step' in r and (r.get('ce') is not None or r.get('train_nll') is not None)]
        if ce:
            # Five-step causal moving average to keep raw observations visible in JSONL.
            smoothed=[sum(x[1] for x in ce[max(0,i-4):i+1])/min(i+1,5) for i in range(len(ce))]
            axes[0].plot([x[0] for x in ce],smoothed,label=variant)
        val=[(r['step'],r['projected_validation']['nll']) for r in logs if 'projected_validation' in r]
        if val: axes[1].plot([x[0] for x in val],[x[1] for x in val],marker='o',label=variant)
    axes[0].set(title='Training cross-entropy (5-step moving average)',xlabel='Optimization step',ylabel='NLL')
    axes[1].set(title='Held-out projected validation NLL',xlabel='Optimization step',ylabel='NLL')
    for ax in axes:
        if ax.lines:ax.legend(fontsize=7,ncols=2)
    fig.savefig(output/'learning_curves.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    ax.barh([f"{r['variant']} ({r['total_plant_updates']} plant steps)" for r in rows],[r['perplexity'] for r in rows],color=['#607d8b' if r['variant']=='dense' else '#4179aa' for r in rows])
    ax.invert_yaxis();ax.set(xlabel='Validation perplexity (lower is better)',title='IFM pilot and recovery studies (plant update counts shown)')
    fig.savefig(output/'perplexity.png',dpi=180);plt.close(fig)
    active=[r for r in rows if r['controller_parameters'] and r['disabled_ppl'] is not None]
    if active:
        fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
        differences=[r['perplexity']-r['disabled_ppl'] for r in active]
        ax.barh([r['variant'] for r in active],differences,color=['#a64e49' if d>0 else '#33806b' for d in differences])
        ax.axvline(0,color='#555',linewidth=.8);ax.invert_yaxis()
        ax.set(xlabel='PPL with steering − PPL without steering',title='Inference effect on identical trained plant weights')
        fig.savefig(output/'controller_effect.png',dpi=180);plt.close(fig)

    with (output/'comparison.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
