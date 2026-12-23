"""Plot completed rank, calibration and unstructured sparsity sweeps."""
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/.matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    output=Path('runs/sweep_report');output.mkdir(parents=True,exist_ok=True)
    shared=json.loads(Path('runs/pilot_ifm/elsa_shared/summary.json').read_text())
    dense=shared['initial']['nll'];sparse=shared['final']['nll']
    for root,field,label,yfield in [('rank_sweep','rank','Steering rank','recovered'),('calibration_sweep','calibration_sequences','Calibration sequences','recovered'),('unstructured_sweep','sparsity','Unstructured plant sparsity','ppl')]:
        points=[]
        for path in Path('runs',root).glob('*/*/summary.json'):
            r=json.loads(path.read_text());cfg=json.loads((path.parent/'config.json').read_text())
            value=(sparse-r['final']['nll'])/(sparse-dense) if yfield=='recovered' else r['final']['perplexity']
            points.append((cfg[field],value))
        if not points:continue
        points.sort();fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
        ax.plot(*zip(*points),marker='o');ax.set(xlabel=label,ylabel='Fraction of NLL recovered' if yfield=='recovered' else 'Validation perplexity')
        fig.savefig(output/f'{root}.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
