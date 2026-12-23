"""Summarize replicate uncertainty without treating same-run tokens as seeds."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='runs/replicates')
    args=parser.parse_args()
    groups=defaultdict(list)
    for path in Path(args.root).glob('seed-*/*/*/summary.json'):
        result=json.loads(path.read_text());groups[result['variant']].append(result['final'])
    rows=[]
    for variant,values in sorted(groups.items()):
        row={'variant':variant,'seeds':len(values)}
        for metric in ('nll','perplexity'):
            scores=[v[metric] for v in values]
            row[metric+'_mean']=mean(scores);row[metric+'_sample_sd']=stdev(scores) if len(scores)>1 else None
        rows.append(row)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
