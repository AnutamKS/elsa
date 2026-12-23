"""Explicit final test evaluation after selecting experiments on validation."""
import argparse
import json
from pathlib import Path

import yaml

from looped.diagnostics import load_variant
from looped.evaluate import load_chunks, DATASET_REVISION
from looped.fit_ifm import validation
from looped.model_adapter import resolve_device

TEST_SHA256='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--sequences',type=int,default=128)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    config=yaml.safe_load(Path(args.config).read_text())
    device=resolve_device(config['device'])
    model,tokenizer,policy=load_variant(config,args.checkpoint,args.variant,device)
    chunks=load_chunks('artifacts/wikitext2/test.parquet',tokenizer,config['seq_len'],args.sequences,expected_sha256=TEST_SHA256)
    result=validation(model,chunks,device,config['seed'],policy)
    record={'split':'test','dataset_revision':DATASET_REVISION,'dataset_sha256':TEST_SHA256,'checkpoint':args.checkpoint,
            'variant':args.variant,'config':config,'sequences':args.sequences,**result}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
