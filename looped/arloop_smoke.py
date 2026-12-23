"""Dense ARLoop feasibility gate; weights must be downloaded explicitly first."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
import psutil

from looped.adapters.arloop import REVISION,load_arloop
from looped.evaluate import load_chunks
from looped.losses import next_token_nll
from looped.model_adapter import resolve_device,eligible_weights,active_stages
from looped.ouro_smoke import MemoryMonitor,synchronize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='auto');p.add_argument('--artifact',default='artifacts/arloop')
    p.add_argument('--output',default='runs/arloop_smoke/summary.json');p.add_argument('--seq-len',type=int,default=16)
    args=p.parse_args();device=resolve_device(args.device);started=time.perf_counter()
    with MemoryMonitor(device) as monitor:
        model,tokenizer=load_arloop(args.artifact,device='cpu',dtype=torch.bfloat16)
        chunks=load_chunks('artifacts/wikitext2/validation.parquet',tokenizer,args.seq_len,4)
        batch=chunks[:1]
        with torch.no_grad():
            reference=model.native_logits(batch);torch.testing.assert_close(model(batch),reference,atol=0,rtol=0)
        model.to(device);batch=batch.to(device)
        with torch.no_grad():
            output=model(batch)
            # The MPS adapter explicitly expands KV heads for SDPA. Cross-device
            # BF16 parity is a tolerance check against the official CPU path.
            torch.testing.assert_close(output.cpu(),reference,atol=.10,rtol=.05)
            torch.testing.assert_close(output,model(batch,intervene=lambda s,h:torch.zeros_like(h)))
            nll,count=0.,0
            for row in chunks:
                tokens=row[None].to(device);loss,n=next_token_nll(model(tokens),tokens);nll+=float(loss);count+=int(n)
        selected=eligible_weights(model,model.enumerate_physical_layers());model.checkpoint_blocks=True
        for parameter in selected.values():parameter.requires_grad_(True)
        loss,n=next_token_nll(model(batch),batch);(loss/n).backward();synchronize(device)
        finite=all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in selected.values())
        if not finite:raise RuntimeError('ARLoop finite gradient check failed')
        result={'checkpoint':'osunlp/ARLoop-0.6B','revision':REVISION,'status':'passed','device':str(device),'dtype':'bfloat16','depth':model.depth,
                'native_logit_parity':True,'native_reference_device':'cpu','max_cross_device_difference':float((output.cpu()-reference).abs().max()),
                'full_core_backward_finite':True,'parameters':sum(p.numel() for p in model.parameters()),'eligible_weights':sum(p.numel() for p in selected.values()),
                'logical_stages':len(model.stage_plan()),'steering_scopes_identical':active_stages(model.stage_plan(),'loop')==active_stages(model.stage_plan(),'all'),
                'nll':nll/count,'perplexity':math.exp(nll/count),'predicted_tokens':count,'sequence_length':args.seq_len,
                'system_memory_gib':psutil.virtual_memory().total/2**30,'elapsed_seconds':time.perf_counter()-started}
    result.update(monitor.peak());path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
