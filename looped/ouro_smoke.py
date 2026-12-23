"""Short real-checkpoint dense correctness and memory feasibility gate for Ouro."""
import argparse
import json
import math
from pathlib import Path
import platform
import resource
import threading
import time

import psutil
import torch

from looped.adapters.ouro import REVISION, load_ouro
from looped.evaluate import load_chunks
from looped.losses import next_token_nll
from looped.model_adapter import active_stages, eligible_weights, resolve_device

GIB = 2**30


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


class MemoryMonitor:
    """Sample process RSS and accelerator allocations separately (unified memory overlaps)."""
    def __init__(self, device):
        self.device = device
        self.process = psutil.Process()
        self.peak_rss = 0
        self.peak_device = 0
        self.peak_driver = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        rss = self.process.memory_info().rss
        allocated = driver = 0
        if self.device.type == 'mps':
            allocated = torch.mps.current_allocated_memory()
            driver = torch.mps.driver_allocated_memory()
        elif self.device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(self.device)
            driver = torch.cuda.memory_reserved(self.device)
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_device = max(self.peak_device, allocated)
        self.peak_driver = max(self.peak_driver, driver)
        return {'rss_gib':rss/GIB,'allocated_gib':allocated/GIB,'driver_or_reserved_gib':driver/GIB}

    def _run(self):
        while not self.stop.wait(.05):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()

    def peak(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if platform.system()=='Darwin' else rss*1024
        return {'peak_rss_gib':max(self.peak_rss,rss_bytes)/GIB,
                'peak_sampled_allocated_gib':self.peak_device/GIB,
                'peak_sampled_driver_or_reserved_gib':self.peak_driver/GIB}


def run(args):
    device=resolve_device(args.device)
    dtype={'bfloat16':torch.bfloat16,'float32':torch.float32}[args.dtype]
    result={'checkpoint':'ByteDance/Ouro-1.4B','revision':REVISION,'device':str(device),'dtype':args.dtype,
            'depth':args.depth,'sequence_length':args.seq_len,'torch_version':torch.__version__,
            'system_memory_gib':psutil.virtual_memory().total/GIB}
    stages=[]
    max_gib=args.max_device_gib
    with MemoryMonitor(device) as monitor:
        def checkpoint_memory(name):
            synchronize(device)
            memory=monitor.sample()
            stages.append({'phase':name,**memory})
            if memory['driver_or_reserved_gib']>max_gib:
                raise RuntimeError(f'{name}: accelerator memory exceeds {max_gib} GiB')
            print(name,memory,flush=True)
        started=time.perf_counter()
        model,tokenizer=load_ouro(args.artifact,depth=args.depth,device=device,dtype=dtype)
        checkpoint_memory('loaded')
        result['load_seconds']=time.perf_counter()-started
        weights=eligible_weights(model,model.enumerate_physical_layers())
        result['parameters']=sum(p.numel() for p in model.parameters())
        result['eligible_weights']=sum(p.numel() for p in weights.values())
        result['unique_weight_bytes']=sum(p.numel()*p.element_size() for p in model.parameters())
        result['eligible_weight_bytes']=sum(p.numel()*p.element_size() for p in weights.values())
        plan=model.stage_plan()
        assert len(plan)==model.core_layers*args.depth
        assert active_stages(plan,'all')==active_stages(plan,'loop')
        if args.depth>1:
            assert model.block(plan[0]) is model.block(plan[model.core_layers])
        result['logical_stages']=len(plan)
        result['steering_scopes_identical']=True
        chunks=load_chunks(args.data,tokenizer,args.seq_len,args.sequences)
        batch=chunks[0:1].to(device)
        with torch.no_grad():
            synchronize(device)
            start=time.perf_counter();reference=model.native_logits(batch);synchronize(device)
            result['native_forward_seconds']=time.perf_counter()-start
            start=time.perf_counter();actual=model(batch);synchronize(device)
            result['adapter_forward_seconds']=time.perf_counter()-start
            torch.testing.assert_close(actual,reference,rtol=0,atol=0)
            result['native_logit_parity']=True
            result['max_logit_difference']=float((actual-reference).abs().max())
            torch.testing.assert_close(actual,model(batch,intervene=lambda s,h:torch.zeros_like(h)),rtol=0,atol=0)
            changed=batch.clone();changed[:,-1]=(changed[:,-1]+1)%model.native.config.vocab_size
            prefix=model(changed)
            torch.testing.assert_close(actual[:,:-1],prefix[:,:-1],rtol=.02,atol=.04)
            result['causal_prefix_parity']=True
            total,count=0.,0
            for row in chunks:
                tokens=row[None].to(device)
                nll,n=next_token_nll(model(tokens),tokens)
                total+=float(nll);count+=int(n)
            result.update(nll=total/count,perplexity=math.exp(total/count),predicted_tokens=count)
        checkpoint_memory('dense inference')
        if args.backward:
            # Actual full core gradient, no optimizer step or pruning. Frozen heads
            # and norm/embedding parameters match the intended training scope.
            for p in weights.values():p.requires_grad_(True)
            model.checkpoint_blocks=True
            checkpoint_memory('before checkpointed backward')
            start=time.perf_counter()
            logits=model(batch)
            nll,n=next_token_nll(logits,batch)
            loss=nll/n
            checkpoint_memory('checkpointed forward')
            loss.backward()
            checkpoint_memory('checkpointed backward')
            finite=all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in weights.values())
            if not finite:raise RuntimeError('Missing or nonfinite eligible gradients')
            result['full_core_backward_finite']=True
            result['checkpointed_step_seconds']=time.perf_counter()-start
            for p in weights.values():p.grad=None;p.requires_grad_(False)
            checkpoint_memory('gradients released')
        else:
            result['full_core_backward_finite']=None
        result['memory_phases']=stages
    result.update(monitor.peak())
    result['status']='passed'
    destination=Path(args.output);destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact',default='artifacts/ouro')
    parser.add_argument('--data',default='artifacts/wikitext2/validation.parquet')
    parser.add_argument('--depth',type=int,default=4)
    parser.add_argument('--seq-len',type=int,default=16)
    parser.add_argument('--sequences',type=int,default=4)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--dtype',choices=['float32','bfloat16'],default='bfloat16')
    parser.add_argument('--backward',action='store_true')
    parser.add_argument('--max-device-gib',type=float,default=16.)
    parser.add_argument('--output',default='runs/ouro_smoke/summary.json')
    run(parser.parse_args())

if __name__=='__main__':main()
