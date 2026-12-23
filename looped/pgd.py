"""Mixed-precision PGD with per-matrix FP32 master weights for BF16 plants."""
import torch
from looped.ouro_projection import project_fast_24


class MasterPGD(torch.optim.Optimizer):
    """Plain projected SGD, accumulating updates in FP32 and executing BF16 weights.

    Only one matrix-sized projection temporary is materialized at a time.
    """
    def __init__(self,params,lr):
        super().__init__(params,{'lr':lr})

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:raise ValueError('MasterPGD does not accept closures')
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:continue
                state=self.state[p]
                if 'master' not in state:
                    state['master']=p.detach().float().clone()
                master=state['master']
                master.add_(p.grad.float(),alpha=-group['lr'])
                if 'mask' in state:
                    master.masked_fill_(~state['mask'],0)
                else:
                    master.copy_(project_fast_24(master)[0])
                p.copy_(master)

    @torch.no_grad()
    def freeze_support(self):
        for group in self.param_groups:
            for p in group['params']:
                state=self.state[p]
                if 'master' not in state:state['master']=p.detach().float().clone()
                state['mask']=project_fast_24(state['master'])[1]
