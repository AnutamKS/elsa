"""Projected feedback policies and conditional affine optimal offsets."""
import torch
from torch import nn

from looped.controller import Controller, riccati, solve, affine_maps, apply_affine_map
from looped.masks import project_24


def conditional_values(A, B, Q, R, Qf, H):
    values = [Qf]
    for j in range(len(A)-1,-1,-1):
        L=A[j]-B[j]@H[j]
        P=Q+H[j].T@R@H[j]+L.T@values[0]@L
        values.insert(0,(P+P.T)*.5)
    return values


def conditional_offset(A,B,R,P,H,disturbances,start):
    p=torch.zeros_like(disturbances[...,0,:])
    for j in range(len(A)-1,start-1,-1):
        a,b,h=A[j],B[j],H[j]
        L=a-b@h
        next_p=P[j+1]
        v=disturbances[...,j-start,:]@next_p+p
        k=solve(R+b.T@next_p@b,(v@b).reshape(-1,b.shape[-1]).T).T.reshape_as(v)
        p=v@L+k@(h.T@R-L.T@next_p@b).T
    return k


class SparseController(Controller):
    """Actual 2:4 feedback in the forward path, with conditional offset synthesis."""
    def __init__(self,basis,dynamics,active,mode='independent',mu=0.,precompute_offsets=False):
        super().__init__(basis,dynamics,active,precompute_offsets=precompute_offsets)
        if basis.shape[1]%4:
            raise ValueError('2:4 controller rank must be divisible by four')
        self.mode,self.mu=mode,mu
        self.register_buffer("fixed_gain_mask",torch.empty(0,dtype=torch.bool,device=basis.device))
        if mode=='independent':
            with torch.no_grad():
                A=self.A; B=-A*self.active[:,None,None]
                Q,R,Qf=self.costs()
                if self.precompute_offsets:
                    _,K=riccati(A.cpu(),B.cpu(),Q.cpu(),R.cpu(),Qf.cpu())
                    H=project_24(torch.stack(K))[0].to(A.device)
                else:
                    _,K=riccati(A,B,Q,R,Qf)
                    H=project_24(torch.stack(K))[0]
            self.H=nn.Parameter(H)

    def feedback(self):
        A=self.A; B=-A*self.active[:,None,None]
        Q,R,Qf=self.costs()
        if self.precompute_offsets:
            _,K=riccati(A.cpu(),B.cpu(),Q.cpu(),R.cpu(),Qf.cpu())
            dense=torch.stack(K).to(A.device)
        else:
            _,K=riccati(A,B,Q,R,Qf)
            dense=torch.stack(K)
        if self.mode=='ste':
            projected=dense.masked_fill(~self.fixed_gain_mask,0) if self.fixed_gain_mask.numel() else project_24(dense)[0]
            H=dense+(projected-dense).detach()
        else:
            H=self.H*self.active[:,None,None]
            if self.fixed_gain_mask.numel():
                H=H.masked_fill(~self.fixed_gain_mask,0)
        return A,B,Q,R,Qf,dense,H

    @torch.no_grad()
    def freeze_support(self):
        self.fixed_gain_mask=project_24(self.feedback()[-1])[1]

    def consistency(self):
        *_,K,H=self.feedback()
        return (H-K).square().sum()/2

    def rollout(self):
        A,B,Q,R,Qf,K,H=self.feedback()
        if self.precompute_offsets:
            cpu_A,cpu_B,cpu_Q,cpu_R,cpu_Qf,cpu_H=(x.cpu() for x in (A,B,Q,R,Qf,H))
            P=conditional_values(cpu_A,cpu_B,cpu_Q,cpu_R,cpu_Qf,cpu_H)
            maps=[x.to(A.device) for x in affine_maps(cpu_A,cpu_B,cpu_R,P,cpu_H,fixed_feedback=True)]
        else:
            P=conditional_values(A,B,Q,R,Qf,H)
            maps=None
        traces=[]; predicted_error=None; rank=self.V.shape[1]
        def intervene(stage,hidden):
            nonlocal predicted_error
            s=stage.index
            features=self.features(hidden.float())
            forecast=self.forecast[s](features).reshape(*features.shape[:-1],len(A)-s,rank)
            estimate=torch.zeros_like(features) if predicted_error is None else predicted_error+self.innovation[s](features)
            offset=apply_affine_map(forecast,maps[s]) if maps is not None else conditional_offset(A,B,R,P,H,forecast,s)
            u=(-estimate@H[s].T-offset)*self.active[s]
            predicted_error=estimate@A[s].T+u@B[s].T+forecast[...,0,:]
            traces.append((forecast,estimate,u,hidden))
            return (u@self.V.T).to(hidden.dtype)
        return intervene,traces
