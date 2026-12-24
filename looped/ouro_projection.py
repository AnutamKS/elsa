"""Exact 2:4 selection via pairwise comparisons on groups of four.

For weighted ELSA projection use the same importance*weight^2 objective in
FP32, with deterministic lower-index tie breaking. Avoids sorting/top-k
launch overhead and index tensors on the Mac. Huginn retains upstream top-k.
"""
import torch


def _at_most_one(a,b,c):
    return ~((a&b)|(a&c)|(b&c))


def select_two(scores):
    groups=scores.reshape(*scores.shape[:-1],-1,4)
    a,b,c,d=groups.unbind(-1)
    ab,ac,ad=a>=b,a>=c,a>=d
    bc,bd,cd=b>=c,b>=d,c>=d
    return torch.stack((_at_most_one(~ab,~ac,~ad),_at_most_one(ab,~bc,~bd),
                        _at_most_one(ac,bc,~cd),_at_most_one(ad,bd,cd)),dim=-1).reshape(scores.shape)


@torch.no_grad()
def project_fast_24(weight,importance=None):
    if weight.shape[-1]%4:raise ValueError('2:4 reduction dimension must be divisible by four')
    scores=weight.float().abs() if importance is None else importance.float()*weight.float().square()
    mask=select_two(scores)
    return weight.masked_fill(~mask,0),mask


@torch.no_grad()
def project_unstructured(weight, sparsity, importance=None):
    # Keep exact counts even when BF16 scores tie at the cutoff.
    device = weight.device
    work = weight.cpu() if device.type == 'mps' else weight
    scores = work.float().abs()
    if importance is not None:
        scores.square_().mul_(importance.to(work.device, dtype=torch.float32))
    keep = work.numel() - int(work.numel() * sparsity)
    indices = scores.flatten().topk(keep, sorted=False).indices
    result = torch.zeros_like(work, memory_format=torch.contiguous_format)
    result.view(-1)[indices] = work.flatten()[indices]
    return result.to(device)


def elsa_fast_projection(w,sparsity,prune_n=0,prune_m=0,importance_matrix=None,comparison_group='layer'):
    if prune_n == prune_m == 0 and comparison_group == 'layer':
        importance_matrix = [None] * len(w) if importance_matrix is None else importance_matrix
        return [project_unstructured(p, sparsity, a) for p, a in zip(w, importance_matrix)]
    if (prune_n,prune_m)!=(2,4) or sparsity!=.5:
        from lib.utils import projection
        return projection(w,sparsity,prune_n,prune_m,importance_matrix,comparison_group=comparison_group)
    importance_matrix=[None]*len(w) if importance_matrix is None else importance_matrix
    return [project_fast_24(weight,importance)[0] for weight,importance in zip(w,importance_matrix)]
