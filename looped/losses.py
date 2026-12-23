import torch
from torch.nn import functional as F


def next_token_nll(logits, tokens, valid=None):
    targets = tokens[:, 1:].contiguous()
    if valid is not None:
        targets = targets.masked_fill(~valid[:, 1:].bool(), -100)
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                             targets.reshape(-1), ignore_index=-100, reduction="sum")
    count = (targets != -100).sum()
    return losses, count
