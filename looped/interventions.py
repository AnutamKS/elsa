"""Direct activation interventions, without Riccati synthesis or an observer."""
import torch
from torch import nn


class DirectIntervention(nn.Module):
    def __init__(self, basis, plan, *, shared, static, full_basis=False):
        super().__init__()
        width, rank = basis.shape
        keys = [s.physical_id if shared else s.index for s in plan if s.region == 'core']
        self.keys = tuple(dict.fromkeys(keys))
        self.shared, self.static, self.full_basis = shared, static, full_basis
        self.register_buffer('V', basis.float())
        if static:
            self.vectors = nn.Parameter(torch.zeros(len(self.keys), width))
        else:
            self.features = nn.Linear(width, rank, bias=False)
            # Shared input projection and rank-r output basis give a budget
            # comparable to rank-r LQR; only reduced maps differ across stages.
            self.maps = nn.ModuleList(nn.Linear(rank, width if full_basis else rank) for _ in self.keys)
            for mapping in self.maps:
                nn.init.zeros_(mapping.weight)
                nn.init.zeros_(mapping.bias)
        self.to(basis.device)

    def rollout(self):
        traces = []

        def intervene(stage, hidden):
            if stage.region != 'core':
                return torch.zeros_like(hidden)
            group = self.keys.index(stage.physical_id if self.shared else stage.index)
            if self.static:
                correction = self.vectors[group].expand_as(hidden)
            else:
                correction = self.maps[group](self.features(hidden.float()))
                if not self.full_basis:
                    correction = correction @ self.V.T
            # Normalize energy in the same rank coordinate convention as LQR.
            traces.append(correction.square().sum(-1).mean() / self.V.shape[1])
            return correction.to(hidden.dtype)

        return intervene, traces
