"""Differentiable finite-horizon affine Riccati control in a fixed channel basis."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def solve(matrix, rhs):
    # Keep the tiny MPS solve differentiable through explicit CPU transfers.
    if matrix.device.type == 'mps':
        return torch.linalg.solve(matrix.cpu(), rhs.cpu()).to(matrix.device)
    return torch.linalg.solve(matrix, rhs)


def riccati(A, B, Q, R, Qf):
    P = [Qf]
    K = []
    for j in range(len(A) - 1, -1, -1):
        a, b = A[j], B[j]
        q = Q[j] if Q.ndim == 3 else Q
        r = R[j] if R.ndim == 3 else R
        p = P[0]
        k = solve(r + b.T @ p @ b, b.T @ p @ a)
        value = q + a.T @ p @ a - a.T @ p @ b @ k
        P.insert(0, (value + value.T) * .5)
        K.insert(0, k)
    return P, K


def affine_offset(A, B, R, P, K, disturbances, start):
    p = torch.zeros_like(disturbances[..., 0, :])
    for j in range(len(A) - 1, start - 1, -1):
        a, b = A[j], B[j]
        v = disturbances[..., j - start, :] @ P[j + 1] + p
        r = R[j] if R.ndim == 3 else R
        system = r + b.T @ P[j + 1] @ b
        k = solve(system, (v @ b).reshape(-1, b.shape[-1]).T).T.reshape_as(v)
        p = v @ (a - b @ K[j])
    return k


class Costs(nn.Module):
    def __init__(self, rank, *, mode='full', stages=None, r_scale=1.):
        super().__init__()
        self.mode = mode
        factors = torch.eye(rank).repeat(3, 1, 1) * math.log(math.expm1(1.))
        factors[1] = torch.eye(rank) * math.log(math.expm1(math.sqrt(r_scale)))
        if mode == 'loop':
            if stages is None:
                raise ValueError('Stage count required for loop-specific costs')
            self.terminal_factor = nn.Parameter(factors[2].clone())
            factors = factors[:2, None].repeat(1, stages, 1, 1)
        self.factors = nn.Parameter(factors, requires_grad=mode != 'identity')

    def forward(self):
        x = self.factors.float()
        lower = x.tril(-1) if self.mode not in ('identity', 'diagonal') else torch.zeros_like(x)
        l = lower + torch.diag_embed(F.softplus(x.diagonal(dim1=-2, dim2=-1)) + 1e-4)
        costs = l @ l.transpose(-1, -2) + 1e-4 * torch.eye(x.shape[-1], device=x.device)
        scale = costs[1].diagonal(dim1=-2, dim2=-1).mean()
        normalized = costs / scale
        if self.mode == 'loop':
            terminal = self.terminal_factor.float()
            terminal_l = terminal.tril(-1) + torch.diag_embed(F.softplus(terminal.diagonal()) + 1e-4)
            terminal_cost = terminal_l @ terminal_l.T + 1e-4 * torch.eye(x.shape[-1], device=x.device)
            return normalized[0], normalized[1], terminal_cost / scale
        return tuple(normalized)


class Controller(nn.Module):
    def __init__(self, basis, dynamics, active, compensate=True, cost_mode='full', r_scale=1.):
        super().__init__()
        width, rank = basis.shape
        stages = len(dynamics)
        self.register_buffer('V', basis.float())
        self.register_buffer('A', dynamics.float())
        self.register_buffer('active', torch.tensor(active, device=basis.device, dtype=torch.bool))
        self.compensate = compensate
        self.costs = Costs(rank, mode=cost_mode, stages=stages, r_scale=r_scale)
        self.features = nn.Linear(width, rank)
        self.forecast = nn.ModuleList(nn.Linear(rank, (stages - s) * rank) for s in range(stages))
        self.innovation = nn.ModuleList(nn.Linear(rank, rank) for _ in range(stages))
        for head in (*self.forecast, *self.innovation):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.to(basis.device)

    def rollout(self):
        A = self.A
        B = -A * self.active[:, None, None]
        Q, R, Qf = self.costs()
        P, K = riccati(A, B, Q, R, Qf)
        traces = []
        predicted_error = None
        rank = self.V.shape[1]

        def intervene(stage, hidden):
            nonlocal predicted_error
            s = stage.index
            features = self.features(hidden.float())
            forecast = self.forecast[s](features).reshape(*features.shape[:-1], len(A) - s, rank)
            if predicted_error is None:
                estimate = torch.zeros_like(features)
            else:
                estimate = predicted_error + self.innovation[s](features)
            offset = affine_offset(A, B, R, P, K, forecast, s) if self.compensate else torch.zeros_like(estimate)
            u = (-estimate @ K[s].T - offset) * self.active[s]
            predicted_error = estimate @ A[s].T + u @ B[s].T + forecast[..., 0, :]
            traces.append((forecast, estimate, u, hidden))
            return (u @ self.V.T).to(hidden.dtype)

        return intervene, traces


class FixedLoopController(nn.Module):
    """Pass-invariant policy per physical block, with a fixed periodic planning horizon.

    Averages calibration dynamics across applications of each recurrent block.
    Forecast and innovation parameters, planning dynamics, gain and affine
    forecast-to-action map are shared across passes. Each application still
    uses its current token features and accumulated estimated error.
    """
    def __init__(self, basis, dynamics, plan):
        super().__init__()
        width, rank = basis.shape
        physical_ids = sorted({s.physical_id for s in plan})
        self.groups = tuple(physical_ids.index(s.physical_id) for s in plan)
        self.active = tuple(s.region == 'core' for s in plan)
        self.core_groups = tuple(dict.fromkeys(g for g, active in zip(self.groups, self.active) if active))
        self.horizon = sum(self.active)
        self.register_buffer('V', basis.float())
        self.register_buffer('A', dynamics.float())
        self.costs = Costs(rank)
        self.features = nn.Linear(width, rank)
        self.forecast = nn.ModuleList(nn.Linear(rank, self.horizon * rank) for _ in physical_ids)
        self.innovation = nn.ModuleList(nn.Linear(rank, rank) for _ in physical_ids)
        for head in (*self.forecast, *self.innovation):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.to(basis.device)

    def policies(self):
        """Synthesize the same finite-horizon policy for every use of a block."""
        averages = torch.stack([self.A[[i for i, group in enumerate(self.groups) if group == g]].mean(0)
                                for g in range(len(self.forecast))])
        Q, R, Qf = self.costs()
        policies = {}
        for i, group in enumerate(self.core_groups):
            cycle = [self.core_groups[(i + j) % len(self.core_groups)] for j in range(self.horizon)]
            A = averages[cycle]
            B = -A
            P, K = riccati(A, B, Q, R, Qf)
            policies[group] = (A, B, R, P, K)
        return averages, policies

    def rollout(self):
        averages, policies = self.policies()
        traces = []
        predicted_error = None
        rank = self.V.shape[1]

        def intervene(stage, hidden):
            nonlocal predicted_error
            s = stage.index
            group = self.groups[s]
            features = self.features(hidden.float())
            forecast = self.forecast[group](features).reshape(*features.shape[:-1], self.horizon, rank)
            if predicted_error is None:
                estimate = torch.zeros_like(features)
            else:
                estimate = predicted_error + self.innovation[group](features)
            if self.active[s]:
                A, B, R, P, K = policies[group]
                offset = affine_offset(A, B, R, P, K, forecast, 0)
                u = -estimate @ K[0].T - offset
            else:
                u = torch.zeros_like(estimate)
            predicted_error = (estimate - u) @ averages[group].T + forecast[..., 0, :]
            traces.append((forecast, estimate, u, hidden))
            return (u @ self.V.T).to(hidden.dtype)

        return intervene, traces
