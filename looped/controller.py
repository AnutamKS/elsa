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
    for a, b in zip(reversed(A), reversed(B)):
        p = P[0]
        k = solve(R + b.T @ p @ b, b.T @ p @ a)
        value = Q + a.T @ p @ a - a.T @ p @ b @ k
        P.insert(0, (value + value.T) * .5)
        K.insert(0, k)
    return P, K


def affine_offset(A, B, R, P, K, disturbances, start):
    p = torch.zeros_like(disturbances[..., 0, :])
    for j in range(len(A) - 1, start - 1, -1):
        a, b = A[j], B[j]
        v = disturbances[..., j - start, :] @ P[j + 1] + p
        system = R + b.T @ P[j + 1] @ b
        k = solve(system, (v @ b).reshape(-1, b.shape[-1]).T).T.reshape_as(v)
        p = v @ (a - b @ K[j])
    return k


class Costs(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.factors = nn.Parameter(torch.eye(rank).repeat(3, 1, 1) * math.log(math.expm1(1.)))

    def forward(self):
        x = self.factors.float()
        l = x.tril(-1) + torch.diag_embed(F.softplus(x.diagonal(dim1=-2, dim2=-1)) + 1e-4)
        costs = l @ l.transpose(-1, -2) + 1e-4 * torch.eye(x.shape[-1], device=x.device)
        return tuple(costs / costs[1].diagonal().mean())


class Controller(nn.Module):
    def __init__(self, basis, dynamics, active):
        super().__init__()
        width, rank = basis.shape
        stages = len(dynamics)
        self.register_buffer('V', basis.float())
        self.register_buffer('A', dynamics.float())
        self.register_buffer('active', torch.tensor(active, device=basis.device, dtype=torch.bool))
        self.costs = Costs(rank)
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
            offset = affine_offset(A, B, R, P, K, forecast, s)
            u = (-estimate @ K[s].T - offset) * self.active[s]
            predicted_error = estimate @ A[s].T + u @ B[s].T + forecast[..., 0, :]
            traces.append((forecast, estimate, u, hidden))
            return (u @ self.V.T).to(hidden.dtype)

        return intervene, traces
