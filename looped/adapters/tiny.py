"""Deterministic debugging model with a causal transformer and input injection."""
import copy
from typing import Callable, Optional

import torch
from torch import nn
from torch.nn import functional as F

from looped.model_adapter import Stage, stage_plan


class TinyBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True)
        x = x + self.out(attn.squeeze(1))
        return x + self.ff(self.ff_norm(x))


class TinyLM(nn.Module):
    def __init__(self, width=16, vocab=32, depth=3, unshared=False):
        super().__init__()
        self.width, self.vocab, self.depth = width, vocab, depth
        self.embedding = nn.Embedding(vocab, width)
        self.prelude = TinyBlock(width)
        self.core = nn.ModuleList(TinyBlock(width) for _ in range(2))
        self.coda = TinyBlock(width)
        self.injection = nn.Linear(2 * width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.unshared = unshared
        self.clones = nn.ModuleList(copy.deepcopy(self.core) for _ in range(depth - 1)) if unshared else nn.ModuleList()

    def unroll(self):
        if self.unshared:
            raise ValueError("Model already unrolled")
        model = copy.deepcopy(self)
        model.unshared = True
        model.clones = nn.ModuleList(copy.deepcopy(model.core) for _ in range(self.depth - 1))
        return model

    def stage_plan(self):
        return stage_plan(self.depth, 1, 2, 1)

    def block(self, stage: Stage):
        if stage.region == "prelude":
            return self.prelude
        if stage.region == "coda":
            return self.coda
        core = self.clones[stage.pass_index - 1] if self.unshared and stage.pass_index else self.core
        return core[stage.physical_id - 1]

    def enumerate_physical_layers(self):
        seen = set()
        for stage in self.stage_plan():
            block = self.block(stage)
            if id(block) not in seen:
                seen.add(id(block))
                yield stage.region, block

    def transition(self, stage, hidden):
        return self.block(stage)(hidden)

    def forward(self, tokens, intervene: Optional[Callable] = None, capture: Optional[Callable] = None):
        hidden = self.embedding(tokens)
        conditioning = None
        for stage in self.stage_plan():
            if stage.region == "core" and stage.physical_id == 1:
                if stage.pass_index == 0:
                    conditioning = hidden
                hidden = self.injection(torch.cat((hidden, conditioning), dim=-1))
            before = hidden
            if intervene is not None:
                hidden = hidden + intervene(stage, hidden)
            hidden = self.transition(stage, hidden)
            if capture is not None:
                capture(stage, before, hidden, conditioning)
        return F.linear(self.norm(hidden), self.embedding.weight)
