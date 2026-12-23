"""Portable implementation of the pinned IFM Huginn-Linear release architecture.

Reference: xllm-loop 755c7b3a91081fe0f83500eabd53bd2490b8b745 (Apache-2.0).
The official builder explicitly requires CUDA and custom extensions.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file
from tokenizers import Tokenizer

from looped.model_adapter import stage_plan

REVISION = "b80bd65d26d650f3a3c6be89c8357a056f594f31"
MANIFEST_SHA256 = "529cee7d141f418388c2f472939d9ca3529b8cc3948bfcad2c71e0c1a99d2ebc"


class RMSNorm(nn.Module):
    def __init__(self, width, eps, affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(width)) if affine else None

    def forward(self, x):
        fp = x.float()
        normalized = fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            normalized = normalized * (self.weight + 1.).float()
        return normalized.to(x.dtype)


def rotary(x, base):
    dim = x.shape[-1]
    frequency = 1. / (base ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    angles = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None] * frequency
    cos, sin = angles.cos()[None, :, None, :], angles.sin()[None, :, None, :]
    a, b = x.float()[..., ::2], x.float()[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg['model_dim']
        self.heads, self.kv_heads, self.dim = cfg['num_heads'], cfg['num_kv_heads'], cfg['head_dim']
        self.base = cfg['rope_base']
        self.norm = RMSNorm(width, cfg['rmsnorm_eps'])
        self.wq = nn.Linear(width, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * self.dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * self.dim, bias=False)
        self.wo = nn.Linear(self.heads * self.dim, width, bias=False)

    def forward(self, x):
        y = self.norm(x)
        b, n, _ = y.shape
        q = rotary(self.wq(y).reshape(b, n, self.heads, self.dim), self.base).transpose(1, 2)
        k = rotary(self.wk(y).reshape(b, n, self.kv_heads, self.dim), self.base).transpose(1, 2)
        v = self.wv(y).reshape(b, n, self.kv_heads, self.dim).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.wo(out.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg['model_dim'], cfg['ffn_hidden_dim']
        self.norm = RMSNorm(d, cfg['rmsnorm_eps'])
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        self.fc3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        y = self.norm(x)
        return x + self.fc2(F.silu(self.fc1(y)) * self.fc3(y))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = Attention(cfg)
        self.nffn = FeedForward(cfg)

    def forward(self, x):
        return self.nffn(self.attention(x))


class IFMHuginn(nn.Module):
    def __init__(self, cfg, depth=5):
        super().__init__()
        expected = {'arch': 'huginn', 'huginn_prelude_layers': 1, 'huginn_recurrent_layers': 2,
                    'huginn_coda_layers': 1, 'num_layers': 4, 'huginn_state_init': 'normal',
                    'huginn_input_injection': 'linear', 'huginn_hierarchical_state': 'none',
                    'huginn_prelude_norm': 'none', 'huginn_recurrent_exit_norm': 'parameterless_rms',
                    'apply_rmsnorm': True, 'swiglu': True, 'qknorm': False, 'apply_attn_gate': False,
                    'residual_func': 'base', 'attn_act_func': 'softmax', 'layernorm_num_groups': 1,
                    'scale_emb': False, 'dropout': 0., 'attention_dropout': 0., 'hidden_dropout': 0.}
        for field, value in expected.items():
            if cfg.get(field) != value:
                raise ValueError(f"Unsupported release setting {field}: {cfg.get(field)}")
        if cfg['rope_head_dim'] != cfg['head_dim']:
            raise ValueError('Partial RoPE is unsupported')
        self.depth, self.width = depth, cfg['model_dim']
        self.cfg = cfg
        self.embed = nn.Embedding(cfg['vocab_size'], self.width)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(4))
        self.input_injection = nn.Module()
        self.input_injection.adapter = nn.Linear(2 * self.width, self.width, bias=cfg['apply_bias_term'])
        self.exit_norm = RMSNorm(self.width, cfg['rmsnorm_eps'], affine=False)
        self.output = nn.Module()
        self.output.final_norm = RMSNorm(self.width, cfg['rmsnorm_eps'])
        self.output.output = nn.Linear(self.width, cfg['vocab_size'], bias=False)
        self.clones = nn.ModuleList()
        self.checkpoint_blocks = False

    def stage_plan(self):
        return stage_plan(self.depth, 1, 2, 1)

    def unroll(self):
        if len(self.clones):
            raise ValueError('Already unrolled')
        model = copy.deepcopy(self)
        model.clones = nn.ModuleList(copy.deepcopy(model.layers[1:3]) for _ in range(self.depth - 1))
        return model

    def block(self, stage):
        if stage.region == 'core' and stage.pass_index and len(self.clones):
            return self.clones[stage.pass_index - 1][stage.physical_id - 1]
        return self.layers[stage.physical_id]

    def enumerate_physical_layers(self):
        seen = set()
        for stage in self.stage_plan():
            block = self.block(stage)
            if id(block) not in seen:
                seen.add(id(block))
                yield stage.region, block

    def transition(self, stage, hidden):
        out = self.block(stage)(hidden)
        if stage.region == 'core' and stage.physical_id == 2:
            out = self.exit_norm(out)
        return out

    def initial_state(self, anchor, example_ids, seed):
        # Same example-identity hash as xLLM terminal_kv_forward. Generate on CPU
        # to keep each example's actual initial state identical across devices.
        batch, length, width = anchor.shape
        ids = torch.as_tensor(example_ids, dtype=torch.long, device='cpu')
        if ids.shape != (batch,):
            raise ValueError('One example identity required per batch row')
        modulus = 16_777_213
        phase = ((ids.remainder(modulus) * 104_729 + (seed % modulus) * 130_363) % modulus).float()
        phase = phase * (2 * math.pi / modulus)
        dim = torch.arange(width, dtype=torch.float32) * .013579
        pos = torch.arange(length, dtype=torch.float32) * .021713
        state = dim[None, None, :] + pos[None, :, None] + phase[:, None, None] + .123457
        state = (state.sin() * 43758.5453123).frac()
        # xLLM computes x - floor(x), including negative values.
        state = state.remainder(1.).clamp(1e-6, 1. - 1e-6)
        return ((2 * state - 1).erfinv() * math.sqrt(2. / width)).to(anchor)

    def forward(self, tokens, intervene=None, capture=None, *, example_ids=None, seed=0):
        if example_ids is None:
            example_ids = list(range(tokens.shape[0]))
        hidden = self.embed(tokens)
        anchor = None
        for stage in self.stage_plan():
            if stage.region == 'core' and stage.physical_id == 1:
                if stage.pass_index == 0:
                    anchor = hidden
                    hidden = self.initial_state(anchor, example_ids, seed)
                hidden = self.input_injection.adapter(torch.cat((hidden, anchor), dim=-1))
            before = hidden
            if intervene is not None:
                hidden = hidden + intervene(stage, hidden)
            if self.checkpoint_blocks and torch.is_grad_enabled():
                hidden = checkpoint(self.transition, stage, hidden, use_reentrant=False)
            else:
                hidden = self.transition(stage, hidden)
            if capture is not None:
                capture(stage, before, hidden, anchor)
        return self.output.output(self.output.final_norm(hidden)).float()


def load_ifm(path, *, depth=5, device='cpu', dtype=torch.float32):
    path = Path(path)
    manifest = json.loads((path / 'artifact_manifest.json').read_text())
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if manifest['manifest_sha256'] != MANIFEST_SHA256 or digest != MANIFEST_SHA256:
        raise ValueError('Unexpected pinned artifact manifest')
    for item in manifest['files']:
        file = path / item['path']
        digest = hashlib.sha256()
        with file.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if file.stat().st_size != item['size_bytes'] or digest.hexdigest() != item['sha256']:
            raise ValueError(f'Artifact integrity check failed: {file.name}')
    cfg = json.loads((path / 'config.json').read_text())['model']
    state = load_file(str(path / 'model-00001-of-00001.safetensors'), device='cpu')
    with torch.device('meta'):
        model = IFMHuginn(cfg, depth=depth)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return model, Tokenizer.from_file(str(path / 'tokenizer/tokenizer.json'))
