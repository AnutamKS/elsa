from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass(frozen=True)
class Stage:
    index: int
    region: str
    pass_index: Optional[int]
    physical_id: int


def stage_plan(depth: int, prelude: int, core: int, coda: int) -> tuple[Stage, ...]:
    if depth < 1 or core < 1 or min(prelude, coda) < 0:
        raise ValueError("Invalid fixed-depth architecture")
    layout = [("prelude", None, i) for i in range(prelude)]
    layout += [("core", t, prelude + i) for t in range(depth) for i in range(core)]
    layout += [("coda", None, prelude + core + i) for i in range(coda)]
    return tuple(Stage(s, region, t, i) for s, (region, t, i) in enumerate(layout))


def active_stages(plan: tuple[Stage, ...], scope: str) -> tuple[int, ...]:
    if scope not in {"none", "loop", "all"}:
        raise ValueError(f"Unknown steering scope: {scope}")
    return tuple(s.index for s in plan if scope == "all" or (scope == "loop" and s.region == "core"))


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"Unknown device: {requested}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return torch.device(requested)


def eligible_weights(model: nn.Module, blocks, scope: str = "core"):
    """Unique Linear weight parameters from selected physical/clone blocks."""
    if scope not in {"core", "all"}:
        raise ValueError(f"Unknown pruning scope: {scope}")
    eligible_block = getattr(model, "is_eligible_block", lambda block: True)
    eligible_linear=getattr(model,"is_eligible_linear",lambda block,module: True)
    selected = {id(m.weight) for region, block in blocks if (scope == "all" or region == "core") and eligible_block(block)
                for m in block.modules() if isinstance(m, nn.Linear) and eligible_linear(block,m)}
    return {name: p for name, p in model.named_parameters() if id(p) in selected}
