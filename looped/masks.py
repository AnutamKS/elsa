import torch


def project_24(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return projected values and exact selected positions on the reduction axis."""
    if weight.ndim < 2 or weight.shape[-1] == 0 or weight.shape[-1] % 4:
        raise ValueError("2:4 requires a nonempty reduction dimension divisible by four")
    groups = weight.detach().reshape(*weight.shape[:-1], -1, 4)
    indices = groups.abs().argsort(dim=-1, descending=True, stable=True)[..., :2]
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, indices, True).reshape(weight.shape)
    return weight.detach().masked_fill(~mask, 0), mask


def feasible_24(weight: torch.Tensor) -> bool:
    if weight.ndim < 2 or weight.shape[-1] == 0 or weight.shape[-1] % 4:
        return False
    return bool((weight.reshape(*weight.shape[:-1], -1, 4).count_nonzero(dim=-1) <= 2).all())


@torch.no_grad()
def pgd_step(parameter: torch.nn.Parameter, lr: float) -> torch.Tensor:
    if parameter.grad is None:
        raise ValueError("Projected SGD requires a fresh gradient")
    projected, mask = project_24(parameter - lr * parameter.grad)
    parameter.copy_(projected)
    return mask
