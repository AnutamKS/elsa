"""Use the actual upstream dense-primal ADMM optimizer on looped weight tensors."""
from lib.optimizers import get_admm_optimizer
from lib.utils import projection
from looped.model_adapter import eligible_weights


def make_optimizer(model, *, scope="core", lr=2e-4, rho=.01, interval=2,
                   steps=5, projection_mode="identity", sparsity=.5, pattern="2:4"):
    if pattern not in ("2:4", "unstructured") or not 0 < sparsity < 1 or (pattern == "2:4" and sparsity != .5):
        raise ValueError("Unsupported sparsity configuration")
    selected = eligible_weights(model, model.enumerate_physical_layers(), scope)
    if not selected:
        raise ValueError("No prunable Linear weights")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in selected.values():
        if parameter.ndim != 2 or (pattern == "2:4" and parameter.shape[-1] % 4):
            raise ValueError("Selected weights must support row-wise 2:4")
        parameter.requires_grad_(True)
    optimizer_class = get_admm_optimizer("adam")
    projection_fn=projection
    if getattr(model,"fast_projection",False):
        from looped.ouro_projection import elsa_fast_projection
        projection_fn=elsa_fast_projection
    optimizer = optimizer_class(
        [{"params": list(selected.values()), "admm": True}], projection_fn=projection_fn,
        sparsity=sparsity, interval=interval, lmda=rho, total_steps=steps,
        prune_n=2 if pattern == "2:4" else 0, prune_m=4 if pattern == "2:4" else 0, projection_mode=projection_mode,
        lr=lr, betas=(.9, .95), weight_decay=0., foreach=False,
    )
    return optimizer, selected
