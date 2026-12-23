"""Load a research adapter from config while keeping model dependencies lazy."""
import torch


def load_research_model(config,device,*,depth=None):
    model_type=config.get('model_type','ifm')
    dtype={'float32':torch.float32,'bfloat16':torch.bfloat16}[config.get('dtype','bfloat16' if model_type in ('ouro','arloop') else 'float32')]
    if model_type=='ifm':
        from looped.adapters.ifm_huginn import load_ifm
        return load_ifm(config['artifact'],depth=depth or config['depth'],device=device,dtype=dtype)
    if model_type in ('ouro','arloop'):
        if model_type=='ouro':
            from looped.adapters.ouro import load_ouro as loader
        else:
            from looped.adapters.arloop import load_arloop as loader
        model,tokenizer=loader(config['artifact'],depth=depth or config['depth'],device=device,dtype=dtype)
        model.fast_projection=config.get('fast_projection',False)
        ids=config.get('prune_physical_layers')
        if ids is not None:
            if not ids or any(not isinstance(i,int) or i<0 or i>=model.core_layers for i in ids):
                raise ValueError('Invalid Ouro physical pruning layer IDs')
            model.prune_physical_ids=frozenset(ids)
        return model,tokenizer
    raise ValueError(f'Unknown model type: {model_type}')


def model_revision(config):
    if config.get('model_type','ifm')=='ouro':
        from looped.adapters.ouro import REVISION
    elif config.get('model_type')=='arloop':
        from looped.adapters.arloop import REVISION
    else:
        from looped.adapters.ifm_huginn import REVISION
    return REVISION


def check_ouro_training_budget(model,config,*,unshared=False,optimizer='admm',steering=False):
    """Conservative preflight estimate before allocating pass copies or optimizer state."""
    if config.get('model_type','ifm') not in ('ouro','arloop'):return None
    from looped.model_adapter import eligible_weights
    selected=eligible_weights(model,model.enumerate_physical_layers())
    count=sum(p.numel() for p in selected.values())
    bytes_selected=sum(p.numel()*p.element_size() for p in selected.values())
    base=sum(p.numel()*p.element_size() for p in model.parameters())
    copies=model.depth if unshared else 1
    weights=base+(copies-1)*bytes_selected
    gradients=copies*bytes_selected
    # Adam moments have the primal dtype; upstream split and dual are FP32.
    state=copies*(2*bytes_selected+8*count+count) if optimizer=='admm' else (copies*4*count if optimizer=='pgd' else 0)
    backup=bytes_selected if steering and optimizer=='admm' else 0
    workspace=2*2**30
    estimate=(weights+gradients+state+backup+workspace)/2**30
    print(f'{config["model_type"]} preflight {optimizer}: estimated lower-bound+workspace {estimate:.2f} GiB; eligible {count:,} x {copies} copies',flush=True)
    if estimate>config['max_device_gib']:
        raise RuntimeError(f'Estimated {estimate:.2f} GiB exceeds {config["max_device_gib"]} GiB limit; reduce identical pruning scope or use CUDA with more memory')
    return estimate
