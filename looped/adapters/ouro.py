"""Pinned Ouro-1.4B wrapper retaining the official transformer blocks and RMSNorm.

The full 24-layer stack recurs at every UT step. No transformer prelude/coda.
Only the full-sequence, fixed-exit, no-cache path is exposed for research.
"""
import copy
import hashlib
import importlib
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

from looped.model_adapter import stage_plan

REVISION = '574fa66cb8bf5abdc979642d01cf2b79b16bfab1'
WEIGHT_SHA256 = '58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af'
SOURCE_DIGESTS = {
    'config.json':'ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3',
    'configuration_ouro.py':'950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb',
    'modeling_ouro.py':'c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413',
    'tokenizer.json':'fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d',
}


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def native_classes(path):
    """Import only the exact inspected source files, without Hub remote-code fetching."""
    path=Path(path).resolve()
    for name,sha in SOURCE_DIGESTS.items():
        if digest(path/name)!=sha:
            raise ValueError(f'Ouro source integrity failed: {name}')
    package_name='ouro_release_'+REVISION
    if package_name not in sys.modules:
        package=types.ModuleType(package_name)
        package.__path__=[str(path)]
        sys.modules[package_name]=package
    config=importlib.import_module(package_name+'.configuration_ouro').OuroConfig
    model=importlib.import_module(package_name+'.modeling_ouro').OuroForCausalLM
    return config,model


class OuroAdapter(nn.Module):
    def __init__(self,native,depth=None):
        super().__init__()
        self.native=native
        self.depth=int(depth if depth is not None else native.config.total_ut_steps)
        if self.depth<1:raise ValueError('Positive fixed UT depth required')
        self.width=native.config.hidden_size
        self.core_layers=native.config.num_hidden_layers
        if any(layer!='full_attention' for layer in native.config.layer_types):
            raise ValueError('This adapter supports full-attention Ouro only')
        self.native.config.total_ut_steps=self.depth
        self.native.model.total_ut_steps=self.depth
        self.native.config.use_cache=False
        self.clones=nn.ModuleList()
        self.prune_physical_ids=None
        self.checkpoint_blocks=False
        self.eval()

    def stage_plan(self):
        return stage_plan(self.depth,0,self.core_layers,0)

    def block(self,stage):
        if stage.pass_index and len(self.clones):
            return self.clones[stage.pass_index-1][stage.physical_id]
        return self.native.model.layers[stage.physical_id]

    def enumerate_physical_layers(self):
        seen=set()
        for stack in (self.native.model.layers,*self.clones):
            for block in stack:
                if id(block) not in seen:
                    seen.add(id(block))
                    yield 'core',block

    def is_eligible_block(self,block):
        return self.prune_physical_ids is None or block.self_attn.layer_idx in self.prune_physical_ids

    def unroll(self):
        """Separate pass copies; consumes this adapter to avoid a redundant base-model copy."""
        if len(self.clones):raise ValueError('Already unrolled')
        # Noneligible physical blocks remain frozen and shared. Only pruned
        # physical blocks acquire independent storage for each extra pass.
        self.clones=nn.ModuleList(nn.ModuleList(copy.deepcopy(block) if self.is_eligible_block(block) else block
                                               for block in self.native.model.layers) for _ in range(self.depth-1))
        return self

    def _context(self,hidden):
        from transformers.masking_utils import create_causal_mask
        pos=torch.arange(hidden.shape[1],device=hidden.device)
        ids=pos.unsqueeze(0)
        mask=create_causal_mask(config=self.native.config,input_embeds=hidden,attention_mask=None,
                                cache_position=pos,past_key_values=None,position_ids=ids)
        rope=self.native.model.rotary_emb(hidden,ids)
        return mask,ids,pos,rope

    def _transition(self,stage,hidden,context):
        mask,ids,pos,rope=context
        hidden=self.block(stage)(hidden,attention_mask=mask,position_ids=ids,past_key_value=None,
                                 use_cache=False,cache_position=pos,position_embeddings=rope,current_ut=stage.pass_index)
        if stage.physical_id==self.core_layers-1:
            hidden=self.native.model.norm(hidden)
        return hidden

    def transition(self,stage,hidden):
        return self._transition(stage,hidden,self._context(hidden))

    def next_boundary(self,stage,output,record,example,seed):
        # Recurrence-boundary RMSNorm is composed with each final block above.
        return output

    def forward(self,tokens,intervene=None,capture=None,*,example_ids=None,seed=0):
        hidden=self.native.model.embed_tokens(tokens)
        context=self._context(hidden)
        for stage in self.stage_plan():
            before=hidden
            if intervene is not None:
                hidden=hidden+intervene(stage,hidden).to(hidden.dtype)
            if self.checkpoint_blocks and torch.is_grad_enabled():
                hidden=checkpoint(self._transition,stage,hidden,context,use_reentrant=False)
            else:
                hidden=self._transition(stage,hidden,context)
            if capture is not None:capture(stage,before,hidden,None)
        return self.native.lm_head(hidden).float()

    def native_logits(self,tokens):
        """Official fixed final-step output; no cache or adaptive exit."""
        if len(self.clones):raise ValueError('Native reference only applies to shared weights')
        return self.native(input_ids=tokens,use_cache=False,exit_at_step=self.depth-1).logits.float()


def load_ouro(path,*,depth=4,device='cpu',dtype=torch.bfloat16):
    path=Path(path)
    if digest(path/'model.safetensors')!=WEIGHT_SHA256:
        raise ValueError('Ouro weight checksum failed')
    Config,Model=native_classes(path)
    config=Config.from_pretrained(str(path),local_files_only=True)
    config.total_ut_steps=depth
    config.use_cache=False
    native=Model.from_pretrained(str(path),config=config,torch_dtype=dtype,low_cpu_mem_usage=True,
                                 attn_implementation='sdpa',local_files_only=True)
    native.to(device).eval().requires_grad_(False)
    return OuroAdapter(native,depth),Tokenizer.from_file(str(path/'tokenizer.json'))
