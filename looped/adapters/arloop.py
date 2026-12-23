"""ARLoop-0.6B adapter with explicit depth-history state and physical sharing.

The controlled coordinate is the current residual accumulator. Frozen route
queries, recent residual blocks and token-dependent value embeddings are
retained in teacher-forced transitions. Their coupling is omitted by the
reduced channel-only Jacobian approximation, not by actual model execution.
"""
import copy
import importlib
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

from looped.adapters.ouro import digest
from looped.model_adapter import stage_plan

REVISION='5cd28f3dbf0d46a7f82f9d34b62aca42ac0ab039'
SOURCE_DIGESTS={
 'config.json':'d4de7ddcfc27fc1a4d672339ebea7726d3b2085758ea1a1e5c59db4db3fbf365',
 'configuration_arloop.py':'2cee68ab826fe096bce71187288f3078d76d881df01d8715ea7a8351a4e51c31',
 'modeling_arloop.py':'a164f7ae0104c7ad12a23ad7efd7274bfe59b6a9f6adf0de0c62425606525722',
 'tokenizer.json':'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
 'model.safetensors.index.json':'9d1d97579bb9d1360eed9bf1972caf56815be222fa89b1bcbb48d349718f9d46',
}
WEIGHT_DIGESTS={'model-00001-of-00002.safetensors': 'd13d6306112469b76198c10f867535e574dab450eb72654afadfc4e836cee67d', 'model-00002-of-00002.safetensors': '3fbcad2bfd7957f7322afa540a028b631500fae0acc09c28fc63363309812b08'}


def native_classes(path):
    path=Path(path).resolve()
    for name,sha in SOURCE_DIGESTS.items():
        if digest(path/name)!=sha:raise ValueError(f'ARLoop source integrity failed: {name}')
    package_name='arloop_release_'+REVISION
    if package_name not in sys.modules:
        package=types.ModuleType(package_name);package.__path__=[str(path)]
        sys.modules[package_name]=package
    return (importlib.import_module(package_name+'.configuration_arloop').ARLoopConfig,
            importlib.import_module(package_name+'.modeling_arloop').ARLoopForCausalLM)


class ARLoopAdapter(nn.Module):
    def __init__(self,native,depth=None):
        super().__init__();self.native=native
        self.depth=native.config.loop_count
        if depth is not None and depth!=self.depth:
            raise ValueError('ARLoop has pretrained logical-stage routing parameters; use its release depth')
        self.width=native.config.hidden_size;self.core_layers=native.config.physical_layers
        self.native.config.use_cache=False;self.clones=nn.ModuleList();self.prune_physical_ids=None
        self.checkpoint_blocks=False;self.eval()

    def stage_plan(self):return stage_plan(self.depth,0,self.core_layers,0)

    def block(self,stage):
        if stage.pass_index and len(self.clones):return self.clones[stage.pass_index-1][stage.physical_id]
        return self.native.transformer.h[stage.physical_id]

    def is_eligible_block(self,block):
        return self.prune_physical_ids is None or any(block is self.block(s) for s in self.stage_plan() if s.physical_id in self.prune_physical_ids)

    def is_eligible_linear(self,block,module):
        return module is not block.attn.ve_gate

    def enumerate_physical_layers(self):
        seen=set()
        for stack in (self.native.transformer.h,*self.clones):
            for block in stack:
                if id(block) not in seen:seen.add(id(block));yield 'core',block

    def unroll(self):
        if len(self.clones):raise ValueError('Already unrolled')
        self.clones=nn.ModuleList(nn.ModuleList(copy.deepcopy(b) if self.is_eligible_block(b) else b for b in self.native.transformer.h) for _ in range(self.depth-1))
        return self

    @staticmethod
    def _attention(block,h,positions,ve,effective):
        # On MPS explicit KV replication avoids the backend's enable_gqa
        # restriction. Reuse the release implementation on CPU and CUDA.
        attn=block.attn
        if h.device.type!='mps':return attn(h,positions,None,ve,None,effective)
        c=attn.config;batch,length,_=h.shape
        q=attn.c_q(h).view(batch,length,c.num_attention_heads,c.head_dim)
        k=attn.c_k(h).view(batch,length,c.num_key_value_heads,c.head_dim)
        v=attn.c_v(h).view_as(k)
        if attn.ve_gate is not None:
            gate=2*torch.sigmoid(attn.ve_gate(h[...,:32]));v=v+gate.unsqueeze(-1)*ve.view_as(v).to(v.dtype)
        freq=1./(c.rope_theta**(torch.arange(0,c.head_dim,2,device=h.device,dtype=torch.float32)/c.head_dim))
        angles=positions.float().unsqueeze(-1)/c.rope_condense_ratio*freq
        cos,sin=angles.cos().unsqueeze(2),angles.sin().unsqueeze(2)
        def rotate(t):
            pairs=t.float().unflatten(-1,(-1,2))
            return torch.stack((pairs[...,0]*cos-pairs[...,1]*sin,pairs[...,1]*cos+pairs[...,0]*sin),-1).flatten(-2).to(t.dtype)
        q,k=rotate(q),rotate(k)
        if c.qk_norm:q,k=F.rms_norm(q,(c.head_dim,)),F.rms_norm(k,(c.head_dim,))
        q,k,v=(t.transpose(1,2) for t in (q,k,v));repeats=c.num_attention_heads//c.num_key_value_heads
        if repeats!=1:k=k.repeat_interleave(repeats,dim=1);v=v.repeat_interleave(repeats,dim=1)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        return attn.c_proj(y.transpose(1,2).contiguous().view(batch,length,c.hidden_size))

    def _step(self,stage,partial,blocks,ve,positions):
        # Enter the native autocast context inside each checkpoint recomputation.
        with torch.autocast(device_type=partial.device.type,dtype=torch.bfloat16):
            effective=stage.index;block=self.block(stage);n=self.native
            h=n._route(n.attnres_queries[2*effective],n.attnres_norms[2*effective],list(blocks),partial,block.attn_norm)
            if effective>0 and effective%(n.config.attnres_block_size//2)==0:
                blocks=(*blocks,partial)
                cap=n.config.sw_blocks-1
                if len(blocks)>cap+1:blocks=(blocks[0],*blocks[-cap:]) if cap else (blocks[0],)
                partial=None
            a=self._attention(block,h,positions,ve,effective)
            partial=a if partial is None else partial+a
            h=n._route(n.attnres_queries[2*effective+1],n.attnres_norms[2*effective+1],list(blocks),partial,block.mlp_norm)
            partial=partial+block.mlp(h)
            if effective==self.depth*self.core_layers-1:
                partial=n._route(n.final_attnres_query,n.final_attnres_norm,list(blocks),partial)
                with torch.autocast(device_type=partial.device.type,enabled=False):partial=n.transformer.ln_f(partial)
        return partial,blocks

    def teacher_transition(self,stage,hidden,record):
        context=record['anchors'][stage.index]
        output,_=self._step(stage,hidden,tuple(context['blocks']),context['ve'],context['positions'])
        return output

    def forward(self,tokens,intervene=None,capture=None,*,example_ids=None,seed=0):
        with torch.autocast(device_type=tokens.device.type,dtype=torch.bfloat16):
            embedded=(self.native.transformer.wte(tokens)*self.native.config.embedding_scale).to(torch.bfloat16)
            ve=self.native.shared_value_embedding(tokens)
        blocks=(embedded,);partial=embedded;positions=torch.arange(tokens.shape[1],device=tokens.device)[None,:]
        for stage in self.stage_plan():
            before=partial;context={'blocks':blocks,'ve':ve,'positions':positions}
            if intervene is not None:partial=partial+intervene(stage,partial).to(partial.dtype)
            if self.checkpoint_blocks and torch.is_grad_enabled():
                partial,blocks=checkpoint(self._step,stage,partial,blocks,ve,positions,use_reentrant=False)
            else:partial,blocks=self._step(stage,partial,blocks,ve,positions)
            if capture is not None:capture(stage,before,partial,context)
        with torch.autocast(device_type=tokens.device.type,dtype=torch.bfloat16):
            logits=F.linear(partial,self.native.transformer.wte.weight).float()
        if self.native.config.logit_softcap is not None:
            cap=self.native.config.logit_softcap;logits=cap*torch.tanh(logits/cap)
        return logits

    def native_logits(self,tokens):
        if len(self.clones):raise ValueError('Native parity requires shared weights')
        return self.native(input_ids=tokens,use_cache=False).logits.float()


def load_arloop(path,*,depth=3,device='cpu',dtype=torch.bfloat16):
    path=Path(path)
    for name,sha in WEIGHT_DIGESTS.items():
        if not (path/name).exists():raise FileNotFoundError(f'Missing pinned ARLoop weights: {name}')
        if digest(path/name)!=sha:raise ValueError(f'ARLoop weight checksum failed: {name}')
    Config,Model=native_classes(path)
    config=Config.from_pretrained(path,local_files_only=True)
    native=Model.from_pretrained(str(path),config=config,torch_dtype=dtype,low_cpu_mem_usage=True,local_files_only=True)
    native.to(device).eval().requires_grad_(False)
    return ARLoopAdapter(native,depth),Tokenizer.from_file(str(path/'tokenizer.json'))
