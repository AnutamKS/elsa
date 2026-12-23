"""Synthetic native-reference checks; weights are never downloaded by tests."""
import importlib.util
import json
from pathlib import Path
import unittest
import torch

HAS_TRANSFORMERS=importlib.util.find_spec('transformers') is not None

@unittest.skipUnless(HAS_TRANSFORMERS and Path('artifacts/ouro/modeling_ouro.py').exists(),'Ouro source/environment not installed')
class OuroAdapterTests(unittest.TestCase):
    def test_native_parity_and_selective_clone(self):
        from looped.adapters.ouro import native_classes,OuroAdapter
        from looped.model_adapter import eligible_weights,active_stages
        C,M=native_classes('artifacts/ouro')
        cfg=json.loads(Path('artifacts/ouro/config.json').read_text())
        cfg.update(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,head_dim=4,vocab_size=32,layer_types=['full_attention']*2,total_ut_steps=2,max_position_embeddings=64)
        config=C(**cfg);config._attn_implementation='sdpa'
        model=OuroAdapter(M(config).eval(),2);model.prune_physical_ids={1}
        x=torch.randint(0,32,(1,8));reference=model(x)
        torch.testing.assert_close(reference,model.native_logits(x),rtol=0,atol=0)
        plan=model.stage_plan();self.assertEqual(active_stages(plan,'all'),active_stages(plan,'loop'))
        selected=eligible_weights(model,model.enumerate_physical_layers());model.unroll()
        self.assertIs(model.block(plan[0]),model.block(plan[2]));self.assertIsNot(model.block(plan[1]),model.block(plan[3]))
        self.assertEqual(len(eligible_weights(model,model.enumerate_physical_layers())),2*len(selected))
        torch.testing.assert_close(reference,model(x),rtol=0,atol=0)

@unittest.skipUnless(HAS_TRANSFORMERS and Path('artifacts/arloop/modeling_arloop.py').exists(),'ARLoop source/environment not installed')
class ARLoopAdapterTests(unittest.TestCase):
    def test_history_replay_and_native_parity(self):
        from looped.adapters.arloop import native_classes,ARLoopAdapter
        from looped.fit_ifm import stage_map,transfer_state
        C,M=native_classes('artifacts/arloop')
        config=C(vocab_size=32,hidden_size=32,intermediate_size=64,physical_layers=2,loop_count=3,num_attention_heads=4,num_key_value_heads=2,attnres_block_size=2,sw_blocks=3)
        n=M(config).eval().to(torch.bfloat16);a=ARLoopAdapter(n);x=torch.randint(0,32,(1,8))
        record={'states':[],'outputs':[],'anchors':[]}
        def capture(s,before,after,context):
            record['states'].append(before.detach());record['outputs'].append(after.detach());record['anchors'].append(transfer_state(context,'cpu'))
        with torch.no_grad():
            out=a(x,capture=capture);torch.testing.assert_close(out,a.native_logits(x),rtol=0,atol=0)
            for stage in a.stage_plan():torch.testing.assert_close(stage_map(a,stage,record['states'][stage.index],record,0,0),record['outputs'][stage.index],rtol=0,atol=0)
            torch.testing.assert_close(a.unroll()(x),out,rtol=0,atol=0)
        a.checkpoint_blocks=True
        a(x).square().mean().backward()
        self.assertTrue(torch.isfinite(a.block(a.stage_plan()[0]).mlp.fc.weight.grad).all())
