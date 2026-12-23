import unittest
import torch
from looped.masks import project_24,feasible_24
from looped.ouro_projection import project_fast_24
from looped.pgd import MasterPGD

class OuroProjectionTests(unittest.TestCase):
    def test_deterministic_exact_projection(self):
        torch.manual_seed(123)
        x=torch.randn(17,64).to(torch.bfloat16)
        x[0,:4]=1; x[0,4:8]=0
        a,b=project_fast_24(x);c,d=project_24(x)
        torch.testing.assert_close(a,c);torch.testing.assert_close(b,d)
        self.assertTrue(feasible_24(a))
        importance=torch.rand_like(x)
        _,mask=project_fast_24(x,importance)
        scores=importance.float()*x.float().square()
        _,expected=project_24(scores)
        torch.testing.assert_close(mask,expected)

    def test_fp32_master_accumulates_sub_bf16_step(self):
        p=torch.nn.Parameter(torch.tensor([[1.,.5,0.,0.]],dtype=torch.bfloat16))
        opt=MasterPGD([p],lr=1e-4)
        for _ in range(10):
            p.grad=torch.tensor([[-1.,0.,0.,0.]],dtype=p.dtype);opt.step()
        self.assertGreater(float(opt.state[p]['master'][0,0]),1.0009)
        self.assertTrue(feasible_24(p))
        opt.freeze_support();mask=opt.state[p]['mask'].clone()
        self.assertEqual(mask.sum().item(),2)
