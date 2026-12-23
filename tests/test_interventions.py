import unittest
import torch

from looped.interventions import DirectIntervention
from looped.controller import Costs, riccati
from looped.model_adapter import stage_plan


class InterventionTests(unittest.TestCase):
    def test_shared_and_loop_specific_adapter(self):
        plan=stage_plan(3,1,2,1)
        basis=torch.eye(4)
        shared=DirectIntervention(basis,plan,shared=True,static=False)
        specific=DirectIntervention(basis,plan,shared=False,static=False)
        with torch.no_grad():
            shared.maps[0].bias.fill_(1.)
            specific.maps[0].bias.fill_(1.)
        h=torch.randn(1,3,4)
        call,_=shared.rollout()
        torch.testing.assert_close(call(plan[1],h),call(plan[3],h))
        call,_=specific.rollout()
        self.assertFalse(torch.equal(call(plan[1],h),call(plan[3],h)))
        self.assertEqual(call(plan[0],h).count_nonzero(),0)
        self.assertEqual(call(plan[-1],h).count_nonzero(),0)

    def test_loop_specific_costs(self):
        costs=Costs(4,mode='loop',stages=3)
        Q,R,Qf=costs()
        self.assertEqual(Q.shape,(3,4,4))
        self.assertEqual(Qf.shape,(4,4))
        A=torch.randn(3,4,4)*.2
        P,K=riccati(A,-A,Q,R,Qf)
        torch.stack(K).square().sum().backward()
        self.assertTrue(torch.isfinite(costs.factors.grad).all())
        self.assertTrue(torch.isfinite(costs.terminal_factor.grad).all())
