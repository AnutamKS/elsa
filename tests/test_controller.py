import unittest
import torch
from looped.controller import riccati, affine_offset, Costs, Controller


class ControllerTests(unittest.TestCase):
    def test_scalar_affine(self):
        A = torch.ones(1, 1, 1)
        B = -A
        q = r = torch.ones(1, 1)
        P, K = riccati(A, B, q, r, q)
        torch.testing.assert_close(K[0], torch.tensor([[-.5]]))
        offset = affine_offset(A, B, r, P, K, torch.tensor([[[2.]]]), 0)
        torch.testing.assert_close(offset, torch.tensor([[-1.]]))
        torch.testing.assert_close(affine_offset(A, B, r, P, K, torch.zeros(1, 1, 1), 0), torch.zeros(1, 1))

    def test_differentiable_costs(self):
        A = torch.tensor([[[1., .2], [.1, .7]], [[.5, .4], [0., .9]]])
        costs = Costs(2)
        q, r, qf = costs()
        P, K = riccati(A, -A, q, r, qf)
        offset = affine_offset(A, -A, r, P, K, torch.ones(1, 2, 2), 0)
        (offset.square().sum() + K[0].square().sum()).backward()
        self.assertTrue(torch.isfinite(costs.factors.grad).all())
        self.assertTrue((costs.factors.grad.abs().sum(dim=(1,2)) > 0).all())
        self.assertTrue(all((torch.linalg.eigvalsh(matrix) > 0).all() for matrix in (q,r,qf)))


class FixedControllerTests(unittest.TestCase):
    def test_reuses_physical_block_policy_across_passes(self):
        from looped.controller import FixedLoopController
        from looped.model_adapter import stage_plan
        plan = stage_plan(3, 1, 2, 1)
        A = torch.stack([torch.eye(2) * (0.6 + s.index * .05) for s in plan])
        fixed = FixedLoopController(torch.eye(2), A, plan)
        self.assertEqual(fixed.groups, (0, 1, 2, 1, 2, 1, 2, 3))
        averages, policies = fixed.policies()
        torch.testing.assert_close(averages[1], A[[1, 3, 5]].mean(0))
        self.assertEqual(len(policies), 2)
        self.assertEqual(fixed.horizon, 6)
        # Identical features and estimates yield identical interventions for
        # the same physical block, irrespective of its recurrent pass.
        with torch.no_grad():
            fixed.forecast[1].bias.fill_(.2)
        def isolated_action(stage):
            intervention, _ = fixed.rollout()
            return intervention(stage, torch.ones(1, 2, 2))
        torch.testing.assert_close(isolated_action(plan[1]), isolated_action(plan[3]))
        torch.testing.assert_close(isolated_action(plan[3]), isolated_action(plan[5]))
        self.assertEqual(isolated_action(plan[0]).count_nonzero().item(), 0)
        self.assertEqual(isolated_action(plan[-1]).count_nonzero().item(), 0)


class SparseControllerTests(unittest.TestCase):
    def test_conditional_offset_matches_dense_when_H_is_K(self):
        from looped.sparse_control import conditional_values, conditional_offset
        torch.manual_seed(42)
        A=torch.randn(3,4,4)*.25
        B=-A
        Q=R=Qf=torch.eye(4)
        P,K=riccati(A,B,Q,R,Qf)
        H=torch.stack(K)
        P_fixed=conditional_values(A,B,Q,R,Qf,H)
        torch.testing.assert_close(torch.stack(P),torch.stack(P_fixed))
        d=torch.randn(2,5,3,4)
        torch.testing.assert_close(affine_offset(A,B,R,P,K,d,0),conditional_offset(A,B,R,P_fixed,H,d,0))

    def test_sparse_feedback_feasible_and_gradient(self):
        from looped.sparse_control import SparseController
        from looped.masks import feasible_24
        from looped.model_adapter import stage_plan
        plan=stage_plan(2,1,2,1)
        A=torch.randn(len(plan),4,4)*.2
        policy=SparseController(torch.eye(4),A,[s.region=='core' for s in plan],mu=.1)
        assert feasible_24(policy.H)
        with torch.no_grad(): policy.forecast[1].bias.fill_(.1)
        act,_=policy.rollout()
        loss=act(plan[0],torch.ones(1,2,4)).square().sum()+act(plan[1],torch.ones(1,2,4)).square().sum()+policy.consistency()
        loss.backward()
        self.assertTrue(torch.isfinite(policy.H.grad).all())
        self.assertTrue(policy.H.grad.abs().sum()>0)


class AffineMapTests(unittest.TestCase):
    def test_precomputed_affine_maps_match_receding_solve(self):
        from looped.controller import affine_maps, apply_affine_map
        from looped.sparse_control import conditional_values, conditional_offset
        torch.manual_seed(71)
        A=torch.randn(5,4,4)*.2; B=-A;Q=R=Qf=torch.eye(4)
        P,K=riccati(A,B,Q,R,Qf)
        maps=affine_maps(A,B,R,P,K)
        H=torch.randn_like(A)*.1
        P_h=conditional_values(A,B,Q,R,Qf,H)
        sparse_maps=affine_maps(A,B,R,P_h,H,fixed_feedback=True)
        P0,K0=riccati(A,B,Q,R,Qf)
        for s in range(len(A)):
            forecast=torch.randn(2,3,len(A)-s,4)
            torch.testing.assert_close(apply_affine_map(forecast,maps[s]),affine_offset(A,B,R,P0,K0,forecast,s))
            torch.testing.assert_close(apply_affine_map(forecast,sparse_maps[s]),conditional_offset(A,B,R,P_h,H,forecast,s))
