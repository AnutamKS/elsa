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
