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
