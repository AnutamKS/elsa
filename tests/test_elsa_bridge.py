import unittest
import torch

from looped.adapters.tiny import TinyLM
from looped.elsa_bridge import make_optimizer
from looped.losses import next_token_nll
from looped.masks import feasible_24
from lib.utils import projection


class ELSABridgeTests(unittest.TestCase):
    def test_upstream_momentum_projection_differs_from_magnitude(self):
        x = torch.tensor([[4., 3., 2., 1.]])
        importance = torch.tensor([[.01, .01, 10., 10.]])
        magnitude = projection([x], .5, 2, 4)[0]
        weighted = projection([x], .5, 2, 4, [importance])[0]
        torch.testing.assert_close(magnitude, torch.tensor([[4., 3., 0., 0.]]))
        torch.testing.assert_close(weighted, torch.tensor([[0., 0., 2., 1.]]))

    def test_batched_projection_matches_upstream_group_loop(self):
        torch.manual_seed(11)
        x = torch.randn(13, 16)
        importance = torch.rand_like(x)
        metric = importance * x.square()
        reference = x.clone()
        for start in range(0, x.shape[-1], 4):
            indices = metric[:, start:start+4].topk(2, dim=1, largest=False).indices
            reference.scatter_(1, start + indices, 0.)
        torch.testing.assert_close(projection([x], .5, 2, 4, [importance])[0], reference)

    def test_shared_and_unshared_training(self):
        torch.manual_seed(7)
        shared = TinyLM(depth=3)
        tokens = torch.randint(0, 32, (2, 8))
        for model in (shared, shared.unroll()):
            opt, selected = make_optimizer(model, steps=2, projection_mode="momentum")
            for _ in range(2):
                opt.zero_grad()
                nll, count = next_token_nll(model(tokens), tokens)
                (nll / count).backward()
                opt.step()
            self.assertEqual(len(opt.state), len(selected))
            for p in selected.values():
                self.assertTrue(feasible_24(opt.state[p]["split"]))
                self.assertEqual(opt.state[p]["dual"].shape, p.shape)
            opt.final_projection()
            self.assertTrue(all(feasible_24(p) for p in selected.values()))


if __name__ == "__main__":
    unittest.main()
