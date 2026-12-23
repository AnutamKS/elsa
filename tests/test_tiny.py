import unittest
import torch

from looped.adapters.tiny import TinyLM
from looped.model_adapter import active_stages, eligible_weights
from looped.masks import feasible_24, project_24, pgd_step
from looped.losses import next_token_nll


class TinyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = TinyLM(depth=3).eval()
        self.tokens = torch.randint(0, 32, (2, 8))

    def test_unroll_and_scope(self):
        m = self.model
        copy = m.unroll()
        torch.testing.assert_close(m(self.tokens), copy(self.tokens))
        plan = m.stage_plan()
        self.assertIs(m.block(plan[1]), m.block(plan[3]))
        self.assertIsNot(copy.block(plan[1]), copy.block(plan[3]))
        self.assertNotEqual(copy.block(plan[1]).qkv.weight.data_ptr(), copy.block(plan[3]).qkv.weight.data_ptr())
        self.assertEqual(len(list(copy.enumerate_physical_layers())), 8)
        self.assertEqual(len(eligible_weights(copy, copy.enumerate_physical_layers())), 3 * len(eligible_weights(m, m.enumerate_physical_layers())))
        self.assertEqual(active_stages(plan, "loop"), tuple(range(1, 7)))
        self.assertEqual(active_stages(plan, "all"), tuple(range(8)))
        torch.testing.assert_close(m(self.tokens), m(self.tokens, lambda s, h: torch.zeros_like(h)))
        changed = m(self.tokens, lambda s, h: torch.randn_like(h) * .1 if s.region == "core" else torch.zeros_like(h))
        self.assertFalse(torch.allclose(m(self.tokens), changed))

    def test_causal_and_depth_one(self):
        changed = self.tokens.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 32
        torch.testing.assert_close(self.model(self.tokens)[:, :-1], self.model(changed)[:, :-1])
        model = TinyLM(depth=1)
        torch.testing.assert_close(model(self.tokens), model.unroll()(self.tokens))
        self.assertEqual(list(model.state_dict()), list(model.unroll().state_dict()))

    def test_projection(self):
        x = torch.tensor([[1., -4., 4., 2., 0., 0., 0., 0.]])
        p, mask = project_24(x)
        self.assertEqual(mask.tolist(), [[False, True, True, False, True, True, False, False]])
        self.assertTrue(feasible_24(p))
        torch.testing.assert_close(project_24(p)[0], p)
        torch.testing.assert_close(project_24(x.expand(2, 3, 8))[0], p.expand(2, 3, 8))
        with self.assertRaises(ValueError):
            project_24(x.T)
        w = torch.nn.Parameter(torch.tensor([[2., 1., 0., 0.]]))
        (w * torch.tensor([[0., 0., -5., 0.]])).sum().backward()
        new_mask = pgd_step(w, 1.)
        self.assertTrue(new_mask[0, 2])
        self.assertTrue(feasible_24(w))

    def test_nll(self):
        logits = self.model(self.tokens)
        valid = torch.ones_like(self.tokens, dtype=torch.bool)
        valid[:, -1] = False
        nll, count = next_token_nll(logits, self.tokens, valid)
        self.assertEqual(count.item(), 12)
        self.assertTrue(torch.isfinite(nll))


if __name__ == "__main__":
    unittest.main()
