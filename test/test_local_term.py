"""Single-frame local termination in real and imagined Stage II rollouts."""

import unittest
from types import SimpleNamespace

import torch

from partymimic.env import local_termination
from partymimic.mdp import MDP, RewardCfg


class LocalTermTest(unittest.TestCase):
    def test_real_strict_boundary_and_overlapping_causes(self):
        error = torch.tensor([.45, .46, .46, .46, .46, .0])
        native = torch.tensor([False, False, True, False, True, True])
        timeout = torch.tensor([False, False, False, True, False, False])
        bad = torch.tensor([False, False, False, False, True, False])
        term, counts = local_termination(error, .45, native, timeout, bad)
        self.assertEqual(term.tolist(), [False, True, True, True, True, True])
        self.assertEqual(counts.tolist(), [3, 1, 5])

    def test_relative_mean_distance_and_imagined_survival(self):
        # Identical poses seen at different root positions and headings. Move one
        # of 14 tracked points by 14*d so the expected mean Euclidean error is d.
        d = torch.tensor([0., .40, .45, .50], requires_grad=True)
        batch = len(d)
        root = torch.tensor([2., -4., 1.]).expand(batch, -1)
        ref_root = torch.tensor([3., 1., .9]).expand_as(root)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).expand(batch, -1, -1)
        identity = torch.eye(3).expand_as(rotation)
        reference = torch.arange(42).reshape(14, 3) / 40
        observed = (reference @ rotation.transpose(-1, -2)) + root[:, None]
        observed[:, 1, 0] += 14 * d
        ref_bodies = reference + ref_root[:, None]
        velocity = torch.zeros_like(observed)
        rot = identity[:, None].expand(-1, 14, -1, -1)
        q = torch.zeros(batch, 29)
        state = (root, rotation, torch.zeros_like(root), torch.zeros_like(root), q, q)
        frames = torch.arange(batch)

        mdp = MDP.__new__(MDP)
        mdp.kin = SimpleNamespace(forward=lambda *args: (observed, rot, velocity, velocity))
        mdp.motion = SimpleNamespace(root_p=ref_root, root_R=identity,
                                     bodies=lambda f: (ref_bodies, rot, velocity, velocity))
        mdp.soft_lo, mdp.soft_hi = -torch.ones(29), torch.ones(29)
        mdp.cfg = RewardCfg()
        base_reward, base_info = mdp.reward(state, frames, q, q, terms=True)
        self.assertNotIn("local_error", base_info)
        base_done = mdp.soft_termination(state, frames)

        mdp.cfg = RewardCfg(local_term=.45)
        reward, info = mdp.reward(state, frames, q, q, terms=True)
        self.assertTrue(torch.equal(base_reward, reward))
        error = info["local_error"]
        torch.testing.assert_close(error, d, atol=2e-7, rtol=1e-6)
        done = mdp.soft_termination(state, frames, local_error=error)
        torch.testing.assert_close(1 - done, (1 - base_done) * (1 - torch.sigmoid((d - .45) / .02)))
        done.sum().backward()
        self.assertTrue(torch.isfinite(d.grad).all())
        self.assertGreater(d.grad[2].item(), 0.)
