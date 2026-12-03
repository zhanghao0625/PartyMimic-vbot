"""Extreme-RGMT §V.B on short, hand-checkable rollout fragments."""

import unittest

import torch

from ergmt.star import gae, select_pool


class StarTest(unittest.TestCase):
    def test_gae_stops_at_done_and_bootstraps_unfinished_trajectory(self):
        reward = torch.tensor([[1.0], [2.0], [3.0]])
        done = torch.tensor([[False], [True], [False]])
        values = torch.tensor([[1.0], [2.0], [10.0], [8.0]], requires_grad=True)
        adv = gae(reward, done, values, gamma=0.5, lam=0.75)
        torch.testing.assert_close(adv, torch.tensor([[1.0], [0.0], [-3.0]]))
        self.assertFalse(adv.requires_grad)
        adv = gae(reward, done, torch.zeros_like(values), gamma=0.5, lam=0.75)
        torch.testing.assert_close(adv, torch.tensor([[1.75], [2.0], [3.0]]))

    def test_separate_normalization_and_empty_pool(self):
        raw = torch.tensor([[1.0, 10.0], [3.0, 20.0]])
        bins = torch.tensor([[0, 1], [0, 1]])
        done = torch.zeros_like(bins, dtype=torch.bool)
        weight, norm = select_pool(raw, bins, done, torch.tensor([1.0, 1.5]), valid=done)
        torch.testing.assert_close(norm, torch.tensor([[-1.0, -1.0], [1.0, 1.0]]))
        self.assertEqual(weight.sum().item(), 0.0)
        weight, norm = select_pool(raw, bins, done, torch.ones(2), valid=~done)
        self.assertEqual(weight.sum().item(), 0.0)
        torch.testing.assert_close(norm, (raw - raw.mean()) / raw.std(unbiased=False))

    def test_terminal_boundary_ranking_and_whole_fragment_weight(self):
        # Bin 0 selects the first fragment, bin 1 the second. Their mean
        # difficulties are (2 + 0.5)/2 and (3 + 0.5)/2 even with a masked tail.
        raw = torch.tensor([[6.0], [1.0], [5.0], [7.0], [-1.0], [0.0]])
        bins = torch.tensor([[0], [2], [1], [2], [0], [1]])
        done = torch.tensor([[False], [True], [False], [True], [False], [False]])
        valid = torch.ones_like(done)
        valid[3] = False
        weight, _ = select_pool(raw, bins, done, torch.tensor([2.0, 3.0, 0.5]), valid)
        torch.testing.assert_close(weight[:, 0], torch.tensor([5, 5, 7, 0, 0, 0]) / 17)

    def test_same_bin_uses_mean_and_multiple_wins_count_once(self):
        # Env 0 has the best single transition in bin 0, but mean 3 loses
        # to env 1's mean 4. Env 1 also wins bin 1. Env 2 wins bin 2.
        raw = torch.tensor([[9.0, 4.0, -3.0], [-3.0, 2.0, 1.0], [1.0, 0.0, 0.0]])
        bins = torch.tensor([[0, 0, 2], [0, 1, 1], [1, 3, 3]])
        done = torch.zeros_like(bins, dtype=torch.bool)
        weight, _ = select_pool(raw, bins, done, torch.tensor([2.0, 2.0, 2.0, 0.5]), ~done)
        torch.testing.assert_close(weight, torch.tensor([[0.0, 1 / 6, 1 / 6]]).expand_as(raw))

    def test_top_five_percent_rounds_up_with_no_easy_group(self):
        raw = torch.arange(21.0).view(1, -1)
        bins = torch.zeros_like(raw, dtype=torch.long)
        done = torch.ones_like(bins, dtype=torch.bool)
        weight, norm = select_pool(raw, bins, done, torch.tensor([2.0]), done)
        self.assertEqual(weight.nonzero().tolist(), [[0, 19], [0, 20]])
        torch.testing.assert_close(weight[0, -2:], torch.tensor([0.5, 0.5]))
        self.assertTrue(torch.isfinite(norm).all())

    def test_legal_start_mask_does_not_change_ranking(self):
        raw = torch.tensor([[4.0, 1.0, 0.0]])
        bins = torch.tensor([[0, 0, 1]])
        done = torch.ones_like(bins, dtype=torch.bool)
        valid = torch.tensor([[False, True, True]])
        weight, norm = select_pool(raw, bins, done, torch.tensor([1.5, 0.5]), valid)
        torch.testing.assert_close(weight, torch.zeros_like(raw))
        torch.testing.assert_close(norm, torch.tensor([[1.0, -1.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
