"""CPU regression tests for Extreme-RGMT environment roles and Eq. 20."""

import unittest
from types import SimpleNamespace

import torch

from ergmt.sampler import RoleSampler


def motion_library():
    # 101, 2 and 53 frames. Bin 2 contains a single terminal frame.
    starts = torch.tensor([0, 50, 100, 101, 103, 153])
    return SimpleNamespace(
        clip_start=torch.tensor([0, 101, 103]),
        clip_end=torch.tensor([100, 102, 155]),
        clip_len=torch.tensor([101, 2, 53]),
        bin_start=starts,
        bin_clip=torch.tensor([0, 0, 0, 1, 2, 2]),
        frame_bin=torch.searchsorted(starts, torch.arange(156), right=True) - 1,
    )


class TestRoleSampler(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.motion = motion_library()
        self.challenging = torch.tensor([True, False, False])
        self.failures = torch.zeros(6)

    def test_partial_resets_preserve_roles_and_bin_ids(self):
        sampler = RoleSampler(self.motion, self.challenging, 4096, True)
        self.assertEqual(sampler.n_acq, 3277)
        ids = torch.tensor([4095, 3276, 3277, 0, 34])
        frames, bins = sampler.sample(ids, self.failures)
        self.assertTrue(torch.equal(frames < 100, ids < sampler.n_acq))
        self.assertTrue(torch.equal(bins, self.motion.frame_bin[frames]))
        self.assertTrue((frames < self.motion.clip_end[self.motion.bin_clip[bins]]).all())
        self.assertEqual(sampler.sample(ids[:0], self.failures)[0].numel(), 0)

    def test_stratification_only_and_clipped_failure_probabilities(self):
        sampler = RoleSampler(self.motion, self.challenging, 128, False)
        self.assertEqual(sampler.n_acq, 128)
        self.assertEqual(sampler.num_bins, 2)
        torch.testing.assert_close(sampler.difficulty(self.failures), torch.tensor([1., 1., 0., 0., 0., 0.]))
        failures = torch.tensor([-1., 2., 1., 1., 1., 1.])
        expected = torch.tensor([0.1, 2.1, 0., 0., 0., 0.]) / 1.1
        torch.testing.assert_close(sampler.difficulty(failures), expected)
        frames, bins = sampler.sample(torch.arange(128), failures)
        self.assertTrue((frames < 100).all())
        self.assertTrue((bins == 1).float().mean() > 0.75)

    def test_uniform_mastered_clips_despite_unequal_lengths(self):
        sampler = RoleSampler(self.motion, self.challenging, 8192, True)
        frames, bins = sampler.sample(torch.arange(sampler.n_acq, 8192), self.failures)
        self.assertTrue((self.motion.bin_clip[bins] != 0).all())
        self.assertAlmostEqual((frames == 101).float().mean().item(), 0.5, delta=0.05)
        self.assertTrue((frames < 155).all())
        self.assertTrue((frames != 102).all())

    def test_refresh_updates_captured_role_tensors_and_both_reset_distributions(self):
        hard = torch.tensor([False, False, True])
        sampler = RoleSampler(self.motion, self.challenging, 2048, True, refreshable=True)
        captured = (sampler.acquisition, sampler.active, sampler.num_bins, sampler.mastered_weights)
        sampler.update_split(hard, horizon=32)
        for original, current in zip(captured, (sampler.acquisition, sampler.active, sampler.num_bins,
                                               sampler.mastered_weights)):
            self.assertEqual(original.data_ptr(), current.data_ptr())
        self.assertEqual(sampler.active.tolist(), [False, False, False, False, True, True])
        self.assertEqual(sampler.mastered_weights.tolist(), [1., 1., 0.])
        frames, _ = sampler.sample(torch.arange(2048), self.failures)
        self.assertTrue((frames[:sampler.n_acq] >= 103).all())
        self.assertEqual(set(self.motion.bin_clip[self.motion.frame_bin[frames[sampler.n_acq:]]].tolist()), {0, 1})
        for mask, error in ((torch.tensor([False, True, False]), "horizon"),
                            (torch.ones(3, dtype=torch.bool), "mastered"),
                            (torch.tensor([True]), "boolean")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                sampler.update_split(mask, horizon=32)
            self.assertTrue(torch.equal(sampler.acquisition, hard))

    def test_refresh_without_pace_allows_all_usable_clips_in_acquisition(self):
        sampler = RoleSampler(self.motion, self.challenging, 4, False, refreshable=True)
        sampler.update_split(torch.ones(3, dtype=torch.bool), horizon=32)
        self.assertEqual(int(sampler.num_bins), 5)
        self.assertIsNone(sampler.mastered_weights)

    def test_unstratified_roles_share_full_library(self):
        for pace in (True, False):
            with self.subTest(pace=pace):
                sampler = RoleSampler(self.motion, None, 4096, pace)
                self.assertEqual(sampler.num_bins, 5)
                frames, bins = sampler.sample(torch.arange(4096), self.failures)
                clips = self.motion.bin_clip[bins]
                self.assertEqual(set(clips[:sampler.n_acq].tolist()), {0, 1, 2})
                if pace:
                    self.assertEqual(set(clips[sampler.n_acq:].tolist()), {0, 1, 2})
                self.assertTrue(torch.equal(self.motion.frame_bin[frames], bins))
                self.assertTrue((frames < self.motion.clip_end[clips]).all())

    def test_successful_bin_exit_counts_and_consolidation_is_excluded(self):
        sampler = RoleSampler(self.motion, None, 5, True)
        bins, exits = sampler.exits(torch.tensor([0, 49, 55, 99, 101]), torch.tensor([0, 0, 1, 1, 1]))
        self.assertEqual(bins.tolist(), [0, 0, 1, 1])
        self.assertEqual(exits.tolist(), [0, 1, 1, 1])

    def test_two_worlds_keep_one_consolidation_world(self):
        sampler = RoleSampler(self.motion, self.challenging, 2, True)
        self.assertEqual(sampler.n_acq, 1)

    def test_reject_unusable_groups(self):
        with self.assertRaisesRegex(ValueError, "mastered"):
            RoleSampler(self.motion, torch.ones(3, dtype=torch.bool), 8, True)
        with self.assertRaisesRegex(ValueError, "acquisition"):
            RoleSampler(self.motion, torch.zeros(3, dtype=torch.bool), 8, True)
        with self.assertRaisesRegex(ValueError, "two environments"):
            RoleSampler(self.motion, None, 1, True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            RoleSampler(self.motion, torch.zeros(2, dtype=torch.bool), 8, False)


if __name__ == "__main__":
    unittest.main()
