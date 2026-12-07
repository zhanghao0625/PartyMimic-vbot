import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from ergmt.reclassify import refresh_counts
from ergmt.stratify import trials_per_seed, validate_refresh_split


class RefreshTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "stage1.pt"
        self.args = argparse.Namespace(log_dir=tmp.name, split=str(self.root / "split.json"),
                                       robot="g1mj", act_lag="0,0", dr_kp="0.2,4.0")
        self.config = dict(robot="g1mj", act_lag="1,4", dr_kp="0.9,1.1")
        self.policy = {"weight": torch.tensor([3.0], requires_grad=True)}
        self.clips = [dict(source="long", start=0, frames=500, successes=20),
                      dict(source="long", start=500, frames=10, successes=0),
                      dict(source="short", start=0, frames=25, successes=16)]
        self.split = dict(version=1, fps=50, height_limit=0.2, tilt_limit=0.6, policy="pi",
                          checkpoint=str(self.base), robot="g1mj", full_dr=True, iteration=12000,
                          seed=0, repeats=20, batch_size=8, clips=self.clips)
        self.directory = self.root / "refresh_15000"

    def run_worker(self, worker):
        Path(self.args.split).write_text(json.dumps(self.split))
        with patch("ergmt.reclassify.subprocess.run", side_effect=worker):
            return refresh_counts(15000, self.policy, self.args, "train-motions")

    def test_initial_seed_groups(self):
        self.assertEqual(trials_per_seed(self.split), 20)
        self.assertEqual(trials_per_seed(dict(self.split, block_seeds=[0, 1, 2, 3])), 5)
        custom = dict(self.split, repeats=7, seed=8, trials_per_seed=3, block_seeds=[8, 9, 10])
        self.assertEqual(trials_per_seed(custom), 3)
        with self.assertRaises(ValueError):
            trials_per_seed(dict(custom, block_seeds=[8, 7, 10]))

    def test_only_matched_t3_partitions_can_be_refreshed(self):
        self.assertEqual(validate_refresh_split(self.split), 20)
        for edit in (dict(tilt_limit=0.8), dict(height_limit=0.25), dict(full_dr=False),
                     dict(policy="pi_live"), dict(training_termination=True), dict(repeats=0),
                     dict(batch_size=0), dict(seed=None)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_refresh_split(dict(self.split, **edit))

    def test_refresh_scores_current_weights_with_the_initial_scoring_configuration(self):
        expected = torch.tensor([3, 20, 0], dtype=torch.long)
        original = self.split
        cases = [(8, 20, {}), (3, 5, {"block_seeds": [3, 4, 5, 6]}),
                 (7, 6, dict(scoring_args=self.config, lazy_fk=False, trials_per_seed=6, block_seeds=[7, 8, 9, 10]))]
        for first_seed, per_seed, metadata in cases:
            with self.subTest(first_seed=first_seed):
                self.split = dict(original, seed=first_seed, **metadata)
                if "scoring_args" in self.split:
                    self.base.unlink(missing_ok=True)  # Embedded config, independent of the source checkpoint.
                else:
                    torch.save({"iteration": 12000, "args": self.config, "pi": {"weight": torch.tensor([-5.0])}}, self.base)

                def worker(cmd, **kwargs):
                    self.assertEqual(cmd[:4], [sys.executable, "-u", "-m", "ergmt.stratify"])
                    options = dict(zip(cmd[4::2], cmd[5::2], strict=True))
                    self.assertEqual((options["--seed"], options["--repeats"], options["--trials-per-seed"]),
                                     (str(first_seed), "20", str(per_seed)))
                    self.assertEqual((options["--motion_dir"], options["--batch_size"]), ("train-motions", "8"))
                    ck = torch.load(options["--ckpt"], map_location="cpu", weights_only=True)
                    self.assertEqual(set(ck), {"iteration", "args", "pi"})
                    self.assertEqual(ck["args"], self.config)
                    self.assertEqual(ck["iteration"], 15000)
                    self.assertFalse(ck["pi"]["weight"].requires_grad)
                    torch.testing.assert_close(ck["pi"]["weight"], self.policy["weight"])
                    self.assertTrue(kwargs["check"])
                    self.assertEqual(kwargs["env"]["MUJOCO_GL"], "disable")
                    if "lazy_fk" in metadata:
                        self.assertEqual(kwargs["env"]["PM_LAZY_FK"], "0")
                    result = dict(self.split, checkpoint=options["--ckpt"], iteration=15000,
                                  clips=[dict(c, successes=n) for c, n in zip(self.clips, expected.tolist())])
                    Path(options["--out"]).write_text(json.dumps(result))

                with patch.dict(os.environ, {"PM_LAZY_FK": "1", "MUJOCO_GL": "egl"}):
                    torch.testing.assert_close(self.run_worker(worker), expected)
                torch.testing.assert_close(torch.load(self.directory / "counts.pt", weights_only=True), expected)
                self.assertEqual({p.name for p in self.directory.iterdir()}, {"worker.log", "counts.pt"})

    def test_reused_checkpoint_path_with_a_different_iteration_is_rejected(self):
        torch.save({"iteration": 24000, "args": self.config}, self.base)
        with self.assertRaisesRegex(ValueError, "overwritten"):
            self.run_worker(AssertionError("unexpected subprocess"))

    def test_failed_worker_or_changed_clips_preserve_the_last_complete_counts(self):
        self.split.update(scoring_args=self.config)
        self.directory.mkdir()
        previous = torch.tensor([20, 0, 16])
        torch.save(previous, self.directory / "counts.pt")
        invalid = [dict(robot="rp1"), dict(iteration=12000), dict(repeats=21),
                   dict(clips=self.clips[::-1]), dict(clips=self.clips[:-1]),
                   dict(clips=[self.clips[0], dict(self.clips[1], frames=11), self.clips[2]]),
                   dict(clips=[dict(self.clips[0], successes=21), *self.clips[1:]])]
        for change in invalid:
            with self.subTest(change=change):
                def bad_result(cmd, **kwargs):
                    result = dict(self.split, checkpoint=cmd[cmd.index("--ckpt") + 1], iteration=15000)
                    result.update(change)
                    Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(result))

                with self.assertRaises(ValueError):
                    self.run_worker(bad_result)
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_worker(subprocess.CalledProcessError(1, "worker"))
        torch.testing.assert_close(torch.load(self.directory / "counts.pt", weights_only=True), previous)
        self.assertEqual({p.name for p in self.directory.iterdir()}, {"worker.log", "counts.pt"})
