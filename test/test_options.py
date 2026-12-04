"""Exercise the ablation controls without loading a simulator."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from ergmt.stage import Stage, add_arguments, make_roles, signature, validate
from ergmt.stratify import segments


class AblationOptions(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_arguments(self.parser)
        self.parser.set_defaults(
            init="base.pt",
            resume=None,
            terrain=False,
            reset_alloc="none",
            start_alloc="none",
            warmup_steps=64,
            buffer_steps=1000,
            num_envs=4096,
            pi_batch=2048,
            horizon=32,
            gamma=0.99,
            lam=0.95,
        )

    def args(self, *flags):
        args = self.parser.parse_args(flags)
        validate(args)
        return args

    def test_invalid_combinations(self):
        for flags in (
            "--pace_weight 0",
            "--star_ratio 0",
            "--hard_min 1",
            "--pace --pace_weight nan",
            "--pace --pace_weight -0.1",
            "--pace --acq_fraction 1",
            "--pace --pace_batch 0",
            "--star --star_top 0",
            "--star --star_ratio 1.1",
            "--star --star_ratio -1",
            "--stratify --split x --hard_max 4",
            "--stratify --split x --hard_min 4",
            "--stratify --split x --mastered_min 6",
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.args(*flags.split())

    def test_selection_gaps_and_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            for lo, hi, con in [(0, 0, 4), (0, 1, 4), (0, 2, 4), (0, 2, 3), (0, 4, 5), (1, 3, 4), (2, 3, 4), (3, 3, 4)]:
                with self.subTest(lo=lo, hi=hi, con=con):
                    motion = SimpleNamespace(
                        names=list("abcdef"),
                        device="cpu",
                        clip_len=torch.full((6,), 50),
                        num_frames=300,
                        bin_start=torch.arange(0, 300, 50),
                        frame_bin=torch.arange(300) // 50,
                    )
                    clips = [dict(clip, successes=i) for i, clip in enumerate(segments(motion))]
                    path.write_text(json.dumps({"version": 1, "fps": 50, "repeats": 5, "clips": clips}))
                    args = self.args(
                        "--pace",
                        "--stratify",
                        "--split",
                        str(path),
                        "--hard_min",
                        str(lo),
                        "--hard_max",
                        str(hi),
                        "--mastered_min",
                        str(con),
                        "--acq_fraction",
                        "0.2",
                    )
                    roles = make_roles(args, motion)
                    self.assertEqual(roles.n_acq, 819)
                    frames, _ = roles.sample(torch.arange(4096), torch.zeros(6))
                    ids = motion.clip_id[frames]
                    self.assertEqual(set(ids[:819].tolist()), set(range(lo, hi + 1)))
                    self.assertEqual(set(ids[819:].tolist()), set(range(con, 6)))

    def test_fixed_pace_loss_and_batch_with_resume(self):
        actor = torch.nn.Linear(2, 2)
        roles = SimpleNamespace(n_acq=819)
        for weight in (0.0, 0.5, 1.0):
            args = self.args("--pace", "--pace_weight", str(weight), "--acq_fraction", "0.2", "--pace_batch", "512")
            stage = Stage(args, roles, actor, None)
            self.assertEqual(stage.pace_batch, 512)
            stage.pace.update_ratio(torch.ones(4096, dtype=torch.bool), roles.n_acq)
            self.assertEqual(float(stage.pace.weight), weight)
            state = stage.state_dict()
            self.assertEqual(float(Stage(args, roles, actor, state).pace.weight), weight)
            args.pace_weight = None
            with self.assertRaisesRegex(ValueError, "resume"):
                Stage(args, roles, actor, state)
        self.assertEqual(signature(self.args("--pace")), {"pace": True, "star": False, "num_envs": 4096, "split": None})

    def test_star_ratio_zero_keeps_sil_and_stats(self):
        n = 20
        done = torch.ones((2, n), dtype=torch.bool)
        data = {k: torch.zeros(2, n, dtype=torch.long) for k in ("s", "s1", "a", "a_prev", "xi", "f")}
        buf = SimpleNamespace(size=2, ptr=0, T=2, data=dict(data, done=done))
        motion = SimpleNamespace(clip_id=torch.tensor([0]), frame_bin=torch.tensor([0]), clip_end=torch.tensor([99]))
        roles = SimpleNamespace(n_acq=n, difficulty=lambda _: torch.tensor([2.0]))
        actor = torch.nn.Linear(1, 1)

        def evaluate(_):
            return torch.arange(2 * n).view(2, n).float(), torch.zeros(3, n)

        for ratio, expected in [(0, 0), (0.1, 204), (0.5, 1024)]:
            args = self.args("--star", "--star_top", "0.25", "--star_ratio", str(ratio))
            stage = Stage(args, roles, actor, None)
            before = stage.metrics()
            stage.prepare(buf, motion, 2, roles, None, evaluate)
            metrics = stage.metrics()
            self.assertEqual(before.keys(), metrics.keys())
            self.assertEqual(metrics["star_starts"], expected)
            self.assertEqual(metrics["star_candidates"], 40)
            self.assertEqual(metrics["star_retained"], 10)
            self.assertEqual(metrics["star_pool_size"], 10)
            self.assertEqual(metrics["star_retention"], 0.25)
            self.assertTrue((stage.adv > 0).any())
            if expected:
                self.assertTrue((stage.env[-expected:] >= 10).all())

            # A later window with no difficult bins must not report stale pool statistics.
            easy = SimpleNamespace(n_acq=n, difficulty=lambda _: torch.tensor([1.0]))
            stage.prepare(buf, motion, 2, easy, None, evaluate)
            self.assertEqual(stage.metrics(), before)
