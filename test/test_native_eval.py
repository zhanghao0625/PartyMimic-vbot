"""CPU tests for fixed native evaluation cohorts and first-failure handling."""

import unittest
from types import SimpleNamespace

import torch

from tools.ergmt_native_eval import evaluate, select_clips, summarize


class NativeEvaluationTest(unittest.TestCase):
    def test_fixed_cohorts(self):
        clips = [{"source": "a", "start": i * 500, "frames": 500, "successes": min(i, 5)} for i in range(510)]
        split = {"version": 1, "fps": 50, "repeats": 5, "height_limit": 0.2, "clips": clips}
        selected = select_clips(split)
        self.assertEqual(selected[:4], clips[:4])
        self.assertEqual(len({c["start"] for c in selected}), 504)
        self.assertEqual(select_clips(dict(split, clips=clips[::-1])), selected)
        with self.assertRaises(ValueError):
            select_clips(dict(split, clips=clips[:10]))
        with self.assertRaises(ValueError):
            select_clips(dict(split, clips=clips + clips[:1]))

    def test_first_failure_and_padded_batch(self):
        class Simulation:
            N, device = 2, "cpu"
            done_eval = torch.zeros(N, dtype=torch.bool)
            failed_eval = torch.zeros(N, dtype=torch.bool)
            motion = SimpleNamespace(
                clip_start=torch.tensor([0, 4, 6]),
                clip_end=torch.tensor([3, 5, 8]),
                root_p=torch.zeros(9, 3),
                root_R=torch.eye(3).repeat(9, 1, 1),
                bodies=lambda f: (torch.zeros(2, 1, 3),),
                goal=lambda f, k: f,
                kin=SimpleNamespace(forward=lambda p, r: (p[:, None],)),
            )

            def reset(self, ids, frames):
                self.f = frames

            def observe(self):
                return self.f[:, None]

            def step(self, actions):
                if not torch.equal(self.f, actions):
                    raise AssertionError("history mismatch")
                self.f = self.f + 1
                self.failed_eval |= torch.isin(self.f, torch.tensor([2, 8])) & ~self.done_eval
                self.done_eval |= self.failed_eval | torch.isin(self.f, self.motion.clip_end)

            def state(self):
                p = torch.zeros(2, 3)
                p[:, 2] = torch.isin(self.f, torch.tensor([2, 8])) * 0.3
                return p, self.motion.root_R[self.f]

        selected = [
            {"source": str(i), "start": 0, "frames": n, "successes": s}
            for i, (n, s) in enumerate([(4, 0), (2, 3), (3, 5)])
        ]
        rows = evaluate(Simulation(), lambda hist, g: hist[:, -1, 0], 3, 1, selected, [0, 1, 2])
        self.assertEqual([r["steps"] for r in rows], [2, 1, 2])
        self.assertEqual([r["complete"] for r in rows], [0, 1, 0])
        self.assertEqual(rows[-1]["progress"], 1.0)
        self.assertAlmostEqual(rows[0]["root_z_cm"], 15, places=4)
        self.assertEqual(rows[0]["body_local_mm"], 0)
        summary = summarize(rows)
        self.assertEqual(summary["hard"]["complete"], 0.5)
        self.assertEqual(summary["mastered"]["n"], 1)
