import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from ergmt.stratify import evaluate, load_split, segments


def library(*lengths):
    starts = []
    offset = 0
    for length in lengths:
        starts.extend(range(offset, offset + length, 50))
        offset += length
    bin_start = torch.tensor(starts)
    return SimpleNamespace(
        device="cpu", names=[f"clip{i}" for i in range(len(lengths))],
        clip_len=torch.tensor(lengths), num_frames=offset, bin_start=bin_start,
        frame_bin=torch.searchsorted(bin_start, torch.arange(offset), right=True) - 1,
    )


class StratifyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "split.json"

    def write(self, clips):
        self.path.write_text(json.dumps(dict(version=1, fps=50, repeats=5, clips=clips)))

    def test_segments_and_roles(self):
        motion = library(501, 502, 1001, 40)
        clips = segments(motion)
        self.assertEqual([c["frames"] for c in clips], [501, 500, 2, 500, 501, 40])
        self.assertEqual([c["start"] for c in clips], [0, 0, 500, 0, 500, 0])
        self.write([dict(c, successes=s) for c, s in zip(clips, [5, 4, 3, 2, 1, 0])])
        difficult = load_split(motion, self.path)
        self.assertEqual(difficult.tolist(), [False, False, True, True, True, True])
        self.assertEqual(motion.clip_start.tolist(), [0, 501, 1001, 1003, 1503, 2004])
        self.assertEqual(motion.clip_end.tolist(), [500, 1000, 1002, 1502, 2003, 2043])
        self.assertTrue(torch.equal(motion.bin_clip[motion.frame_bin], motion.clip_id))
        self.assertEqual(len(set(motion.names)), len(clips))

    def test_invalid_manifest_does_not_mutate_library(self):
        motion = library(525)
        clips = [dict(c, successes=4) for c in segments(motion)]
        for invalid in (clips[:-1], clips[::-1], [clips[0], dict(clips[1], frames=24)],
                        [clips[0], dict(clips[1], successes=6)], [clips[0], dict(clips[1], successes=True)]):
            with self.subTest(invalid=invalid):
                self.write(invalid)
                with self.assertRaises(ValueError):
                    load_split(motion, self.path)
                self.assertEqual(motion.names, ["clip0"])
                self.assertEqual(motion.clip_len.tolist(), [525])

    def test_batched_evaluation(self):
        motion = library(2, 4, 3)
        self.write([dict(c, successes=0) for c in segments(motion)])
        load_split(motion, self.path)

        class Simulation:
            # Four worlds force a partial last batch and split trials across resets.
            N = 4
            device = "cpu"
            done_eval = torch.zeros(N, dtype=torch.bool)
            failed_eval = torch.zeros(N, dtype=torch.bool)

            def reset(self, ids, frames):
                self.f = frames.clone()
                self.end = self.motion.clip_end[self.motion.clip_id[frames]]

            def observe(self):
                return self.f[:, None]

            def step(self, actions):
                if (self.f >= self.end).any() or not torch.equal(actions, self.f):
                    raise AssertionError("invalid frame or history")
                # The shortest clip is last in the sorted batches. All its trials
                # succeed, so accidentally counting padded trials would exceed five.
                self.failed_eval |= self.motion.clip_id[self.f] == 2
                self.f += 1
                self.done_eval |= self.f == self.end

        motion.goal = lambda f, goals: f
        env = Simulation()
        env.motion = motion
        counts = evaluate(env, lambda history, goal: history[:, -1, 0], history=3, goals=1)
        self.assertEqual(counts, [5, 5, 0])
