"""CPU checks for the three switches, learner sampling and checkpoint semantics."""

import argparse
import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ergmt.pace import Pace
from ergmt.sampler import RoleSampler
from ergmt.stage import Stage, add_arguments, entering_stage, iteration_target, validate


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)
        self.register_buffer("scale", torch.ones(1))

    def forward(self, obs, goal):
        return self.linear(obs + goal) * self.scale


class Replay:
    def __init__(self):
        self.N, self.T, self.ptr, self.size = 5, 32, 29, 29
        self.data = {key: torch.zeros(32, 5) for key in ("s", "s1", "a", "a_prev", "xi")}
        self.data.update(f=torch.zeros(32, 5, dtype=torch.long), done=torch.zeros(32, 5, dtype=torch.bool),
                         ep_step=torch.full((32, 5), 10))
        self.data["f"][:, 0] = 1
        self.data["f"][:, 4] = 90

    def _row(self, age):
        return (age + self.ptr - self.size) % self.T


class StageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.actor = Actor()
        self.args = SimpleNamespace(num_envs=5, pi_batch=32, star=True, pace=True, split=None,
                                    split_refresh_interval=None, local_term=None, horizon=4, gamma=0.99, lam=0.95)
        self.roles = SimpleNamespace(n_acq=4, difficulty=lambda _: torch.tensor([0.5, 1.5]))
        self.motion = SimpleNamespace(clip_id=torch.zeros(100, dtype=torch.long),
                                      clip_end=torch.tensor([99]), frame_bin=torch.arange(100))
        self.buf = Replay()

    def test_checkpoint_transitions(self):
        native = {"args": {"pace": False}}
        saved = {"ergmt": {"signature": {}}}
        self.assertFalse(entering_stage(native, False))
        self.assertTrue(entering_stage(native, True))
        self.assertFalse(entering_stage(saved, True))
        with self.assertRaisesRegex(ValueError, "stage settings"):
            entering_stage(saved, False)
        for flag in ("ergmt", "stratify", "pace", "star"):
            with self.assertRaisesRegex(ValueError, "missing stage state"):
                entering_stage({"args": {flag: True}}, True)

    def test_stage_iteration_targets(self):
        self.assertEqual(iteration_target(None, 0, False), 12000)
        self.assertEqual(iteration_target(None, 4000, False), 12000)
        self.assertEqual(iteration_target(None, 0, True), 12000)
        self.assertEqual(iteration_target(None, 12000, True), 24000)
        self.assertEqual(iteration_target(24000, 18000, True), 24000)
        with self.assertRaisesRegex(ValueError, "must exceed"):
            iteration_target(12000, 12000, True)

    def test_all_switch_combinations_and_invalid_configuration(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        parser.set_defaults(init="last.pt", resume=None, terrain=False, reset_alloc="none", start_alloc="none",
                            warmup_steps=64, buffer_steps=1000)
        for split, pace, star in itertools.product([False, True], repeat=3):
            flags = ["--stratify", "--split", "partition.json"] if split else []
            flags += ["--pace"] if pace else []
            flags += ["--star"] if star else []
            args = parser.parse_args(flags)
            self.assertEqual((args.stratify, args.pace, args.star), (split, pace, star))
            self.assertEqual(validate(args), any((split, pace, star)))
        self.assertTrue(validate(parser.parse_args(["--ergmt"])))
        with self.assertRaises(ValueError):
            validate(parser.parse_args(["--stratify"]))
        with self.assertRaises(ValueError):
            validate(parser.parse_args(["--split", "stale.json"]))
        for flags in (["--split-refresh-interval", "3000"],
                      ["--stratify", "--split", "partition.json", "--split-refresh-interval", "0"],
                      ["--local-term", "0.45"], ["--ergmt", "--local-term", "inf"],
                      ["--ergmt", "--local-term", "nan"], ["--ergmt", "--local-term", "0"]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                validate(parser.parse_args(flags))
        self.assertTrue(validate(parser.parse_args(["--ergmt", "--local-term", "0.45"])))
        parser.set_defaults(init=None)
        with self.assertRaises(ValueError):
            validate(parser.parse_args(["--pace"]))

    def test_pace_frozen_target_gradient_and_reduction(self):
        pace = Pace(self.actor)
        x = torch.zeros(4, 3)
        self.assertEqual(pace.penalty(self.actor, x, x).item(), 0)
        with torch.no_grad():
            self.actor.linear.bias.add_(1.0)
        loss = pace.penalty(self.actor, x, x)
        self.assertAlmostEqual(loss.item(), 0.6, places=5)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in pace.reference.parameters()))
        self.assertTrue(torch.allclose(self.actor.linear.bias.grad, torch.full((2,), 0.6)))
        self.assertFalse(pace.reference.training)
        self.actor.scale.zero_()
        self.assertEqual(pace.reference.scale.item(), 1)

    def test_resume_checks_role_settings(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args.split = Path(tmp.name) / "split.json"
        self.args.split.write_text('{"repeats": 5}')
        state = Stage(self.args, self.roles, self.actor, None).state_dict()
        settings = state["signature"]
        self.assertEqual(settings["acq_fraction"], 0.8)
        self.assertEqual((settings["hard_max"], settings["mastered_min"]), (4, 5))
        restored = Stage(self.args, self.roles, self.actor, state)
        self.assertEqual(restored.signature, settings)
        incomplete = settings.copy()
        del incomplete["acq_fraction"]
        with self.assertRaisesRegex(ValueError, "role settings"):
            Stage(self.args, self.roles, self.actor, {**state, "signature": incomplete})
        for change in ({"acq_fraction": 0.6}, {"acq_fraction": 0.7}, {"hard_max": 3}, {"mastered_min": 4}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "role settings"):
                Stage(self.args, self.roles, self.actor, {**state, "signature": settings | change})

    def test_weight_and_resume(self):
        stage = Stage(self.args, self.roles, self.actor, None)
        pace = stage.pace
        pace.update_ratio(torch.zeros(5, dtype=torch.bool), 4)
        self.assertAlmostEqual(float(pace.rho), 0.6, places=6)
        pace.update_ratio(torch.ones(5, dtype=torch.bool), 4)
        self.assertAlmostEqual(float(pace.rho), 0.602, places=6)
        self.assertAlmostEqual(float(pace.weight), 0.31, places=5)
        state = copy.deepcopy(stage.state_dict())
        other = Stage(self.args, self.roles, Actor(), state)
        self.assertTrue(torch.equal(other.pace.reference.linear.weight, self.actor.linear.weight))
        self.assertTrue(torch.equal(other.pace.rho, pace.rho))
        pace.rho.fill_(0.9)
        self.assertEqual(float(pace.weight), 1)
        with self.assertRaisesRegex(ValueError, "missing PACE reference"):
            Stage(self.args, self.roles, self.actor, {**state, "pace": None})
        self.args.star = False
        with self.assertRaises(ValueError):
            Stage(self.args, self.roles, self.actor, state)

    def test_refresh_schedule_partition_and_anchor_survive_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.args.split = Path(tmp) / "split.json"
            self.args.split.write_text(json.dumps(dict(version=1, fps=50, repeats=20, policy="pi", full_dr=True, seed=0, batch_size=128,
                                                       height_limit=0.20, tilt_limit=0.6)))
            self.args.split_refresh_interval = 3000
            self.args.local_term = 0.45
            motion = SimpleNamespace(clip_start=torch.tensor([0, 10]), clip_end=torch.tensor([9, 19]),
                                     bin_start=torch.tensor([0, 10]), bin_clip=torch.arange(2),
                                     clip_len=torch.tensor([10, 10]))
            initial = torch.tensor([True, False])
            changed = ~initial

            def make(state, start):
                roles = RoleSampler(motion, initial, 5, True, refreshable=True)
                return Stage(self.args, roles, Actor(), state, start_it=start)

            stage = make(None, 12000)
            self.assertEqual([i for i in range(12000, 24001) if stage.refresh_due(i)], [15000, 18000, 21000])
            ref = stage.pace.reference.linear.weight.clone()
            stage.pool, stage.priority_count = object(), 3
            stage.apply_refresh(changed, 15000)
            self.assertIsNone(stage.pool)
            self.assertEqual(stage.priority_count, 0)
            saved = stage.state_dict()
            restored = make(saved, 17000)
            self.assertTrue(torch.equal(restored.roles.acquisition, changed))
            self.assertTrue(torch.equal(restored.pace.reference.linear.weight, ref))
            with self.assertRaisesRegex(ValueError, "no split refresh"):
                restored.apply_refresh(initial, 15000)
            restored.apply_refresh(initial, 18000)
            self.assertTrue(torch.equal(saved["partition"]["challenging"], changed))
            self.assertTrue(restored.refresh_due(21000))
            self.assertFalse(restored.refresh_due(24000))
            self.args.local_term = None
            with self.assertRaisesRegex(ValueError, "settings"):
                make(saved, 17000)

    def test_acquisition_excludes_consolidation_and_short_tails(self):
        self.args.star = False
        stage = Stage(self.args, self.roles, self.actor, None)
        self.buf.data["f"][:, :4] = 97
        self.buf.data["f"][0, 3] = 50
        stage.prepare(self.buf, self.motion, self.buf.size)
        self.assertTrue((stage.env == 3).all())
        self.assertTrue((stage.age == 0).all())
        self.buf.data["f"][0, 3] = 97
        with self.assertRaisesRegex(RuntimeError, "no legal"):
            stage.prepare(self.buf, self.motion, self.buf.size)

    def test_star_replay_wrap_refresh_and_empty_pool(self):
        stage = Stage(self.args, self.roles, self.actor, None)
        scored = []

        def score(data):
            scored.append(data["f"])
            return torch.ones(24, 4), torch.zeros(25, 4)

        for added in (0, 4, 3, 2):
            self.buf.ptr = (self.buf.ptr + added) % self.buf.T
            self.buf.size = min(self.buf.T, self.buf.size + added)
            stage.prepare(self.buf, self.motion, added, self.roles, None, score)
            self.assertEqual(stage.priority_count, 8)
            self.assertTrue((stage.env[-8:] == 0).all())
            self.assertTrue((stage.env < 4).all())
            self.assertTrue(((stage.age >= 0) & (stage.age < self.buf.size)).all())
            self.assertTrue(torch.isfinite(stage.adv).all())
        self.assertEqual(len(scored), 2)
        rho = stage.pace.rho.clone()
        stage.prepare(self.buf, self.motion, 0, self.roles, None, score)
        self.assertTrue(torch.equal(rho, stage.pace.rho))
        self.assertEqual(len(scored), 2)
        self.roles.difficulty = lambda _: torch.ones(2)
        stage = Stage(self.args, self.roles, self.actor, None)
        stage.prepare(self.buf, self.motion, added, self.roles, None, score)
        self.assertEqual(stage.priority_count, 0)
        self.assertTrue((stage.env < 4).all())
