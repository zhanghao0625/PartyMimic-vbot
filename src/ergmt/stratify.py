"""Extreme-RGMT §IV-C. Score 10 s clips with the frozen policy and training DR from its checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from partymimic.env import TrackingSim
    from partymimic.motion import MotionLib


FPS = 50  # §IV-C and PartyMimic's resampled MotionLib
CLIP_FRAMES = 10 * FPS
DEFAULT_REPEATS = 20
HEIGHT_LIMIT = 0.2  # m, §VI-A.1
TILT_LIMIT = 0.6


def segments(motion: MotionLib) -> list[dict]:
    """Source-relative, disjoint frame ranges in MotionLib order (§IV-C)."""
    clips = []
    for name, length in zip(motion.names, motion.clip_len.tolist(), strict=True):
        if length < 2:
            raise ValueError(f"{name}: a clip needs at least two frames")
        start = 0
        # [UNSPECIFIED] Keep a short tail. A lone frame joins the preceding clip,
        # so that 501 frames give exactly 500 transitions instead of a zero-step tail.
        while length - start > CLIP_FRAMES + 1:
            clips.append(dict(source=name, start=start, frames=CLIP_FRAMES))
            start += CLIP_FRAMES
        clips.append(dict(source=name, start=start, frames=length - start))
    if not clips:
        raise ValueError("empty motion library")
    return clips


def _install_clips(motion: MotionLib, clips: list[dict]) -> None:
    """Reindex existing frames. Every split falls on a PartyMimic one-second bin boundary."""
    motion.names = [f"{c['source']}@{c['start']}" for c in clips]
    motion.clip_len = torch.tensor([c["frames"] for c in clips], device=motion.device)
    stop = motion.clip_len.cumsum(0)
    motion.clip_start = stop - motion.clip_len
    motion.clip_end = stop - 1
    motion.clip_id = torch.repeat_interleave(
        torch.arange(len(clips), device=motion.device), motion.clip_len, output_size=motion.num_frames
    )
    motion.bin_clip = motion.clip_id[motion.bin_start]


def trial_count(data: dict) -> int:
    """Each split requires all of its own trials to succeed for mastery."""
    repeats = data.get("repeats")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("split repeats must be a positive integer")
    return repeats


def trial_blocks(repeats: int, trials_per_seed: int, seed: int = 0) -> list[tuple[int, int]]:
    """Consecutive independent seeds, with a partial final block when needed."""
    if type(trials_per_seed) is not int or trials_per_seed <= 0:
        raise ValueError("trials_per_seed must be a positive integer")
    return [(seed + i, min(trials_per_seed, repeats - offset))
            for i, offset in enumerate(range(0, repeats, trials_per_seed))]


def trials_per_seed(split: dict) -> int:
    """Recover the original single-seed or block schedule from the initial manifest."""
    repeats = trial_count(split)
    seeds = split.get("block_seeds")
    per_seed = split.get("trials_per_seed")
    if per_seed is None:
        if seeds is None:
            return repeats
        # Historical T3 manifests merged equal-sized blocks and recorded their seeds.
        if not seeds or repeats % len(seeds):
            raise ValueError("cannot infer trials per seed from the initial split")
        per_seed = repeats // len(seeds)
    blocks = trial_blocks(repeats, per_seed, split["seed"])
    if seeds is not None and seeds != [seed for seed, _ in blocks]:
        raise ValueError("split block_seeds do not match its trial schedule")
    return per_seed


def validate_refresh_split(data: dict) -> int:
    """Only refresh partitions measured against the same T3 criterion and training DR."""
    if (data.get("version") != 1 or data.get("fps") != FPS or data.get("policy") != "pi"
            or data.get("height_limit") != HEIGHT_LIMIT or data.get("tilt_limit") != TILT_LIMIT
            or data.get("full_dr") is not True or data.get("training_termination", False)):
        raise ValueError("offline refresh needs a 50 Hz T3 split with the evaluation policy and training DR")
    if type(data.get("batch_size")) is not int or data["batch_size"] < 1 or type(data.get("seed")) is not int:
        raise ValueError("offline refresh needs the initial split's batch_size and seed")
    trials_per_seed(data)
    return trial_count(data)


def split_counts(clips: list[dict], data: dict) -> list[int]:
    repeats = trial_count(data)
    records = data.get("clips")
    if not isinstance(records, list) or len(records) != len(clips):
        raise ValueError("split size does not match the motion library")
    counts = []
    for expected, record in zip(clips, records, strict=True):
        if not isinstance(record, dict) or any(record.get(k) != expected[k] for k in ("source", "start", "frames")):
            raise ValueError(f"split does not match the motion library at {expected}")
        successes = record.get("successes")
        if type(successes) is not int or not 0 <= successes <= repeats:
            raise ValueError(f"invalid success count at {expected}")
        counts.append(successes)
    return counts


def load_split(motion: MotionLib, path: str | Path) -> torch.Tensor:
    """Validate the entire partition before mutating motion. Return True for challenging clips."""
    data = json.loads(Path(path).read_text())
    if data.get("version") != 1 or data.get("fps") != FPS:
        raise ValueError("expected a version 1, 50 Hz Extreme-RGMT split")
    clips = segments(motion)
    counts = split_counts(clips, data)
    _install_clips(motion, clips)
    return torch.tensor(counts, device=motion.device) < data["repeats"]


@torch.no_grad()
def evaluate(env: TrackingSim, policy: torch.nn.Module, history: int, goals: int, repeats: int = DEFAULT_REPEATS) -> list[int]:
    """Randomized trials from the first frame (§IV-C), bounded by the simulator batch size."""
    motion = env.motion
    # Group similar durations to reduce padding. Adjacent trials use different simulator
    # worlds, including their startup-only domain randomization, within a batch.
    order = motion.clip_len.argsort(descending=True).repeat_interleave(repeats)
    counts = torch.zeros(len(motion.names), device=env.device, dtype=torch.long)
    ids = torch.arange(env.N, device=env.device)
    for offset in range(0, len(order), env.N):
        batch = order[offset : offset + env.N]
        n = len(batch)
        indices = batch[ids % n]  # last batch padded to the fixed simulation shape
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(ids, motion.clip_start[indices])
        last_start = motion.clip_end[indices] - 1
        hist = None
        for _ in range(int(motion.clip_len[batch[0]]) - 1):
            obs = env.observe().unsqueeze(1)
            hist = obs.expand(-1, history, -1) if hist is None else torch.cat((hist[:, 1:], obs), 1)
            env.step(policy(hist, motion.goal(env.f, goals)))
            env.f = torch.minimum(env.f, last_start)
        if not env.done_eval[:n].all():
            raise RuntimeError("stratification trial ended without reaching the final frame or failing")
        counts.index_add_(0, batch, (~env.failed_eval[:n]).long())
        print(f"Trials {offset + n}/{len(order)}", flush=True)
    return counts.tolist()


def score(ck: dict, motion_dir: str, batch_size: int, blocks: list[tuple[int, int]]):
    """Score every canonical clip under the initial split's evaluation protocol."""
    from partymimic import networks
    from partymimic.dr import XiLayout, action_lag, apply_training_dr
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP, RewardCfg
    from partymimic.motion import MotionLib
    from partymimic.robot import get_robot

    device = "cuda:0"
    torch.manual_seed(blocks[0][0])
    cfg = ck["args"]
    if cfg.get("terrain"):
        raise ValueError("stratification currently supports flat-ground motion libraries")
    robot = apply_training_dr(get_robot(cfg["robot"]), cfg)
    kin = Kinematics(robot, device)
    motion = MotionLib.from_dir(motion_dir, robot, kin, device)
    motion.set_interface(cfg.get("interface", "joint"), robot.tracked_bodies, cfg.get("obs_err", "none"))
    clips = segments(motion)
    _install_clips(motion, clips)
    criteria = RewardCfg(term_height=HEIGHT_LIMIT, term_tilt=TILT_LIMIT)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device),
              XiLayout(robot, device).dim, robot.sensing, criteria)
    networks.AMP_DTYPE = torch.bfloat16 if cfg.get("amp") == "bf16" else None
    history, goals = cfg["hist"], cfg["goal_frames"]
    policy = networks.Policy(
        mdp.obs_dim, motion.goal_dim(goals), robot.num_joints, hist=history,
        enc_hidden=tuple(map(int, cfg["enc_hidden"].split(","))),
        dec_hidden=tuple(map(int, cfg["dec_hidden"].split(","))),
        **networks.policy_kwargs(cfg, robot),
    ).to(device)
    policy.load_state_dict(ck["pi"])
    policy.eval()
    sim = make_sim(robot)
    # Match the constraint capacity used for contact-heavy clips in T3.
    sim.njmax = max(sim.njmax, 3072)
    total = torch.zeros(len(clips), dtype=torch.long)
    for block, (seed, repeats) in enumerate(blocks):
        if block:
            torch.manual_seed(seed)
        size = min(batch_size, len(clips) * repeats)
        # A fresh simulation resamples startup-only DR for each seed. The library and policy are shared.
        env = TrackingSim(sim, size, robot, motion, mdp, device, eval_mode=True, randomize=True)
        env.set_act_lag(*action_lag(cfg))
        counts = torch.tensor(evaluate(env, policy, history, goals, repeats), dtype=torch.long)
        if counts.shape != total.shape or ((counts < 0) | (counts > repeats)).any():
            raise RuntimeError(f"incomplete or invalid stratification counts for seed {seed}")
        total.add_(counts)
        if len(blocks) > 1:
            print(f"Seed {seed}: {len(clips)} clips, {repeats} trials per clip", flush=True)
        if block + 1 < len(blocks):
            # DomainRandomizer holds a reference back to its simulation.
            del env
            gc.collect()
    return clips, total, robot.name, motion.lazy_fk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--motion_dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=2048, help="maximum simultaneous simulation worlds")
    parser.add_argument("--seed", type=int, default=0, help="first random seed")
    parser.add_argument("--trials-per-seed", type=int,
                        help="use independent successive seeds (e.g. 5 for four 5-trial blocks at 20 repeats)")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                        help="randomized trials per clip (default: %(default)s); all must succeed for mastery")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be a positive integer")
    if args.trials_per_seed is not None and args.trials_per_seed < 1:
        parser.error("--trials-per-seed must be positive")
    if args.out.resolve() == args.ckpt.resolve():
        parser.error("--out must differ from --ckpt")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    blocks = trial_blocks(args.repeats, args.trials_per_seed or args.repeats, args.seed)
    clips, total, robot, lazy_fk = score(ck, args.motion_dir, args.batch_size, blocks)
    counts = total.tolist()
    size = min(args.batch_size, len(clips) * blocks[0][1])
    for clip, successes in zip(clips, counts, strict=True):
        clip["successes"] = successes
    result = dict(version=1, checkpoint=str(args.ckpt.resolve()), iteration=ck["iteration"], policy="pi",
                  robot=robot, seed=args.seed, batch_size=size, fps=FPS, repeats=args.repeats,
                  scoring_args=ck["args"], lazy_fk=lazy_fk,
                  full_dr=True, height_limit=HEIGHT_LIMIT, tilt_limit=TILT_LIMIT, clips=clips)
    if args.trials_per_seed is not None:
        result.update(trials_per_seed=args.trials_per_seed, block_seeds=[seed for seed, _ in blocks])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.out.parent, delete=False) as out:
        json.dump(result, out, ensure_ascii=False)
    Path(out.name).replace(args.out)
    mastered = sum(s == args.repeats for s in counts)
    print(f"Mastered {mastered}, challenging {len(clips) - mastered}. Split saved to {args.out}")


if __name__ == "__main__":
    main()
