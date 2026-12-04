"""Extreme-RGMT §IV-C. Measure the frozen PartyMimic policy on virtual 10 s clips."""

from __future__ import annotations

import argparse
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
REPEATS = 5
MASTERED = 4  # ≥80% successes (§IV-C)
HEIGHT_LIMIT = 0.2  # m, §VI-A.1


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


def load_counts(motion: MotionLib, path: str | Path) -> torch.Tensor:
    """Validate the entire partition before installing clips and returning trial counts."""
    data = json.loads(Path(path).read_text())
    if data.get("version") != 1 or data.get("fps") != FPS or data.get("repeats") != REPEATS:
        raise ValueError("expected a version 1, 50 Hz, five-rollout Extreme-RGMT split")
    clips = segments(motion)
    records = data.get("clips")
    if not isinstance(records, list) or len(records) != len(clips):
        raise ValueError("split size does not match the motion library")
    counts = []
    for expected, record in zip(clips, records):
        if not isinstance(record, dict) or any(record.get(k) != v for k, v in expected.items()):
            raise ValueError(f"split does not match the motion library at {expected}")
        successes = record.get("successes")
        if type(successes) is not int or not 0 <= successes <= REPEATS:
            raise ValueError(f"invalid success count at {expected}")
        counts.append(successes)
    _install_clips(motion, clips)
    return torch.tensor(counts, device=motion.device, dtype=torch.long)


def load_split(motion: MotionLib, path: str | Path) -> torch.Tensor:
    """Return the default challenging mask for consumers of the five-trial split."""
    return load_counts(motion, path) < MASTERED


@torch.no_grad()
def evaluate(env: TrackingSim, policy: torch.nn.Module, history: int, goals: int) -> list[int]:
    """Five randomized trials from the first frame (§IV-C), bounded by the simulator batch size."""
    motion = env.motion
    # Group similar durations to reduce padding. Adjacent trials use different simulator
    # worlds, including their startup-only domain randomization, within a batch.
    order = motion.clip_len.argsort(descending=True).repeat_interleave(REPEATS)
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
        counts.index_add_(0, batch, (~env.failed_eval[:n]).long())
        print(f"Trials {offset + n}/{len(order)}", flush=True)
    return counts.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--motion_dir", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=2048, help="maximum simultaneous simulation worlds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.out.resolve() == args.ckpt.resolve():
        parser.error("--out must differ from --ckpt")

    from partymimic import networks
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP, RewardCfg
    from partymimic.motion import MotionLib
    from partymimic.robot import get_robot

    torch.manual_seed(args.seed)
    device = "cuda:0"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ck["args"]
    if cfg.get("terrain"):
        parser.error("stratification currently supports flat-ground motion libraries")
    robot = get_robot(cfg["robot"])
    kin = Kinematics(robot, device)
    motion = MotionLib.from_dir(args.motion_dir, robot, kin, device)
    motion.set_interface(cfg.get("interface", "joint"), robot.tracked_bodies, cfg.get("obs_err", "none"))
    clips = segments(motion)
    _install_clips(motion, clips)
    # Match PartyMimic evaluate --dr_from self. Use the paper's root-height criterion
    # instead of the default height + tilt criterion. Numerical failures still terminate.
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device),
              XiLayout(robot, device).dim, robot.sensing, RewardCfg(term_height=HEIGHT_LIMIT, term_tilt=float("inf")))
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
    size = min(args.batch_size, len(clips) * REPEATS)
    env = TrackingSim(make_sim(robot), size, robot, motion, mdp, device, eval_mode=True, randomize=True)
    counts = evaluate(env, policy, history, goals)
    for clip, successes in zip(clips, counts, strict=True):
        clip["successes"] = successes
    result = dict(version=1, checkpoint=str(args.ckpt.resolve()), iteration=ck["iteration"], policy="pi",
                  robot=robot.name, seed=args.seed, batch_size=size, fps=FPS, repeats=REPEATS,
                  height_limit=HEIGHT_LIMIT, clips=clips)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.out.parent, delete=False) as out:
        json.dump(result, out, ensure_ascii=False)
    Path(out.name).replace(args.out)
    mastered = sum(s >= MASTERED for s in counts)
    print(f"Mastered {mastered}, challenging {len(clips) - mastered}. Split saved to {args.out}")


if __name__ == "__main__":
    main()
