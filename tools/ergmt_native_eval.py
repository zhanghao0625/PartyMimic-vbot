"""Evaluate the same Stage-I hard clips and 500 mastered clips for every G1 ablation.

Run from the repository with PYTHONPATH=src. First-frame starts, no randomization,
one rollout per clip. Errors include the first failing step and exclude padding.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import fmean

import torch

from ergmt.stratify import (
    FPS,
    HEIGHT_LIMIT,
    MASTERED,
    REPEATS,
    _install_clips,
    segments,
)
from partymimic.rotations import mm3, mv3, yaw_mat


def select_clips(split: dict, mastered_count: int = 500) -> list[dict]:
    """Always use the original 4/5 threshold, regardless of the training switches."""
    if (split["version"], split["fps"], split["repeats"], split["height_limit"]) != (1, FPS, REPEATS, HEIGHT_LIMIT):
        raise ValueError("unexpected stratification protocol")
    clips = sorted(split["clips"], key=lambda c: (c["source"], c["start"]))
    if len({(c["source"], c["start"]) for c in clips}) != len(clips):
        raise ValueError("duplicate clip in split")
    if any(type(c["successes"]) is not int or not 0 <= c["successes"] <= REPEATS for c in clips):
        raise ValueError("invalid successes in split")
    hard = [c for c in clips if c["successes"] < MASTERED]
    mastered = [c for c in clips if c["successes"] >= MASTERED]
    if not hard or not 0 < mastered_count <= len(mastered):
        raise ValueError(f"insufficient evaluation clips: {len(hard)} hard and {len(mastered)} mastered")
    return hard + random.Random(0).sample(mastered, mastered_count)


def step_errors(env):
    motion, f = env.motion, env.f
    state = env.state()
    pos, rot = state[:2]
    offset = pos - motion.root_p[f]
    robot_local = motion.kin.forward(*state)[0] - pos[:, None]
    ref_local = motion.bodies(f)[0] - motion.root_p[f, None]
    yaw = yaw_mat(mm3(rot, motion.root_R[f].transpose(-1, -2)))
    local = (robot_local - mv3(yaw[:, None], ref_local)).norm(dim=-1).mean(-1)
    return torch.stack(
        (offset.norm(dim=-1) * 100, offset[:, :2].norm(dim=-1) * 100, offset[:, 2].abs() * 100, local * 1000), dim=-1
    )


ERRORS = ("root_xyz_cm", "root_xy_cm", "root_z_cm", "body_local_mm")


@torch.no_grad()
def evaluate(env, policy, history: int, goals: int, selected: list[dict], indices: list[int]) -> list[dict]:
    motion = env.motion
    ids = torch.arange(env.N, device=env.device)
    rows = []
    for start in range(0, len(selected), env.N):
        clips = selected[start : start + env.N]
        n = len(clips)
        batch = torch.tensor(indices[start : start + n], device=env.device)[ids % n]
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(ids, motion.clip_start[batch])
        last_start = motion.clip_end[batch] - 1
        steps = torch.zeros_like(ids)
        error = torch.zeros((env.N, len(ERRORS)), device=env.device)
        hist = None
        for _ in range(max(c["frames"] for c in clips) - 1):
            obs = env.observe().unsqueeze(1)
            hist = obs.expand(-1, history, -1) if hist is None else torch.cat((hist[:, 1:], obs), 1)
            active = ~env.done_eval
            env.step(policy(hist, motion.goal(env.f, goals)))
            steps += active
            error += torch.where(active[:, None], step_errors(env), 0.0)
            env.f = torch.minimum(env.f, last_start)
        if not env.done_eval[:n].all() or not torch.isfinite(error[:n]).all():
            raise RuntimeError(f"unfinished or non-finite rollout at batch offset {start}")
        means = (error[:n] / steps[:n, None]).tolist()
        for c, failed, length, metrics in zip(
            clips, env.failed_eval[:n].tolist(), steps[:n].tolist(), means, strict=True
        ):
            total = c["frames"] - 1
            if not 1 <= length <= total or (not failed and length != total):
                raise RuntimeError(f"invalid rollout length for {c}")
            group = "hard" if c["successes"] < MASTERED else "mastered"
            rows.append(
                dict(
                    group=group,
                    source=c["source"],
                    start=c["start"],
                    frames=c["frames"],
                    original_successes=c["successes"],
                    complete=int(not failed),
                    steps=length,
                    progress=length / total,
                    first_fail_s=length / FPS if failed else "",
                    **dict(zip(ERRORS, metrics, strict=True)),
                )
            )
        print(f"Native evaluation {len(rows)}/{len(selected)}", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    groups = {}
    for group in ("hard", "mastered"):
        part = [row for row in rows if row["group"] == group]
        groups[group] = dict(
            n=len(part),
            completed=sum(row["complete"] for row in part),
            **{k: fmean(row[k] for row in part) for k in ("complete", "progress", *ERRORS)},
        )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "motion_dir", "split", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--mastered_count", type=int, default=500, help="override only for smoke tests")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    from partymimic import networks
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP, RewardCfg
    from partymimic.motion import MotionLib, load_npz
    from partymimic.robot import get_robot

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda:0"
    split = json.loads(args.split.read_text())
    selected = select_clips(split, args.mastered_count)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = ck["args"]
    if cfg["robot"] != split["robot"] or cfg["robot"] != "g1mj" or cfg.get("terrain"):
        parser.error("expected a matching flat-ground G1 checkpoint and split")
    robot = get_robot(cfg["robot"])
    kin = Kinematics(robot, device)
    files = sorted({str(args.motion_dir / (c["source"] + ".npz")) for c in selected})
    motion = MotionLib(files, kin, device, load_npz)
    motion.set_interface(cfg["interface"], robot.tracked_bodies, cfg["obs_err"])
    clips = segments(motion)
    lookup = {(c["source"], c["start"], c["frames"]): i for i, c in enumerate(clips)}
    indices = [lookup[c["source"], c["start"], c["frames"]] for c in selected]
    _install_clips(motion, clips)
    mdp = MDP(
        kin,
        motion,
        torch.tensor(robot.default_joint_pos_list(), device=device),
        XiLayout(robot, device).dim,
        robot.sensing,
        RewardCfg(term_height=HEIGHT_LIMIT, term_tilt=float("inf")),
    )
    networks.AMP_DTYPE = torch.bfloat16 if cfg.get("amp") == "bf16" else None
    history, goals = cfg["hist"], cfg["goal_frames"]
    policy = networks.Policy(
        mdp.obs_dim,
        motion.goal_dim(goals),
        robot.num_joints,
        hist=history,
        enc_hidden=tuple(map(int, cfg["enc_hidden"].split(","))),
        dec_hidden=tuple(map(int, cfg["dec_hidden"].split(","))),
        **networks.policy_kwargs(cfg, robot),
    ).to(device)
    policy.load_state_dict(ck["pi"])
    env = TrackingSim(
        make_sim(robot),
        min(len(selected), args.batch_size),
        robot,
        motion,
        mdp,
        device,
        eval_mode=True,
        randomize=False,
    )
    rows = evaluate(env, policy.eval(), history, goals, selected, indices)
    summary = json.dumps(summarize(rows), indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp = args.out / "summary.json.tmp"
    tmp.write_text(summary + "\n")
    tmp.replace(args.out / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
