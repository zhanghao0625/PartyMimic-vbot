"""Run one EMA policy through the G1 sim2real benchmark, or reuse the saved I01 baseline."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"locomotion": 80, "manipulation": 48, "ground": 60, "dance": 40, "extreme": 308}


def extreme_success(row):
    """README criterion on the same trajectories as the official metrics, omitting the terminal sentinel."""
    length = int(row["motion_length"])
    with np.load(row["path"]) as d:
        keep = d["motion_t"] < length - 1
        t = d["sim_time"][keep]
        q = d["robot_root_quat_w"][keep].astype(float)
        ref = d["motion_root_quat_w"][keep].astype(float)
    if len(t) < 2 or not np.allclose(np.diff(t), 0.02, atol=1e-5):
        raise ValueError(f"Expected 50 Hz trajectory: {row['path']}")
    norm = np.linalg.norm(q, axis=1) * np.linalg.norm(ref, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError(f"Invalid root quaternion: {row['path']}")
    bad = abs((q * ref).sum(1)) / norm < math.cos(math.radians(57) / 2)
    sustained = len(bad) >= 10 and np.any(np.convolve(bad, np.ones(10, dtype=int), "valid") == 10)
    return int(int(row["motion_end"]) >= length - 2 and not sustained)


def evaluate(root, out, ckpt, workers, smoke):
    """Only reuse trajectories from the same policy and test mode after interruption."""
    hasher = hashlib.sha256()
    with ckpt.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    key = out / "evaluation.json"
    identity = {"sha256": digest, "smoke": smoke, "eval_root": str(root)}
    if key.exists():
        if json.loads(key.read_text()) != identity:
            raise ValueError(f"Evaluation inputs changed, use a new directory: {out}")
    elif any(out.glob("*/trajectories")):
        raise ValueError(f"Unidentified existing trajectories in {out}")
    key.write_text(json.dumps(identity))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        SIM2REAL_ORT_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    subprocess.run(
        [root / "venv/bin/python", ROOT / "tools/export_deploy_onnx.py", ckpt, out / "policy.onnx"],
        check=True,
        cwd=ROOT,
        env=dict(env, PYTHONPATH=str(ROOT / "src")),
    )
    sim = root / "sim2real"
    env.pop("PYTHONPATH", None)
    env["PATH"] = str(sim / ".venv/bin") + os.pathsep + env["PATH"]
    common = [
        "--policy",
        f"model={out / 'policy.yaml'}",
        "--robot",
        "g1",
        "--max-workers",
        str(workers),
        "--skip-existing",
    ]

    def run(script, *args):
        subprocess.run(
            [sim / ".venv/bin/python", sim / "scripts/tracking_experiment" / script, *args, *common],
            cwd=sim,
            env=env,
            check=True,
        )

    md = root / "testsets/motiondecode"
    if not smoke:
        run("run_motiondecode_eval.py", "--datasets-root", md, "--splits", *list(COUNTS)[:-1], "--output-dir", out)
    ds = md / "locomotion" if smoke else root / "testsets/extreme_g1"
    run(
        "run_tracking_metrics_eval.py",
        "--motions-root",
        ds,
        "--motion-list",
        ds / "motion-list.txt",
        "--seeds",
        "0",
        "--initial-pause-s",
        "0.0",
        "--output-dir",
        out / ("locomotion" if smoke else "extreme"),
        *(["--num-motions", "1"] if smoke else []),
    )
    return digest


def read_group(root, results, policy, group, smoke):
    ds = root / "testsets" / ("extreme_g1" if group == "extreme" else f"motiondecode/{group}")
    motions = [(ds / line).resolve() for line in (ds / "motion-list.txt").read_text().splitlines()]
    if len(motions) != COUNTS[group] or len(set(motions)) != len(motions):
        raise ValueError(f"Bad test manifest for {group}")
    if group == "extreme" and {p.stem for p in motions} != set(json.loads((ds / "split.json").read_text())["test"]):
        raise ValueError("Extreme manifest differs from its test split")
    with (results / group / "tracking_metrics.csv").open() as stream:
        rows = sorted(
            (r for r in csv.DictReader(stream) if r["policy"] == policy), key=lambda r: int(r["motion_index"])
        )
    for i, (motion, r) in enumerate(zip(motions[:1] if smoke else motions, rows, strict=True)):
        if int(r["motion_index"]) != i or int(r["seed"]) != 0 or Path(r["motion_path"]).resolve() != motion:
            raise ValueError(f"Unexpected rollout for {group} index {i}")
        yield {
            "group": group,
            "motion": motion.stem,
            "complete": 1 - int(r["terminated"]),
            "reason": r["termination_reason"],
            "progress_pct": 100 * float(r["progress"]),
            "local_mm": 1000 * float(r["local_body_tracking_error"]),
            "endpoint_cm": 100 * float(r["root_final_error_norm"]),
            "endpoint_xy_cm": 100 * float(r["root_final_error_xy_norm"]),
            "extreme57": extreme_success(r) if group == "extreme" else "",
        }


def aggregate(rows):
    completed = sum(r["complete"] for r in rows)
    stats = {"n": len(rows), "completed": completed, "completion_pct": 100 * completed / len(rows)}
    for k in ("progress_pct", "local_mm", "endpoint_cm", "endpoint_xy_cm"):
        stats[k] = mean(r[k] for r in rows)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval_root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--baseline", action="store_true", help="reuse eval_dec04 official/s1_24k metrics")
    args = parser.parse_args()
    if args.workers < 1 or not (args.ckpt or args.baseline):
        parser.error("Require workers >= 1 and either a checkpoint or --baseline")
    root, out = args.eval_root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        results, policy = root / "official", "s1_24k"
        if args.ckpt and args.ckpt.resolve() not in {
            root.parent / "runs/20261203-223153-g1-mix-pipeline-resume12000" / name
            for name in ("ckpt_024000.pt", "last.pt")
        }:
            parser.error("--baseline is only valid for the original Stage 1 24000-step checkpoint")
        digest = None
    else:
        results, policy = out, "model"
        digest = evaluate(root, out, args.ckpt.resolve(), args.workers, args.smoke)

    rows, groups = [], {}
    for name in ["locomotion"] if args.smoke else COUNTS:
        part = list(read_group(root, results, policy, name, args.smoke))
        groups[name] = aggregate(part)
        rows.extend(part)
    stats = aggregate(rows)
    stats["local_mm"] = mean(g["local_mm"] for g in groups.values())
    if "extreme" in groups:
        stats["extreme57_pct"] = 100 * mean(r["extreme57"] for r in rows if r["group"] == "extreme")
        groups["extreme"]["extreme57_pct"] = stats["extreme57_pct"]
    stats.update(groups=groups, smoke=args.smoke, baseline=args.baseline, checkpoint_sha256=digest)
    summary = json.dumps(stats, indent=2, allow_nan=False)
    with (out / "details.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp = out / "summary.json.tmp"
    tmp.write_text(summary + "\n")
    tmp.replace(out / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
