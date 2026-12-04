"""Exercise a real PartyMimic training entry point on a small, pre-stratified G1 library."""

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def run(args, mode: str, directory: Path, checkpoint: Path, resume: bool = False) -> Path:
    split, pace, star = mode
    flags = ["--ergmt"]
    if split == "1":
        flags.extend(["--stratify", "--split", str(args.split)])
    if pace == "1":
        flags.append("--pace")
    if star == "1":
        flags.append("--star")
    if args.pipeline:
        flags.append("--pipeline")
    previous = torch.load(checkpoint, map_location="cpu", weights_only=True) if resume else None
    steps = (previous["iteration"] if resume else 0) + 8
    cmd = [
        "bash", "scripts/train.sh", str(directory), "--robot", "g1mj", "--motion_dir", str(args.motion_dir),
        "--resume" if resume else "--init", str(checkpoint), "--num_envs", "128", "--buffer_steps", "96",
        "--wm_batches", "1", "--pi_batch", "128", "--wm_batch", "128", "--log_every", "1",
        "--iterations", str(steps), *flags,
    ]
    subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHON=sys.executable), check=True)
    with (directory / "train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and int(rows[-1]["iteration"]) == steps
    for row in rows:
        assert all(math.isfinite(float(v)) for v in row.values()), row
        assert float(row["nonfinite"]) == 0
        assert ("pace_weight" in row) == (pace == "1")
        assert ("star_starts" in row) == (star == "1")
        if pace == "1":
            assert 0.3 <= float(row["pace_weight"]) <= 1.0
        if star == "1":
            assert int(row["star_starts"]) in (0, 32)
    if not resume and pace == "1":
        assert float(rows[0]["pace_mse"]) < 1e-5
    saved = directory / "last.pt"
    state = torch.load(saved, map_location="cpu", weights_only=True)
    assert state["iteration"] == steps
    if resume:
        assert state["pi_avg"]["n_averaged"] > previous["pi_avg"]["n_averaged"]
        assert state["ctrl"]["decay_at"] == previous["ctrl"]["decay_at"]
        for model in (state, previous):
            assert model["opt_wm"]["adam"]["flat_adam"]
        assert state["opt_wm"]["adam"]["step"] > previous["opt_wm"]["adam"]["step"]
        assert state["opt_v"]["step"] > previous["opt_v"]["step"]
        def actor_step(ck):
            return next(iter(ck["opt_pi"]["adam"]["state"].values()))["step"]
        assert actor_step(state) > actor_step(previous)
    if pace == "1":
        base = torch.load(args.ckpt, map_location="cpu", weights_only=True)["pi"]
        ref = state["ergmt"]["pace"]["reference"]
        assert all(torch.equal(t, ref[k]) for k, t in base.items())
        assert any(not torch.equal(t, state["pi_live"][k]) for k, t in base.items())
    print(f"PASS {mode} iteration {steps}", flush=True)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "motion_dir", "split"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--from_native", action="store_true", help="resume the original full Stage I checkpoint")
    parser.add_argument("--modes", nargs="+", choices=[f"{i:03b}" for i in range(8)], default=["111"],
                        help="binary switches in order: stratification, PACE, STAR")
    args = parser.parse_args()
    for mode in args.modes:
        with tempfile.TemporaryDirectory() as tmp:
            last = run(args, mode, Path(tmp) / "first", args.ckpt, resume=args.from_native)
            if mode == "111":
                run(args, mode, Path(tmp) / "resume", last, resume=True)
