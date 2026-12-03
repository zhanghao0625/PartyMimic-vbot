"""Exercise a real PartyMimic training entry point on a small, pre-stratified G1 library."""

import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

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
    steps = 16 if resume else 8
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
    parser.add_argument("--modes", nargs="+", choices=[f"{i:03b}" for i in range(8)], default=["111"],
                        help="binary switches in order: stratification, PACE, STAR")
    args = parser.parse_args()
    for mode in args.modes:
        with tempfile.TemporaryDirectory() as tmp:
            last = run(args, mode, Path(tmp) / "init", args.ckpt)
            if mode == "111":
                run(args, mode, Path(tmp) / "resume", last, resume=True)
