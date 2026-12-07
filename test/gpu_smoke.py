"""Exercise a real PartyMimic training entry point on a small, pre-stratified G1 library."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[1]


def run(args, mode: str, directory: Path, checkpoint: Path, resume: bool = True,
        *, updates: int = 8) -> Path:
    split, pace, star = mode
    flags = ["--ergmt"]
    if split == "1":
        flags.extend(["--stratify", "--split", args.split])
    if pace == "1":
        flags.append("--pace")
    if star == "1":
        flags.append("--star")
    if args.dynamic:
        flags.extend(["--split-refresh-interval", "2", "--local-term", "0.45"])
    if args.pipeline:
        flags.append("--pipeline")
    previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
    steps = (previous["iteration"] if resume else 0) + updates
    cmd = [
        "bash", "scripts/train.sh", str(directory), "--robot", "g1mj", "--motion_dir", args.motion_dir,
        "--resume" if resume else "--init", str(checkpoint), "--num_envs", "128", "--buffer_steps", "96",
        "--wm_batches", "1", "--pi_batch", "128", "--wm_batch", "128", "--log_every", "1",
        "--iterations", str(steps), *flags,
    ]
    subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHON=sys.executable), check=True)
    with (directory / "train_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == updates and int(rows[-1]["iteration"]) == steps
    for row in rows:
        assert all(math.isfinite(float(v)) for v in row.values()), row
        assert float(row["nonfinite"]) == 0
        assert ("local_term_frac" in row) == args.dynamic
        if args.dynamic:
            assert 0 <= float(row["local_only_frac"]) <= float(row["local_term_frac"]) <= 1, row
        assert ("pace_weight" in row) == (pace == "1")
        assert ("star_starts" in row) == (star == "1")
        if pace == "1":
            assert 0.3 <= float(row["pace_weight"]) <= 1.0
        if star == "1":
            assert int(row["star_starts"]) in (0, 32)
    saved = directory / "last.pt"
    state = torch.load(saved, map_location="cpu", weights_only=True)
    assert state["iteration"] == steps
    if resume:
        assert state["pi_avg"]["n_averaged"] > previous["pi_avg"]["n_averaged"]
        old_decay = (previous.get("ctrl") or {}).get("decay_at")
        if old_decay is not None:
            assert state["ctrl"]["decay_at"] == old_decay
        assert state["opt_wm"]["adam"]["step"] > previous["opt_wm"]["adam"]["step"]
        assert state["opt_v"]["step"] > previous["opt_v"]["step"]

        def actor_step(ck):
            return next(iter(ck["opt_pi"]["adam"]["state"].values()))["step"]

        assert actor_step(state) > actor_step(previous)
    if pace == "1":
        base = previous["ergmt"]["pace"]["reference"] if resume and previous.get("ergmt") else previous["pi"]
        ref = state["ergmt"]["pace"]["reference"]
        assert all(torch.equal(t, ref[k]) for k, t in base.items())
        assert any(not torch.equal(t, state["pi_live"][k]) for k, t in base.items())
    print(f"PASS {mode} iteration {steps}", flush=True)
    return saved


def run_dynamic(args, directory: Path, checkpoint: Path) -> None:
    """Refresh at +2, interrupt at +3, resume through +8 from the saved split."""
    manifest = json.loads(Path(args.split).read_text())
    base = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert not base.get("ergmt"), "the dynamic smoke starts from a Stage I checkpoint"
    start = base["iteration"]
    del base
    for label, updates, offsets in [("first", 3, [2]), ("resume", 5, [4, 6])]:
        run_dir = directory / label
        run_dir.mkdir(parents=True, exist_ok=False)
        checkpoint = run(args, "111", run_dir, checkpoint, updates=updates)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        partition = state["ergmt"]["partition"]
        assert partition["start"] == start and partition["last_refresh"] == start + offsets[-1]
        artifacts = {int(path.parent.name.removeprefix("refresh_")): path
                     for path in run_dir.glob("refresh_*/counts.pt")}
        assert sorted(artifacts) == [start + offset for offset in offsets], artifacts
        for step, path in sorted(artifacts.items()):
            counts = torch.load(path, map_location="cpu", weights_only=True)
            assert counts.dtype == torch.long and counts.shape == (len(manifest["clips"]),)
            assert ((0 <= counts) & (counts <= manifest["repeats"])).all(), step
            if step == partition["last_refresh"]:
                assert torch.equal(partition["challenging"], counts < manifest["repeats"]), step
    print("PASS dynamic offline refresh, checkpoint resume and local termination", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--resume", type=os.path.abspath, help="continue from a full last.pt")
    start.add_argument("--init", type=os.path.abspath, help="load network weights only")
    parser.add_argument("--motion_dir", type=os.path.abspath, required=True)
    parser.add_argument("--split", type=os.path.abspath, required=True)
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=[f"{i:03b}" for i in range(8)], default=["111"],
                        help="binary switches in order: stratification, PACE, STAR")
    parser.add_argument("--dynamic", action="store_true", help="smoke-test three offline refreshes plus local termination")
    parser.add_argument("--out", type=Path, help="retain dynamic smoke logs and checkpoints under this directory")
    args = parser.parse_args()
    checkpoint = Path(args.resume or args.init)
    if args.dynamic:
        if not args.resume:
            parser.error("--dynamic requires --resume with a Stage I checkpoint")
        if args.out:
            run_dynamic(args, args.out, checkpoint)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                run_dynamic(args, Path(tmp), checkpoint)
        sys.exit(0)
    for mode in args.modes:
        with tempfile.TemporaryDirectory() as tmp:
            last = run(args, mode, Path(tmp) / "first", checkpoint, resume=args.resume is not None)
            if mode == "111":
                run(args, mode, Path(tmp) / "resume", last)
