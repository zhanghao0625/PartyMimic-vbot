"""Rescore the original training clips with the current policy using the initial stratification command."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from ergmt.stratify import split_counts, trials_per_seed


def refresh_counts(step: int, policy_state: dict, args: argparse.Namespace, motion_dir: str) -> torch.Tensor:
    split = json.loads(Path(args.split).read_text())
    config = split.get("scoring_args")
    if config is None:
        # Historical T3 manifests keep the scoring configuration in their source checkpoint.
        base = torch.load(split["checkpoint"], map_location="cpu", mmap=True, weights_only=True)
        if base["iteration"] != split["iteration"]:
            raise ValueError("the checkpoint referenced by the initial split has been overwritten")
        config = base["args"]
        del base

    folder = Path(args.log_dir) / f"refresh_{step}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "worker.log"
    print(f"Offline split refresh at {step}: {log}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        snapshot, scored = Path(tmp) / "policy.pt", Path(tmp) / "split.json"
        state = {k: v.detach().cpu() for k, v in policy_state.items()}
        torch.save({"iteration": step, "args": config, "pi": state}, snapshot)
        cmd = [sys.executable, "-u", "-m", "ergmt.stratify", "--ckpt", str(snapshot),
               "--motion_dir", str(motion_dir), "--out", str(scored), "--batch_size", str(split["batch_size"]),
               "--seed", str(split["seed"]), "--repeats", str(split["repeats"]),
               "--trials-per-seed", str(trials_per_seed(split))]
        # The simulator scores without rendering, even when the trainer has initialized EGL.
        env = dict(os.environ, MUJOCO_GL="disable")
        if "lazy_fk" in split:
            env["PM_LAZY_FK"] = str(int(split["lazy_fk"]))
        # Release unused training allocations before the initial-size simulator uses the same GPU.
        torch.cuda.empty_cache()
        with log.open("a") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
        result = json.loads(scored.read_text())
        if result["robot"] != split["robot"] or result["iteration"] != step or result["repeats"] != split["repeats"]:
            raise ValueError("offline scoring returned a different robot, iteration or trial count")
        counts = torch.tensor(split_counts(split["clips"], result), dtype=torch.long)
        pending = Path(tmp) / "counts.pt"
        torch.save(counts, pending)
        pending.replace(folder / "counts.pt")
    return counts
