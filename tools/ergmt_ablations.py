"""Run one serial two-GPU training queue and one independent sim2real CPU queue."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import statistics
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import strftime

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {"R111": "I03", "I111": "I04", "S04": "H2-5"}


@dataclass(frozen=True)
class Run:
    name: str
    mode: str
    bits: str = ""
    params: tuple = ()

    def command(self, folder, base, motions, split):
        args = [
            sys.executable,
            "-u",
            "-m",
            "partymimic.train",
            "--log_dir",
            str(folder),
            "--robot",
            "g1mj",
            "--motion_dir",
            str(motions),
            "--pipeline",
            "--seed",
            "0",
            "--num_envs",
            "4096",
            "--ckpt_every",
            "2000",
            "--" + self.mode,
            str(base),
            "--iterations",
            "24000" if self.mode == "resume" else "12000",
        ]
        if self.bits:
            args.append("--ergmt")
            if self.bits[0] == "1":
                args.extend(["--stratify", "--split", str(split)])
            if self.bits[1] == "1":
                args.append("--pace")
            if self.bits[2] == "1":
                args.append("--star")
        return args + list(self.params)


def initial_runs():
    runs = [Run("I02", "init"), Run("I03", "resume", "111"), Run("I04", "init", "111")]
    for bits in ("000", "100", "010", "001", "110", "101", "011"):
        runs.extend([Run("R" + bits, "resume", bits), Run("I" + bits, "init", bits)])
    return runs


def variants(mode, mean_weight):
    runs = []

    def add(name, **params):
        flags = tuple(item for key, val in params.items() for item in ("--" + key, str(val)))
        runs.append(Run(name, mode, "111", flags))

    for key, weight in (("0", 0), ("0.5", 0.5), ("mean", mean_weight), ("1", 1)):
        add("H3-" + key, pace_weight=weight, pace_batch=512)
    for pct in (20, 40, 60):
        add(f"H1-{pct}", acq_fraction=pct / 100, pace_batch=512, pace_weight=0.5)
    for threshold in (3, 5):
        add(f"H2-{threshold}", hard_max=threshold - 1, mastered_min=threshold)
    for pct in (10, 25, 50):
        add(f"H4-{pct}", star_top=pct / 100)
    for pct in (0, 10, 50):
        add(f"H5-{pct}", star_ratio=pct / 100)
    for idx, lo, hi in [(1, 0, 0), (2, 0, 1), (3, 0, 2), (5, 1, 3), (6, 2, 3), (7, 3, 3)]:
        add(f"S{idx:02d}", hard_min=lo, hard_max=hi, mastered_min=4)
    return runs


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def select(root):
    scores = {}
    for name in ("I03", "I04"):
        d = json.loads((root / name / "native/summary.json").read_text())
        scores[name] = statistics.mean(d[k]["complete"] for k in ("hard", "mastered"))
    winner = "I03" if scores["I03"] >= scores["I04"] else "I04"
    with (root / winner / "train_log.csv").open() as f:
        weight = statistics.mean(float(row["pace_weight"]) for row in csv.DictReader(f))
    return {
        "scores": scores,
        "selected": winner,
        "mode": "resume" if winner == "I03" else "init",
        "mean_weight": weight,
    }


def log(*args):
    print(strftime("%F %T"), *args, flush=True)


def execute(cmd, path, cpu=False):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with path.open("a") as f:
        print(json.dumps(cmd), file=f, flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def validate_run(folder, run):
    import torch

    ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    target = 24000 if run.mode == "resume" else 12000
    if ck["iteration"] != target or bool(ck.get("ergmt")) != bool(run.bits):
        raise ValueError(f"{run.name}: unexpected final checkpoint")
    with (folder / "train_log.csv").open() as f:
        rows = list(csv.DictReader(f))
    if int(rows[-1]["iteration"]) != target or any(float(row["nonfinite"]) for row in rows):
        raise ValueError(f"{run.name}: incomplete or nonfinite training")
    for key in ("pi", "pi_live", "critic", "wm"):
        if not all(torch.isfinite(t).all() for t in ck[key].values() if torch.is_tensor(t)):
            raise ValueError(f"{run.name}: nonfinite {key}")


def check_evaluation(dest, hard_count=None):
    """Check both new and cached results before accepting a completion marker."""
    official = hard_count is None
    details = dest / ("details.csv" if official else "clips.csv")
    summary = dest / "summary.json"
    if not summary.is_file() or not details.is_file():
        raise ValueError(f"missing evaluation files in {dest}")
    metrics = json.loads(summary.read_text())
    expected = 536 if official else hard_count + 500
    if official:
        valid = metrics["n"] == expected
    else:
        valid = metrics["hard"]["n"] == hard_count and metrics["mastered"]["n"] == 500
    with details.open(newline="") as stream:
        if not valid or sum(1 for _ in csv.DictReader(stream)) != expected:
            raise ValueError(f"incomplete evaluation in {dest}")
    return metrics


def campaign(args):
    root, split = args.out, args.out / "split.json"
    manifest = json.loads(split.read_text())
    if (
        manifest["iteration"] != 12000
        or Path(manifest["checkpoint"]).resolve() != args.base
        or manifest["policy"] != "pi"
        or manifest["repeats"] != 5
    ):
        raise ValueError("expected the Stage I 12000 EMA five-trial split")
    counts = [sum(c["successes"] == i for c in manifest["clips"]) for i in range(6)]
    config = {
        "base": str(args.base),
        "motions": str(args.motion_dir),
        "baseline": str(args.baseline),
        "eval_root": str(args.eval_root),
        "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "counts": counts,
        "aliases": ALIASES,
    }
    campaign_path = root / "campaign.json"
    if campaign_path.exists():
        previous = json.loads(campaign_path.read_text())
        # Older campaigns recorded the evaluator path only in the baseline command.
        if "eval_root" not in previous:
            with (root / "I01/official.log").open() as stream:
                command = json.loads(stream.readline())
            previous["eval_root"] = command[command.index("--eval_root") + 1]
        if previous != config:
            raise ValueError("campaign inputs changed, choose a fresh output directory")
    write_json(campaign_path, config)
    log("D0-D5", counts)

    def official(folder, ck):
        dest = folder / "official"
        done = folder / "official.done"
        if not done.exists():
            log(folder.name, "official evaluation")
            cmd = [
                sys.executable,
                "tools/ergmt_official_eval.py",
                "--ckpt",
                str(ck),
                "--out",
                str(dest),
                "--eval_root",
                str(args.eval_root),
                "--workers",
                str(args.workers),
            ]
            if folder.name == "I01":
                cmd.append("--baseline")
            execute(cmd, folder / "official.log", cpu=True)
        check_evaluation(dest)
        if not done.exists():
            done.touch()
            log(folder.name, "official complete")

    def evaluate(folder, ck):
        pending.append(pool.submit(official, folder, ck))
        done = folder / "native.done"
        if not done.exists():
            log(folder.name, "native evaluation")
            execute(
                [
                    sys.executable,
                    "tools/ergmt_native_eval.py",
                    "--ckpt",
                    str(ck),
                    "--motion_dir",
                    str(args.motion_dir),
                    "--split",
                    str(split),
                    "--out",
                    str(folder / "native"),
                ],
                folder / "native.log",
            )
        metrics = check_evaluation(folder / "native", sum(counts[:4]))
        if not done.exists():
            done.touch()
            log(folder.name, "native complete", metrics["hard"]["complete"], metrics["mastered"]["complete"])

    def train(run):
        while pending and pending[0].done():
            pending.popleft().result()
        folder = root / run.name
        folder.mkdir(exist_ok=True)
        cmd = run.command(folder, args.base, args.motion_dir, split)
        plan = folder / "command.json"
        if plan.exists():
            if json.loads(plan.read_text()) != cmd:
                raise ValueError(f"{run.name}: run configuration changed")
        else:
            write_json(plan, cmd)
        if (folder / "trained.done").exists():
            if not (folder / "last.pt").is_file() or not (folder / "train_log.csv").is_file():
                raise ValueError(f"{run.name}: missing completed training files")
        else:
            if not (folder / "last.pt").exists():
                if (folder / "train_log.csv").exists():
                    raise RuntimeError(f"{folder}: interrupted run, archive before retrying")
                log(run.name, "training", run.mode, run.bits, run.params)
                execute(cmd, folder / "stdout.log")
            validate_run(folder, run)
            (folder / "trained.done").touch()
        evaluate(folder, folder / "last.pt")

    pending = deque()
    with ThreadPoolExecutor(max_workers=1) as pool:
        (root / "I01").mkdir(exist_ok=True)
        evaluate(root / "I01", args.baseline)
        runs = initial_runs()
        write_json(root / "plan.json", [asdict(r) for r in runs])
        for run in runs:
            train(run)
        choice = select(root)
        write_json(root / "selection.json", choice)
        extra = variants(choice["mode"], choice["mean_weight"])
        write_json(root / "plan.json", [asdict(r) for r in runs + extra])
        for run in extra:
            train(run)
        for future in pending:
            future.result()
    log("completed", len(runs + extra), "new runs and baseline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "baseline", "motion_dir", "out", "eval_root"):
        parser.add_argument("--" + key, required=True, type=lambda v: Path(v).resolve(strict=True))
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    with (args.out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign(args)
