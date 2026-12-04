import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ergmt import stage
from tools import ergmt_ablations as queue


class CampaignTest(unittest.TestCase):
    def test_matrix_and_budget(self):
        parser = argparse.ArgumentParser()
        stage.add_arguments(parser)
        parser.set_defaults(
            reset_alloc="none",
            start_alloc="none",
            terrain=False,
            warmup_steps=64,
            buffer_steps=1000,
            init=None,
            resume=None,
        )
        for method in ("init", "resume"):
            runs = queue.initial_runs() + queue.variants(method, 0.72)
            self.assertEqual(len({r.name for r in runs}), 38)
            self.assertEqual(len({(r.mode, r.bits, r.params) for r in runs}), 38)
            for run in runs:
                cmd = run.command("out", "base", "motion", "split")
                self.assertEqual(cmd[cmd.index("--iterations") + 1], "24000" if run.mode == "resume" else "12000")
                args, _ = parser.parse_known_args(cmd)
                setattr(args, run.mode, "base")
                self.assertEqual(stage.validate(args), bool(run.bits))
                if run.bits:
                    self.assertEqual([args.stratify, args.pace, args.star], [b == "1" for b in run.bits])
            self.assertEqual({r.bits for r in runs[:17] if r.mode == method and r.bits}, {f"{i:03b}" for i in range(8)})

    def test_queue_reuses_results_and_selects_from_native_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            args = argparse.Namespace(
                out=root, base=root / "base", baseline=root / "ref", motion_dir=root, workers=1, eval_root=root
            )
            queue.write_json(
                root / "split.json",
                {
                    "iteration": 12000,
                    "checkpoint": str(args.base),
                    "policy": "pi",
                    "repeats": 5,
                    "clips": [{"successes": i} for i in range(6)],
                },
            )
            calls = []

            def simulate(cmd, path, cpu=False):
                folder = path.parent
                calls.append((folder.name, path.name))
                if cpu:
                    (folder / "official").mkdir()
                    queue.write_json(folder / "official/summary.json", {"n": 536})
                    (folder / "official/details.csv").write_text("complete\n" + "1\n" * 536)
                elif "tools/ergmt_native_eval.py" in cmd:
                    (folder / "native").mkdir()
                    (folder / "native/clips.csv").write_text("complete\n" + "1\n" * 504)
                    queue.write_json(
                        folder / "native/summary.json",
                        {
                            "hard": {"n": 4, "complete": 0.5},
                            "mastered": {"n": 500, "complete": 0.8 if folder.name == "I04" else 0.7},
                        },
                    )
                else:
                    (folder / "last.pt").touch()
                    (folder / "train_log.csv").write_text("pace_weight\n0.5\n0.9\n")

            with (
                patch.object(queue, "execute", side_effect=simulate),
                patch.object(queue, "validate_run"),
                patch.object(queue, "log"),
            ):
                queue.campaign(args)
                # Existing campaigns predate the eval_root field.
                config = json.loads((root / "campaign.json").read_text())
                del config["eval_root"]
                queue.write_json(root / "campaign.json", config)
                (root / "I01/official.log").write_text(json.dumps(["--eval_root", str(root)]) + "\n")
                queue.campaign(args)
                args.eval_root = root / "other"
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    queue.campaign(args)
                args.eval_root = root
                (root / "I01/native/summary.json").unlink()
                with self.assertRaisesRegex(ValueError, "missing evaluation"):
                    queue.campaign(args)
            self.assertEqual(len(calls), 38 + 2 * 39)
            self.assertEqual(len(set(calls)), len(calls))
            self.assertEqual(json.loads((root / "selection.json").read_text())["selected"], "I04")
            self.assertIn("0.7", json.loads((root / "H3-mean/command.json").read_text()))

    def test_rejects_truncated_official_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            queue.write_json(dest / "summary.json", {"n": 536})
            (dest / "details.csv").write_text("complete\n1\n")
            with self.assertRaisesRegex(ValueError, "incomplete evaluation"):
                queue.check_evaluation(dest)
