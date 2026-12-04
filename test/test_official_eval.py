"""Boundary tests for the separate Extreme-RGMT benchmark report."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import ergmt_official_eval as official


class OfficialTests(unittest.TestCase):
    def test_orientation_duration_and_terminal_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout.npz"
            row = {"path": path, "motion_length": 12, "motion_end": 11}
            ref = np.tile([1.0, 0.0, 0.0, 0.0], (12, 1))
            for start, expected in [(2, 1), (1, 0)]:
                q = -ref.copy()  # -q and q represent the same rotation
                q[start:] = [0.0, 1.0, 0.0, 0.0]
                np.savez(
                    path,
                    motion_t=np.arange(12),
                    sim_time=np.arange(12) * 0.02,
                    robot_root_quat_w=q,
                    motion_root_quat_w=ref,
                )
                self.assertEqual(official.extreme_success(row), expected)

    def test_group_validates_identity_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(official.COUNTS, locomotion=2):
            root = Path(tmp)
            ds = root / "testsets/motiondecode/locomotion"
            ds.mkdir(parents=True)
            (ds / "motion-list.txt").write_text("a.npz\nb.npz\n")
            out = root / "locomotion"
            out.mkdir()
            row = {
                "policy": "model",
                "seed": 0,
                "terminated": 0,
                "termination_reason": "motion_end",
                "motion_index": 0,
                "motion_path": ds / "a.npz",
                "progress": 1,
                "local_body_tracking_error": 0.01,
                "root_final_error_norm": 0.2,
                "root_final_error_xy_norm": 0.1,
            }
            with (out / "tracking_metrics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            args = root, root, "model", "locomotion"
            self.assertRaises(ValueError, list, official.read_group(*args, False))
            stats = official.aggregate(list(official.read_group(*args, True)))
            self.assertEqual((stats["completion_pct"], stats["local_mm"], stats["endpoint_cm"]), (100, 10, 20))
