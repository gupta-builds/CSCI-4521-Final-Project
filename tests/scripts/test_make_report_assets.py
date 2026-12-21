"""Tests for make_report_assets: the report folder rebuilds from its own data with identical files, and the counting helpers and exact interval are right."""
import filecmp
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config

sys.path.insert(0, str(config.PROJECT_DIR / "scripts"))
import make_report_assets  # noqa: E402  (importable because the script only runs main() under __main__)

REPORT_DATA = config.PROJECT_DIR / "report" / "data"


def rebuild(folder):
    """Copy the committed report data into folder and run the script there."""
    shutil.copytree(REPORT_DATA, Path(folder) / "data")
    return subprocess.run([sys.executable, str(config.PROJECT_DIR / "scripts" / "make_report_assets.py"), "--report-dir", str(folder)],
                          capture_output=True, text=True, cwd=config.PROJECT_DIR)


class RebuildTests(unittest.TestCase):
    def test_rebuild_from_data_alone_is_identical_and_matches_the_committed_tables(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            for folder in (first, second):
                done = rebuild(folder)
                self.assertEqual(done.returncode, 0, done.stderr)
            figures = sorted(p.name for p in (Path(first) / "figures" / "report").iterdir())
            self.assertEqual(len(figures), 2 * len(make_report_assets.FIGURES))  # a PNG and a PDF each
            for name in figures:
                self.assertTrue(filecmp.cmp(Path(first) / "figures" / "report" / name, Path(second) / "figures" / "report" / name, shallow=False), name)
            for path in sorted((Path(first) / "tables").iterdir()):
                self.assertEqual(path.read_bytes(), (Path(second) / "tables" / path.name).read_bytes(), path.name)
                self.assertEqual(path.read_bytes(), (config.PROJECT_DIR / "report" / "tables" / path.name).read_bytes(), f"committed {path.name} is out of date")
            picking = pd.read_csv(Path(first) / "tables" / "picking_the_limit.csv").set_index("chooser")
            self.assertEqual((picking.loc["Neural network", "ties"], picking.loc["Neural network", "correct_untied"]), (64, 24))


class HelperTests(unittest.TestCase):
    def test_outstanding_peak_counts_requests_in_flight(self):
        logs = pd.DataFrame({"send_time": [0.0, 1.0, 2.0, 5.0], "finish_time": [3.0, 2.0, 4.0, 6.0]})  # the one finishing at 2.0 is gone before the send at 2.0
        self.assertEqual(make_report_assets.outstanding_peak(logs), 2)

    def test_good_mask_needs_completion_and_both_targets(self):
        logs = pd.DataFrame({"ok": [True, True, True, False], "first_token_latency": [1.0, 1.2, 1.0, 0.1], "mean_inter_token_latency": [0.05, 0.05, 0.06, 0.01]})
        targets = {"first_token": 1.1, "inter_token": 0.051}
        self.assertEqual(make_report_assets.good_mask(logs, targets).tolist(), [True, False, False, False])

    def test_clopper_pearson_matches_known_exact_intervals(self):
        for successes, trials, low, high in ((24, 40, 0.4333, 0.7514), (0, 10, 0.0, 0.3085), (10, 10, 0.6915, 1.0)):
            with self.subTest(successes=successes, trials=trials):
                np.testing.assert_allclose(make_report_assets.clopper_pearson(successes, trials), (low, high), atol=5e-4)


if __name__ == "__main__":
    unittest.main()
