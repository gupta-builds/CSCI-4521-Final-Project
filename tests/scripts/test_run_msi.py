"""Check which MSI runs are marked finished, with the GPU server replaced by a fake."""

import asyncio
import importlib.util
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock

import config
from goodput.schedule import results
from goodput.schedule.replay import RequestLog

# The tests folder has its own scripts package, so load the script by its path.
SPEC = importlib.util.spec_from_file_location("run_msi", config.PROJECT_DIR / "scripts" / "run_msi.py")
run_msi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_msi)


@asynccontextmanager
async def fake_server(limit, destination):
    yield "http://unused"


def replay_with_failures(share):
    async def replay(queue, url, seed):
        failed = int(len(queue) * share)
        logs = [RequestLog(r.session_id, r.send_time, r.input_tokens, r.new_tokens, r.output_tokens,
                           r.send_time, 0.1, 0.01, r.send_time + 1, i >= failed) for i, r in enumerate(queue)]
        return logs, {}, {}
    return replay


@unittest.skipUnless((config.PROJECT_DIR / "handoff" / "benchmark_requests_n120.csv").is_file(),
                     "handoff/ is not in the repository; run scripts/export_requests.py first")
class RunMsiTests(unittest.TestCase):
    def finished_runs(self, share):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            results.write_json(out / "targets.json", {})
            with mock.patch.object(run_msi, "OUT", out), mock.patch.object(run_msi, "freeze"), \
                    mock.patch.object(run_msi.msi, "server", fake_server), \
                    mock.patch.object(run_msi.msi, "replay", replay_with_failures(share)), \
                    mock.patch.dict(os.environ, SLURM_JOB_ID="1"), mock.patch("builtins.print"):
                asyncio.run(run_msi.run("benchmark"))
            return len(list(out.glob("runs/*/meta.json")))

    def test_good_runs_are_marked_finished(self):
        self.assertEqual(self.finished_runs(0), 16)

    def test_runs_with_too_many_failures_stay_unfinished(self):
        self.assertEqual(self.finished_runs(0.5), 0)


if __name__ == "__main__":
    unittest.main()
