"""Tests that run_benchmark marks a run as finished only when most of its requests were served."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import config
from goodput.schedule import plan, results
from support.dry_run import write_server_record, write_synthetic_trace
from support.stub_vllm import StubVLLM

SCRIPTS = config.PROJECT_DIR / "scripts"


def run_script(name, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / name), *args], capture_output=True, text=True, cwd=config.PROJECT_DIR)


class RunBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trace = self.root / "trace.jsonl.gz"
        write_synthetic_trace(self.trace, 300)
        made = run_script("make_manifest.py", "--trace", str(self.trace), "--n-sessions", "5", "--span", "10", "--pilot-size", "10",
                          "--rungs", "5", "10", "--results-dir", str(self.root))
        self.assertEqual(made.returncode, 0, made.stderr)
        write_server_record(self.root, "small")
        manifest = plan.load_manifest(self.root / results.MANIFEST_NAME)
        self.small_runs = [s.run_id for s in manifest if s.kind == "benchmark" and s.limit == "small" and s.tier == "A"]

    def run_small(self, url):
        return run_script("run_benchmark.py", "--limit", "small", "--tier", "A", "--time-scale", "1000", "--url", url,
                          "--trace", str(self.trace), "--results-dir", str(self.root))

    def test_a_run_whose_requests_nearly_all_failed_is_not_marked_finished(self):
        with StubVLLM(fail_if=lambda payload: True) as stub:  # the server answers every request with HTTP 500
            done = self.run_small(stub.url)
        self.assertEqual(done.returncode, 0, done.stderr)
        for run_id in self.small_runs:
            self.assertTrue(results.run_log_path(self.root, run_id).exists(), run_id)  # the logs stay for diagnosis
            self.assertFalse(results.run_is_finished(self.root, run_id), run_id)
        self.assertIn("not marked finished", done.stdout)
        self.assertIn(f"0 of {len(self.small_runs)} runs finished", done.stdout)

    def test_a_run_that_was_served_is_marked_finished(self):
        with StubVLLM(first_token_delay=0.0, inter_token_delay=0.0) as stub:
            done = self.run_small(stub.url)
        self.assertEqual(done.returncode, 0, done.stderr)
        for run_id in self.small_runs:
            meta = results.read_json(results.run_meta_path(self.root, run_id))
            self.assertEqual(meta["failed"], 0)
        self.assertNotIn("not marked finished", done.stdout)


if __name__ == "__main__":
    unittest.main()
