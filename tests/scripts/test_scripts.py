"""Tests for the scripts: the server launcher (dry run), check_data on a synthetic trace, and the pilot-to-targets chain."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import config
from goodput.schedule import results
from goodput.schedule.replay import RequestLog
from support.helpers import make_record, write_trace

SCRIPTS = config.PROJECT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check_data  # noqa: E402  (the script is importable because it only runs main() under __main__)


def run_script(name, *args, results_dir=None):
    """Run a script with the current interpreter; return the finished process."""
    command = [sys.executable, str(SCRIPTS / name), *args]
    if results_dir is not None:
        command += ["--results-dir", str(results_dir)]
    return subprocess.run(command, capture_output=True, text=True, cwd=config.PROJECT_DIR)


def find_bash_with_python():
    """The first bash that can run python (on Windows the bash on PATH may be WSL, which has no python). None if there is none."""
    git = shutil.which("git")
    candidates = [shutil.which("bash")]
    if git:  # Git for Windows keeps its own bash beside the git executable
        candidates += [str(Path(git).parent.parent / "usr" / "bin" / "bash.exe"), str(Path(git).parent.parent / "bin" / "bash.exe")]
    for bash in filter(None, candidates):
        if Path(bash).exists():
            probe = subprocess.run([bash, "-c", "command -v python"], capture_output=True, text=True)
            if probe.returncode == 0:
                return bash
    return None


BASH = find_bash_with_python()


@unittest.skipUnless(BASH, "no bash that can run python was found")
class ServeScriptTests(unittest.TestCase):
    def run_serve(self, name, results_dir):
        env = {**os.environ, "DRY_RUN": "1", "RESULTS_DIR": str(results_dir)}
        return subprocess.run([BASH, "scripts/serve_vllm.sh", name], capture_output=True, text=True, env=env, cwd=config.PROJECT_DIR)

    def test_command_has_every_decided_flag_for_each_limit(self):
        for name, limit in config.TOKEN_LIMITS.items():
            with tempfile.TemporaryDirectory() as tmp:
                done = self.run_serve(name, tmp)
                self.assertEqual(done.returncode, 0, done.stderr)
                command = done.stdout.strip()
                for flag in (f"vllm serve {config.MODEL_NAME}", f"--max-model-len {config.CONTEXT_WINDOW}", "--enable-prefix-caching",
                             f"--max-num-batched-tokens {limit}", f"--seed {config.SEED}", f"--port {config.SERVER_PORT}"):
                    self.assertIn(flag, command)
                self.assertNotIn("--chat-template", command)
                self.assertNotIn("reasoning", command)
                record = json.loads((Path(tmp) / f"server_{name}.json").read_text())
                self.assertEqual((record["limit"], record["max_num_batched_tokens"], record["max_model_len"]), (name, limit, config.CONTEXT_WINDOW))
                self.assertTrue(record["enable_prefix_caching"])

    def test_unknown_limit_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = self.run_serve("medium", tmp)
        self.assertEqual(done.returncode, 2)
        self.assertIn("usage", done.stderr)


class CheckDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        times = [f"2026-01-0{d}T00:00:{s:02d}.000Z" for d in (1, 2, 3) for s in (0, 10, 20, 30)]
        records = []
        for i, session in enumerate(("a", "b", "c")):  # a, b fit; c has a third call that is too long for the context window
            provider, user = ("claude", "u1") if i < 2 else ("codex", "u2")
            for k in range(3):
                too_long = session == "c" and k == 2
                records.append(make_record(session, k, times[i * 4 + k], input_tokens=40000 if too_long else 1000 + k, prefix_tokens=500,
                                           output_tokens=50, provider=provider, user=user))
        records.append(make_record("d", 1, times[0]))  # round 0 is missing: not index-complete
        self.path = write_trace(Path(self.tmp.name), records)

    def test_measure_counts_a_known_trace(self):
        m = check_data.measure(self.path)
        self.assertEqual((m["sessions"], m["rounds"]), (4, 10))
        self.assertEqual((m["claude sessions"], m["codex sessions"]), (3, 1))  # d is a claude session without round 0
        self.assertEqual(m["sessions with round indices 0..n-1"], 3)
        self.assertEqual(m["rows where input != prefix + new"], 0)
        self.assertEqual((m["old pool sessions (drop long sessions)"], m["old pool calls"]), (2, 6))
        self.assertEqual((m["pool sessions (truncate)"], m["pool calls"]), (3, 8))  # c keeps its first two calls
        self.assertEqual(m["pool users"], 2)
        self.assertAlmostEqual(m["pool codex share of sessions"], 1 / 3)
        self.assertEqual(m["pool sessions cut by truncation"], 1)
        self.assertEqual(m["codex sessions with round 0 prefix > 0"], 1.0)

    def test_matches_uses_the_precision_of_the_expected_number(self):
        self.assertTrue(check_data.matches(21628.5, 21628, 0))
        self.assertTrue(check_data.matches(0.9564, 0.956, 3))
        self.assertFalse(check_data.matches(0.97, 0.98, 2))
        self.assertTrue(check_data.matches(7616, 7600, -2))

    def test_hash_comparison(self):
        import hashlib
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(check_data.sha256_of(self.path), digest)
        self.assertTrue(check_data.hash_matches(self.path, digest))
        self.assertFalse(check_data.hash_matches(self.path, "0" * 64))
        self.assertFalse(check_data.hash_matches(self.path))  # the expected hash belongs to the real file, not this one

    def test_hash_option_prints_match_or_mismatch_only(self):
        done = run_script("check_data.py", "--path", str(self.path), "--hash")
        self.assertEqual(done.stdout.strip(), "mismatch")

    def test_script_prints_only_aggregates_and_exits_1_when_a_fact_differs(self):
        done = run_script("check_data.py", "--path", str(self.path))
        self.assertEqual(done.returncode, 1, done.stderr)  # the synthetic file cannot reproduce the real trace's facts
        self.assertRegex(done.stdout, r"[1-9]\d* fact\(s\) differ")
        for secret in ("u1", "u2", "2026-01"):  # user ids and timestamps from the file must never be printed
            self.assertNotIn(secret, done.stdout)
        self.assertIn("pool sessions (truncate)", done.stdout)


def write_pilot(results_dir, limit, rung, ok_latencies):
    """A pilot log file and summary row for one rung."""
    logs = [RequestLog("s", float(i), 100, 50, 10, float(i), v, v / 10, float(i) + 1, True) for i, v in enumerate(ok_latencies)]
    results.save_logs(results.pilot_log_path(results_dir, limit, rung), logs)
    results.write_json(results.pilot_summary_path(results_dir, limit, rung), {
        "limit": limit, "rung": rung, "requests": len(logs), "failed_fraction": 0.0, "first_token_p50": 1.0, "first_token_p90": max(ok_latencies),
        "inter_token_p50": 0.1, "inter_token_p90": 0.2, "throughput": 1.0, "prefix_hit_rate": None, "kv_usage_max": None})


class RungOptionTests(unittest.TestCase):
    def test_the_three_pilot_scripts_accept_rungs(self):
        for name in ("run_pilot.py", "make_manifest.py", "pick_operating_point.py"):
            done = run_script(name, "--help")
            self.assertIn("--rungs", done.stdout, name)

    def test_plan_capacity_prints_suggested_rungs(self):
        if not config.RAW_TRACE_PATH.exists():
            self.skipTest("the real trace is not in data/raw")
        done = run_script("plan_capacity.py", "--vram-gb", "24")
        self.assertEqual(done.returncode, 0, done.stderr)
        line = next(text_line for text_line in done.stdout.splitlines() if text_line.startswith("suggested rungs:"))
        rungs = [int(x) for x in line.split(":")[1].split("(")[0].split()]
        self.assertTrue(all(r % 10 == 0 and r <= 240 for r in rungs))


class PilotChainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        for limit in ("small", "large"):
            write_pilot(self.dir, limit, 60, [float(v) for v in range(1, 11)])
            write_pilot(self.dir, limit, 120, [float(v) for v in range(1, 41)])  # first-token P90 above 30 s

    def test_pick_applies_the_default_rule_and_writes_the_record(self):
        done = run_script("pick_operating_point.py", results_dir=self.dir)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(results.read_json(self.dir / results.OPERATING_POINT_NAME), {"rung": 60, "chosen_by": "default rule"})
        self.assertIn("rung 60", done.stdout)

    def test_pick_looks_at_every_rung_that_was_run_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)
            for limit in ("small", "large"):
                write_pilot(other, limit, 7, [1.0, 2.0, 3.0])  # a rung that is not in config.PILOT_RUNGS
            done = run_script("pick_operating_point.py", results_dir=other)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(results.read_json(other / results.OPERATING_POINT_NAME)["rung"], 7)

    def test_pick_can_be_limited_to_some_rungs(self):
        run_script("pick_operating_point.py", "--rungs", "60", results_dir=self.dir)
        self.assertEqual(results.read_json(self.dir / results.OPERATING_POINT_NAME)["rung"], 60)
        other = run_script("pick_operating_point.py", "--rungs", "999", results_dir=self.dir)
        self.assertNotEqual(other.returncode, 0)  # no summaries for that rung

    def test_pick_accepts_an_override(self):
        run_script("pick_operating_point.py", "--rung", "120", results_dir=self.dir)
        self.assertEqual(results.read_json(self.dir / results.OPERATING_POINT_NAME)["rung"], 120)

    def test_freeze_writes_p90_of_the_small_limit_pilot_and_refuses_to_overwrite(self):
        run_script("pick_operating_point.py", results_dir=self.dir)
        first = run_script("freeze_targets.py", results_dir=self.dir)
        self.assertEqual(first.returncode, 0, first.stderr)
        targets = results.read_json(self.dir / results.TARGETS_NAME)
        self.assertAlmostEqual(targets["first_token"], 9.1)  # P90 of 1..10
        self.assertAlmostEqual(targets["inter_token"], 0.91)
        self.assertEqual((targets["rung"], targets["limit"], targets["arm"]), (60, "small", "original"))
        second = run_script("freeze_targets.py", "--rung", "120", results_dir=self.dir)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(results.read_json(self.dir / results.TARGETS_NAME)["rung"], 60)  # untouched
        forced = run_script("freeze_targets.py", "--rung", "120", "--force", results_dir=self.dir)
        self.assertEqual(forced.returncode, 0)
        self.assertEqual(results.read_json(self.dir / results.TARGETS_NAME)["rung"], 120)

    def test_pick_does_nothing_but_print_when_the_cache_is_saturated(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)
            write_pilot(other, "small", 60, [1.0, 2.0])
            summary = results.read_json(results.pilot_summary_path(other, "small", 60))
            results.write_json(results.pilot_summary_path(other, "small", 60), {**summary, "prefix_hit_rate": 0.1, "kv_usage_max": 0.99})
            done = run_script("pick_operating_point.py", results_dir=other)
            self.assertIn("FOOTER", done.stdout)
            self.assertFalse((other / results.OPERATING_POINT_NAME).exists())


if __name__ == "__main__":
    unittest.main()
