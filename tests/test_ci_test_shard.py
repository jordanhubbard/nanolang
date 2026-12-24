import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ci_test_shard as shard  # noqa: E402

# One goal with a shared phony helper, a dependent pair, a failing target and a
# target-specific variable that must not be read as a prerequisite.
MAKEFILE = """\
.PHONY: goal helper a b c d fails
helper:
\t@echo helper-ran >> log
a: helper
\t@echo a >> log
b: helper a
\t@echo b >> log
c: | helper
\t@echo c >> log
c: NOTE = x
d:
\t@echo d >> log
fails:
\t@exit 3
goal: a b c
goal: d fails
"""


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.dir.name)
        (self.root / "Makefile").write_text(MAKEFILE)
        self.deps, self.phony = shard.parse_rules(shard.database("Makefile", "goal", self.root))

    def tearDown(self):
        self.dir.cleanup()

    def test_members_follow_make_order_and_ignore_variables(self):
        self.assertEqual(shard.members(self.deps, "goal"), ["a", "b", "c", "d", "fails"])
        self.assertEqual(self.deps["c"], ["helper"])
        self.assertIn("helper", self.phony)

    def test_dependent_members_share_a_group(self):
        self.assertEqual(shard.groups(self.deps, "goal"), [["a", "b"], ["c"], ["d"], ["fails"]])

    def test_plan_partitions_every_member_exactly_once(self):
        for count in range(1, 7):
            shards, loads = shard.plan(self.deps, "goal", count, {"d": 500})
            flat = [name for s in shards for name in s]
            self.assertEqual(sorted(flat), ["a", "b", "c", "d", "fails"])
            self.assertEqual(len(shards), count)
            self.assertAlmostEqual(sum(loads), 500 + 4 * shard.DEFAULT_SECONDS)
        shards, _ = shard.plan(self.deps, "goal", 2, {"d": 500})
        self.assertEqual(shards, [["d"], ["a", "b", "c", "fails"]])

    def test_plan_is_balanced_by_weight_on_the_real_goal(self):
        deps, _ = shard.parse_rules(shard.database("Makefile.gnu", "test-units", ROOT))
        names = shard.members(deps, "test-units")
        self.assertIn("test-units-c-transpiler", names)
        weights = shard.load_weights(shard.DEFAULT_WEIGHTS)
        shards, loads = shard.plan(deps, "test-units", 6, weights)
        self.assertEqual(sorted(n for s in shards for n in s), sorted(names))
        biggest = max(sum(shard.estimate(n, weights) for n in g) for g in shard.groups(deps, "test-units"))
        self.assertLessEqual(max(loads) - min(loads), biggest)

    def test_measured_weights_take_precedence_over_estimates(self):
        weights = self.root / "weights.json"
        weights.write_text(json.dumps({"estimated_seconds": {"a": 600, "d": 300}, "seconds": {"a": 30}}))
        self.assertEqual(shard.load_weights(weights), {"a": 30.0, "d": 300.0})
        weights.write_text('{"estimated_seconds": {"d": Infinity}}')
        with self.assertRaisesRegex(RuntimeError, "estimated_seconds"):
            shard.load_weights(weights)

    def test_nanoisa_module_uses_the_c_seed_without_the_legacy_bootstrap(self):
        deps, _ = shard.parse_rules(shard.database("Makefile.gnu", "test-units", ROOT))
        prerequisites = shard.closure(deps, "test-nanoisa-module")
        self.assertIn("bin/nanoc_c", prerequisites)
        self.assertIn("modules-index", prerequisites)
        self.assertNotIn("build", prerequisites)
        self.assertNotIn(".stage2.built", prerequisites)

    def test_source_borrow_and_inline_owned_share_a_shard_with_independent_recipes(self):
        deps, _ = shard.parse_rules(shard.database("Makefile.gnu", "test-units", ROOT))
        source = "test-source-borrow-emission"
        inline = "test-inline-owned-construction"
        for target in (source, inline, "test-local-binding-metadata"):
            self.assertIn(target, deps["test-units"])
            self.assertIn("obj/test_local_bindings", deps[target])
        source_group = next(group for group in shard.groups(deps, "test-units") if source in group)
        self.assertEqual(source_group, [source, inline])
        self.assertNotIn(source, shard.closure(deps, inline))
        self.assertNotIn(inline, shard.closure(deps, source))

    def test_run_times_each_target_skips_done_helpers_and_continues_after_failure(self):
        report = self.root / "out" / "report.json"
        with redirect_stdout(io.StringIO()) as out:
            results = shard.run_shard("Makefile", ["a", "fails", "b", "c"], [], self.deps, self.phony,
                                      report, "shard 1/1", root=self.root)
        self.assertEqual([r["status"] for r in results], ["pass", "fail", "pass", "pass"])
        self.assertEqual(results[1]["exit_code"], 2)
        # helper ran once although a, b and c all reach it, and b did not repeat a.
        self.assertEqual((self.root / "log").read_text().split(), ["helper-ran", "a", "b", "c"])
        self.assertIn("::error::fails failed", out.getvalue())
        saved = json.loads(report.read_text())
        self.assertEqual(saved["planned"], 4)
        self.assertEqual([r["target"] for r in saved["results"]], ["a", "fails", "b", "c"])

    def test_source_borrow_storage_is_scoped_to_one_shard_and_its_two_targets(self):
        source, inline = shard.SOURCE_BORROW_TARGETS
        seen = []

        def capture(argv, cwd, env):
            directory = env.get(shard.SOURCE_BORROW_PRODUCER_DIR)
            if directory:
                self.assertTrue(pathlib.Path(directory).is_dir())
            seen.append(directory)
            return subprocess.CompletedProcess(argv, 0)

        with patch.dict(os.environ, {shard.SOURCE_BORROW_PRODUCER_DIR: "foreign"}):
            for targets in ([source, "c", inline], [source, inline], [inline]):
                with redirect_stdout(io.StringIO()):
                    shard.run_shard("Makefile", targets, [], self.deps, self.phony,
                                    None, "shard 1/1", runner=capture, root=self.root)
        self.assertEqual(seen, [seen[0], None, seen[0], seen[3], seen[3], None])
        self.assertNotEqual(seen[0], seen[3])
        for directory in (seen[0], seen[3]):
            self.assertIsNotNone(directory)
            self.assertFalse(pathlib.Path(directory).exists())

    def test_cli_run_reports_failure_and_rejects_non_variables(self):
        def cli(*args):
            with redirect_stdout(io.StringIO()):
                return shard.main(["run", "--root", str(self.root), "--makefile", "Makefile", "--goal", "goal",
                                   "--weights", str(self.root / "none.json"), *args])
        self.assertEqual(cli("--count", "4", "--index", "0", "NOTE=1"), 0)  # shard holding a, b
        self.assertEqual(cli("--count", "4", "--index", "3"), 1)  # shard holding fails
        self.assertEqual(cli("--count", "2", "--index", "2"), 2)
        self.assertEqual(cli("--count", "2", "--index", "0", "clean"), 2)

    def test_interrupted_first_target_leaves_an_incomplete_report(self):
        report = self.root / "report.json"
        report.write_text("stale result")

        def interrupted(argv, cwd, env):
            raise KeyboardInterrupt

        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            shard.run_shard("Makefile", ["a", "b"], [], self.deps, self.phony,
                            report, "shard 1/1", runner=interrupted, root=self.root)
        self.assertEqual(json.loads(report.read_text()),
                         dict(label="shard 1/1", planned=2, seconds=0, results=[]))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(shard.summarize([report], None, 40), 1)

    def test_failed_report_replace_preserves_the_previous_report(self):
        report = self.root / "report.json"
        shard.write_report(report, "shard 1/1", [], 0, 1)
        previous = report.read_bytes()
        with patch.object(pathlib.Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                shard.write_report(report, "shard 1/1",
                                   [dict(target="a", seconds=1.0, status="pass", exit_code=0)], 1, 1)
        self.assertEqual(report.read_bytes(), previous)
        self.assertEqual(list(self.root.glob(".report.json.*")), [])

    def test_summarize_ranks_flags_incomplete_and_refreshes_weights(self):
        first = self.root / "one.json"
        second = self.root / "two.json"
        first.write_text(json.dumps(dict(label="shard 1/2", planned=2, seconds=9,
                                         results=[dict(target="a", seconds=7.0, status="pass", exit_code=0),
                                                  dict(target="b", seconds=2.0, status="pass", exit_code=0)])))
        second.write_text(json.dumps(dict(label="shard 2/2", planned=2, seconds=5,
                                          results=[dict(target="d", seconds=5.0, status="pass", exit_code=0)])))
        weights = self.root / "weights.json"
        estimates = {"a": 70, "c": 30}
        weights.write_text(json.dumps({"_source": "kept", "estimated_seconds": estimates, "seconds": {"old": 3}}))
        with redirect_stdout(io.StringIO()) as out:
            code = shard.summarize([first, second], weights, 2)
        self.assertEqual(code, 1)
        text = out.getvalue()
        self.assertIn("::error::shard 2/2: 1/2 targets finished", text)
        self.assertLess(text.index("a\n"), text.index("d\n"))
        self.assertNotIn("  b\n", text.split("Slowest")[1])
        self.assertEqual(json.loads(weights.read_text()),
                         {"_source": "kept", "estimated_seconds": estimates,
                          "seconds": {"a": 7.0, "b": 2.0, "d": 5.0, "old": 3}})

    def test_script_runs_as_a_program(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/ci_test_shard.py"), "plan", "--count", "6"],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.count("shard "), 6)

    def test_verify_plan_requires_each_exact_passing_report(self):
        paths = [self.root / f"report-{index}.json" for index in (1, 2)]
        weights = self.root / "measured.json"

        def write(path, label, targets, planned, exit_code=0):
            rows = [dict(target=name, status="pass", seconds=1, exit_code=exit_code) for name in targets]
            shard.write_report(path, label, rows, len(rows), planned)

        def verify():
            with redirect_stdout(io.StringIO()) as out:
                code = shard.main([
                    "summarize", "--verify-plan", "--count", "2", "--root", str(self.root),
                    "--makefile", "Makefile", "--goal", "goal", "--weights", str(self.root / "none.json"),
                    "--weights-out", str(weights), *(str(path) for path in paths),
                ])
            return code, out.getvalue()

        write(paths[0], "shard 1/2", ["a", "b", "fails"], 3)
        write(paths[1], "shard 2/2", ["c", "d"], 2)
        self.assertEqual(verify()[0], 0)

        for label, targets, planned, exit_code, message in [
            ("shard 1/2", ["a", "b", "fails"], 3, 0, "repeated report"),
            ("shard 3/2", ["c", "d"], 2, 0, "unexpected or repeated report"),
            ("shard 2/2", ["c"], 1, 0, "does not match my Make shard plan"),
            ("shard 2/2", ["c", "b"], 2, 0, "does not match my Make shard plan"),
            ("shard 2/2", ["d", "c"], 2, 0, "does not match my Make shard plan"),
            ("shard 2/2", ["c"], 2, 0, "1/2 targets finished"),
            ("shard 2/2", ["c", "d"], 2, 1, "c failed"),
        ]:
            with self.subTest(label=label, targets=targets, planned=planned, exit_code=exit_code):
                weights.unlink(missing_ok=True)
                write(paths[1], label, targets, planned, exit_code)
                code, output = verify()
                self.assertEqual(code, 1)
                self.assertIn(message, output)
                measured = json.loads(weights.read_text())["seconds"]
                self.assertIn("a", measured)
                self.assertEqual("c" in measured, message == "1/2 targets finished")

        paths[1].unlink()
        paths.pop()
        code, output = verify()
        self.assertEqual(code, 1)
        self.assertIn("shard 2/2: missing report", output)

    def test_verify_plan_keeps_a_valid_prefix_after_an_invalid_report(self):
        invalid = self.root / "invalid.json"
        partial = self.root / "partial.json"
        weights = self.root / "measured.json"
        expected = {"shard 1/1": ["a", "b"]}
        rows = [dict(target="a", status="pass", seconds=3.0, exit_code=0)]
        shard.write_report(partial, "shard 1/1", rows, 3.0, 2)

        for contents, message in [
            ('{"label":', "invalid timing report"),
            (json.dumps(dict(label="shard 1/1", planned=2, seconds=1.0,
                             results=[dict(rows[0], exit_code=False)])), "invalid timing report"),
            (json.dumps(dict(label="shard 1/1", planned=2, seconds=1.0,
                             results=[dict(rows[0], target="c")])), "does not match my Make shard plan"),
        ]:
            with self.subTest(message=message, contents=contents):
                weights.unlink(missing_ok=True)
                invalid.write_text(contents)
                with redirect_stdout(io.StringIO()) as out:
                    code = shard.summarize([invalid, partial], weights, 10, expected)
                self.assertEqual(code, 1)
                self.assertIn(message, out.getvalue())
                self.assertIn("shard 1/1: 1/2 targets finished", out.getvalue())
                self.assertIn("3.0s  pass  a", out.getvalue())
                self.assertEqual(json.loads(weights.read_text())["seconds"], {"a": 3.0})


if __name__ == "__main__":
    unittest.main()
