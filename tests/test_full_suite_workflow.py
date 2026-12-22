"""I check that my scheduled Full Suite workflow runs all of `make test` within its budget (#1378)."""
import os
import pathlib
import subprocess
import sys
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ci_test_shard  # noqa: E402

RELEASE_GATE_MINUTES = 240


def runs(job):
    return "\n".join(str(step.get("run", "")) for step in job["steps"])


def step(job, name):
    return next(s for s in job["steps"] if s.get("name") == name)


class FullSuiteWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = yaml.safe_load((ROOT / ".github/workflows/full-suite.yml").read_text())
        cls.jobs = cls.workflow["jobs"]
        # PyYAML reads the bare `on:` key as the boolean True.
        cls.triggers = cls.workflow.get("on", cls.workflow.get(True))

    def test_runs_on_a_schedule_and_on_demand(self):
        self.assertIn("workflow_dispatch", self.triggers)
        self.assertTrue(self.triggers["schedule"][0]["cron"].strip())
        self.assertNotIn("pull_request", self.triggers)
        self.assertNotIn("NANO_SHADOW_TIMEOUT_SECONDS", self.workflow["env"])

    def test_every_job_and_step_fits_the_hosted_budget(self):
        for name, job in self.jobs.items():
            with self.subTest(job=name):
                self.assertLess(job["timeout-minutes"], RELEASE_GATE_MINUTES)
                bounded = sum(s.get("timeout-minutes", 0) for s in job["steps"])
                self.assertLessEqual(bounded, job["timeout-minutes"])
        for name in ("units", "rest"):
            packages = step(self.jobs[name], "Install dependencies")["run"].split()
            self.assertIn("llvm", packages)
            self.assertIn("lld", packages)
            self.assertTrue(step(self.jobs[name], "Install Wasmtime")["with"]["version"].startswith("v"))
            for s in self.jobs[name]["steps"]:
                if "make " in str(s.get("run", "")) or "ci_test_shard.py run" in str(s.get("run", "")):
                    self.assertIn("timeout-minutes", s, s["name"])

    def test_units_shards_cover_test_units_with_the_declared_count(self):
        job = self.jobs["units"]
        shards = job["strategy"]["matrix"]["shard"]
        self.assertEqual(shards, list(range(1, len(shards) + 1)))
        self.assertEqual(int(self.workflow["env"]["FULL_SUITE_SHARDS"]), len(shards))
        self.assertFalse(job["strategy"]["fail-fast"])
        run = step(job, "Run this shard of test-units")["run"]
        self.assertIn("ci_test_shard.py run --goal test-units", run)
        self.assertIn('--count "$FULL_SUITE_SHARDS"', run)
        self.assertIn("--index $(( ${{ matrix.shard }} - 1 ))", run)
        self.assertIn("--weights scripts/full_suite_weights.json", run)
        # The shard selects the same corpus compiler `make test` passes to test-impl.
        self.assertIn('NANOLANG_COMPILER="$PWD/bin/nanoc_c"', run)
        self.assertIn("ln -sf nanoc_c bin/nanoc", run)
        self.assertIn("make build", runs(job))
        self.assertEqual(step(job, "Retain shard timing")["if"], "always()")

    def test_rest_runs_make_test_without_only_test_units(self):
        run = runs(self.jobs["rest"])
        self.assertIn("make test TEST_IMPL_GOAL=test-impl-tail", run)
        self.assertNotIn("test-units", run)
        test_step = step(self.jobs["rest"], "Run make test without test-units")
        timeout = int(test_step["run"].split("TEST_TIMEOUT=", 1)[1].split()[0])
        self.assertLess(timeout, test_step["timeout-minutes"] * 60)

    def test_verdict_requires_both_halves_and_every_shard_report(self):
        job = self.jobs["full-suite"]
        self.assertEqual(set(job["needs"]), {"units", "rest"})
        self.assertEqual(job["if"], "always()")
        decide = step(job, "Decide from both halves")
        self.assertIn("needs.units.result", decide["env"]["UNITS"])
        self.assertIn("needs.rest.result", decide["env"]["REST"])
        self.assertIn('test "$UNITS" = success && test "$REST" = success && test "$SUMMARY" = success',
                      decide["run"])
        summary = step(job, "Rank the suite and refresh shard weights")
        self.assertIn('test "${#reports[@]}" -eq "$FULL_SUITE_SHARDS"', summary["run"])
        self.assertIn("--weights-out", summary["run"])

    def test_weights_file_is_valid(self):
        ci_test_shard.load_weights(ROOT / "scripts/full_suite_weights.json")


def make_dry_run(*args):
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES")}
    # I inspect the outer recipe. GNU Make otherwise executes recursive recipes even with -n.
    return subprocess.run(["make", "-f", "Makefile.gnu", "-n", "--no-print-directory", "MAKE=true", *args],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


class TestImplSplitTests(unittest.TestCase):
    """`make test` still runs test-units then the tail; the tail alone omits test-units."""

    def test_test_impl_is_test_units_then_the_tail(self):
        deps, _ = ci_test_shard.parse_rules(ci_test_shard.database("Makefile.gnu", "test-impl"))
        self.assertEqual(deps["test-impl"], ["test-units"])
        self.assertNotIn("test-units", ci_test_shard.closure(deps, "test-impl-tail"))
        recipe = (ROOT / "Makefile.gnu").read_text().split("\ntest-impl: test-units\n", 1)[1]
        self.assertEqual(recipe.split("\n", 1)[0], "\t@$(MAKE) --no-print-directory test-impl-tail")

    def test_make_test_selects_the_impl_goal(self):
        text = (ROOT / "Makefile.gnu").read_text()
        self.assertIn("TEST_IMPL_GOAL ?= test-impl\n", text)
        self.assertIn('$(MAKE) $(TEST_IMPL_GOAL) NANOLANG_COMPILER="$(abspath $(COMPILER_C))"', text)

    def test_parallel_test_waits_for_the_guide_checkers_compiler(self):
        deps, _ = ci_test_shard.parse_rules(ci_test_shard.database("Makefile.gnu", "test"))
        self.assertIn("bin/nanoc_c", deps["build/userguide/userguide_snippets_check"])

    def test_source_borrow_and_inline_owned_tests_can_run_on_separate_shards(self):
        deps, _ = ci_test_shard.parse_rules(ci_test_shard.database("Makefile.gnu", "test-units"))
        source = "test-source-borrow-emission"
        inline = "test-inline-owned-construction"
        for target in (source, inline, "test-local-binding-metadata"):
            self.assertIn(target, deps["test-units"])
            self.assertIn("obj/test_local_bindings", deps[target])
        source_group = next(group for group in ci_test_shard.groups(deps, "test-units") if source in group)
        self.assertNotIn(inline, source_group)

    def test_tail_dry_run_reaches_the_complete_suite(self):
        result = make_dry_run("test-impl-tail")
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        for marker in ("python3 -m unittest tests.test_bootstrap_messages",
                       "./tests/run_all_tests.sh", "test-negative", "tests/test_proptest.sh"):
            self.assertIn(marker, result.stdout)


if __name__ == "__main__":
    unittest.main()
