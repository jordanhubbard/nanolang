"""I check that `make examples` is a pre-release qualification gate and not a per-PR check.

Task 01a287cb moved the strict example build out of per-PR CI into
.github/workflows/pre-release-examples.yml. These tests hold both halves of that
decision and the build/test/infra classification its receipts depend on.
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import examples_qualification as eq  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "examples_qualification"
WORKFLOW = ROOT / ".github" / "workflows" / "pre-release-examples.yml"
HOSTED_MAXIMUM_MINUTES = 360
PER_PR_EVENTS = {"pull_request", "pull_request_target", "merge_group"}


def load(path):
    data = yaml.safe_load(path.read_text())
    # PyYAML reads the bare `on:` key as the boolean True.
    return data, data.get("on", data.get(True))


def runs(job):
    return "\n".join(str(s.get("run", "")) for s in job.get("steps", []))


class PreReleaseWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow, cls.triggers = load(WORKFLOW)
        cls.jobs = cls.workflow["jobs"]

    def test_is_never_triggered_per_pull_request(self):
        self.assertFalse(PER_PR_EVENTS & set(self.triggers), self.triggers)

    def test_runs_on_demand_and_for_releases(self):
        self.assertIn("workflow_dispatch", self.triggers)
        self.assertEqual(self.triggers["workflow_dispatch"]["inputs"]["release"]["default"], "v5.2.0")
        push = self.triggers["push"]
        self.assertIn("v*", push["tags"])
        self.assertIn("release/**", push["branches"])
        # A plain push to main or develop is per-merge CI, not pre-release.
        self.assertFalse({"main", "develop"} & set(push["branches"]))

    def test_runs_make_examples_on_every_supported_platform(self):
        job = self.jobs["examples"]
        legs = job["strategy"]["matrix"]["include"]
        platforms = [leg["platform"] for leg in legs]
        self.assertEqual(platforms, list(eq.PLATFORMS))
        self.assertEqual(self.workflow["env"]["EXPECTED_PLATFORMS"], ",".join(platforms))
        self.assertFalse(job["strategy"]["fail-fast"])
        runners = {leg["platform"]: leg["runner"] for leg in legs}
        # ubuntu-latest carries binutils 2.46, which my capture predicate refuses.
        self.assertEqual(runners["linux-x64"], "ubuntu-24.04")
        self.assertEqual(runners["linux-arm64"], "ubuntu-24.04-arm")
        # macos-14 is retired on hosted runners (run 50244377612).
        self.assertEqual(runners["macos-arm64"], "xcode-27")
        self.assertEqual(runners["windows-arm64"], "windows-11-arm")
        self.assertIn("examples_qualification.py run", runs(job))

    def test_receipt_requires_every_leg(self):
        job = self.jobs["receipt"]
        self.assertEqual(job["needs"], "examples")
        self.assertEqual(job["if"], "always()")
        text = runs(job)
        self.assertIn("examples_qualification.py aggregate", text)
        self.assertIn('--expected "$EXPECTED_PLATFORMS"', text)

    def test_every_job_and_step_fits_its_budget(self):
        for name, job in self.jobs.items():
            with self.subTest(job=name):
                self.assertLessEqual(job["timeout-minutes"], HOSTED_MAXIMUM_MINUTES)
                bounded = sum(s.get("timeout-minutes", 0) for s in job["steps"])
                self.assertLessEqual(bounded, job["timeout-minutes"])

    def test_examples_default_command_is_make_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            # --setup-outcome short-circuits before any command runs.
            rc = eq.main(["run", "--release", "v5.2.0", "--platform", "p", "--commit", "c",
                          "--setup-outcome", "dependency-install-failure",
                          "--log", f"{tmp}/l.log", "--receipt", f"{tmp}/r.json"])
            receipt = json.loads(pathlib.Path(tmp, "r.json").read_text())
        self.assertEqual(rc, 1)
        self.assertEqual(receipt["command"], ["make", "examples", "EXAMPLES_TIMEOUT=2400"])
        self.assertEqual(receipt["class"], "infra")


class PerPullRequestCITests(unittest.TestCase):
    def test_no_per_pr_workflow_runs_make_examples(self):
        for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
            if path == WORKFLOW:
                continue
            workflow, triggers = load(path)
            if not (PER_PR_EVENTS & set(triggers or {})):
                continue
            for name, job in workflow.get("jobs", {}).items():
                with self.subTest(workflow=path.name, job=name):
                    self.assertNotRegex(runs(job), r"make\s+examples(\s|$)")

    def test_required_strict_examples_context_still_reports(self):
        # The live ruleset requires "Strict examples (x64)"; removing the job would stall merges.
        workflow, _ = load(ROOT / ".github" / "workflows" / "ci.yml")
        job = workflow["jobs"]["examples"]
        self.assertEqual(job["name"], "Strict examples (${{ matrix.arch }})")
        self.assertEqual(job["strategy"]["matrix"]["include"][0]["arch"], "x64")
        self.assertIn("make test-examples-regressions", runs(job))


class ClassificationTests(unittest.TestCase):
    def check(self, log, exit_code, cls, cause, setup="success"):
        result = eq.classify(log, exit_code, setup)
        self.assertEqual((result["class"], result["cause"]), (cls, cause), result)
        return result

    def test_pass(self):
        result = eq.classify("✅ Examples built successfully!\n", 0)
        self.assertEqual(result["verdict"], "pass")
        self.assertIsNone(result["class"])

    def test_real_unqualified_assembler_log_is_infra(self):
        # Captured from `make examples` on an Ubuntu 26.04 host (GNU as 2.46).
        log = (FIXTURES / "unqualified_assembler.log").read_text()
        result = self.check(log, 2, "infra", "unsupported-toolchain")
        self.assertEqual(result["failed_targets"], ["nl_dispatch_counter", "examples-core"])

    def test_infra_signals(self):
        self.check("cc1: fatal error: No space left on device\n", 2, "infra", "disk-full")
        quota = self.check("program.c:1:1: fatal error: Disk quota exceeded\n"
                           "make: *** [Makefile:3: examples-core] Error 1\n",
                           2, "infra", "disk-full")
        self.assertEqual(quota["failed_targets"], ["examples-core"])
        self.check("x\n", 137, "infra", "out-of-memory")
        self.check("x\n", 142, "infra", "deadline-exceeded")
        self.check("Alarm clock\nmake: *** [all] Error 142\n", 2, "infra", "deadline-exceeded")
        for diagnostic in ("Alarm clock", "Alarm clock: 14", "Error 142"):
            with self.subTest(diagnostic=diagnostic):
                result = self.check(f"make: *** [Makefile.gnu:3823: examples-core] {diagnostic}\n",
                                    2, "infra", "deadline-exceeded")
                self.assertEqual(result["failed_targets"], ["examples-core"])
        self.check("curl: (6) Could not resolve host: github.com\n", 2, "infra", "network")
        self.check("API rate limit exceeded\n", 1, "infra", "rate-limited")
        self.check("Package sdl2 was not found in the pkg-config search path.\n", 2,
                   "infra", "missing-dependency")
        self.check("x.c:1:10: fatal error: SDL.h: No such file or directory\n", 2,
                   "infra", "missing-dependency")
        self.check("", 1, "infra", "setup-dependency-install-failure",
                   setup="dependency-install-failure")

    def test_real_macos_module_package_refusal_is_infra(self):
        # Captured from hosted run 50244536207 (macos-arm64 on xcode-27).
        log = (FIXTURES / "macos_sdl_mixer_package.log").read_text()
        result = self.check(log, 2, "infra", "missing-dependency")
        self.assertIn("SDL2_mixer", result["evidence"])
        self.assertEqual(result["failed_targets"], ["sdl_nanoviz", "examples-core"])

    def test_test_signals(self):
        self.check("  Shadow test 'add' FAILED: 1 failure(s)\nmake: *** [a] Error 1\n", 2,
                   "test", "shadow-test")
        self.check("Assertion failed at line 3, column 5\n", 2, "test", "assertion")
        self.check("Segmentation fault (core dumped)\n", 139, "test", "crash")
        self.check("I will not publish after File shadow failure (status 3).\n",
                   2, "test", "shadow-test")

    def test_build_signals(self):
        self.check("/tmp/x.c:12:3: error: unknown type name 'foo'\n", 2, "build", "c-compile")
        self.check("D:/a/_temp/msys64/clangarm64/include/c++/v1/fstream:1116:9: error: "
                   "no member named 'nl_win_fflush' in namespace 'std'\r\n"
                   "Error: Failed to compile module bullet\n", 2, "build", "c-compile")
        self.check("x.o: undefined reference to `bar'\n", 2, "build", "link")
        self.check("Error at line 4: Type mismatch\n", 2, "build", "nanoc")
        self.check("I cannot retain the original source of this File service declaration.\n"
                   "make[1]: *** [Makefile:852: ../bin/file_service_roundtrip] Error 1\n",
                   2, "build", "nanoc")
        self.check("seed.c:12:3: error: unknown type name 'foo'\n", 1,
                   "build", "c-compile", setup="stage1-failure")
        self.check("D:/a/nanolang/modules/readline/readline_helpers.c:14:10: fatal error: "
                   "'sys/select.h' file not found\n", 2, "build", "unsupported-platform-header")
        self.check("I cannot start my shadow child: Function not implemented.\n"
                   "I will not publish after File shadow failure (status 5).\n",
                   2, "build", "unsupported-shadow-supervisor")

    def test_stage1_receipt_preserves_and_classifies_setup_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            diagnostic = "cc1: fatal error: No space left on device\n"
            (root / "stage1.log").write_text(diagnostic)
            rc = eq.main(["run", "--release", "v5.2.0", "--platform", "linux-x64",
                          "--setup-outcome", "stage1-failure",
                          "--setup-log", str(root / "stage1.log"),
                          "--log", str(root / "leg.log"),
                          "--receipt", str(root / "leg.json")])
            receipt = json.loads((root / "leg.json").read_text())
            self.assertIn(diagnostic, (root / "leg.log").read_text())
        self.assertEqual(rc, 1)
        self.assertEqual((receipt["class"], receipt["cause"]), ("infra", "disk-full"))
        self.assertIn("stage1", receipt["failed_targets"])

    def test_unrecognized_failure_is_build_and_flagged(self):
        result = self.check("something odd\n", 3, "build", "unrecognized")
        self.assertFalse(result["recognized"])

    def test_infra_wins_over_downstream_build_noise(self):
        log = ("fatal error: SDL.h: No such file or directory\n"
               "Error: Failed to build module 'sdl'\n"
               "make[1]: *** [Makefile:1: ../bin/x] Error 1\n")
        self.check(log, 2, "infra", "missing-dependency")


class AggregateTests(unittest.TestCase):
    EXPECTED = ["linux-x64", "linux-arm64", "macos-arm64"]

    def leg(self, platform, verdict="pass", cls=None, commit="abc"):
        return {"schema": eq.SCHEMA_LEG, "platform": platform, "verdict": verdict, "release": "v5.2.0",
                "class": cls, "cause": None, "commit": commit, "examples_built": 100}

    def test_all_legs_pass(self):
        r = eq.aggregate([self.leg(p) for p in self.EXPECTED], self.EXPECTED, "v5.2.0", "abc")
        self.assertEqual(r["verdict"], "pass")
        self.assertEqual(r["failures_by_class"], {"build": [], "test": [], "infra": []})

    def test_missing_leg_is_an_infra_failure(self):
        r = eq.aggregate([self.leg("linux-x64"), self.leg("linux-arm64")], self.EXPECTED,
                         "v5.2.0", "abc")
        self.assertEqual(r["verdict"], "fail")
        self.assertEqual(r["failures_by_class"]["infra"], ["macos-arm64"])

    def test_failures_are_grouped_by_class(self):
        legs = [self.leg("linux-x64", "fail", "build"), self.leg("linux-arm64", "fail", "test"),
                self.leg("macos-arm64")]
        r = eq.aggregate(legs, self.EXPECTED, "v5.2.0", "abc")
        self.assertEqual(r["failures_by_class"],
                         {"build": ["linux-x64"], "test": ["linux-arm64"], "infra": []})

    def test_leg_from_another_commit_does_not_count(self):
        legs = [self.leg(p) for p in self.EXPECTED[:2]] + [self.leg("macos-arm64", commit="old")]
        r = eq.aggregate(legs, self.EXPECTED, "v5.2.0", "abc")
        self.assertEqual(r["verdict"], "fail")
        self.assertEqual(r["legs"][2]["cause"], "commit-mismatch")

    def test_aggregate_rejects_duplicate_and_mismatched_leg_receipts(self):
        legs = [dict(self.leg(p), run_url="run/42") for p in self.EXPECTED]
        for replacement, cause in (
            ([legs[-1], legs[-1]], "duplicate-receipt"),
            ([dict(legs[-1], release="v5.2.1")], "receipt-identity-mismatch"),
            ([dict(legs[-1], run_url="run/41")], "receipt-identity-mismatch"),
        ):
            with self.subTest(replacement=replacement):
                r = eq.aggregate(legs[:-1] + replacement, self.EXPECTED, "v5.2.0", "abc", "run/42")
                self.assertEqual(r["verdict"], "fail")
                self.assertEqual(r["legs"][-1]["cause"], cause)

    def test_aggregate_cli_reads_leg_files_and_sets_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            for p in self.EXPECTED:
                d = pathlib.Path(tmp, "legs", f"examples-qualification-{p}")
                d.mkdir(parents=True)
                (d / f"{p}.json").write_text(json.dumps(self.leg(p)))
                (d / f"{p}.log").write_text("log\n")
            out = pathlib.Path(tmp, "receipt.json")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "examples_qualification.py"), "aggregate",
                 "--legs-dir", f"{tmp}/legs", "--expected", ",".join(self.EXPECTED),
                 "--release", "v5.2.0", "--commit", "abc", "--output", str(out)],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(json.loads(out.read_text())["verdict"], "pass")

    def test_publication_receipt_must_match_run_release_commit_and_platforms(self):
        commit = "a" * 40
        run_url = "https://github.com/jordanhubbard/nanolang/actions/runs/42"
        legs = [dict(self.leg(p, commit=commit), exit_code=0, failed_targets=[],
                     log_sha256="b" * 64, run_url=run_url) for p in eq.PLATFORMS]
        receipt = eq.aggregate(legs, list(eq.PLATFORMS), "v5.2.0", commit)
        receipt["run_url"] = run_url
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "receipt.json")
            args = ["verify", "--receipt", str(path), "--release", "v5.2.0",
                    "--commit", commit, "--run-url", run_url]
            self.assertEqual(eq.main(args), 1)
            path.write_text(json.dumps(receipt))
            self.assertEqual(eq.main(args), 0)
            for changes in ({"commit": "c" * 40}, {"release": "v5.2.1"},
                            {"run_url": run_url + "0"}, {"verdict": "fail"},
                            {"legs": receipt["legs"][:-1]},
                            {"legs": [dict(receipt["legs"][0], exit_code=2), *receipt["legs"][1:]]}):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps({**receipt, **changes}))
                    self.assertEqual(eq.main(args), 1)


if __name__ == "__main__":
    unittest.main()
