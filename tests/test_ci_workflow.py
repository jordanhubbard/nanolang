import itertools
import json
import os
import pathlib
import subprocess
import tempfile
import unittest

import yaml


ROOT = pathlib.Path(__file__).resolve().parents[1]


class CIWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        cls.jobs = workflow["jobs"]

    def test_proposed_merge_contexts_have_pr_producers(self):
        workflows = ROOT / ".github/workflows"
        qualification = yaml.load(
            (workflows / "retirement-qualification.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        events = qualification["on"]
        self.assertIn("main", events["pull_request"]["branches"])
        self.assertNotIn("paths", events["pull_request"])
        self.assertNotIn("paths-ignore", events["pull_request"])
        self.assertIn("paths", events["push"])
        job = qualification["jobs"]["retirement"]
        self.assertNotIn("if", job)
        matrix = job["strategy"]["matrix"]
        names = {
            job["name"].replace("${{ matrix.corpus }}", corpus).replace("${{ matrix.os }}", os_name)
            for corpus, os_name in itertools.product(matrix["corpus"], matrix["os"])
        }
        build = self.jobs["build-and-test"]
        for leg in build["strategy"]["matrix"]["include"]:
            names.add(build["name"].replace("${{ matrix.os }}", leg["os"]).replace(
                "${{ matrix.arch || 'x64' }}", leg.get("arch", "x64")
            ))
        examples = self.jobs["examples"]
        for leg in examples["strategy"]["matrix"]["include"]:
            names.add(examples["name"].replace("${{ matrix.arch }}", leg["arch"]))
        names.add(self.jobs["sanitizers"]["name"])
        payload = json.loads((ROOT / "docs/release-gates/proposed-ruleset.json").read_text())
        required = next(rule for rule in payload["rules"] if rule["type"] == "required_status_checks")
        self.assertCountEqual(names, [check["context"] for check in required["parameters"]["required_status_checks"]])

    def test_prs_cannot_skip_long_jobs_after_a_documentation_push(self):
        command = next(step["run"] for step in self.jobs["changes"]["steps"] if step.get("id") == "changed")
        with tempfile.TemporaryDirectory() as directory:
            work = pathlib.Path(directory)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid", *args],
                    cwd=work,
                    text=True,
                ).strip()

            git("init", "--quiet")
            git("remote", "add", "origin", ".")
            git("commit", "--quiet", "--allow-empty", "-m", "Base")
            before = git("rev-parse", "HEAD")
            (work / "README.md").write_text("Documentation\n", encoding="utf-8")
            git("add", "README.md")
            git("commit", "--quiet", "-m", "Documentation")
            after = git("rev-parse", "HEAD")
            (work / "scripts").mkdir()
            (work / "scripts/ci_changed.py").write_bytes((ROOT / "scripts/ci_changed.py").read_bytes())
            output = work / "github-output"
            for event, expected in (("pull_request", "true"), ("push", "false"), ("workflow_dispatch", "true")):
                with self.subTest(event=event):
                    output.write_text("", encoding="utf-8")
                    env = dict(os.environ, EVENT=event, BEFORE=before, AFTER=after, GITHUB_OUTPUT=str(output))
                    subprocess.run(["bash", "-e", "-c", command], cwd=work, env=env, check=True,
                                   capture_output=True, text=True)
                    self.assertEqual(output.read_text(encoding="utf-8"), f"code={expected}\n")

    def test_ci_omits_retired_coverage_jobs(self):
        self.assertNotIn("coverage-bootstrap", self.jobs)
        self.assertNotIn("coverage", self.jobs)

    def test_required_test_jobs_use_bounded_suite(self):
        commands = "\n".join(
            str(step.get("run", "")) for step in self.jobs["build-and-test"]["steps"]
        )
        self.assertIn("make test-quick", commands)
        self.assertNotIn("make test ", commands)

    def test_sanitizers_have_instrumented_runtime_budget(self):
        job = self.jobs["sanitizers"]
        self.assertGreaterEqual(job["timeout-minutes"], 150)
        test_step = next(
            step for step in job["steps"] if step["name"] == "Run tests with sanitizers"
        )
        self.assertGreaterEqual(test_step["timeout-minutes"], 120)

    def test_sanitizers_bootstrap_real_generations_before_tests(self):
        job=self.jobs["sanitizers"]
        env=job["env"]
        self.assertIn("-O3",env["CFLAGS"].split())
        for flags in ("CFLAGS","LDFLAGS"):
            self.assertIn("-fsanitize=address,undefined",env[flags].split())
        commands=[str(step.get("run","")) for step in job["steps"]]
        bootstrap=next(i for i,c in enumerate(commands) if "make bootstrap3 " in c)
        tests=next(i for i,c in enumerate(commands) if "make test-units " in c)
        self.assertLess(bootstrap,tests)
        for command in commands:
            if any(target in command for target in ("make sanitize ","make bootstrap3 ","make test-units ")):
                self.assertIn('CFLAGS="$CFLAGS" LDFLAGS="$LDFLAGS"',command)

    def test_sanitizer_continuation_requires_the_successful_exact_checkpoint(self):
        first = self.jobs["sanitizers-stage1"]
        final = self.jobs["sanitizers"]
        self.assertIn("sanitizers-stage1", final["needs"])
        self.assertIn("always()", final["if"])
        first_commands = "\n".join(s.get("run", "") for s in first["steps"])
        self.assertIn("make bootstrap1 ", first_commands)
        self.assertNotIn("make bootstrap3 ", first_commands)
        self.assertIn("ci_bootstrap_checkpoint.py pack", first_commands)
        steps = final["steps"]
        commands = [s.get("run", "") for s in steps]
        restore = next(i for i,c in enumerate(commands) if "ci_bootstrap_checkpoint.py restore" in c)
        bootstrap = next(i for i,c in enumerate(commands) if "make bootstrap3 " in c)
        self.assertLess(restore, bootstrap)
        self.assertIn("verify-resume", commands[bootstrap])
        self.assertIn("needs.sanitizers-stage1.result", commands[0])
        self.assertEqual(first["env"], final["env"])
        upload = next(s for s in first["steps"] if s.get("id") == "stage1-checkpoint")
        download = next(s for s in steps if "actions/download-artifact@" in s.get("uses", "") and "checkpoint-artifact" in s.get("with", {}).get("artifact-ids", ""))
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        self.assertIn("needs.sanitizers-stage1.outputs.checkpoint-artifact", download["with"]["artifact-ids"])

    def test_service_generations_have_a_budget_after_bootstrap(self):
        job = self.jobs["build-and-test"]
        steps = job["steps"]
        bootstrap = next(s for s in steps if "make -f Makefile.gnu bootstrap3" in s.get("run", ""))
        generations = next(s for s in steps if "for generation in 1 2" in s.get("run", ""))
        self.assertLess(steps.index(bootstrap), steps.index(generations))
        self.assertNotIn("bootstrap3", generations["run"])
        for suite in ("test_nano_service_driver", "test_socket_service_drivers", "test_mixed_service_drivers"):
            self.assertIn(suite, generations["run"])
        self.assertEqual(generations["env"]["NANO_SHADOW_TIMEOUT_SECONDS"], "10")
        self.assertGreaterEqual(job["timeout-minutes"], bootstrap["timeout-minutes"] + generations["timeout-minutes"] + 75)

    def test_instrumented_bootstrap_and_suite_budgets_fit_jobs(self):
        job = self.jobs["sanitizers"]
        steps = job["steps"]
        bootstrap = next(s for s in steps if "make bootstrap3 " in s.get("run", ""))
        tests = next(s for s in steps if any(t in s.get("run", "") for t in ("make test-units ", "make test-quick ")))
        self.assertLess(steps.index(bootstrap), steps.index(tests))
        command_limit = int(job["env"].get("BOOTSTRAP_NANOISA_TIMEOUT", "1800"))
        self.assertGreater(bootstrap["timeout-minutes"] * 60, command_limit)
        self.assertGreaterEqual(job["timeout-minutes"], bootstrap["timeout-minutes"] + tests["timeout-minutes"] + 20)
        self.assertIn('CFLAGS="$CFLAGS" LDFLAGS="$LDFLAGS"', bootstrap["run"])
        self.assertEqual(job["env"]["NANO_SHADOW_TIMEOUT_SECONDS"], "300")

    def test_sqlite_headers_are_installed_for_test_jobs(self):
        build_commands = "\n".join(
            str(step.get("run", "")) for step in self.jobs["build-and-test"]["steps"]
        )
        self.assertIn("libsqlite3-dev", build_commands)
        self.assertIn("sqlite", build_commands)
        recipe = (ROOT / ".github/containers/instrumented/Dockerfile").read_text()
        self.assertIn("libsqlite3-dev", recipe)
        self.assertIn("python3-yaml", recipe)
        for job_name in ("sanitizers-stage1", "sanitizers"):
            job = self.jobs[job_name]
            self.assertIn("instrumented-image", job["needs"])
            self.assertEqual(job["defaults"]["run"]["shell"], "bash scripts/ci-log-step.sh {0} python3 scripts/ci_container.py shell")
            download = next(s for s in job["steps"] if "actions/download-artifact@" in s.get("uses", "") and "image-artifact" in s.get("with", {}).get("artifact-ids", ""))
            self.assertEqual(download["with"]["artifact-ids"], "${{ needs.instrumented-image.outputs.image-artifact }}")

    def test_sanitizer_dependency_setup_is_pinned_and_separately_bounded(self):
        image = self.jobs["instrumented-image"]
        self.assertGreaterEqual(image["timeout-minutes"], 30)
        self.assertLessEqual(image["timeout-minutes"], 35)
        recipe = (ROOT / ".github/containers/instrumented/Dockerfile").read_text()
        sources = (ROOT / ".github/containers/instrumented/ubuntu.sources").read_text()
        self.assertRegex(recipe, r"FROM ubuntu:24\.04@sha256:[0-9a-f]{64}")
        self.assertIn("Acquire::Retries=2", recipe)
        self.assertIn("APT::Update::Error-Mode=any", recipe)
        self.assertIn("https://snapshot.ubuntu.com/ubuntu/20261019T000000Z", sources)
        self.assertIn("Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg", sources)
        for name in ("sanitizers-stage1", "sanitizers"):
            commands = "\n".join(s.get("run", "") for s in self.jobs[name]["steps"])
            self.assertNotIn("apt-get", commands)
            self.assertNotIn("pip install", commands)
            self.assertIn("ci_container.py load", commands)
            for key, output in (("NANO_CI_IMAGE_ID", "image-id"), ("NANO_CI_ARCHIVE_SHA256", "archive-sha256"), ("NANO_CI_IMAGE_PLATFORM", "platform")):
                self.assertEqual(self.jobs[name]["env"][key], "${{ needs.instrumented-image.outputs." + output + " }}")


if __name__ == "__main__":
    unittest.main()
