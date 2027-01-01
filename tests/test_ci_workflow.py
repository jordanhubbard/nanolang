import itertools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import yaml

from scripts import fast_gate
from scripts.ci_container_smoke import assert_sanitizer_shells


ROOT = pathlib.Path(__file__).resolve().parents[1]


class CIWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        cls.jobs = workflow["jobs"]

    @unittest.skipUnless(sys.platform == "linux", "My Alpine staging step runs on a Linux host.")
    def test_alpine_bootstrap_evidence_staging(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/stage2-prefix-install.yml").read_text())
        steps = workflow["jobs"]["alpine-stage2-prefix-install"]["steps"]
        stage, upload = steps[-2:]
        self.assertEqual(stage["name"], "Stage Alpine bootstrap evidence for the runner")
        self.assertEqual(stage["if"], "always()")
        self.assertEqual(stage["shell"], "bash")
        self.assertEqual(upload["if"], "always()")
        self.assertTrue(upload["uses"].startswith("actions/upload-artifact@"))
        self.assertEqual(upload["with"]["path"], "${{ runner.temp }}/alpine-stage2-prefix-install")

        with tempfile.TemporaryDirectory() as directory:
            work = pathlib.Path(directory)
            runner_temp = work / "runner temp"
            evidence = runner_temp / "alpine-stage2-prefix-install"
            evidence.mkdir(parents=True)
            (evidence / "qualification.log").write_bytes(b"qualified\n")
            expected = {"qualification.log": b"qualified\n"}

            # I exercise the real find and tar pipelines without requiring sudo in my unit suite.
            command = ["bash", "-eo", "pipefail", "-c", 'sudo() { "$@"; }\n' + stage["run"]]
            env = dict(os.environ, RUNNER_TEMP=str(runner_temp))
            subprocess.run(command, cwd=work, env=env, check=True)
            self.assertEqual(list(evidence.iterdir()), [evidence / "qualification.log"])

            bootstrap = pathlib.Path("obj/bootstrap-nanoisa/run with spaces")
            (work / bootstrap).mkdir(parents=True)
            for name, contents in {
                "00-seed.log": b"seed\n",
                "manifest.json": b"{}\n",
                "compiler.nvm": b"excluded",
            }.items():
                relative = bootstrap / name
                (work / relative).write_bytes(contents)
                if name != "compiler.nvm":
                    expected[relative.as_posix()] = contents

            for attempt in (1, 2):
                with self.subTest(attempt=attempt):
                    subprocess.run(command, cwd=work, env=env, check=True)
                    self.assertEqual(
                        {path.relative_to(evidence).as_posix(): path.read_bytes()
                         for path in evidence.rglob("*") if path.is_file()},
                        expected,
                    )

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

    def test_affine_qualification_requires_leak_detection(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/retirement-qualification.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        step = next(step for step in workflow["jobs"]["retirement"]["steps"]
                    if step.get("name") == "Qualify affine identity with sanitized native products")
        self.assertEqual(step["if"], "matrix.corpus == 'retirement' && !inputs.headers_only")
        self.assertEqual(step["timeout-minutes"], "30")
        self.assertEqual(step["env"]["NANO_FORCE_DETECT_LEAKS"], "1")
        for name in ("ASAN_OPTIONS", "LSAN_OPTIONS"):
            options = dict(option.split("=", 1) for option in step["env"][name].split(":"))
            self.assertEqual(options["detect_leaks"], "1")
            self.assertEqual(options["leak_check_at_exit"], "1")
        self.assertIn('export NANO_NATIVE_TEST_CC="${CC:-cc} -fsanitize=address,undefined ', step["run"])
        self.assertRegex(step["run"], r"test_sanitized_runner_reports_leaks_despite_inherited_options &&\s+"
                                      r'make -f Makefile\.gnu CC="\$\{CC:-cc\}" test-affine-selfhost')

    def test_header_qualification_requires_raw_fixed_point_and_both_test_targets(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/retirement-qualification.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        steps = {step["name"]: step for step in workflow["jobs"]["retirement"]["steps"] if "name" in step}
        command = steps["Qualify C-header integers through all three compilers"]["run"]
        stub = '''make() {
          [[ "$*" == *"test-header-constant-functions test-selfhost-header-constants" ]] || return 99
          echo "I ran both header targets."
          return "$TEST_STATUS"
        }
        '''
        for stage2, test_status, expected_status, executed in (
            (b"same", "0", 0, True),
            (b"same", "42", 42, True),
            (b"different", "0", 1, False),
        ):
            with self.subTest(stage2=stage2, test_status=test_status), tempfile.TemporaryDirectory() as directory:
                work = pathlib.Path(directory)
                (work / "bin").mkdir()
                evidence = work / ".test_output/retirement"
                evidence.mkdir(parents=True)
                (work / "bin/nanoc_stage1.nvm").write_bytes(b"same")
                (work / "bin/nanoc_stage2.nvm").write_bytes(stage2)
                result = subprocess.run(["bash", "-e", "-c", stub + command], cwd=work,
                                        env=dict(os.environ, TEST_STATUS=test_status), capture_output=True)
                self.assertEqual(result.returncode, expected_status, result.stdout + result.stderr)
                self.assertEqual("I ran both header targets." in (evidence / "header-constants.log").read_text(),
                                 executed)

    def test_qualification_retains_affine_observations_and_checks_providers(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/retirement-qualification.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        retirement_steps = workflow["jobs"]["retirement"]["steps"]
        artifact_names = [step["with"]["name"] for step in retirement_steps
                          if step.get("uses", "").startswith("actions/upload-artifact@")]
        self.assertEqual(len(artifact_names), len(set(artifact_names)))
        self.assertEqual(
            [name for name in artifact_names if name.startswith("qualification-bootstrap-")],
            ["qualification-bootstrap-${{ matrix.corpus }}-${{ matrix.os }}-attempt-${{ github.run_attempt }}"],
        )
        steps = {step["name"]: step for step in retirement_steps if "name" in step}
        bootstrap = steps["Build and verify fresh compiler generations"]
        affine = steps["Qualify affine identity with sanitized native products"]
        advisory = steps["Qualify advisory metadata and paired source effects"]
        guard = steps["Verify unchanged source and compiler providers"]
        upload = steps["Retain qualification evidence"]

        evidence = affine["env"]["AFFINE_PROFILE_EVIDENCE_DIR"].replace("${{ github.workspace }}/", "")
        self.assertEqual(evidence, ".test_output/retirement/affine-boundaries")
        self.assertIn(str(pathlib.PurePosixPath(evidence).parent) + "/", upload["with"]["path"].splitlines())
        self.assertEqual(upload["if"], "always()")
        self.assertEqual(upload["with"]["include-hidden-files"], "true")
        self.assertEqual(bootstrap["env"]["QUALIFICATION_CORPUS"], "${{ matrix.corpus }}")
        self.assertEqual(advisory["if"], "matrix.corpus == 'contract-effects'")
        self.assertIn("test-advisory-metadata", advisory["run"].split())
        self.assertIn("-o nanoisa_emit", advisory["run"])

        build_stub = """make() {
          for target in "$@"; do
            case "$target" in
              nvm2c-runtime) printf 'built runtime\n' > bin/nano_aot_runtime.o ;;
              obj/test_affine_c_frontend) printf 'built frontend\n' > "$target" ;;
              bootstrap3) printf 'built disassembler\n' > bin/nanoisa ;;
              nanoisa_emit) printf 'built raw emitter\n' > bin/nanoisa_emit ;;
            esac
          done
          return 0
        }
        """
        providers = ("obj/test_module_generation_probe", "bin/nano_virt", "bin/nano_vm", "bin/nvm2c",
                     "bin/nanoc_c", "bin/nanoc_stage1", "bin/nanoc_stage2",
                     "bin/nanoc_stage1.nvm", "bin/nanoc_stage2.nvm")
        for corpus in ("retirement", "compiler-contracts", "contract-effects", "record-maps"):
            with self.subTest(corpus=corpus), tempfile.TemporaryDirectory() as directory:
                work = pathlib.Path(directory)
                evidence_dir = work / ".test_output/retirement"
                evidence_dir.mkdir(parents=True)
                subprocess.run(["git", "init", "--quiet"], cwd=work, check=True)
                subprocess.run(
                    ["git", "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid",
                     "commit", "--quiet", "--allow-empty", "-m", "Fixture"],
                    cwd=work, check=True,
                )
                for name in providers:
                    path = work / name
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(name, encoding="utf-8")

                subprocess.run(["bash", "-eo", "pipefail", "-c", build_stub + bootstrap["run"]],
                               cwd=work, env=dict(os.environ, QUALIFICATION_CORPUS=corpus),
                               capture_output=True, text=True, check=True)
                manifest = (evidence_dir / "providers-before.sha256").read_text(encoding="utf-8")
                runtime = "bin/nano_aot_runtime.o"
                expected = [*providers, runtime]
                frontend = "obj/test_affine_c_frontend"
                guarded = [runtime]
                if corpus == "retirement":
                    expected.append(frontend)
                    guarded.append(frontend)
                if corpus == "contract-effects":
                    tools = ["bin/nanoisa", "bin/nanoisa_emit"]
                    expected.extend(tools)
                    guarded.extend(tools)
                self.assertCountEqual([line.split("  ", 1)[1] for line in manifest.splitlines()], expected)

                verify = ["bash", "-eo", "pipefail", "-c", guard["run"]]
                subprocess.run(verify, cwd=work, capture_output=True, text=True, check=True)
                for name in guarded:
                    with self.subTest(provider=name):
                        path = work / name
                        original = path.read_bytes()
                        path.write_bytes(b"changed provider")
                        failed = subprocess.run(verify, cwd=work, capture_output=True, text=True)
                        self.assertNotEqual(failed.returncode, 0)
                        self.assertIn(f"{name}: FAILED",
                                      (evidence_dir / "providers-after.log").read_text(encoding="utf-8"))
                        path.write_bytes(original)

    def test_ci_omits_retired_coverage_jobs(self):
        self.assertNotIn("coverage-bootstrap", self.jobs)
        self.assertNotIn("coverage", self.jobs)

    def test_required_test_jobs_use_bounded_suite(self):
        commands = "\n".join(
            str(step.get("run", "")) for step in self.jobs["build-and-test"]["steps"]
        )
        self.assertIn("make test-quick", commands)
        self.assertNotIn("make test ", commands)

    def test_sanitizer_units_are_sharded_inside_the_unchanged_step_budget(self):
        job = self.jobs["sanitizers-units"]
        shards = job["strategy"]["matrix"]["shard"]
        self.assertEqual(shards, [1, 2, 3, 4, 5, 6])
        self.assertTrue(job["name"].endswith(f"/{len(shards)})"))
        self.assertFalse(job["strategy"]["fail-fast"])
        test_step = next(s for s in job["steps"] if s["name"] == "Run tests with sanitizers")
        self.assertEqual(test_step["timeout-minutes"], 120)
        self.assertGreaterEqual(job["timeout-minutes"], test_step["timeout-minutes"] + 20)
        run = test_step["run"]
        self.assertIn("ci_test_shard.py run", run)
        self.assertIn(f"--count {len(shards)} ", run)
        self.assertIn("--index $(( ${{ matrix.shard }} - 1 ))", run)
        self.assertIn('CFLAGS="$CFLAGS" LDFLAGS="$LDFLAGS"', run)
        self.assertNotIn("make test-units", "\n".join(s.get("run", "") for s in job["steps"]))
        timing = next(s for s in job["steps"] if s["name"] == "Retain shard timing")
        self.assertEqual(timing["if"], "always()")
        self.assertIn("matrix.shard", timing["with"]["path"])
        self.assertIn("--report", run)

    def test_sanitizers_bootstrap_real_generations_before_tests(self):
        for name in ("sanitizers-stage1", "sanitizers-stage2", "sanitizers-units"):
            env = self.jobs[name]["env"]
            self.assertEqual(env["CFLAGS"].split(), fast_gate.SANITIZER_CFLAGS.split())
            self.assertIn("-O3", env["CFLAGS"].split())
            for flags in ("CFLAGS", "LDFLAGS"):
                self.assertIn("-fsanitize=address,undefined", env[flags].split())
            for command in (str(step.get("run", "")) for step in self.jobs[name]["steps"]):
                if any(t in command for t in ("make sanitize ", "make bootstrap1 ", "make bootstrap3 ", "ci_test_shard.py run")):
                    self.assertIn('CFLAGS="$CFLAGS" LDFLAGS="$LDFLAGS"', command)

    def test_sanitizer_continuation_requires_the_successful_exact_checkpoint(self):
        first = self.jobs["sanitizers-stage1"]
        second = self.jobs["sanitizers-stage2"]
        units = self.jobs["sanitizers-units"]
        self.assertIn("sanitizers-stage1", second["needs"])
        self.assertIn("sanitizers-stage2", units["needs"])
        for job in (second, units):
            self.assertEqual(job["if"], "needs.changes.outputs.code == 'true'")
            self.assertEqual(first["env"], job["env"])
        first_commands = "\n".join(s.get("run", "") for s in first["steps"])
        self.assertIn("make bootstrap1 ", first_commands)
        self.assertNotIn("make bootstrap3 ", first_commands)
        self.assertIn("ci_bootstrap_checkpoint.py pack", first_commands)
        commands = [s.get("run", "") for s in second["steps"]]
        restore = next(i for i, c in enumerate(commands) if "ci_bootstrap_checkpoint.py restore" in c)
        bootstrap = next(i for i, c in enumerate(commands) if "make bootstrap3 " in c)
        pack = next(i for i, c in enumerate(commands) if "ci_bootstrap_checkpoint.py pack --phase stage2" in c)
        negative = next(i for i, c in enumerate(commands) if "run_negative_tests.sh" in c)
        self.assertLess(restore, bootstrap)
        self.assertLess(bootstrap, pack)
        self.assertLess(pack, negative)
        self.assertIn("verify-resume", commands[bootstrap])
        self.assertIn("needs.sanitizers-stage1.result", commands[0])
        for producer, consumer, phase in ((first, second, "stage1"), (second, units, "stage2")):
            upload = next(s for s in producer["steps"] if s.get("id") == f"{phase}-checkpoint")
            self.assertEqual(upload["with"]["if-no-files-found"], "error")
            self.assertEqual(producer["outputs"]["checkpoint-artifact"],
                             "${{ steps.%s-checkpoint.outputs.artifact-id }}" % phase)
            steps = consumer["steps"]
            download = next(s for s in steps if "actions/download-artifact@" in s.get("uses", "") and "checkpoint-artifact" in s.get("with", {}).get("artifact-ids", ""))
            producer_name = "sanitizers-stage1" if phase == "stage1" else "sanitizers-stage2"
            self.assertIn(f"needs.{producer_name}.outputs.checkpoint-artifact", download["with"]["artifact-ids"])
            runs = [s.get("run", "") for s in steps]
            restore = next(i for i, c in enumerate(runs) if f"restore \"$RUNNER_TEMP/sanitizer-checkpoint/sanitizer-{phase}.tar.gz\"" in c)
            self.assertLess(steps.index(download), restore)
        self.assertIn("needs.sanitizers-stage2.outputs.checkpoint-artifact", units["steps"][0]["run"])

    def test_sanitizer_consumers_restore_the_exact_run_source(self):
        first = self.jobs["sanitizers-stage1"]
        self.assertEqual(first["outputs"]["source-artifact"],
                         "${{ steps.retained-source.outputs.artifact-id }}")
        pack = next(s["run"] for s in first["steps"] if s["name"] == "Pack the exact sanitizer source")
        restore = None
        for name in ("sanitizers-stage2", "sanitizers-units", "sanitizers"):
            job = self.jobs[name]
            self.assertIn("sanitizers-stage1", job["needs"])
            steps = job["steps"]
            download = next(s for s in steps if s["name"] == "Download the exact sanitizer source")
            checkout = next(s for s in steps if s["name"] == "Check out the retained sanitizer source")
            self.assertEqual(download["with"]["artifact-ids"],
                             "${{ needs.sanitizers-stage1.outputs.source-artifact }}")
            self.assertLess(steps.index(download), steps.index(checkout))
            first_repository_step = next(s for s in steps if "scripts/" in s.get("run", ""))
            self.assertLess(steps.index(checkout), steps.index(first_repository_step))
            if restore is None:
                restore = checkout["run"]
            self.assertEqual(checkout["run"], restore)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            source = root / "source"
            source.mkdir()
            download_dir = root / "sanitizer-source"
            download_dir.mkdir()
            retained_pack = root / "sanitizer-source.pack"
            downloaded_pack = download_dir / retained_pack.name

            def git(directory, *args):
                return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()

            def shell(directory, sha, script):
                return subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", script], cwd=directory,
                    env={**os.environ, "RUNNER_TEMP": root.as_posix(), "GITHUB_SHA": sha},
                    capture_output=True, text=True,
                )

            git(source, "init", "--quiet")
            git(source, "config", "user.name", "CI source test")
            git(source, "config", "user.email", "ci@example.invalid")
            git(source, "commit", "--quiet", "--allow-empty", "-m", "base")
            base = git(source, "rev-parse", "HEAD")
            tracked = source / "tracked.txt"
            tracked.write_bytes(b"original source\n")
            git(source, "add", "tracked.txt")
            git(source, "commit", "--quiet", "-m", "original")
            original = git(source, "rev-parse", "HEAD")
            original_tree = git(source, "rev-parse", "HEAD^{tree}")
            packed = shell(source, original, pack)
            self.assertEqual(packed.returncode, 0, packed.stderr)
            original_pack = retained_pack.read_bytes()

            git(source, "reset", "--hard", base)
            tracked.write_bytes(b"replacement source\n")
            git(source, "add", "tracked.txt")
            git(source, "commit", "--quiet", "-m", "replacement")
            replacement = git(source, "rev-parse", "HEAD")
            self.assertNotEqual(shell(source, original, pack).returncode, 0)
            packed = shell(source, replacement, pack)
            self.assertEqual(packed.returncode, 0, packed.stderr)
            git(source, "reflog", "expire", "--expire=now", "--all")
            git(source, "gc", "--prune=now", "--quiet")
            missing_commit = subprocess.run(["git", "cat-file", "-e", original],
                                            cwd=source, capture_output=True)
            self.assertNotEqual(missing_commit.returncode, 0)

            for case, data in (("missing", None), ("corrupt", original_pack[:-4]),
                               ("replacement", retained_pack.read_bytes()), ("original", original_pack)):
                with self.subTest(case=case):
                    consumer = root / case
                    consumer.mkdir()
                    if data is not None:
                        downloaded_pack.write_bytes(data)
                    restored = shell(consumer, original, restore)
                    if case == "original":
                        self.assertEqual(restored.returncode, 0, restored.stderr)
                        self.assertEqual(git(consumer, "rev-parse", "HEAD"), original)
                        self.assertEqual(git(consumer, "rev-parse", "HEAD^{tree}"), original_tree)
                        self.assertEqual(git(consumer, "status", "--porcelain"), "")
                        self.assertEqual((consumer / "tracked.txt").read_bytes(), b"original source\n")
                    else:
                        self.assertNotEqual(restored.returncode, 0)
                        self.assertFalse((consumer / "tracked.txt").exists())

    def test_sanitizer_shells_pass_the_image_admission_check(self):
        assert_sanitizer_shells(self.jobs)

    def test_memory_sanitizers_checks_source_before_restoring_checkout(self):
        steps = self.jobs["sanitizers"]["steps"]
        require_source, download, checkout = steps[:3]
        self.assertEqual(require_source["id"], "require-source")
        self.assertEqual(require_source["env"]["SOURCE_ARTIFACT"], download["with"]["artifact-ids"])
        self.assertEqual(checkout["id"], "checkout")
        self.assertEqual(download["if"], "needs.sanitizers-stage1.outputs.source-artifact != ''")
        self.assertNotIn("if", checkout)
        self.assertNotIn("continue-on-error", require_source)

        for artifact, expected in (("", 1), ("12345", 0)):
            with self.subTest(source_artifact=artifact):
                result = subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", require_source["run"]],
                    env=dict(os.environ, SOURCE_ARTIFACT=artifact, STAGE1="cancelled",
                             STAGE2="cancelled", UNITS="cancelled"),
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr)
                if expected:
                    self.assertIn("I have no retained sanitizer source", result.stderr)
                    self.assertIn("Stage 1: cancelled, Stage 2: cancelled, units: cancelled", result.stderr)
                else:
                    self.assertEqual(result.stderr, "")

    def test_memory_sanitizers_reports_from_evidence_of_every_shard(self):
        final = self.jobs["sanitizers"]
        self.assertEqual(final["name"], "Memory Sanitizers")
        self.assertIn("sanitizers-units", final["needs"])
        self.assertIn("sanitizers-stage2", final["needs"])
        self.assertEqual(
            final["if"],
            "${{ !cancelled() && (needs.changes.result != 'success' || needs.changes.outputs.code != 'false') }}",
        )
        shards = len(self.jobs["sanitizers-units"]["strategy"]["matrix"]["shard"])
        rank = next(s for s in final["steps"] if s["name"] == "Rank the instrumented suite by measured duration")
        self.assertIn(f"of {shards} shard reports.", rank["run"])
        self.assertIn("ci_test_shard.py summarize", rank["run"])
        self.assertIn(f'--verify-plan --count {shards}', rank["run"])
        self.assertNotIn("continue-on-error", rank)
        receipt = next(s for s in self.jobs["sanitizers-stage2"]["steps"] if s["name"] == "Retain the Stage 2 pass receipt")
        self.assertNotIn("if", receipt)
        weights = next(s for s in final["steps"] if s["name"] == "Retain refreshed shard weights")
        require = next(s for s in final["steps"] if s["name"] == "Require successful sanitizer jobs and the Stage 2 receipt")
        for step in (weights, require):
            self.assertEqual(step["if"], "${{ !cancelled() && steps.require-source.outcome == 'success' }}")
        self.assertIn("stage2-passed.txt", require["run"])
        self.assertIn("$GITHUB_SHA", require["run"])
        self.assertEqual(require["env"]["STAGE2"], "${{ needs.sanitizers-stage2.result }}")
        self.assertEqual(require["env"]["UNITS"], "${{ needs.sanitizers-units.result }}")

        with tempfile.TemporaryDirectory() as directory:
            receipt_file = pathlib.Path(directory) / "receipt" / "stage2-passed.txt"
            receipt_file.parent.mkdir()
            sha = "a" * 40
            for receipt_sha, stage2, units, expected in (
                (None, "success", "success", 2),
                ("b" * 40, "success", "success", 1),
                (sha, "success", "failure", 1),
                (sha, "cancelled", "success", 1),
                (sha, "success", "cancelled", 1),
                (sha, "success", "success", 0),
            ):
                with self.subTest(receipt_sha=receipt_sha, stage2=stage2, units=units):
                    if receipt_sha is not None:
                        receipt_file.write_text(f"{receipt_sha} sanitizer Stage 2 and negative tests passed\n")
                    result = subprocess.run(
                        ["bash", "-eo", "pipefail", "-c", require["run"]],
                        env=dict(os.environ, RUNNER_TEMP=directory, GITHUB_SHA=sha,
                                 CLASSIFICATION="success", CODE_CHANGED="true", STAGE2=stage2, UNITS=units),
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, expected, result.stderr)

    def test_sanitizer_jobs_are_blocking(self):
        for name in ("instrumented-image", "sanitizers-stage1", "sanitizers-stage2",
                     "sanitizers-units", "sanitizers"):
            job = self.jobs[name]
            self.assertFalse(job.get("continue-on-error", False), name)
            for step in job["steps"]:
                if step.get("continue-on-error"):
                    self.assertTrue(step.get("uses", "").startswith("actions/download-artifact@"))
        self.assertIn("needs.changes.result != 'success'", self.jobs["sanitizers"]["if"])
        self.assertIn("needs.changes.outputs.code != 'false'", self.jobs["sanitizers"]["if"])

    def test_service_generations_have_a_budget_after_bootstrap(self):
        job = self.jobs["build-and-test"]
        steps = job["steps"]
        bootstrap = next(s for s in steps if "make -f Makefile.gnu bootstrap3" in s.get("run", ""))
        generations = next(s for s in steps if "for generation in 1 2" in s.get("run", ""))
        self.assertLess(steps.index(bootstrap), steps.index(generations))
        self.assertNotIn("bootstrap3", generations["run"])
        for suite in ("test_nano_service_driver", "test_socket_service_drivers", "test_mixed_service_drivers",
                      "test_websocket_service_drivers", "test_websocket_service_network",
                      "test_mixed_websocket_source.MixedWebSocketProducts"):
            self.assertIn(suite, generations["run"])
        self.assertIn('NANO_WEBSOCKET_DRIVER_MODULE="$PWD/bin/nanoc_stage${generation}.nvm"', generations["run"])
        self.assertIn('NANO_WEBSOCKET_DRIVER_NATIVE="$PWD/bin/nanoc_stage${generation}"', generations["run"])
        self.assertIn("make -f Makefile.gnu bin/nano-resolver websocket-public-runtime", generations["run"])
        self.assertEqual(generations["env"]["NANO_SHADOW_TIMEOUT_SECONDS"], "10")
        self.assertGreaterEqual(job["timeout-minutes"], bootstrap["timeout-minutes"] + generations["timeout-minutes"] + 75)

    def test_instrumented_bootstrap_and_suite_budgets_fit_jobs(self):
        for name in ("sanitizers-stage1", "sanitizers-stage2"):
            job = self.jobs[name]
            bootstrap = next(s for s in job["steps"] if any(t in s.get("run", "") for t in ("make bootstrap1 ", "make bootstrap3 ")))
            self.assertGreater(bootstrap["timeout-minutes"] * 60, int(job["env"]["BOOTSTRAP_NANOISA_TIMEOUT"]))
            bounded = sum(s.get("timeout-minutes", 0) for s in job["steps"])
            self.assertGreaterEqual(job["timeout-minutes"], bounded + 20, name)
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
        for job_name in ("sanitizers-stage1", "sanitizers-stage2", "sanitizers-units"):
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
        for name in ("sanitizers-stage1", "sanitizers-stage2", "sanitizers-units"):
            commands = "\n".join(s.get("run", "") for s in self.jobs[name]["steps"])
            self.assertNotIn("apt-get", commands)
            self.assertNotIn("pip install", commands)
            self.assertIn("ci_container.py load", commands)
            for key, output in (("NANO_CI_IMAGE_ID", "image-id"), ("NANO_CI_ARCHIVE_SHA256", "archive-sha256"), ("NANO_CI_IMAGE_PLATFORM", "platform")):
                self.assertEqual(self.jobs[name]["env"][key], "${{ needs.instrumented-image.outputs." + output + " }}")


class UserGuidePagesConcurrencyTests(unittest.TestCase):
    """I scope user-guide validation and deployment cancellation under #1178."""

    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/userguide_pages.yml").read_text()
        )
        cls.concurrency = workflow["concurrency"]
        # PyYAML reads the bare `on:` key as boolean True.
        cls.events = workflow.get("on", workflow.get(True))

    def test_pull_requests_get_their_own_group(self):
        pr_group, _, _ = self.concurrency["group"].partition(" || ")
        self.assertEqual(
            pr_group,
            "userguide-pages-${{ github.event_name == 'pull_request'"
            " && format('pr-{0}', github.event.pull_request.number)",
        )

    def test_non_pr_publishing_keeps_one_shared_group(self):
        _, _, deploy_group = self.concurrency["group"].partition(" || ")
        self.assertEqual(deploy_group, "'deploy' }}")
        self.assertIs(self.concurrency["cancel-in-progress"], True)
        self.assertEqual(self.events["push"]["branches"], ["main"])
        self.assertIn("workflow_dispatch", self.events)


if __name__ == "__main__":
    unittest.main()
