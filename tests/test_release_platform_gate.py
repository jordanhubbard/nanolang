"""I check my release platform declaration and the gate that refuses partial-platform promotion.

Task 01a287c8 declares linux/amd64, macos/arm64 (xcode-27) and windows/arm64 as
required release platforms in vteam.project.json and adds
.github/workflows/release-platform-matrix.yml to prove them. Task 01a287cb
(#1685) makes windows/arm64 a native MSYS2 CLANGARM64 leg and requires every
leg to pass the native test suite and publish its package with SHA256SUMS.
These tests hold the declaration, the workflow, the packager and
scripts/release_platform_gate.py together.
"""
import copy
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_platform_gate as gate  # noqa: E402
import native_platform_suite as suite  # noqa: E402
import package_platform_release as packager  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "release-platform-matrix.yml"
REQUIRED = {"linux-amd64": "ubuntu-24.04", "macos-arm64": "xcode-27", "windows-arm64": "windows-11-arm"}
SHA = "a" * 40


def ci_status(jobs, sha=SHA, workflow="Release platform matrix", extra_runs=()):
    run = {"workflow_name": workflow, "head_sha": sha, "run_id": "1", "status": "completed",
           "conclusion": "success", "created_at": "2026-12-18T00:00:00Z", "jobs": jobs}
    return {"project_name": "nanolang", "provider": "github_actions", "runs": [run, *extra_runs]}


def job(platform, conclusion="success", status="completed"):
    j = {"name": f"Release platform ({platform})", "status": status, "url": f"https://x/{platform}"}
    if status == "completed":
        j["conclusion"] = conclusion
    return j


class DeclarationTests(unittest.TestCase):
    def setUp(self):
        self.decl = gate.load_declaration()

    def test_declares_exactly_the_three_required_platforms(self):
        plats = {p["id"]: p["runner"] for p in gate.required_platforms(self.decl)}
        self.assertEqual(plats, REQUIRED)
        macos = next(p for p in self.decl["required_platforms"] if p["id"] == "macos-arm64")
        self.assertEqual(macos["toolchain"], "xcode-27")

    def test_every_required_platform_has_a_release_target_and_worker(self):
        self.assertEqual(set(gate.targets_by_platform(self.decl)), set(REQUIRED))
        workers = {(w["os"], w["arch"]) for w in self.decl["required_workers"]}
        self.assertEqual(workers, {("linux", "amd64"), ("macos", "arm64"), ("windows", "arm64")})

    def test_release_and_pre_release_workflows_are_declared(self):
        roles = {w["path"]: w["role"] for w in self.decl["ci_workflows"]}
        self.assertEqual(roles[".github/workflows/release-platform-matrix.yml"], "release")
        self.assertEqual(roles[".github/workflows/pre-release-examples.yml"], "pre_release")
        self.assertEqual(roles[".github/workflows/release-publication.yml"], "pre_release")

    def test_pre_release_examples_profile_matches_workflow_matrix(self):
        path = ".github/workflows/pre-release-examples.yml"
        workflow = yaml.safe_load((ROOT / path).read_text())
        legs = workflow["jobs"]["examples"]["strategy"]["matrix"]["include"]
        aliases = {"linux-x64": "linux-amd64"}
        platforms = [aliases.get(leg["platform"], leg["platform"]) for leg in legs]
        profile = next(entry for entry in self.decl["ci_workflows"] if entry["path"] == path)
        self.assertCountEqual(profile["platforms"], platforms)
        for worker in self.decl["required_workers"]:
            platform = f"{worker['os']}-{worker['arch']}"
            if platform in platforms:
                with self.subTest(platform=platform):
                    self.assertIn(path, worker["release_evidence"])
                    self.assertIn(path, worker["sources"])

    def test_checked_in_declaration_is_valid(self):
        self.assertEqual(gate.validate(self.decl), [])

    def test_validate_refuses_partial_promotion_policy(self):
        bad = copy.deepcopy(self.decl)
        bad["release_policy"]["allow_partial_platform_promotion"] = True
        self.assertTrue(any("allow_partial" in p for p in gate.validate(bad)))

    def test_validate_refuses_a_platform_without_target(self):
        bad = copy.deepcopy(self.decl)
        bad["release_targets"] = [t for t in bad["release_targets"] if t["platform"] != "windows-arm64"]
        self.assertTrue(any("windows-arm64" in p for p in gate.validate(bad)))

    def test_every_target_requires_the_native_suite_and_checksummed_package(self):
        for t in self.decl["release_targets"]:
            self.assertEqual(t["test_suite"]["manifest"], "tests/native_platform_suite.json")
            self.assertEqual(t["release_artifacts"]["checksums"], "SHA256SUMS")
            self.assertEqual(t["release_artifacts"]["format"], t["qualification_bundle"])
        win = gate.targets_by_platform(self.decl)["windows-arm64"]
        self.assertEqual(win["release_artifacts"]["format"], "zip")

    def test_validate_refuses_a_missing_suite_manifest(self):
        bad = copy.deepcopy(self.decl)
        bad["release_targets"][2]["test_suite"]["manifest"] = "tests/nope.json"
        self.assertTrue(any("test suite manifest" in p for p in gate.validate(bad)))

    def test_validate_refuses_a_runner_the_workflow_does_not_use(self):
        bad = copy.deepcopy(self.decl)
        bad["required_platforms"][1]["runner"] = "macos-14"
        self.assertTrue(any("macos-14" in p for p in gate.validate(bad)))


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wf = yaml.safe_load(WORKFLOW.read_text())
        cls.on = cls.wf.get("on", cls.wf.get(True))

    def test_matrix_covers_every_required_platform_on_its_runner(self):
        legs = {i["platform"]: i["runner"] for i in self.wf["jobs"]["platform"]["strategy"]["matrix"]["include"]}
        self.assertEqual(legs, REQUIRED)
        self.assertFalse(self.wf["jobs"]["platform"]["strategy"]["fail-fast"])

    def test_job_names_match_declared_evidence_jobs(self):
        decl = gate.load_declaration()
        template = self.wf["jobs"]["platform"]["name"]
        for t in decl["release_targets"]:
            self.assertEqual(template.replace("${{ matrix.platform }}", t["platform"]), t["evidence_job"])

    def test_gate_runs_after_every_leg_even_on_failure(self):
        g = self.wf["jobs"]["gate"]
        self.assertEqual(g["needs"], "platform")
        self.assertEqual(g["if"], "always()")
        self.assertIn("release_platform_gate.py aggregate", "\n".join(s.get("run", "") for s in g["steps"]))

    def test_windows_leg_builds_natively_in_msys2_clangarm64(self):
        legs = {i["platform"]: i for i in self.wf["jobs"]["platform"]["strategy"]["matrix"]["include"]}
        self.assertEqual(legs["windows-arm64"]["shell"], "msys2 {0}")
        self.assertIn("CC=clang", legs["windows-arm64"]["make_args"])
        self.assertEqual(self.wf["jobs"]["platform"]["defaults"]["run"]["shell"], "${{ matrix.shell }}")
        setup = next(s for s in self.wf["jobs"]["platform"]["steps"] if s.get("id") == "deps-windows")
        self.assertTrue(setup["uses"].startswith("msys2/setup-msys2@"))
        self.assertEqual(setup["with"]["msystem"], "CLANGARM64")
        for pkg in ("clang", "libffi", "openssl", "dlfcn", "libsystre", "python"):
            self.assertIn(f"mingw-w64-clang-aarch64-{pkg}", setup["with"]["install"])
        steps = self.wf["jobs"]["platform"]["steps"]
        lf = next(i for i, s in enumerate(steps) if "core.autocrlf false" in s.get("run", ""))
        checkout = next(i for i, s in enumerate(steps) if s.get("uses", "").startswith("actions/checkout@"))
        self.assertLess(lf, checkout)

    def test_every_leg_runs_the_suite_and_packages(self):
        build = next(s for s in self.wf["jobs"]["platform"]["steps"]
                     if "release_platform_gate.py leg" in s.get("run", ""))
        for flag in ("--suite", "--package", "make platform-release-binaries"):
            self.assertIn(flag, build["run"])
        self.assertIn("deps-windows", build["env"]["SETUP"])

    def test_gate_publishes_verified_release_artifacts(self):
        runs = "\n".join(s.get("run", "") for s in self.wf["jobs"]["gate"]["steps"])
        self.assertIn("--sha256sums", runs)
        self.assertIn("sha256sum -c SHA256SUMS", runs)

    def test_legs_skip_evidence_paths_too_long_for_windows(self):
        checkout = next(s for s in self.wf["jobs"]["platform"]["steps"]
                        if s.get("uses", "").startswith("actions/checkout@"))
        self.assertIn("!/docs/evidence/*", checkout["with"]["sparse-checkout"])

    def test_runs_on_release_events_not_per_pull_request(self):
        self.assertIn("workflow_dispatch", self.on)
        self.assertIn("v*", self.on["push"]["tags"])
        self.assertNotIn("pull_request", self.on)


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.decl = gate.load_declaration()

    def leg(self, platform, status="pass", commit=SHA, suite_status="pass", packaged=True):
        fmt = gate.targets_by_platform(self.decl)[platform]["release_artifacts"]["format"]
        artifacts = []
        if packaged:
            artifacts = [
                {"name": f"nanolang-v5.2.0-{platform}.{fmt}", "sha256": "d" * 64, "bytes": 1,
                 "kind": "release-package"},
                {"name": "SHA256SUMS", "sha256": "e" * 64, "bytes": 1, "kind": "checksums"},
            ]
        return {"schema": gate.SCHEMA_LEG, "platform": platform, "status": status, "commit": commit,
                "release": "v5.2.0", "test_suite": None if suite_status is None else {"status": suite_status},
                "artifacts": artifacts}

    def test_all_platforms_pass_allows_promotion(self):
        r = gate.aggregate_legs([self.leg(p) for p in REQUIRED], self.decl, "v5.2.0", SHA)
        self.assertEqual(r["promotion"], "allowed")
        self.assertEqual(r["blocked_platforms"], [])

    def test_missing_platform_rejects_promotion(self):
        r = gate.aggregate_legs([self.leg("linux-amd64"), self.leg("macos-arm64")], self.decl, "v5.2.0", SHA)
        self.assertEqual(r["promotion"], "rejected")
        self.assertEqual(r["platforms"]["windows-arm64"], "missing")

    def test_failed_platform_rejects_promotion(self):
        legs = [self.leg("linux-amd64"), self.leg("macos-arm64", "fail"), self.leg("windows-arm64")]
        self.assertEqual(gate.aggregate_legs(legs, self.decl, "v5.2.0", SHA)["blocked_platforms"], ["macos-arm64"])

    def test_failed_or_missing_test_suite_rejects_promotion(self):
        legs = [self.leg("linux-amd64"), self.leg("macos-arm64"), self.leg("windows-arm64", suite_status="fail")]
        r = gate.aggregate_legs(legs, self.decl, "v5.2.0", SHA)
        self.assertEqual(r["platforms"]["windows-arm64"], "test-suite-failed")
        legs[2] = self.leg("windows-arm64", suite_status=None)
        r = gate.aggregate_legs(legs, self.decl, "v5.2.0", SHA)
        self.assertEqual(r["platforms"]["windows-arm64"], "test-suite-missing")
        self.assertEqual(r["promotion"], "rejected")

    def test_missing_release_package_rejects_promotion(self):
        legs = [self.leg("linux-amd64"), self.leg("macos-arm64"), self.leg("windows-arm64", packaged=False)]
        r = gate.aggregate_legs(legs, self.decl, "v5.2.0", SHA)
        self.assertEqual(r["platforms"]["windows-arm64"], "release-artifacts-missing")

    def test_release_receipt_lists_every_platform_package(self):
        r = gate.aggregate_legs([self.leg(p) for p in REQUIRED], self.decl, "v5.2.0", SHA)
        names = {a["name"] for a in r["release_artifacts"]}
        self.assertIn("nanolang-v5.2.0-windows-arm64.zip", names)
        self.assertIn("nanolang-v5.2.0-linux-amd64.tar.gz", names)

    def test_receipt_from_another_commit_does_not_count(self):
        legs = [self.leg(p) for p in REQUIRED]
        legs[2]["commit"] = "b" * 40
        r = gate.aggregate_legs(legs, self.decl, "v5.2.0", SHA)
        self.assertEqual(r["promotion"], "rejected")
        self.assertTrue(r["problems"])

    def test_downloaded_suite_and_package_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            platform = "windows-arm64"
            target = gate.targets_by_platform(self.decl)[platform]
            folder = pathlib.Path(tmp)
            dist = folder / "dist"
            dist.mkdir()
            leg = self.leg(platform)
            leg["run_url"] = "https://example.invalid/runs/1"
            receipt = folder / target["test_suite"]["receipt"]
            totals = {"runs": 1, "passed": 1, "failed": 0, "backend_disagreements": 0}
            receipt.write_text(json.dumps({
                **{key: leg[key] for key in ("commit", "release", "platform", "run_url")},
                "schema": gate.SCHEMA_SUITE, "kind": "test_suite", "status": "pass",
                "manifest_sha256": gate._sha256(gate.ROOT / target["test_suite"]["manifest"]),
                "totals": totals,
            }))
            leg["test_suite"].update(receipt=receipt.name, sha256=gate._sha256(receipt), totals=totals)
            package, sums = leg["artifacts"]
            archive = dist / package["name"]
            archive.write_bytes(b"archive")
            (dist / "SHA256SUMS").write_text(f"{gate._sha256(archive)}  {archive.name}\n")
            for artifact in (package, sums):
                source = dist / artifact["name"]
                artifact.update(path=f"dist/{source.name}", sha256=gate._sha256(source), bytes=source.stat().st_size)

            def verify():
                return gate._verified_leg_files(leg, folder / "leg.json", target, leg["run_url"])

            self.assertTrue(verify())
            content = receipt.read_text()
            receipt.write_text(content + "\n")
            self.assertFalse(verify())
            receipt.write_text(content)
            archive.write_bytes(b"changed")
            self.assertFalse(verify())

    def test_aggregate_cli_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            legs = pathlib.Path(tmp, "legs")
            for p in ("linux-amd64", "macos-arm64"):
                (legs / p).mkdir(parents=True)
                (legs / p / f"{p}.json").write_text(json.dumps(self.leg(p)))
            out = pathlib.Path(tmp, "r.json")
            args = ["aggregate", "--legs-dir", str(legs), "--release", "v5.2.0", "--commit", SHA, "--output", str(out)]
            self.assertEqual(gate.main(args), 1)
            (legs / "windows-arm64").mkdir()
            (legs / "windows-arm64" / "w.json").write_text(json.dumps(self.leg("windows-arm64")))
            sums = pathlib.Path(tmp, "SHA256SUMS")
            self.assertEqual(gate.main(args + ["--sha256sums", str(sums)]), 0)
            self.assertIn("d" * 64 + "  nanolang-v5.2.0-windows-arm64.zip", sums.read_text())


class CiStatusDecisionTests(unittest.TestCase):
    def setUp(self):
        self.decl = gate.load_declaration()
        self.gate_job = {"name": self.decl["release_policy"]["gate_job"],
                         "status": "completed", "conclusion": "success"}
        self.passing_jobs = [job(p) for p in REQUIRED] + [self.gate_job]

    def test_all_required_jobs_successful_allows_promotion(self):
        d = gate.decide_from_ci_status(ci_status(self.passing_jobs), self.decl, SHA)
        self.assertEqual(d["promotion"], "allowed")

    def test_job_evidence_counts_when_run_conclusion_is_omitted(self):
        status = ci_status(self.passing_jobs)
        del status["runs"][0]["conclusion"]
        decision = gate.decide_from_ci_status(status, self.decl, SHA)
        self.assertEqual(decision["promotion"], "allowed")

    def test_run_must_complete_successfully_at_an_identified_commit(self):
        for fields in ({"status": "in_progress", "conclusion": None},
                       {"conclusion": "failure"},
                       {"head_sha": None}):
            with self.subTest(fields=fields):
                status = ci_status(self.passing_jobs)
                status["runs"][0].update(fields)
                decision = gate.decide_from_ci_status(status, self.decl)
                self.assertEqual(decision["promotion"], "rejected")

    def test_duplicate_evidence_job_is_rejected_in_either_order(self):
        duplicates = (job("windows-arm64", "failure"), {**self.gate_job, "conclusion": "failure"})
        for failed in duplicates:
            for insertion in (0, len(self.passing_jobs)):
                with self.subTest(job=failed["name"], insertion=insertion):
                    jobs = self.passing_jobs.copy()
                    jobs.insert(insertion, failed)
                    decision = gate.decide_from_ci_status(ci_status(jobs), self.decl, SHA)
                    self.assertEqual(decision["promotion"], "rejected")

    def test_provider_pass_string_does_not_count_as_completed_success(self):
        for fields in ({"status": "pass"}, {"conclusion": "pass"}):
            with self.subTest(fields=fields):
                jobs = self.passing_jobs.copy()
                jobs[0] = {**jobs[0], **fields}
                decision = gate.decide_from_ci_status(ci_status(jobs), self.decl, SHA)
                self.assertEqual(decision["promotion"], "rejected")

    def test_aggregate_verification_is_required_after_all_legs_pass(self):
        legs = [job(p) for p in REQUIRED]
        self.assertEqual(gate.decide_from_ci_status(ci_status(legs), self.decl, SHA)["promotion"], "rejected")
        failed_gate = {"name": self.decl["release_policy"]["gate_job"],
                       "status": "completed", "conclusion": "failure"}
        decision = gate.decide_from_ci_status(ci_status(legs + [failed_gate]), self.decl, SHA)
        self.assertEqual(decision["promotion"], "rejected")
        self.assertEqual(decision["gate"]["state"], "failure")

    def test_partial_platform_success_is_rejected(self):
        jobs = [job("linux-amd64"), job("macos-arm64"), job("windows-arm64", "failure")]
        d = gate.decide_from_ci_status(ci_status(jobs), self.decl, SHA)
        self.assertEqual(d["promotion"], "rejected")
        self.assertEqual(d["blocked_platforms"], ["windows-arm64"])
        self.assertIn("partial-platform", d["reason"])

    def test_running_or_missing_platforms_are_rejected(self):
        jobs = [job("linux-amd64"), job("macos-arm64", status="in_progress")]
        d = gate.decide_from_ci_status(ci_status(jobs), self.decl, SHA)
        self.assertEqual(d["platforms"]["macos-arm64"]["state"], "in_progress")
        self.assertEqual(d["platforms"]["windows-arm64"]["state"], "missing")

    def test_other_workflows_and_commits_do_not_count(self):
        other = ci_status([job(p) for p in REQUIRED], workflow="CI")
        self.assertEqual(gate.decide_from_ci_status(other, self.decl, SHA)["promotion"], "rejected")
        stale = ci_status([job(p) for p in REQUIRED], sha="c" * 40)
        self.assertEqual(gate.decide_from_ci_status(stale, self.decl, SHA)["promotion"], "rejected")

    def test_newest_run_at_the_commit_wins(self):
        older = {"workflow_name": "Release platform matrix", "head_sha": SHA, "run_id": "0",
                 "created_at": "2026-12-17T00:00:00Z", "jobs": [job(p) for p in REQUIRED]}
        newer_partial = ci_status([job("linux-amd64")], extra_runs=[older])
        newer_partial["runs"][0]["created_at"] = "2026-12-18T09:00:00Z"
        self.assertEqual(gate.decide_from_ci_status(newer_partial, self.decl, SHA)["promotion"], "rejected")


class PackagerTests(unittest.TestCase):
    def make_root(self, tmp, exe=".exe"):
        root = pathlib.Path(tmp, "root")
        (root / "bin").mkdir(parents=True)
        for name in packager.REQUIRED_BINS:
            (root / "bin" / f"{name}{exe}").write_bytes(name.encode())
        if exe:
            (root / "lib" / "windows").mkdir(parents=True)
            (root / "bin" / "nano_ffi_runtime.dll").write_bytes(b"runtime")
            (root / "lib" / "windows" / "libnano_ffi_runtime.dll.a").write_bytes(b"import")
        (root / "src" / "runtime").mkdir(parents=True)
        (root / "src" / "runtime" / "gc.c").write_text("int gc;\n")
        (root / "LICENSE").write_text("license\n")
        return root

    def test_windows_zip_carries_runtime_and_verified_sha256sums(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp)
            out = pathlib.Path(tmp, "dist")
            result = packager.package(root, "windows-arm64", "v5.2.0", "zip", out)
            archive = out / "nanolang-v5.2.0-windows-arm64.zip"
            self.assertEqual(result["archive"], archive.name)
            names = zipfile.ZipFile(archive).namelist()
            prefix = "nanolang-v5.2.0-windows-arm64/"
            for expected in ("bin/nanoc.exe", "bin/nano_vm.exe", "bin/nano_ffi_runtime.dll",
                             "lib/windows/libnano_ffi_runtime.dll.a", "src/runtime/gc.c",
                             "PLATFORM.md", "RELEASE.json"):
                self.assertIn(prefix + expected, names)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual((out / "SHA256SUMS").read_text(), f"{digest}  {archive.name}\n")
            self.assertEqual(packager.verify_sums(out / "SHA256SUMS"), [])

    def test_archives_are_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp, exe="")
            a = packager.package(root, "linux-amd64", "v5.2.0", "tar.gz", pathlib.Path(tmp, "a"))
            b = packager.package(root, "linux-amd64", "v5.2.0", "tar.gz", pathlib.Path(tmp, "b"))
            self.assertEqual(a["sha256"], b["sha256"])

    def test_missing_binary_refuses_to_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp)
            (root / "bin" / "nano_vm.exe").unlink()
            with self.assertRaises(SystemExit):
                packager.package(root, "windows-arm64", "v5.2.0", "zip", pathlib.Path(tmp, "dist"))

    def test_tampered_archive_fails_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp)
            out = pathlib.Path(tmp, "dist")
            packager.package(root, "windows-arm64", "v5.2.0", "zip", out)
            with open(out / "nanolang-v5.2.0-windows-arm64.zip", "ab") as f:
                f.write(b"x")
            self.assertTrue(packager.verify_sums(out / "SHA256SUMS"))


class NativeSuiteManifestTests(unittest.TestCase):
    def test_manifest_is_valid_and_exercises_every_backend(self):
        manifest = suite.load_manifest(suite.MANIFEST)
        self.assertGreaterEqual(len(manifest["cases"]), 20)
        backends = {b for c in manifest["cases"] for b in c.get("backends", suite.BACKENDS)}
        self.assertEqual(backends, set(suite.BACKENDS))
        for case in manifest["cases"]:
            self.assertTrue((ROOT / case["source"]).is_file(), case["source"])
        hello = next(c for c in manifest["cases"] if c["source"] == gate.HELLO)
        self.assertIn(gate.HELLO_EXPECTED, hello["expect_stdout_contains"])

    def test_duplicate_case_ids_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp, "m.json")
            path.write_text(json.dumps({"schema": suite.MANIFEST_SCHEMA, "cases": [
                {"id": "a", "source": "x.nano"}, {"id": "a", "source": "y.nano"}]}))
            with self.assertRaises(SystemExit):
                suite.load_manifest(path)


if __name__ == "__main__":
    unittest.main()
