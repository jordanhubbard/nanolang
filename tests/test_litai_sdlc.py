"""I check my pinned literate-ai SDLC driver (issue #1687).

literate-ai 1.5.2 is pinned in tools/litai/pin.json and adopted natively under
litai/. scripts/litai_sdlc.py runs authority -> build -> test -> qualify ->
package from tools/litai/sdlc.json and writes one receipt per platform, and
.github/workflows/litai-sdlc.yml runs it on every required release platform.
These tests hold the pin, plan, adoption, workflow, receipts and verifier
together without network access or a real build.
"""
import argparse
import copy
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import litai_sdlc as sdlc  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "litai-sdlc.yml"
REQUIRED = {"linux-amd64": "ubuntu-24.04", "macos-arm64": "xcode-27", "windows-arm64": "windows-11-arm"}
SHA = "b" * 40


class PinTests(unittest.TestCase):
    def setUp(self):
        self.pin = sdlc.load_pin()

    def test_pin_is_exactly_literate_ai_1_5_2(self):
        self.assertEqual(self.pin["version"], "1.5.2")
        self.assertEqual(self.pin["git_commit"], "b0d7fd041e8baed7e85a34f4c22ae300013d2243")
        self.assertEqual(self.pin["wheel"]["sha256"],
                         "63f713c5c1dc9681adc101b7cc6303cdff44752d3d1fc0eae45f84d0e1a668e9")
        self.assertEqual(sdlc.validate_pin(self.pin), [])

    def test_pin_rejects_floating_or_foreign_wheels(self):
        for mutate in (lambda p: p.update(version="1.5"),
                       lambda p: p["wheel"].update(sha256="0" * 63),
                       lambda p: p["wheel"].update(url="https://example.com/literate_ai-1.5.2-py3-none-any.whl"),
                       lambda p: p.update(git_commit="main"),
                       lambda p: p.update(profile="convert")):
            pin = copy.deepcopy(self.pin)
            mutate(pin)
            self.assertTrue(sdlc.validate_pin(pin), pin)

    def test_constraints_pin_every_dependency_exactly(self):
        lines = [ln for ln in (ROOT / self.pin["constraints"]).read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
        self.assertTrue(lines)
        for ln in lines:
            self.assertRegex(ln, r"^[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-]+$")
        self.assertFalse(any(ln.lower().startswith("literate-ai") for ln in lines))

    def test_version_line_must_match_version_and_commit(self):
        good = f"litai 1.5.2 (publication unverified; git {self.pin['git_commit']})"
        self.assertTrue(sdlc.version_matches(good, self.pin))
        self.assertFalse(sdlc.version_matches(good.replace("1.5.2", "1.5.1"), self.pin))
        self.assertFalse(sdlc.version_matches(good.replace("b0d7", "aaaa"), self.pin))

    def test_vteam_declaration_names_the_same_driver(self):
        decl = json.loads((ROOT / "vteam.project.json").read_text(encoding="utf-8"))
        drv = decl["sdlc_driver"]
        self.assertEqual(drv["tool"], "literate-ai")
        self.assertEqual(drv["version"], self.pin["version"])
        self.assertEqual(drv["pin"], "tools/litai/pin.json")
        self.assertIn("literate-ai", decl["build_systems"])
        wf = {w["path"]: w for w in decl["ci_workflows"]}[".github/workflows/litai-sdlc.yml"]
        self.assertEqual(set(wf["platforms"]), set(REQUIRED))

    def test_byte_bound_litai_files_stay_lf_on_every_checkout(self):
        attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        self.assertIn("litai/** text eol=lf", attrs)
        self.assertIn("literate/** text eol=lf", attrs)
        self.assertIn("tools/litai/** text eol=lf", attrs)

    def test_litai_refusal_on_stderr_is_read_not_masked(self):
        refusal = {"ok": False, "error": {"code": "x", "message": "refused"}}
        proc = mock.Mock(returncode=2, stdout="", stderr=json.dumps(refusal))
        with mock.patch("subprocess.run", return_value=proc):
            doc = sdlc.run_litai_json(pathlib.Path("litai"), ["status"], ROOT, mock.Mock())
        self.assertEqual(doc, refusal)

    def test_pip_can_use_a_separate_toolchain_from_make(self):
        version = f"litai {self.pin['version']} (publication unverified; git {self.pin['git_commit']})"
        native_env = {"PATH": "clangarm64", "CC": "clang", "LITAI_PIP_PATH": "msvc",
                      "OPENSSL_DIR": "arm64-windows-static-md"}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, native_env, clear=True), \
                mock.patch.object(sdlc, "fetch_wheel", return_value=pathlib.Path(self.pin["wheel"]["filename"])), \
                mock.patch.object(sdlc, "litai_version_line", return_value=version), \
                mock.patch.object(sdlc.subprocess, "run") as run:
            sdlc.bootstrap(ROOT, pathlib.Path(tmp), log=mock.Mock())
            pip = run.call_args_list[1]
            self.assertEqual(pip.args[0][1:4], ["-m", "pip", "install"])
            self.assertEqual(pip.kwargs["env"], {"PATH": "msvc", "OPENSSL_DIR": "arm64-windows-static-md"})
            self.assertEqual(dict(os.environ), native_env)

    def test_runtime_directories_are_ignored(self):
        text = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".litai-venv/", text)
        self.assertIn(".litai-cache/", text)


class AdoptionTests(unittest.TestCase):
    def test_native_adoption_is_committed_under_litai(self):
        proj = json.loads((ROOT / "litai" / "literate.project.json").read_text(encoding="utf-8"))
        self.assertEqual(proj["project_id"], "nanolang")
        self.assertEqual(proj["framework_directory"], "litai")
        component_root, = proj["component_roots"]
        locks = {path.parent.name for path in (ROOT / component_root).glob("*/component.lock.json")}
        self.assertEqual(locks, {
            "bootstrap", "distribution", "frontend", "isa", "libraries", "native", "qualification", "vm",
        })
        rel_src, _, rel_frag = proj["repository_policy"]["release_engineer_source"].partition("#")
        self.assertEqual((rel_src, rel_frag), ("skills/releasing/SKILL.md", "releasing"))
        self.assertRegex((ROOT / rel_src).read_text(encoding="utf-8"), r"(?m)^# Releasing$")
        conv = json.loads((ROOT / "litai" / ".literate" / "conversion-authority.json").read_text(encoding="utf-8"))
        self.assertEqual(conv["release_authority"], "original-source")
        self.assertEqual(conv["stage"], "original")

    def test_version_authority_agrees_with_every_mirror(self):
        va = sdlc.version_authority(ROOT, sdlc.load_pin())
        self.assertEqual(va["problems"], [])
        self.assertRegex(va["version"], r"^\d+\.\d+\.\d+")

    def test_version_mirror_drift_is_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "src").mkdir()
            (root / "litai").mkdir()
            version = "5.2.0"
            (root / "src" / "version.h").write_text(f'#define NANOLANG_VERSION "{version}"\n')
            mirrors = ("package.json", "litai/literate.project.json")
            for name in mirrors:
                (root / name).write_text(json.dumps({"version": version}))
            pin = sdlc.load_pin()
            self.assertEqual(sdlc.version_authority(root, pin)["problems"], [])
            for name in mirrors:
                with self.subTest(mirror=name):
                    mirror = root / name
                    mirror.write_text('{"version": "5.1.0"}')
                    va = sdlc.version_authority(root, pin)
                    self.assertEqual(va["version"], version)
                    self.assertEqual(va["problems"], [
                        f"{name}#/version is '5.1.0', src/version.h is {version!r}",
                    ])
                    mirror.write_text(json.dumps({"version": version}))


class PlanTests(unittest.TestCase):
    def test_checked_in_plan_is_valid_and_ordered(self):
        plan = sdlc.load_plan()
        self.assertEqual([s["id"] for s in plan["stages"]], list(sdlc.STAGE_ORDER))
        self.assertEqual(set(plan["required_platforms"]), set(REQUIRED))

    def test_plan_refuses_reordered_or_missing_stages(self):
        plan = sdlc.load_plan()
        bad = copy.deepcopy(plan)
        bad["stages"] = list(reversed(bad["stages"]))
        self.assertTrue(sdlc.validate_plan(bad))
        bad = copy.deepcopy(plan)
        bad["stages"] = bad["stages"][1:]
        self.assertTrue(sdlc.validate_plan(bad))

    def test_plan_requires_litai_authority_first_and_an_archive(self):
        plan = sdlc.load_plan()
        bad = copy.deepcopy(plan)
        bad["stages"][0]["steps"] = [{"kind": "command", "argv": ["true"]}]
        self.assertTrue(any("litai-authority" in p for p in sdlc.validate_plan(bad)))
        bad = copy.deepcopy(plan)
        bad["stages"][4]["steps"] = [s for s in bad["stages"][4]["steps"] if s["kind"] != "archive"]
        self.assertTrue(any("archive" in p for p in sdlc.validate_plan(bad)))

    def test_plan_declares_the_repository_shadow_budget(self):
        plan = sdlc.load_plan()
        self.assertEqual(plan["environment"]["NANO_SHADOW_TIMEOUT_SECONDS"], "120")
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(sdlc.cycle_environment(plan)["NANO_SHADOW_TIMEOUT_SECONDS"], "120")
        with mock.patch.dict("os.environ", {"NANO_SHADOW_TIMEOUT_SECONDS": "300"}):
            self.assertEqual(sdlc.cycle_environment(plan)["NANO_SHADOW_TIMEOUT_SECONDS"], "300")

    def test_plan_covers_every_required_platform_in_every_stage(self):
        plan = sdlc.load_plan()
        for plat in REQUIRED:
            for stage in plan["stages"]:
                matched = [s for s in stage["steps"] if sdlc.step_matches_platform(s, plat)]
                self.assertTrue(matched, f"stage {stage['id']} missing steps for {plat}")
        bad = copy.deepcopy(plan)
        bad["stages"][2]["steps"] = [s for s in bad["stages"][2]["steps"]
                                     if not sdlc.step_matches_platform(s, "windows-arm64")]
        self.assertTrue(any("windows-arm64" in p for p in sdlc.validate_plan(bad)))
        bad = copy.deepcopy(plan)
        bad["stages"][1]["steps"][0]["platforms"] = ["plan9-amd64"]
        self.assertTrue(any("unknown platforms" in p for p in sdlc.validate_plan(bad)))

    def test_make_targets_exist(self):
        text = (ROOT / "Makefile.gnu").read_text(encoding="utf-8")
        for target in ("litai-bootstrap:", "litai-authority:", "litai-sdlc:", "litai-sdlc-verify:", "test-litai-sdlc:"):
            self.assertIn("\n" + target, text)
        self.assertIn("test-quick test-units: test-litai-sdlc", text)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

    def test_cycle_runs_every_required_platform(self):
        legs = {i["platform"]: i["runner"] for i in self.wf["jobs"]["cycle"]["strategy"]["matrix"]["include"]}
        self.assertEqual(legs, REQUIRED)
        self.assertFalse(self.wf["jobs"]["cycle"]["strategy"]["fail-fast"])

    def test_cycle_uses_the_driver_not_a_floating_install(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("scripts/litai_sdlc.py cycle", text)
        self.assertNotIn("pip install literate-ai", text)
        self.assertNotIn("pip install literate_ai", text)

    def test_windows_cycle_uses_the_native_make_toolchain(self):
        job = self.wf["jobs"]["cycle"]
        windows = next(leg for leg in job["strategy"]["matrix"]["include"]
                       if leg["platform"] == "windows-arm64")
        self.assertEqual(windows["shell"], "msys2 {0}")
        setup = next(step for step in job["steps"] if step.get("uses", "").startswith("msys2/setup-msys2@"))
        self.assertEqual(setup["with"]["msystem"], "CLANGARM64")
        cycle = next(step for step in job["steps"] if "scripts/litai_sdlc.py cycle" in step.get("run", ""))
        self.assertEqual(job["defaults"]["run"]["shell"], "${{ matrix.shell }}")
        self.assertNotIn("shell", cycle)
        self.assertIn('test "$(clang -dumpmachine)" = aarch64-w64-windows-gnu', cycle["run"])
        self.assertIn('export MAKEFLAGS="CC=clang AR=llvm-ar"', cycle["run"])
        self.assertIn('"$SDLC_PYTHON" scripts/litai_sdlc.py cycle', cycle["run"])

    def test_verify_requires_all_platforms_at_one_commit(self):
        job = self.wf["jobs"]["verify"]
        self.assertEqual(job["needs"], "cycle")
        run = "\n".join(s.get("run", "") for s in job["steps"])
        self.assertIn("--require-platforms linux-amd64,macos-arm64,windows-arm64", run)
        self.assertIn("--check-files", run)
        self.assertIn("--commit", run)
        self.assertIn('--release "$RELEASE"', run)


def fake_receipt(platform="linux-amd64", status="pass", commit=SHA, pin=None):
    pin = pin or sdlc.load_pin()
    version = sdlc.source_version(ROOT, sdlc.load_pin())
    stages = [{"id": s, "status": status if s == "package" else "pass", "steps": []} for s in sdlc.STAGE_ORDER]
    r = {
        "schema": sdlc.SCHEMA_RECEIPT, "platform": platform, "commit": commit, "status": status,
        "release": f"v{version}", "version": version, "plan_sha256": sdlc.sha256_file(sdlc.PLAN),
        "reason": "" if status == "pass" else "package:fail",
        "litai": {"pinned_version": pin["version"], "pinned_commit": pin["git_commit"],
                  "wheel_sha256": pin["wheel"]["sha256"],
                  "version_line": f"litai {pin['version']} (publication unverified; git {pin['git_commit']})"},
        "authority": {"authority_review": "current", "release_authority": "original-source"},
        "stages": stages,
        "artifacts": [{"name": "pkg.tar.gz", "sha256": "0" * 64}] if status == "pass" else [],
    }
    r["receipt_identity"] = sdlc.receipt_identity(r)
    return r


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.pin = sdlc.load_pin()

    def check(self, r, commit=SHA):
        version = sdlc.source_version(ROOT, self.pin)
        return sdlc.verify_receipt(r, self.pin, None, commit,
                                   plan_sha256=sdlc.sha256_file(sdlc.PLAN), release=f"v{version}", version=version)

    def test_honest_receipts_verify(self):
        self.assertEqual(self.check(fake_receipt()), [])
        self.assertEqual(self.check(fake_receipt(status="fail")), [])

    def test_tampering_breaks_the_identity(self):
        r = fake_receipt(status="fail")
        r["status"] = "pass"
        problems = self.check(r)
        self.assertTrue(any("receipt_identity" in p for p in problems))
        self.assertTrue(any("disagrees" in p for p in problems))

    def test_foreign_pin_and_commit_are_refused(self):
        other = copy.deepcopy(self.pin)
        other["version"], other["wheel"]["sha256"] = "1.5.1", "1" * 64
        self.assertTrue(any("pin" in p for p in self.check(fake_receipt(pin=other))))
        self.assertTrue(any("commit" in p for p in self.check(fake_receipt(commit="c" * 40))))

    def run_verify(self, receipts, required="linux-amd64,macos-arm64,windows-arm64", release=None,
                   with_report=False):
        with tempfile.TemporaryDirectory() as tmp:
            for r in receipts:
                (pathlib.Path(tmp) / f"litai-sdlc-{r['platform']}.json").write_text(json.dumps(r))
            if with_report:
                report = pathlib.Path(tmp) / "litai-sdlc-verification" / "litai-sdlc-test.json"
                report.parent.mkdir()
                report.write_text(json.dumps({"schema": sdlc.SCHEMA_VERIFY, "verdict": "pass"}))
            out = pathlib.Path(tmp) / "v.json"
            args = argparse.Namespace(root=str(ROOT), receipts=[tmp], commit=SHA, require_platforms=required,
                                      release=release, check_files=False, output=str(out))
            with mock.patch("sys.stdout"):
                code = sdlc.run_verify(args)
            return code, json.loads(out.read_text(encoding="utf-8"))

    def test_all_platforms_passing_is_accepted(self):
        code, summary = self.run_verify([fake_receipt(p) for p in REQUIRED])
        self.assertEqual((code, summary["verdict"]), (0, "pass"))

    def test_artifact_tree_can_contain_a_report_but_still_requires_receipts(self):
        code, summary = self.run_verify([fake_receipt(p) for p in REQUIRED], with_report=True)
        self.assertEqual((code, summary["verdict"]), (0, "pass"))
        code, summary = self.run_verify([], required=None, with_report=True)
        self.assertEqual((code, summary["verdict"], summary["problems"]), (1, "refused", ["no receipts found"]))

    def test_resealed_receipt_for_wrong_plan_release_or_version_is_refused(self):
        for key, value, reason in (("plan_sha256", "0" * 64, "plan sha256"),
                                   ("release", "v0.0.0", "release"),
                                   ("version", "0.0.0", "source version")):
            with self.subTest(field=key):
                receipts = [fake_receipt(p) for p in REQUIRED]
                receipt = receipts[0]
                receipt[key] = value
                receipt["receipt_identity"] = sdlc.receipt_identity(receipt)
                code, summary = self.run_verify(receipts)
                self.assertEqual(code, 1)
                self.assertEqual(len(summary["problems"]), 1)
                self.assertIn(f"I require {reason}", summary["problems"][0])

    def test_selected_release_must_match_source_even_with_matching_receipts(self):
        receipts = [fake_receipt(p) for p in REQUIRED]
        for receipt in receipts:
            receipt["release"] = "v0.0.0"
            receipt["receipt_identity"] = sdlc.receipt_identity(receipt)
        code, summary = self.run_verify(receipts, release="v0.0.0")
        self.assertEqual(code, 1)
        self.assertEqual(len(summary["problems"]), 1)
        self.assertIn("src/version.h", summary["problems"][0])

    def test_partial_platform_set_is_refused(self):
        code, summary = self.run_verify([fake_receipt("linux-amd64"), fake_receipt("macos-arm64"),
                                         fake_receipt("windows-arm64", status="fail")])
        self.assertEqual((code, summary["verdict"]), (1, "refused"))
        self.assertTrue(any(p.startswith("windows-arm64: fail") for p in summary["problems"]))
        code, summary = self.run_verify([fake_receipt("linux-amd64")])
        self.assertEqual(code, 1)
        self.assertIn("macos-arm64: no receipt", summary["problems"])


class CycleTests(unittest.TestCase):
    """I run the real cycle loop over a scratch tree with trivial commands."""

    def check(self, root, out, receipt):
        pin = sdlc.load_pin()
        version = sdlc.source_version(root, pin)
        return sdlc.verify_receipt(receipt, pin, out, SHA, release=f"v{version}", version=version,
                                   plan_sha256=sdlc.sha256_file(root / "tools/litai/sdlc.json"))

    def make_root(self, tmp, build_ok=True):
        root = pathlib.Path(tmp)
        for rel in ("tools/litai/pin.json", "tools/litai/constraints.txt", "src/version.h", "package.json",
                    "litai/literate.project.json", "examples/language/nl_hello.nano"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, root / rel)
        py = sys.executable
        plan = sdlc.load_plan()
        plan["stages"][1]["steps"] = [{"kind": "command", "argv": [py, "-c", f"raise SystemExit({0 if build_ok else 3})"]}]
        plan["stages"][2]["steps"] = [{"kind": "command", "argv": [py, "-c",
                                       "import os; assert os.environ['NANO_SHADOW_TIMEOUT_SECONDS'] == '120'"]}]
        plan["stages"][3]["steps"] = [{"kind": "command", "argv": [py, "-c", "print('qualified')"]}]
        plan["stages"][4]["steps"] = [
            {"kind": "command", "argv": [py, "-c",
                                          "import pathlib,sys; d=pathlib.Path(sys.argv[1])/'bin'; d.mkdir(parents=True); (d/'nanoc').write_text('x')",
                                          "{prefix}"]},
            {"kind": "archive", "source": "{prefix}"},
        ]
        (root / "tools/litai/sdlc.json").write_text(json.dumps(plan))
        return root

    def cycle(self, root, out, release=None):
        args = argparse.Namespace(root=str(root), out=str(out), platform="linux-amd64", release=release,
                                  commit=SHA, run_url="", stages=None, archive_format="tar.gz",
                                  known_blocker="", venv=None, wheel=None)
        pin = sdlc.load_pin()
        boot = {"litai": "litai", "reused": True,
                "version_line": f"litai {pin['version']} (publication unverified; git {pin['git_commit']})"}
        facts = {"authority_review": "current", "release_authority": "original-source", "problems": []}
        with mock.patch.object(sdlc, "bootstrap", return_value=boot), \
                mock.patch.object(sdlc, "authority_check", return_value=facts), mock.patch("sys.stdout"):
            code = sdlc.run_cycle(args)
        return code, json.loads((out / "litai-sdlc-linux-amd64.json").read_text(encoding="utf-8"))

    def test_platform_scoped_steps_run_only_for_selected_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp)
            plan = json.loads((root / "tools/litai/sdlc.json").read_text(encoding="utf-8"))
            py = sys.executable
            plan["stages"][1]["steps"] = [
                {"kind": "command", "platforms": ["linux-amd64"], "argv": [py, "-c", "print('unix')"]},
                {"kind": "command", "platforms": ["macos-arm64", "windows-arm64"], "argv": [py, "-c", "raise SystemExit(9)"]},
            ]
            (root / "tools/litai/sdlc.json").write_text(json.dumps(plan), encoding="utf-8")
            code, receipt = self.cycle(root, root / "out")
            self.assertEqual(code, 0)
            self.assertEqual(len(receipt["stages"][1]["steps"]), 1)
            self.assertEqual(receipt["stages"][1]["steps"][0]["status"], "pass")

    def test_resolve_executable_finds_windows_exe_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = pathlib.Path(tmp) / "nanoc.exe"
            exe.write_bytes(b"MZ")
            target = pathlib.Path(tmp) / "nanoc"
            with mock.patch.object(sdlc.os, "name", "nt"):
                self.assertEqual(sdlc.resolve_executable(target), exe)

    def test_passing_cycle_writes_a_verifiable_receipt_and_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp)
            out = root / "out"
            code, receipt = self.cycle(root, out)
            self.assertEqual(code, 0)
            self.assertEqual(receipt["status"], "pass")
            self.assertEqual([s["status"] for s in receipt["stages"]], ["pass"] * 5)
            self.assertEqual(len(receipt["artifacts"]), 1)
            self.assertEqual(receipt["environment"], sdlc.load_plan()["environment"])
            self.assertEqual(self.check(root, out, receipt), [])
            (out / receipt["artifacts"][0]["name"]).write_bytes(b"tampered")
            self.assertTrue(self.check(root, out, receipt))

    def test_failed_build_stops_the_cycle_and_records_the_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp, build_ok=False)
            code, receipt = self.cycle(root, root / "out")
            self.assertEqual(code, 1)
            self.assertEqual(receipt["status"], "fail")
            self.assertEqual(receipt["reason"], "build:fail")
            self.assertEqual([s["status"] for s in receipt["stages"]],
                             ["pass", "fail", "skipped", "skipped", "skipped"])
            self.assertEqual(receipt["artifacts"], [])
            self.assertEqual(receipt["stages"][1]["steps"][0]["exit_code"], 3)

    def test_release_label_must_match_source_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_root(tmp)
            out = root / "out"
            code, receipt = self.cycle(root, out, release="v0.0.0")
            self.assertEqual(code, 1)
            self.assertEqual(receipt["release"], "v0.0.0")
            self.assertEqual(receipt["reason"], "authority:fail")
            self.assertEqual([s["status"] for s in receipt["stages"]],
                             ["fail", "skipped", "skipped", "skipped", "skipped"])
            self.assertEqual(receipt["artifacts"], [])
            expected = f"v{receipt['version']}"
            self.assertIn(expected, receipt["stages"][0]["steps"][0]["problems"][0])
            problems = self.check(root, out, receipt)
            self.assertEqual(len(problems), 1)
            self.assertIn(f"I require release '{expected}'", problems[0])


if __name__ == "__main__":
    unittest.main()
