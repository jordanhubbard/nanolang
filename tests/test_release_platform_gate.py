"""I check my release platform declaration and the gate that refuses partial-platform promotion.

Task 01a287c8 declares linux/amd64, macos/arm64 (xcode-27) and windows/arm64 as
required release platforms in vteam.project.json and adds
.github/workflows/release-platform-matrix.yml to prove them. These tests hold
the declaration, the workflow and scripts/release_platform_gate.py together.
"""
import copy
import json
import pathlib
import sys
import tempfile
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_platform_gate as gate  # noqa: E402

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

    def test_legs_skip_evidence_paths_too_long_for_windows(self):
        checkout = self.wf["jobs"]["platform"]["steps"][0]
        self.assertIn("!/docs/evidence/*", checkout["with"]["sparse-checkout"])

    def test_runs_on_release_events_not_per_pull_request(self):
        self.assertIn("workflow_dispatch", self.on)
        self.assertIn("v*", self.on["push"]["tags"])
        self.assertNotIn("pull_request", self.on)


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.decl = gate.load_declaration()

    def leg(self, platform, status="pass", commit=SHA):
        return {"schema": gate.SCHEMA_LEG, "platform": platform, "status": status, "commit": commit}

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

    def test_receipt_from_another_commit_does_not_count(self):
        legs = [self.leg(p) for p in REQUIRED]
        legs[2]["commit"] = "b" * 40
        r = gate.aggregate_legs(legs, self.decl, "v5.2.0", SHA)
        self.assertEqual(r["promotion"], "rejected")
        self.assertTrue(r["problems"])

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
            self.assertEqual(gate.main(args), 0)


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


if __name__ == "__main__":
    unittest.main()
