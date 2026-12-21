"""I exercise the actual publication shell with real Git objects and fake outward actions."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills"))
from releasing.lib.publication import ACTION_CHECKS, ATTESTED_GATES, PLAN_SHA256

REAL_GIT = shutil.which("git")
REPOSITORY = "jordanhubbard/nanolang"

FAKE_COMMAND = r'''
import hashlib,json,os
from pathlib import Path
import subprocess,sys
from urllib.parse import parse_qs,urlsplit

path=Path(os.environ["NANO_PUBLICATION_STATE"])
s=json.loads(path.read_text())
a=sys.argv[1:];tool=Path(sys.argv[0]).name
s["calls"].append({"tool":tool,"argv":a})
def save():path.write_text(json.dumps(s))
def fail(message):
    save();print(message,file=sys.stderr);raise SystemExit(99)
def output(data,code=0):
    save();print(json.dumps(data));raise SystemExit(code)
def absent(message="Not Found",status="404"):output({"message":message,"status":status},1)
tag="v"+s["version"];ref="refs/tags/"+tag
tag_oid=hashlib.sha1(("tag:"+s["candidate"]).encode()).hexdigest()
if tool=="git":
    if a[:1]==["show-ref"] and a[-1]==ref and s.get("local_tag"):
        save()
        raise SystemExit(0)
    if a==["cat-file","-t",ref]:
        save();print("commit" if s.get("local_lightweight") else "tag");raise SystemExit(0)
    if a==["cat-file","tag",ref]:
        save()
        print("object "+s.get("local_direct_target",s["candidate"])+"\ntype "+
              s.get("local_object_type","commit")+"\ntag "+s.get("local_internal_name",tag)+
              "\ntagger NanoLang Test <test@example.invalid> 0 +0000\n\nRelease "+tag)
        raise SystemExit(0)
    if a==["rev-parse",ref+"^{commit}"]:
        save();print(s.get("local_target",s["candidate"]));raise SystemExit(0)
    if a==["tag","-l","v*"]:save();print("v5.1.0");raise SystemExit(0)
    if a and a[0]=="tag":
        if a!=["tag","-a",tag,s["candidate"],"-m","Release "+tag]:fail("unexpected tag command")
        s["actions"].append("tag")
        if s.get("fail")=="tag":save();raise SystemExit(1)
        s["local_tag"]=True;save();raise SystemExit(0)
    if a and a[0]=="push":
        if a!=["push","--no-follow-tags","origin",ref+":"+ref]:fail("unexpected push command")
        s["actions"].append("push")
        if s.get("fail")=="push":save();raise SystemExit(1)
        s["remote_tag"]=True;save();raise SystemExit(0)
    if not a or a[0] not in {"rev-parse","symbolic-ref","status","remote","ls-tree",
                            "cat-file","merge-base","rev-list","diff","show","show-ref"}:
        fail("unexpected Git command")
    save()
    env=dict(os.environ,GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM="1")
    raise SystemExit(subprocess.run([os.environ["NANO_REAL_GIT"],*a],env=env).returncode)
if tool!="gh":fail("unexpected executable")
if a==["auth","status"]:output({})
if a==["repo","view","--json","url","-q",".url"]:output({})
if a==["repo","view","--json","nameWithOwner"]:output({"nameWithOwner":s.get("repo","jordanhubbard/nanolang")})
for kind in ("issue","pr"):
    if a==[kind,"list","--repo","jordanhubbard/nanolang","--state","open","--limit","1000",
           "--json","number,title,body,url,labels,milestone"]:
        if s.get("fail_list")==kind:fail("scope lookup unavailable")
        output(s["issues"] if kind=="issue" else s["prs"])
if a[:2]==["release","create"]:
    if a[:11]!=["release","create",tag,"--repo","jordanhubbard/nanolang","--verify-tag",
                "--target",s["candidate"],"--title",tag,"--notes-file"] :
        fail("unexpected release command")
    s["actions"].append("release")
    if s.get("fail")=="release":save();raise SystemExit(1)
    notes=Path(a[11]);s["notes_mode"]=notes.stat().st_mode & 0o777
    s["release"]={"id":42,"tag_name":tag,"name":tag,"target_commitish":s["candidate"],
                  "draft":False,"prerelease":False,"body":notes.read_text()}
    s["release"]["assets"]=[dict(name=Path(asset).name,state="uploaded",
        digest="sha256:"+hashlib.sha256(Path(asset).read_bytes()).hexdigest()) for asset in a[12:]]
    save();print("https://example.invalid/release");raise SystemExit(0)
if len(a)!=4 or a[:3]!=["api","--hostname","github.com"]:fail("unexpected GitHub command")
base="repos/jordanhubbard/nanolang/"
if not a[3].startswith(base):fail("unexpected API repository")
url=urlsplit(a[3][len(base):]);name=url.path;query=parse_qs(url.query)
if name in s.get("api_errors",{}):
    error=s["api_errors"][name];absent(error[1],error[0])
if name=="git/ref/heads/main":
    s["validations"]+=1;n=s["validations"]
    if s.get("extra_issue_at")==n:s["issues"].append(s["extra_issue"])
    if s.get("edit_root_at")==n:s["issues"][0]["body"]+="\nchanged root"
    target="0"*40 if n>=s.get("main_moves_at",10**9) else s["candidate"]
    output({"object":{"sha":target}})
if name=="git/ref/heads/"+s["evidence_branch"]:
    target="0"*40 if s["validations"]>=s.get("evidence_moves_at",10**9) else s["evidence"]
    output({"object":{"sha":target}})
if name=="branches/main":output({"name":"main","protection":{"enabled":s.get("classic_enabled",False)}})
if name=="branches/main/protection":
    if "classic" in s:output(s["classic"])
    absent("Branch not protected")
if name=="git/ref/tags/"+tag:
    if not s.get("remote_tag"):absent()
    output({"object":{"type":s.get("remote_type","tag"),"sha":tag_oid}})
if name=="git/tags/"+tag_oid:
    output({"sha":tag_oid,"tag":tag,"object":{"type":"commit","sha":s.get("remote_target",s["candidate"])}})
if name=="releases/tags/"+tag:
    if s.get("change_handoff") and not s.get("handoff_changed"):
        h=Path(s["handoff"]);data=json.loads(h.read_text());data["changed"]=True
        h.write_text(json.dumps(data));s["handoff_changed"]=True
    if s.get("release") is None:absent()
    output(s["release"])
page=int(query.get("page",["1"])[0]);size=int(query.get("per_page",["100"])[0])
if size!=100 or page<1:fail("unexpected pagination")
field=None
if name=="rules/branches/main":rows=s["rules"]
elif name=="commits/"+s["candidate"]+"/check-runs":rows=s["checks"];field="check_runs"
elif name=="commits/"+s["candidate"]+"/check-suites":rows=s["suites"];field="check_suites"
elif name=="commits/"+s["candidate"]+"/status":rows=s["statuses"];field="statuses"
else:fail("unexpected API path: "+name)
part=rows[(page-1)*size:page*size]
if field:
    data={"total_count":len(rows)+(s.get("count_offset",0) if field=="check_runs" else 0),field:part}
    if field=="statuses":data["sha"]=s["candidate"]
    output(data)
output(part)
'''


class PublicationFixture:
    version = "5.1.0"
    root_number = 976

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nano-publication-")
        self.directory = Path(self.temporary.name)
        self.repo = self.directory / "repo"
        self.repo.mkdir()
        self.external = self.directory / "external"
        self.external.mkdir()
        self.handoff_path = self.external / "handoff.json"
        self.state_path = self.directory / "state.json"
        self.fakebin = self.directory / "bin"
        self.fakebin.mkdir()
        self.env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT")
                    if k in os.environ}
        self.env.update(PATH=str(self.fakebin) + os.pathsep + os.environ["PATH"],
                        NANO_REAL_GIT=REAL_GIT, NANO_PUBLICATION_STATE=str(self.state_path),
                        PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(self.directory))
        for name in ("git", "gh"):
            path = self.fakebin / name
            path.write_text(f"#!{sys.executable} -I\n" + FAKE_COMMAND)
            path.chmod(0o755)
        self.git("init", "-q", "-b", "main")
        for name in ("scripts/release.sh", "skills/releasing/publish_handoff.py",
                     "docs/RELEASE_DELIVERY_PLAN.json", ".github/merge-gates.json"):
            target = self.repo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        shutil.copytree(ROOT / "skills/releasing/lib", self.repo / "skills/releasing/lib",
                        ignore=shutil.ignore_patterns("__pycache__"))
        supplement = ROOT / "docs/RELEASE_SCOPE_SUPPLEMENT.json"
        if supplement.exists():
            shutil.copyfile(supplement, self.repo / "docs" / supplement.name)
        (self.repo / "src").mkdir()
        (self.repo / "src/version.h").write_text(
            f'#define NANOLANG_VERSION "{self.version}"\n#define NANOLANG_VERSION_MAJOR 5\n'
            f'#define NANOLANG_VERSION_MINOR 1\n#define NANOLANG_VERSION_PATCH {self.version[-1]}\n'
            '#define NANOLANG_VERSION_SUFFIX ""\n')
        (self.repo / "package.json").write_text(json.dumps({"version": self.version}) + "\n")
        (self.repo / "CHANGELOG.md").write_text(f"## [{self.version}] - 2026-12-03\n\nI retain my release contract.\n")
        self.git("remote", "add", "origin", "https://github.com/" + REPOSITORY + ".git")
        self.commit("candidate")
        self.candidate = self.git("rev-parse", "HEAD").stdout.strip()
        self.plan = json.loads((self.repo / "docs/RELEASE_DELIVERY_PLAN.json").read_text())
        self.commitments = [r["id"] for r in self.plan["entries"]
                            if r.get("primary_gate") is True and r.get("delivery") == "v5.1.0"]
        self.state = dict(candidate=self.candidate, version=self.version, issues=[], prs=[], calls=[], actions=[],
                          validations=0, rules=[dict(type="required_status_checks", parameters={
                              "required_status_checks": [{"context": "Fast gate (GCC and clang)",
                                                          "integration_id": 15368}]})],
                          checks=[], suites=[], statuses=[])
        for index, name in enumerate(sorted(ACTION_CHECKS | {"GitGuardian Security Checks"})):
            app = 46505 if name == "GitGuardian Security Checks" else 15368
            self.state["checks"].append(dict(id=1000 + index, name=name, head_sha=self.candidate,
                app={"id": app}, check_suite={"id": app}, started_at="2026-12-03T00:00:00Z",
                status="completed", conclusion="success"))
        for app in (15368, 46505):
            self.state["suites"].append(dict(id=app, head_sha=self.candidate, app={"id": app},
                status="completed", conclusion="success",
                latest_check_runs_count=sum(r["app"]["id"] == app for r in self.state["checks"])))
        self.state["suites"].append(dict(id=999, head_sha=self.candidate, app={"id": 999},
            status="queued", conclusion=None, latest_check_runs_count=0))
        self.evidence_count = 0
        self.build_evidence()
        self.state["extra_issue"] = dict(number=1252, title="I retain a current defect.", body="5.1",
            url="https://example.invalid/1252", labels=[], milestone={"title": "v5.1.0", "number": 3})
        self.save()

    def tearDown(self):
        self.external.chmod(0o700)
        self.assertEqual(self.git("tag", "-l").stdout, "")
        self.temporary.cleanup()

    def git(self, *args):
        env = {**self.env, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        result = subprocess.run([REAL_GIT, *args], cwd=self.repo, env=env, capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def commit(self, message):
        self.git("add", ".")
        self.git("-c", "user.name=NanoLang Test", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", message)

    @staticmethod
    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    def build_evidence(self, report_changes=None, review_checksums=True):
        self.evidence_count += 1
        self.git("checkout", "-qb", "review-test-" + str(self.evidence_count), self.candidate)
        records = "release-reviews" if self.version == "5.1.1" else "evidence"
        prefix = f"docs/{records}/release-publication-v{self.version}-{self.candidate}/"
        directory = self.repo / prefix
        directory.mkdir(parents=True)
        payload = b"I am hermetic evidence, not real release acceptance.\n"
        notes = ("<!-- nanolang-release-candidate: " + self.candidate +
                 " -->\nI exercise a synthetic publication.\n").encode()
        ref = lambda name, raw: dict(path=prefix + name, sha256=self.digest(raw))
        report = dict(schema=1, candidate=self.candidate, verdict="passed",
            claims=["commitment:" + number for number in self.commitments] +
                   ["gate:" + gate for gate in sorted(ATTESTED_GATES)] + ["release-readiness"],
            reviewer="Hermetic test reviewer", summary="I claim only this synthetic fixture.",
            evidence=[ref("payload.txt", payload)])
        if self.version == "5.1.1":
            report["claims"].extend(["owner-approved-continuation:v5.1.1", "patch-package-acceptance:v5.1.1",
                                     "patch-pr-and-test-quick:v5.1.1"])
            sums = []
            for suffix in ("src", "linux-x86_64"):
                asset = self.external / f"nanolang-{self.version}-{suffix}.tar.gz"
                asset.write_text(f"synthetic {suffix} archive")
                sums.append(f"{self.digest(asset.read_bytes())}  {asset.name}\n")
            manifest = "".join(sums).encode()
            (self.external / "SHA256SUMS").write_bytes(manifest)
            manifest_review = (self.digest(manifest) + "\n").encode()
            (directory / "checksums-reviewed.txt").write_bytes(manifest_review)
            if review_checksums:
                report["evidence"].append(ref("checksums-reviewed.txt", manifest_review))
        report.update(report_changes or {})
        raw = json.dumps(report).encode()
        for name, body in (("payload.txt", payload), ("notes.md", notes), ("report.json", raw)):
            (directory / name).write_bytes(body)
        self.commit("review evidence")
        evidence = self.git("rev-parse", "HEAD").stdout.strip()
        self.git("checkout", "-q", "main")
        root_body = ("<!-- publication-only: candidate=" + self.candidate + " evidence=" +
                     evidence + " -->\nI retain only synthetic publication work.")
        issue = dict(number=self.root_number, title=f"Release {self.version}", body=root_body,
            url=f"https://example.invalid/{self.root_number}", labels=[], milestone=None)
        coordination = dict(number=1280, title="Coordinate my final publication",
            body=self.coordination_body(evidence), url="https://example.invalid/1280",
            labels=[], milestone=None)
        supplement = self.repo / "docs/RELEASE_SCOPE_SUPPLEMENT.json"
        self.handoff = dict(schema=1, repository=REPOSITORY, version=self.version,
            candidate=self.candidate, evidence_commit=evidence, plan_sha256=PLAN_SHA256,
            supplement_sha256=self.digest(supplement.read_bytes()) if supplement.exists() else None,
            root=self.issue_identity(issue), coordination=self.issue_identity(coordination),
            notes=ref("notes.md", notes), reviewer_report=ref("report.json", raw),
            commitments=[dict(id=number, report=ref("report.json", raw)) for number in self.commitments],
            attested_gates={gate: ref("report.json", raw) for gate in ATTESTED_GATES})
        if self.version == "5.1.1":
            self.handoff["patch_sha256sums"] = ref("checksums-reviewed.txt", manifest_review)
        self.state.update(evidence=evidence, evidence_branch=f"release-evidence/v{self.version}-{self.candidate}",
                          issues=[issue, coordination], notes=notes.decode(), handoff=str(self.handoff_path))
        self.save()

    def coordination_body(self, evidence):
        return (f"<!-- publication-coordination: version=v{self.version} candidate={self.candidate} "
                f"evidence={evidence} -->\nI retain only coordination for this publication.")

    def issue_identity(self, issue):
        return dict(number=issue["number"], title_sha256=self.digest(issue["title"].encode()),
                    body_sha256=self.digest(issue["body"].encode()))

    def save(self):
        self.state_path.write_text(json.dumps(self.state))
        self.handoff_path.write_text(json.dumps(self.handoff))

    def invoke(self, *args, success=True, environment=None, rewrite=True):
        if rewrite:
            self.save()
        result = subprocess.run(["bash", str(self.repo / "scripts/release.sh"), *args],
            cwd=self.repo, env={**self.env, **(environment or {})}, capture_output=True,
            text=True, timeout=45)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        self.state = json.loads(self.state_path.read_text())
        for call in self.state["calls"]:
            self.assertNotIn("--force", call["argv"])
            self.assertFalse(any(a.startswith("+refs/") for a in call["argv"]))
            self.assertNotEqual(call["argv"][:2], ["release", "edit"])
            self.assertNotEqual(call["argv"][:2], ["issue", "close"])
        self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), self.candidate)
        return result

    def receipt(self, publish=True):
        suffix = ".publication.json" if publish else ".verification.json"
        return json.loads(self.handoff_path.with_name(self.handoff_path.name + suffix).read_text())

    def extend_evidence(self, operation):
        self.git("checkout", "-q", "--detach", self.state["evidence"])
        operation(self.repo / Path(self.handoff["notes"]["path"]).parent)
        self.commit("extended evidence")
        evidence = self.git("rev-parse", "HEAD").stdout.strip()
        self.git("checkout", "-q", "main")
        self.state["evidence"] = evidence
        self.handoff["evidence_commit"] = evidence
        body = ("<!-- publication-only: candidate=" + self.candidate + " evidence=" +
                evidence + " -->\nI retain only synthetic publication work.")
        self.state["issues"][0]["body"] = body
        self.handoff["root"]["body_sha256"] = self.digest(body.encode())
        self.state["issues"][1]["body"] = self.coordination_body(evidence)
        self.handoff["coordination"] = self.issue_identity(self.state["issues"][1])

    def refuse(self, needle=None):
        result = self.invoke("--publish-handoff", str(self.handoff_path), success=False)
        self.assertEqual(self.state["actions"], [])
        if needle:
            self.assertIn(needle, result.stderr)
        return result

@unittest.skipUnless(os.name == "posix" and REAL_GIT and shutil.which("bash"),
                     "I exercise the POSIX Bash publication entry point.")
class PublicationShellTest(PublicationFixture, unittest.TestCase):
    def test_ordinary_scope_keeps_unqualified_root_with_future_milestone(self):
        self.state["issues"][0].update(title="Release 5.1", body="I still owe corpus and platform qualification.",
                                       milestone={"number": 4, "title": "v5.2.0"})
        result = self.invoke("5.1.0", success=False)
        self.assertIn("issue #976", result.stderr)
        self.assertEqual(self.state["actions"], [])
        self.assertEqual(self.git("status", "--porcelain").stdout, "")

    def test_ordinary_scope_fails_closed_on_unreadable_list(self):
        self.state.update(issues=[], fail_list="pr")
        result = self.invoke("5.1.0", success=False)
        self.assertIn("I refuse ordinary release", result.stderr)
        self.assertEqual(self.state["actions"], [])
        self.assertEqual(self.git("status", "--porcelain").stdout, "")

    def test_real_check_runs_do_not_require_creation_timestamps(self):
        self.assertTrue(all("created_at" not in row for row in self.state["checks"]))
        self.invoke("--verify-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], [])

    def test_verify_has_no_publication_actions(self):
        self.invoke("--verify-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], [])
        self.assertEqual(self.receipt(False)["state"], "verified_for_publication")
        self.assertEqual(self.receipt(False)["semantic_review"], "attested, not machine-verified")

    def test_tag_push_disables_implicit_follow_tags(self):
        self.invoke("--publish-handoff", str(self.handoff_path))
        pushes = [row["argv"] for row in self.state["calls"]
                  if row["tool"] == "git" and row["argv"][0] == "push"]
        self.assertEqual(len(pushes), 1)
        self.assertIn("--no-follow-tags", pushes[0])

    def test_publish_and_matching_state_recovery(self):
        self.invoke("--publish-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], ["tag", "push", "release"])
        self.assertEqual(self.state["notes_mode"], 0o600)
        self.assertEqual(self.receipt()["state"], "published")
        self.assertFalse(self.receipt()["root_closed"])
        self.state["actions"] = []
        self.invoke("--publish-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], [])

    def test_invalid_shell_arguments_never_enter_prerequisites(self):
        for arguments in [("--publish-handoff",), ("--verify-handoff",),
                          ("--publish-handoff", "", "patch"), ("patch", "--publish-handoff"),
                          ("--publish-handoff", str(self.handoff_path), "patch"),
                          ("--publsh-handoff", str(self.handoff_path))]:
            with self.subTest(arguments=arguments):
                self.state["calls"] = []
                self.invoke(*arguments, success=False)
                self.assertEqual(self.state["calls"], [])

    def test_fixed_contexts_include_the_entire_merge_policy(self):
        policy = json.loads((ROOT / ".github/merge-gates.json").read_text())
        self.assertLessEqual(set(policy["required_contexts"]), ACTION_CHECKS)

    def test_another_open_defect_blocks_even_with_green_checks(self):
        self.state["issues"].append(self.state["extra_issue"])
        self.refuse("only remaining release work")

    def test_closed_root_is_not_an_exemption(self):
        self.state["issues"] = []
        self.refuse("only remaining release work")

    def test_changed_root_body_refuses(self):
        self.state["issues"][0]["body"] += "\nchanged"
        self.refuse("changed root review")

    def test_missing_commitment_refuses(self):
        self.handoff["commitments"].pop()
        self.refuse("every approved primary commitment")

    def test_duplicate_commitment_refuses(self):
        self.handoff["commitments"][-1] = copy.deepcopy(self.handoff["commitments"][0])
        self.refuse("duplicate commitment")

    def test_missing_historical_security_review_refuses(self):
        self.handoff["attested_gates"].pop("historical_security")
        self.refuse("declared handoff fields")

    def test_stale_attested_report_refuses(self):
        self.build_evidence({"candidate": "0" * 40})
        self.refuse("stale or partial attested review")

    def test_partial_attested_report_refuses(self):
        self.build_evidence({"verdict": "partial"})
        self.refuse("stale or partial attested review")

    def test_wrong_evidence_digest_refuses(self):
        self.handoff["notes"]["sha256"] = "0" * 64
        self.refuse("changed evidence bytes")

    def test_unsafe_evidence_path_refuses(self):
        self.handoff["notes"]["path"] += "/../notes.md"
        self.refuse("unsafe evidence path")

    def test_stale_head_refuses(self):
        self.handoff["candidate"] = "0" * 40
        self.refuse("clean exact candidate")

    def test_changed_plan_refuses(self):
        self.handoff["plan_sha256"] = "0" * 64
        self.refuse("exact owner-approved delivery plan")

    def test_unknown_handoff_fields_refuse(self):
        self.handoff["ignore_issues"] = [1252]
        self.refuse("declared handoff fields")

    def test_invalid_duplicate_and_nonfinite_json_refuse(self):
        for raw in ('{"schema":1,"schema":1}', '{"schema":NaN}', '{"schema":'):
            with self.subTest(raw=raw):
                self.handoff_path.write_text(raw)
                self.invoke("--publish-handoff", str(self.handoff_path), success=False, rewrite=False)
                self.assertEqual(self.state["actions"], [])

    def test_routing_environment_override_refuses(self):
        for name, value in (("GH_REPO", "other/repo"), ("GH_HOST", "example.invalid"),
                            ("GIT_DIR", str(self.repo / ".git"))):
            with self.subTest(name=name):
                self.invoke("--publish-handoff", str(self.handoff_path), success=False,
                            environment={name: value})
                self.assertEqual(self.state["actions"], [])

    def test_required_check_pending_failure_neutral_and_skip_refuse(self):
        for status, conclusion in (("queued", None), ("completed", "failure"),
                                   ("completed", "neutral"), ("completed", "skipped")):
            with self.subTest(status=status, conclusion=conclusion):
                row = next(r for r in self.state["checks"] if r["name"] == "Fast gate (GCC and clang)")
                row.update(status=status, conclusion=conclusion)
                self.refuse("successful latest checks")

    def test_missing_fixed_check_refuses_despite_live_rule_subset(self):
        self.state["checks"] = [r for r in self.state["checks"] if r["name"] != "Immutable instrumented toolchain"]
        self.refuse("every live and fixed check")

    def test_empty_required_set_refuses(self):
        self.state["rules"][0]["parameters"]["required_status_checks"] = []
        self.refuse("empty live required-check set")

    def test_ruleset_forbidden_and_classic_wrong_absence_refuse(self):
        for name, error in (("rules/branches/main", ["403", "Forbidden"]),
                            ("branches/main/protection", ["404", "Not Found"]),
                            ("branches/main/protection", ["500", "server failure"])):
            with self.subTest(name=name, error=error):
                self.state["api_errors"] = {name: error}
                self.refuse("unreadable GitHub API")

    def test_malformed_classic_success_refuses(self):
        self.state["classic"] = {"enabled": False}
        self.refuse("corroborated classic protection")

    def test_valid_classic_protection_is_supported(self):
        self.state["classic_enabled"] = True
        self.state["classic"] = {"url": "https://api.github.com/repos/" + REPOSITORY + "/branches/main/protection",
                                "required_status_checks": {"contexts": [], "checks": []}}
        self.invoke("--verify-handoff", str(self.handoff_path))

    def test_api_count_mismatch_refuses(self):
        self.state["count_offset"] = 1
        self.refuse("incomplete GitHub pages")

    def test_capped_scope_refuses(self):
        self.state["issues"] = [dict(self.state["extra_issue"], number=10000 + n) for n in range(1000)]
        self.refuse("capped GitHub list")

    def test_pending_reporting_suite_refuses(self):
        self.state["suites"][0]["status"] = "queued"
        self.refuse("pending or empty suites")

    def test_provider_mismatch_refuses(self):
        self.state["suites"][0]["app"]["id"] = 888
        self.refuse("provider identity mismatch")

    def test_nonrequired_conditional_skip_and_dormant_app_are_reported(self):
        self.state["checks"].append(dict(id=9000, name="Conditional docs", head_sha=self.candidate,
            app={"id": 15368}, check_suite={"id": 15368}, started_at="2026-12-03T00:00:00Z",
            status="completed", conclusion="skipped"))
        self.state["suites"][0]["latest_check_runs_count"] += 1
        self.invoke("--verify-handoff", str(self.handoff_path))
        checks = self.receipt(False)["checks"]
        self.assertEqual(checks["non_required_actions_skipped"], [9000])
        self.assertEqual(checks["dormant_non_required_zero_output_suites"], [999])

    def test_main_moves_before_publication(self):
        self.state["main_moves_at"] = 2
        self.refuse("moved remote main")

    def test_new_issue_before_publication(self):
        self.state["extra_issue_at"] = 2
        self.refuse("only remaining release work")

    def test_evidence_branch_moves_before_publication(self):
        self.state["evidence_moves_at"] = 2
        self.refuse("remote evidence branch")

    def test_handoff_changes_before_publication(self):
        self.state["change_handoff"] = True
        self.refuse("handoff changed during publication")

    def test_tag_push_and_release_failures_preserve_recovery(self):
        for phase, actions, local, remote in (
                ("tag", ["tag"], False, False), ("push", ["tag", "push"], True, False),
                ("release", ["tag", "push", "release"], True, True)):
            with self.subTest(phase=phase):
                self.state.update(fail=phase, actions=[], calls=[], local_tag=False, remote_tag=False,
                                  release=None, validations=0)
                self.invoke("--publish-handoff", str(self.handoff_path), success=False)
                self.assertEqual(self.state["actions"], actions)
                self.assertEqual(self.state.get("local_tag", False), local)
                self.assertEqual(self.state.get("remote_tag", False), remote)
                self.assertFalse(self.receipt()["root_closed"])
        self.state.update(fail=None, actions=[], calls=[])
        self.invoke("--publish-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], ["release"])

    def test_conflicting_local_or_remote_tag_refuses(self):
        for mutation in (dict(local_tag=True, local_lightweight=True),
                         dict(local_tag=True, local_target="0" * 40),
                         dict(remote_tag=True, remote_type="commit"),
                         dict(remote_tag=True, remote_target="0" * 40)):
            with self.subTest(mutation=mutation):
                for name in ("local_tag", "local_lightweight", "local_target", "remote_tag",
                             "remote_type", "remote_target"):
                    self.state.pop(name, None)
                self.state.update(mutation)
                self.refuse()

    def test_draft_release_refuses_without_edit(self):
        self.state.update(remote_tag=True, release=dict(id=42, tag_name="v5.1.0", name="v5.1.0",
            target_commitish=self.candidate, draft=True, prerelease=False, body=self.state["notes"]))
        self.refuse("draft, conflicting or unbound")

    def test_post_publication_drift_preserves_remote_state(self):
        self.state["main_moves_at"] = 4
        self.invoke("--publish-handoff", str(self.handoff_path), success=False)
        self.assertIsNotNone(self.state["release"])
        self.assertTrue(self.receipt()["publication_may_have_started"])
        self.assertFalse(self.receipt()["root_closed"])

    def test_modified_candidate_tree_in_evidence_refuses(self):
        self.extend_evidence(lambda _: (self.repo / "package.json").write_text('{"version":"5.1.0","changed":true}'))
        self.refuse("evidence-only final tree")

    def test_symlink_and_executable_evidence_refuse(self):
        def symlink(directory):
            (directory / "link").symlink_to("payload.txt")
        self.extend_evidence(symlink)
        self.refuse("symlinks, executable evidence")

    def test_executable_evidence_refuses(self):
        def executable(directory):
            path = directory / "extra"
            path.write_text("I am not executable review data.\n")
            path.chmod(0o755)
        self.extend_evidence(executable)
        self.refuse("symlinks, executable evidence")

    def test_intermediate_add_then_remove_refuses(self):
        def intermediate(directory):
            path = directory / "transient.txt"
            path.write_text("I cannot disappear from retained review history.\n")
            self.commit("transient evidence")
            path.unlink()
        self.extend_evidence(intermediate)
        self.refuse("only added evidence")

    def test_root_publication_marker_is_mandatory(self):
        body = "I still have implementation and qualification work."
        self.state["issues"][0]["body"] = body
        self.handoff["root"]["body_sha256"] = self.digest(body.encode())
        self.refuse("explicit publication-only handoff")

    def test_version_metadata_mismatch_refuses(self):
        self.handoff["version"] = "5.1.2"
        self.refuse("prepared package/header version")

    def test_malformed_local_tag_header_refuses_before_push(self):
        for mutation in (dict(local_internal_name="v5.0.0"),
                         dict(local_object_type="tag"), dict(local_direct_target="0" * 40)):
            with self.subTest(mutation=mutation):
                for key in ("local_internal_name", "local_object_type", "local_direct_target"):
                    self.state.pop(key, None)
                self.state.update(local_tag=True, **mutation)
                self.refuse("direct candidate annotation")

    def test_local_tag_only_recovers_without_recreation(self):
        self.state["local_tag"] = True
        self.invoke("--publish-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], ["push", "release"])

    def test_conflicting_release_metadata_refuses(self):
        baseline = dict(id=42, tag_name="v5.1.0", name="v5.1.0", target_commitish=self.candidate,
                        draft=False, prerelease=False, body=self.state["notes"])
        for mutation in (dict(target_commitish="main"), dict(name="another release"),
                         dict(prerelease=True), dict(body="changed notes")):
            with self.subTest(mutation=mutation):
                self.state.update(remote_tag=True, release={**baseline, **mutation})
                self.refuse("draft, conflicting or unbound")

    def test_latest_check_rerun_ordering(self):
        for last, accepted in (("success", True), ("failure", False)):
            with self.subTest(last=last):
                self.state["checks"] = [r for r in self.state["checks"] if r["app"]["id"] != 888]
                self.state["suites"] = [r for r in self.state["suites"] if r["id"] != 888]
                for number, conclusion in ((8000, "failure" if accepted else "success"), (8001, last)):
                    self.state["checks"].append(dict(id=number, name="Rerun control",
                        head_sha=self.candidate, app={"id": 888}, check_suite={"id": 888},
                        started_at=f"2026-12-03T00:00:0{8001 - number}Z",
                        status="completed", conclusion=conclusion))
                self.state["suites"].append(dict(id=888, head_sha=self.candidate, app={"id": 888},
                    status="completed", conclusion=last, latest_check_runs_count=1))
                self.invoke("--verify-handoff", str(self.handoff_path), success=accepted)
                self.assertEqual(self.state["actions"], [])

    def test_latest_status_rerun_ordering(self):
        for last, accepted in (("success", True), ("failure", False)):
            with self.subTest(last=last):
                self.state["statuses"] = [
                    dict(id=8000, context="status control", created_at="2026-12-03T00:00:00Z",
                         state="failure" if accepted else "success"),
                    dict(id=8001, context="status control", created_at="2026-12-03T00:00:01Z", state=last)]
                self.invoke("--verify-handoff", str(self.handoff_path), success=accepted)
                self.assertEqual(self.state["actions"], [])

    def test_complete_multi_page_checks(self):
        for index in range(101):
            self.state["checks"].append(dict(id=10000 + index, name=f"Additional check {index}",
                head_sha=self.candidate, app={"id": 15368}, check_suite={"id": 15368},
                started_at="2026-12-03T00:00:00Z", status="completed", conclusion="success"))
        self.state["suites"][0]["latest_check_runs_count"] += 101
        self.invoke("--verify-handoff", str(self.handoff_path))
        self.assertTrue(any("page=2" in " ".join(r["argv"]) for r in self.state["calls"]))

    def test_oversized_handoff_refuses_before_git_or_api(self):
        self.handoff_path.write_bytes(b" " * (1024 * 1024 + 1))
        self.invoke("--publish-handoff", str(self.handoff_path), success=False, rewrite=False)
        self.assertEqual(self.state["calls"], [])

    def test_invalid_handoff_cannot_leave_a_stale_published_receipt(self):
        receipt = self.handoff_path.with_name(self.handoff_path.name + ".publication.json")
        receipt.write_text('{"schema":1,"state":"published"}')
        self.handoff_path.write_text('{"schema":1,"schema":1}')
        self.invoke("--publish-handoff", str(self.handoff_path), success=False, rewrite=False)
        self.assertEqual(self.receipt()["state"], "refused")
        self.assertFalse(self.receipt()["root_closed"])

    def test_receipt_write_failure_preserves_remote_publication(self):
        self.save()
        self.external.chmod(0o500)
        self.invoke("--publish-handoff", str(self.handoff_path), success=False, rewrite=False)
        self.assertIsNotNone(self.state["release"])
        self.assertEqual(self.state["actions"], ["tag", "push", "release"])

    def test_python_path_does_not_override_the_controller(self):
        evil = self.directory / "python-path"
        evil.mkdir()
        (evil / "sitecustomize.py").write_text("raise RuntimeError('unexpected import')\n")
        self.invoke("--verify-handoff", str(self.handoff_path), environment={"PYTHONPATH": str(evil)})

    def test_handoff_must_be_utf8_json(self):
        self.handoff_path.write_bytes(json.dumps(self.handoff).encode("utf-16"))
        self.invoke("--verify-handoff", str(self.handoff_path), success=False, rewrite=False)
        self.assertEqual(self.state["actions"], [])

    def test_invalid_inside_candidate_handoff_writes_no_receipt(self):
        inside = self.repo / "handoff.json"
        inside.write_text(json.dumps(self.handoff))
        self.invoke("--publish-handoff", str(inside), success=False)
        self.assertFalse(inside.with_name(inside.name + ".publication.json").exists())
        self.assertEqual(self.state["actions"], [])


@unittest.skipUnless(os.name == "posix" and REAL_GIT and shutil.which("bash"),
                     "I exercise the POSIX Bash publication entry point.")
class PatchPublicationShellTest(PublicationFixture, unittest.TestCase):
    version = "5.1.1"
    root_number = 1610

    def test_patch_verification_publication_and_recovery(self):
        self.invoke("--verify-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], [])
        self.invoke("--publish-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], ["tag", "push", "release"])
        receipt = self.receipt()
        self.assertEqual((receipt["version"], receipt["root"], receipt["coordination"]),
                         ("5.1.1", 1610, 1280))
        self.assertEqual(set(receipt["assets_sha256"]),
                         {"SHA256SUMS", "nanolang-5.1.1-src.tar.gz", "nanolang-5.1.1-linux-x86_64.tar.gz"})
        self.assertFalse(receipt["root_closed"])
        self.assertFalse(receipt["coordination_closed"])
        self.state["actions"] = []
        self.invoke("--publish-handoff", str(self.handoff_path))
        self.assertEqual(self.state["actions"], [])
        self.state["release"]["assets"].pop()
        self.refuse("missing, extra or changed published patch assets")

    def test_patch_ordinary_path_requires_handoff_with_or_without_open_work(self):
        result = self.invoke("patch", success=False)
        self.assertIn("issue #1610", result.stderr)
        self.assertIn("issue #1280", result.stderr)
        self.state["issues"] = []
        result = self.invoke("patch", success=False)
        self.assertIn("require the explicit publication handoff", result.stderr)
        self.assertEqual(self.state["actions"], [])
        self.assertEqual(self.git("status", "--porcelain").stdout, "")

    def test_patch_rejects_early_coordination_closure(self):
        self.state["issues"].pop()
        self.refuse("only remaining release work")

    def test_patch_rejects_stale_coordination_even_with_matching_body_hash(self):
        issue = self.state["issues"][1]
        issue["body"] = self.coordination_body("0" * 40)
        self.handoff["coordination"] = self.issue_identity(issue)
        self.refuse("explicit publication-coordination handoff")

    def test_patch_rejects_unqualified_coordination_even_with_matching_body_hash(self):
        issue = self.state["issues"][1]
        issue["body"] = "I still owe independent release qualification."
        self.handoff["coordination"] = self.issue_identity(issue)
        self.refuse("explicit publication-coordination handoff")

    def test_patch_retains_open_historical_root(self):
        self.state["issues"].append(dict(number=976, title="Release 5.1", body="My corpus is unqualified.",
                                         labels=[], milestone={"number": 4, "title": "v5.2.0"}))
        self.refuse("only remaining release work")

    def test_patch_retains_newly_open_work(self):
        self.state["extra_issue_at"] = 2
        self.state["extra_issue"] = dict(number=2020, title="New mixed product bug", body="",
                                         labels=[], milestone=None)
        self.refuse("only remaining release work")

    def test_patch_preserves_approved_future_scope_until_explicitly_patch_scoped(self):
        row = next(row for row in self.plan["github_assignments"]
                   if row["kind"] == "issue" and row["delivery"] == "v5.2.0")
        item = dict(number=row["number"], title=row["original_title"], labels=[],
                    body="<!-- approved-delivery-split-20261128 -->\n"
                         "**Current delivery: v5.2.0**\nI keep all 5.1 shipped-path gates.",
                    milestone={"number": row["milestone_number"], "title": row["delivery"]})
        self.state["issues"].append(item)
        self.invoke("--verify-handoff", str(self.handoff_path))
        self.state["issues"][-1]["labels"] = [{"name": "release/v5.1.1"}]
        self.refuse("only remaining release work")

    def test_patch_requires_review_of_owner_approval(self):
        path = self.handoff["reviewer_report"]["path"]
        raw = json.loads(self.git("show", f'{self.state["evidence"]}:{path}').stdout)
        raw["claims"].remove("owner-approved-continuation:v5.1.1")
        self.build_evidence({"claims": raw["claims"]})
        self.refuse("require review of the patch continuation")

    def test_patch_requires_review_of_exact_checksums(self):
        self.build_evidence(review_checksums=False)
        self.refuse("require review of the patch continuation and exact package checksums")

    def test_patch_refuses_changed_or_missing_package(self):
        asset = self.external / "nanolang-5.1.1-src.tar.gz"
        asset.write_text("changed bytes")
        self.refuse("changed patch asset bytes")
        asset.unlink()
        self.refuse("nanolang-5.1.1-src.tar.gz")

    def test_patch_refuses_changed_checksum_manifest(self):
        manifest = self.external / "SHA256SUMS"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        self.refuse("changed patch checksum manifest bytes")


if __name__ == "__main__":
    unittest.main()
