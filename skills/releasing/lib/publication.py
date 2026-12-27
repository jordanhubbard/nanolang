"""I publish one qualified candidate; I verify custody, not review semantics."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from releasing.lib.scope import blockers

PLAN_SHA256 = "989aa8288e7a78ee733a2ef0e355e0b8228e3ef0c5d4a3d925703f5d5bac251f"
REPOSITORY = "jordanhubbard/nanolang"
PATCH_TAG = "v5.1.1"
PATCH_ROOT = 1610
PATCH_PR = 1609
COORDINATION_ISSUE = 1280
BUILD_CONTEXT = "Build and Test (ubuntu-latest, x64)"
SECURITY_CONTEXT = "GitGuardian Security Checks"
ORIGINAL_NATIVE_GATES = {
    f"c_repair_{host}_{gate}" for host in ("linux", "darwin") for gate in ("bootstrap", "cache")
}
ATTESTED_GATES = {
    "implementation", "source_corpus", "refusal_prior_output",
    "standalone_install", "target_platforms", "integration",
    "documentation", "presentation", "historical_security",
} | ORIGINAL_NATIVE_GATES
# I retain the productive contexts and sanitizer prerequisites after #1360.
# My original C-repair recipes remain independently reviewed gates; their
# historical workflow requires test inputs that have yet to land on main.
ACTION_CHECKS = {
    BUILD_CONTEXT, "Strict examples (x64)",
    "Immutable instrumented toolchain", "Memory Sanitizers Stage 1", "Memory Sanitizers",
    *[f"Qualification ({corpus}, {os_name})"
      for corpus in ["retirement", "compiler-contracts", "contract-effects", "record-maps"]
      for os_name in ["ubuntu-latest", "xcode-27"]],
}


class PublicationError(ValueError):
    """I cannot establish this final publication handoff."""


def need(condition, message):
    if not condition:
        raise PublicationError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw, limit=32 * 1024 * 1024):
    need(len(raw) <= limit, "I refuse oversized JSON.")

    def pairs(items):
        result = {}
        for key, value in items:
            need(key not in result, "I refuse duplicate JSON keys.")
            result[key] = value
        return result

    def constant(_):
        raise PublicationError("I refuse non-finite JSON numbers.")

    try:
        decoded = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        return json.loads(decoded, object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise PublicationError("I require valid UTF-8 JSON.") from error


def keys(value, expected):
    need(isinstance(value, dict) and set(value) == set(expected),
         "I require exactly the declared handoff fields.")


def identity(value, digits):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{" + str(digits) + "}", value)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def normalized_notes(value):
    return value.replace("\r\n", "\n").rstrip("\n") + "\n"


def issue_scope_fields(item):
    milestone = item["milestone"]
    return {
        "labels": sorted(label["name"] for label in item["labels"]),
        "milestone": {key: milestone[key] for key in ("number", "title")} if milestone else None,
    }


def issue_review_claim(item, comments, marker):
    body = (item.get("body") or "").replace("\r\n", "\n").rstrip("\n")
    body = "\n".join(line for line in body.split("\n") if not line.startswith(marker)).strip("\n")
    snapshot = {
        "number": item["number"], "title": item["title"], "body": body,
        **issue_scope_fields(item), "comments": sorted(comments, key=lambda c: c["id"]),
    }
    return f'publication-issue:{item["number"]}:{sha(canonical(snapshot))}'


def read_handoff(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        need(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "I require a regular handoff file.")
        raw = stream.read(1024 * 1024 + 1)
    return raw, strict_json(raw, 1024 * 1024)


def open_release_work(command, repo):
    return [strict_json(command([
        "gh", kind, "list", "--repo", repo, "--state", "open", "--limit", "1000",
        "--json", "number,title,body,url,labels,milestone",
    ]).stdout) for kind in ("issue", "pr")]


def release_blockers(rows, tag, plan, repo, supplement):
    baseline = plan["current_product_release"]
    found = blockers(*rows, baseline, plan, repo, supplement, PLAN_SHA256,
                     patch_tag=tag if tag == PATCH_TAG else None)
    if tag == PATCH_TAG:
        # The baseline already classifies generic 5.1 references.
        exact_patch = re.compile(r"(?<![\w.])v?" + re.escape(tag[1:]) + r"(?![\w.])")
        seen = {(row["kind"], row["number"]) for row in found}
        for kind, items in zip(("issue", "pr"), rows):
            for item in items:
                if (kind, item["number"]) in seen:
                    continue
                if ((item.get("milestone") or {}).get("title") == tag
                        or any(label["name"] == "release/" + tag for label in item["labels"])
                        or exact_patch.search(item["title"] + "\n" + (item.get("body") or ""))):
                    found.append(dict(kind=kind, number=item["number"], title=item["title"]))
    return found


def ordinary_scope(root, tag):
    def command(argv):
        return subprocess.run(argv, cwd=root, capture_output=True, check=True, timeout=60)

    raw = command(["git", "show", "HEAD:docs/RELEASE_DELIVERY_PLAN.json"]).stdout
    need(sha(raw) == PLAN_SHA256, "I retain my exact owner-approved delivery plan.")
    plan = strict_json(raw)
    need(tag in {plan["current_product_release"], PATCH_TAG},
         "I require a release covered by my approved delivery plan or its exact patch handoff.")
    supplement = strict_json(command([
        "git", "show", "HEAD:docs/RELEASE_SCOPE_SUPPLEMENT.json",
    ]).stdout)
    found = release_blockers(open_release_work(command, REPOSITORY), tag, plan, REPOSITORY, supplement)
    for row in found:
        print(f'{row["kind"]} #{row["number"]}: {row["title"]}', file=sys.stderr)
    need(not found, "I retain open release work under my approved delivery plan.")
    raise PublicationError("I require the explicit publication handoff for this release.")


class Publisher:
    def __init__(self, root, handoff):
        self.root = Path(root).resolve()
        self.path = Path(handoff).absolute()
        need(not self.path.resolve().is_relative_to(self.root),
             "I keep the handoff and publication receipt outside the candidate checkout.")
        forbidden = [name for name in os.environ if name.startswith("GIT_")
                     and name not in {"GIT_PAGER", "GIT_OPTIONAL_LOCKS", "GIT_NO_LAZY_FETCH",
                                      "GIT_TERMINAL_PROMPT"}]
        need(not forbidden and not any(name in os.environ for name in ["GH_REPO", "GH_HOST"]),
             "I refuse repository-routing environment overrides.")
        self.env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1",
                        GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1")
        self.attempted = []
        self.raw, self.handoff = read_handoff(self.path)
        fields = {
            "schema", "repository", "version", "candidate", "evidence_commit",
            "plan_sha256", "supplement_sha256", "root", "coordination", "notes", "reviewer_report",
            "commitments", "attested_gates", "release_pr", "examples",
        }
        if isinstance(self.handoff, dict) and self.handoff.get("version") == PATCH_TAG[1:]:
            fields.add("patch_sha256sums")
        keys(self.handoff, fields)
        h = self.handoff
        need(type(h["schema"]) is int and h["schema"] == 2, "I require handoff schema 2.")
        need(h["repository"] == REPOSITORY, "I require my exact repository.")
        need(isinstance(h["version"], str) and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", h["version"]),
             "I require a complete stable release version.")
        need(identity(h["candidate"], 40) and identity(h["evidence_commit"], 40),
             "I require full candidate and evidence commit identities.")
        self.candidate = h["candidate"]
        self.evidence = h["evidence_commit"]
        self.tag = "v" + h["version"]
        self.repo = h["repository"]
        records = "release-reviews" if self.tag == PATCH_TAG else "evidence"
        self.prefix = f"docs/{records}/release-publication-{self.tag}-{self.candidate}/"
        self.evidence_branch = f"release-evidence/{self.tag}-{self.candidate}"
        self.base = "repos/" + self.repo + "/"
        self.blobs = {}
        self.notes = b""
        self.assets = {}

    def command(self, argv, *, allowed=()):
        result = subprocess.run(argv, cwd=self.root, env=self.env, capture_output=True, timeout=60)
        need(result.returncode == 0 or result.returncode in allowed,
             f"I could not complete {argv[0]} {argv[1]} (exit {result.returncode}).")
        return result

    def git(self, *argv, allowed=()):
        return self.command(["git", *argv], allowed=allowed)

    def api(self, suffix, *, absent=None):
        result = self.command(["gh", "api", "--hostname", "github.com", self.base + suffix],
                              allowed=(1,))
        data = strict_json(result.stdout)
        if result.returncode:
            if (absent is not None and isinstance(data, dict)
                    and data.get("status") == "404" and data.get("message") == absent):
                return None
            raise PublicationError("I refuse an unreadable GitHub API response.")
        return data

    def pages(self, suffix, field=None):
        result, total = [], None
        for page in range(1, 101):
            data = self.api(suffix + ("&" if "?" in suffix else "?")
                            + f"per_page=100&page={page}")
            if field:
                need(isinstance(data, dict) and type(data.get("total_count")) is int,
                     "I require a complete counted GitHub response.")
                count, rows = data["total_count"], data.get(field)
                need(count >= 0 and (total is None or total == count),
                     "I refuse a changing GitHub page count.")
                total = count
                if field == "statuses":
                    need(data.get("sha") == self.candidate, "I require statuses for the candidate.")
            else:
                rows = data
            need(isinstance(rows, list) and len(rows) <= 100, "I require valid GitHub pages.")
            result.extend(rows)
            if len(rows) < 100:
                need(total is None or len(result) == total, "I refuse incomplete GitHub pages.")
                return result
            if total is not None and len(result) == total:
                return result
        raise PublicationError("I refuse capped GitHub pagination.")

    def blob(self, revision, path):
        need(isinstance(path, str) and path and not path.startswith("/")
             and str(PurePosixPath(path)) == path and ".." not in PurePosixPath(path).parts
             and not re.search(r"[\x00-\x20:*?\[\\]", path), "I refuse an unsafe evidence path.")
        key = (revision, path)
        if key not in self.blobs:
            row = self.git("ls-tree", "-z", revision, "--", path).stdout
            need(row.endswith(b"\0") and row.count(b"\0") == 1,
                 "I require one retained evidence blob.")
            header, name = row[:-1].split(b"\t", 1)
            need(header.split()[:2] == [b"100644", b"blob"] and name.decode() == path,
                 "I refuse symlinks, executable evidence and non-blob inputs.")
            raw = self.git("cat-file", "blob", f"{revision}:{path}").stdout
            need(len(raw) <= 32 * 1024 * 1024, "I refuse oversized evidence blobs.")
            self.blobs[key] = raw
        return self.blobs[key]

    def reference(self, ref):
        keys(ref, {"path", "sha256"})
        need(isinstance(ref["path"], str) and ref["path"].startswith(self.prefix)
             and identity(ref["sha256"], 64), "I require digest-bound release evidence.")
        raw = self.blob(self.evidence, ref["path"])
        need(sha(raw) == ref["sha256"], "I refuse changed evidence bytes.")
        return raw

    def report(self, ref, claim):
        report = strict_json(self.reference(ref))
        keys(report, {"schema", "candidate", "verdict", "claims", "reviewer", "summary", "evidence"})
        need(type(report["schema"]) is int and report["schema"] == 1
             and report["candidate"] == self.candidate and report["verdict"] == "passed",
             "I refuse a stale or partial attested review.")
        claims = report["claims"]
        need(isinstance(claims, list) and all(nonempty(x) for x in claims)
             and len(claims) == len(set(claims)) and claim in claims
             and nonempty(report["reviewer"]) and nonempty(report["summary"]),
             "I require an explicit candidate-bound review claim.")
        need(isinstance(report["evidence"], list) and report["evidence"],
             "I require review evidence, not a status alone.")
        for reference in report["evidence"]:
            self.reference(reference)
        return report

    def evidence_history(self):
        self.git("merge-base", "--is-ancestor", self.candidate, self.evidence)
        final = self.git("diff", "--name-status", "-z", "--no-renames",
                         self.candidate, self.evidence).stdout.split(b"\0")
        need(final[-1] == b"" and len(final[:-1]) % 2 == 0 and len(final) > 1,
             "I require an explicit candidate-to-review tree comparison.")
        for action, name in zip(final[0:-1:2], final[1:-1:2]):
            path = name.decode()
            need(action == b"A" and path.startswith(self.prefix),
                 "I require an evidence-only final tree.")
            self.blob(self.evidence, path)
        commits = self.git("rev-list", "--reverse", self.candidate + ".." + self.evidence).stdout.decode().splitlines()
        need(commits, "I require a separate review commit after the candidate.")
        previous = self.candidate
        for commit in commits:
            parents = self.git("rev-list", "--parents", "-n", "1", commit).stdout.decode().split()
            need(parents == [commit, previous], "I require a linear append-only review history.")
            rows = self.git("diff", "--name-status", "-z", "--no-renames", previous, commit).stdout.split(b"\0")
            need(rows[-1] == b"" and len(rows[:-1]) % 2 == 0 and len(rows) > 1,
                 "I require explicit added review paths.")
            for action, name in zip(rows[0:-1:2], rows[1:-1:2]):
                path = name.decode()
                need(action == b"A" and path.startswith(self.prefix),
                     "I permit only added evidence after the candidate.")
                self.blob(commit, path)
            previous = commit
        need(previous == self.evidence, "I require the exact review-history tip.")
        remote = self.api("git/ref/heads/" + self.evidence_branch)
        need(isinstance(remote, dict) and remote.get("object", {}).get("sha") == self.evidence,
             "I require the retained remote evidence branch at its reviewed commit.")

    def local_identity(self):
        need(self.git("rev-parse", "--show-toplevel").stdout.decode().strip() == str(self.root)
             and self.git("symbolic-ref", "--quiet", "--short", "HEAD").stdout.strip() == b"main"
             and self.git("rev-parse", "HEAD").stdout.decode().strip() == self.candidate
             and not self.git("status", "--porcelain", "--untracked-files=all").stdout,
             "I require the clean exact candidate on attached main.")
        for args in [("remote", "get-url", "--all", "origin"),
                     ("remote", "get-url", "--push", "--all", "origin")]:
            urls = self.git(*args).stdout.decode().splitlines()
            need(len(urls) == 1 and re.fullmatch(
                r"(?:git@github\.com:|https://github\.com/)" + re.escape(self.repo) + r"(?:\.git)?",
                urls[0], re.I), "I refuse a different origin or push destination.")
        self.command(["gh", "auth", "status", "--hostname", "github.com"])
        repo = strict_json(self.command(
            ["gh", "repo", "view", "--json", "nameWithOwner"]).stdout)
        need(isinstance(repo, dict) and repo.get("nameWithOwner") == self.repo,
             "I require matching Git and GitHub repository identities.")
        remote = self.api("git/ref/heads/main")
        need(isinstance(remote, dict) and remote.get("object", {}).get("sha") == self.candidate,
             "I refuse a moved remote main.")

    def version_inputs(self):
        version = self.handoff["version"]
        package = strict_json(self.blob(self.candidate, "package.json"))
        header = self.blob(self.candidate, "src/version.h").decode()
        need(isinstance(package, dict) and package.get("version") == version
             and re.findall(r'^#define NANOLANG_VERSION "([^"]+)"$', header, re.M) == [version],
             "I require prepared package/header version metadata.")
        for field, value in zip(["MAJOR", "MINOR", "PATCH"], version.split(".")):
            need(re.findall(r"^#define NANOLANG_VERSION_" + field + r" ([0-9]+)$", header, re.M)
                 == [value], "I require matching numeric version fields.")
        need(re.findall(r'^#define NANOLANG_VERSION_SUFFIX "(.*)"$', header, re.M) == [""],
             "I require an empty stable-version suffix.")
        releases = re.findall(r"^## \[([^\]]+)\] - \d{4}-\d{2}-\d{2}$",
                              self.blob(self.candidate, "CHANGELOG.md").decode(), re.M)
        need(releases and releases[0] == version and releases.count(version) == 1,
             "I require the prepared release changelog.")
        authority = self.git("ls-tree", "--name-only", self.candidate, "--",
                             "scripts/litai_sdlc.py", "tools/litai/pin.json").stdout.splitlines()
        if authority:
            need(len(authority) == 2, "I require the complete version authority inputs.")
            self.command([sys.executable, "-I", "-B", "scripts/litai_sdlc.py",
                          "check-release-version", version])

    def pre_tag_examples(self):
        ref = self.handoff["examples"]
        keys(ref, {"run_id", "receipt"})
        run_id = ref["run_id"]
        need(type(run_id) is int and run_id > 0, "I require the exact examples workflow run ID.")
        url = f"https://github.com/{self.repo}/actions/runs/{run_id}"
        run = self.api(f"actions/runs/{run_id}")
        need(run["id"] == run_id and run["head_sha"] == self.candidate
             and run["path"] == ".github/workflows/pre-release-examples.yml"
             and run["html_url"] == url and run["head_branch"] == "main"
             and run["event"] == "workflow_dispatch"
             and run["status"] == "completed" and run["conclusion"] == "success"
             and type(run["run_attempt"]) is int and run["run_attempt"] > 0,
             "I require a successful hosted examples dispatch for the exact landed candidate.")
        expected = self.reference(ref["receipt"])
        with tempfile.TemporaryDirectory(prefix="nano-pre-tag-examples-") as temporary:
            self.command(["gh", "run", "download", str(run_id), "--repo", self.repo,
                          "--name", "examples-qualification-receipt", "--dir", temporary])
            receipt = Path(temporary) / f'examples-qualification-{self.tag}.json'
            with receipt.open("rb") as stream:
                need(stream.read(len(expected) + 1) == expected,
                     "I refuse examples receipt bytes that differ from the reviewed hosted receipt.")
            result = self.command([sys.executable, "-I", "-B", "scripts/examples_qualification.py", "verify",
                                   "--receipt", str(receipt), "--release", self.tag,
                                   "--commit", self.candidate, "--run-url", url], allowed=(1,))
            need(result.returncode == 0, "I require a passing examples receipt for every platform.")
        return {"run_id": run_id, "run_attempt": run["run_attempt"], "receipt_sha256": sha(expected)}

    def landed_release_pr(self, live_required):
        number = self.handoff["release_pr"]
        need(type(number) is int and number > 0 and (self.tag != PATCH_TAG or number == PATCH_PR),
             "I require the exact release preparation pull request.")
        pr = self.api(f"pulls/{number}")
        need(pr["number"] == number and pr["merged"] is True and pr["state"] == "closed"
             and pr["merge_commit_sha"] == self.candidate and pr["base"]["ref"] == "main"
             and pr["head"]["ref"] == "release/" + self.tag and identity(pr["head"]["sha"], 40)
             and all(pr[side]["repo"]["full_name"] == self.repo for side in ("base", "head")),
             "I require the merged release PR at the exact landed candidate.")
        head = pr["head"]["sha"]
        prepared = self.api("git/commits/" + head)
        tree = self.git("rev-parse", self.candidate + "^{tree}").stdout.decode().strip()
        need(prepared["sha"] == head and prepared["tree"]["sha"] == tree,
             "I require the release PR and landed candidate to have identical source trees.")
        required_checks = strict_json(self.command(
            ["gh", "pr", "checks", str(number), "--repo", self.repo, "--required",
             "--json", "name,state,link"]).stdout)
        need(isinstance(required_checks, list) and required_checks
             and all(nonempty(row["name"]) and nonempty(row["link"]) and row["state"] == "SUCCESS"
                     for row in required_checks)
             and {name for name, _ in live_required} <= {row["name"] for row in required_checks},
             "I require successful live required checks on my release PR.")
        checks = self.pages(f"commits/{head}/check-runs?check_name=GitGuardian%20Security%20Checks"
                            "&filter=all", "check_runs")
        security = [r for r in checks if r.get("name") == SECURITY_CONTEXT and r.get("app", {}).get("id") == 46505]
        need(security and all(r.get("head_sha") == head and type(r.get("id")) is int
                             for r in security)
             and len({r["id"] for r in security}) == len(security),
             "I require GitGuardian checks from the exact release PR head.")
        latest = max(security, key=lambda row: row["id"])
        need(latest.get("status") == "completed" and latest.get("conclusion") == "success",
             "I require a successful latest GitGuardian check for the identical release tree.")
        return {"number": number, "head": head, "tree": tree, "security_check_id": latest["id"],
                "required_checks": sorted((row["name"], row["link"]) for row in required_checks)}

    def reviewed_inputs(self):
        h = self.handoff
        raw = self.blob(self.candidate, "docs/RELEASE_DELIVERY_PLAN.json")
        need(h["plan_sha256"] == sha(raw) == PLAN_SHA256,
             "I retain my exact owner-approved delivery plan.")
        plan = strict_json(raw)
        baseline = plan["current_product_release"]
        need(self.tag in {baseline, PATCH_TAG}, "I require the approved current release or its exact patch handoff.")
        supplement_raw = self.git("ls-tree", self.candidate, "--",
                                  "docs/RELEASE_SCOPE_SUPPLEMENT.json").stdout
        supplement = None
        if supplement_raw:
            data = self.blob(self.candidate, "docs/RELEASE_SCOPE_SUPPLEMENT.json")
            need(h["supplement_sha256"] == sha(data), "I refuse a changed scope supplement.")
            supplement = strict_json(data)
        else:
            need(h["supplement_sha256"] is None, "I require the actual supplement identity.")
        self.evidence_history()
        expected = {row["id"] for row in plan["entries"]
                    if row.get("primary_gate") is True and row.get("delivery") == baseline}
        rows = h["commitments"]
        need(isinstance(rows, list) and len(rows) == len(expected),
             "I require every approved primary commitment.")
        seen = set()
        for row in rows:
            keys(row, {"id", "report"})
            need(isinstance(row["id"], str) and row["id"] in expected and row["id"] not in seen,
                 "I refuse missing, extra or duplicate commitment claims.")
            seen.add(row["id"])
            self.report(row["report"], "commitment:" + row["id"])
        keys(h["attested_gates"], ATTESTED_GATES)
        for gate, ref in h["attested_gates"].items():
            self.report(ref, "gate:" + gate)
        review = self.report(h["reviewer_report"], "release-readiness")
        need(h["examples"]["receipt"] in review["evidence"],
             "I require an independent review of the hosted examples receipt.")
        if self.tag == PATCH_TAG:
            need({"owner-approved-continuation:" + PATCH_TAG, "patch-package-acceptance:" + PATCH_TAG,
                  "patch-pr-and-test-quick:" + PATCH_TAG}
                 <= set(review["claims"]) and h["patch_sha256sums"] in review["evidence"],
                 "I require review of the patch continuation and exact package checksums.")
            self.patch_assets()
        notes = self.reference(h["notes"])
        marker = f"<!-- nanolang-release-candidate: {self.candidate} -->\n".encode()
        need(notes.startswith(marker) and notes[len(marker):].strip(), "I require candidate-bound notes.")
        self.notes = normalized_notes(notes.decode()).encode()
        return plan, supplement, set(review["claims"])

    def scope(self, plan, supplement, claims):
        rows = open_release_work(self.command, self.repo)
        found = release_blockers(rows, self.tag, plan, self.repo, supplement)
        root_number = PATCH_ROOT if self.tag == PATCH_TAG else plan["current_release_issue"]
        required = {root_number, COORDINATION_ISSUE}
        live = {item["number"]: item for item in rows[0] if item["number"] in required}
        need(set(live) == required and {(row["kind"], row["number"]) for row in found}
             <= {("issue", number) for number in required},
             "I require the still-open exact root and coordination issue as my only remaining release work.")
        issue_revisions = [
            self.publication_issue(live[root_number], "root", "publication-only", claims),
            self.publication_issue(live[COORDINATION_ISSUE], "coordination", "publication-coordination", claims),
        ]
        return sha(canonical([issue_revisions, *[sorted(r, key=lambda x: x["number"]) for r in rows]]))

    def publication_issue(self, item, field, marker, claims):
        reviewed = self.handoff[field]
        keys(reviewed, {"number", "title_sha256", "body_sha256"})
        body = item.get("body") or ""
        need(type(reviewed["number"]) is int and reviewed["number"] == item["number"]
             and sha(item["title"].encode()) == reviewed["title_sha256"]
             and sha(body.encode()) == reviewed["body_sha256"],
             f"I refuse a changed {field} review.")
        version = f"version={self.tag} " if field == "coordination" else ""
        expected = f"<!-- {marker}: {version}candidate={self.candidate} evidence={self.evidence} -->"
        markers = [line for line in body.splitlines() if line.startswith(f"<!-- {marker}:")]
        need(markers == [expected], f"I require the {field}'s explicit {marker} handoff.")
        resource = f'issues/{item["number"]}'
        issue = self.api(resource)
        need(issue["number"] == item["number"] and issue["state"] == "open"
             and "pull_request" not in issue and issue["title"] == item["title"]
             and (issue.get("body") or "") == body and nonempty(issue["updated_at"])
             and issue_scope_fields(issue) == issue_scope_fields(item)
             and type(issue["comments"]) is int and issue["comments"] >= 0,
             f"I refuse a changed or incomplete {field} issue record.")
        comments = self.pages(resource + "/comments")
        need(len(comments) == issue["comments"], f"I require all {field} comments.")
        discussion = []
        ids = set()
        for row in comments:
            need(type(row["id"]) is int and row["id"] not in ids
                 and type(row["user"]["id"]) is int and isinstance(row["body"], str)
                 and nonempty(row["updated_at"]),
                 f"I require complete {field} comment identities.")
            ids.add(row["id"])
            discussion.append({"id": row["id"], "user_id": row["user"]["id"],
                               "body": row["body"], "updated_at": row["updated_at"]})
        claim = issue_review_claim(item, discussion, f"<!-- {marker}:")
        need(claim in claims, f"I refuse a stale or missing independent review of the {field} discussion.")
        return {"claim": claim, "updated_at": issue["updated_at"]}

    def patch_assets(self):
        manifest_digest = self.reference(self.handoff["patch_sha256sums"]).decode("ascii").strip()
        need(identity(manifest_digest, 64), "I require the reviewed checksum manifest digest.")
        with self.open_asset("SHA256SUMS") as stream:
            manifest = stream.read(4097)
        need(len(manifest) <= 4096 and sha(manifest) == manifest_digest,
             "I refuse changed patch checksum manifest bytes.")
        prefix = "nanolang-" + self.handoff["version"]
        expected = {f"{prefix}-src.tar.gz", f"{prefix}-linux-x86_64.tar.gz"}
        assets = {}
        for line in manifest.decode("ascii").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            need(match and match[2] in expected and match[2] not in assets,
                 "I require exact and unique patch archive checksums.")
            assets[match[2]] = match[1]
        need(set(assets) == expected, "I require both patch archive checksums.")
        self.assets = {**assets, "SHA256SUMS": manifest_digest}

    def open_asset(self, name):
        flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
        stream = os.fdopen(os.open(self.path.parent / name, flags), "rb")
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size == 0:
            stream.close()
            raise PublicationError("I require nonempty regular patch assets.")
        return stream

    def stage_assets(self, directory):
        staged = []
        for name, digest in self.assets.items():
            target = directory / name
            with self.open_asset(name) as stream:
                with target.open("wb") as output:
                    shutil.copyfileobj(stream, output)
            with target.open("rb") as stream:
                checksum = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
            need(checksum.hexdigest() == digest, f"I refuse changed patch asset bytes for {name}.")
            staged.append(str(target))
        return staged

    def checks(self):
        branch = self.api("branches/main")
        classic = self.api("branches/main/protection", absent="Branch not protected")
        rules = self.pages("rules/branches/main")
        need(isinstance(branch, dict) and branch.get("name") == "main"
             and isinstance(rules, list) and rules, "I require complete live branch protection.")
        if classic is None:
            need(branch.get("protection", {}).get("enabled") is False,
                 "I require corroborated classic-protection absence.")
        else:
            need(isinstance(classic, dict)
                 and branch.get("protection", {}).get("enabled") is True
                 and classic.get("url") == "https://api.github.com/" + self.base + "branches/main/protection",
                 "I require corroborated classic protection.")
        required = set()

        def add(context, app):
            need(nonempty(context) and (app is None or type(app) is int and app > 0),
                 "I require explicit required-check identities.")
            required.add((context, app))

        for rule in rules:
            need(isinstance(rule, dict) and nonempty(rule.get("type")), "I require valid branch rules.")
            if rule["type"] == "required_status_checks":
                params = rule.get("parameters")
                need(isinstance(params, dict) and isinstance(params.get("required_status_checks"), list),
                     "I require the full ruleset check list.")
                for row in params["required_status_checks"]:
                    need(isinstance(row, dict), "I require structured required checks.")
                    add(row.get("context"), row.get("integration_id"))
        if classic and classic.get("required_status_checks"):
            status = classic["required_status_checks"]
            need(isinstance(status, dict) and isinstance(status.get("contexts"), list)
                 and isinstance(status.get("checks"), list), "I require classic required checks.")
            for context in status["contexts"]:
                add(context, None)
            for row in status["checks"]:
                add(row.get("context"), row.get("app_id"))
        need(required, "I refuse an empty live required-check set.")
        live_required = sorted(required, key=lambda x: (x[0], x[1] or 0))
        required.update((name, 15368) for name in ACTION_CHECKS)
        checks = self.pages(f"commits/{self.candidate}/check-runs?filter=all", "check_runs")
        suites = self.pages(f"commits/{self.candidate}/check-suites", "check_suites")
        statuses = self.pages(f"commits/{self.candidate}/status", "statuses")
        latest, seen, run_suites, suite_apps = {}, set(), {}, {}
        for row in checks:
            need(isinstance(row, dict) and type(row.get("id")) is int and row["id"] not in seen
                 and row.get("head_sha") == self.candidate and nonempty(row.get("name"))
                 and type(row.get("app", {}).get("id")) is int
                 and type(row.get("check_suite", {}).get("id")) is int,
                 "I require complete candidate check identities.")
            seen.add(row["id"])
            suite = row["check_suite"]["id"]
            need(suite not in suite_apps or suite_apps[suite] == row["app"]["id"],
                 "I refuse inconsistent check-suite providers.")
            suite_apps[suite] = row["app"]["id"]
            run_suites[suite] = run_suites.get(suite, 0) + 1
            key = (row["name"], row["app"]["id"])
            # I use GitHub's assigned run identity; check runs have no created_at.
            if key not in latest or row["id"] > latest[key]["id"]:
                latest[key] = row
        skipped = []
        for key, row in latest.items():
            if (row.get("status") == "completed" and row.get("conclusion") == "skipped"
                    and key[1] == 15368 and key not in required and (key[0], None) not in required):
                skipped.append(row["id"])
            else:
                need(row.get("status") == "completed" and row.get("conclusion") == "success",
                     "I require successful latest checks; pending, failed or neutral checks refuse.")
        status_map, status_ids = {}, set()
        for row in statuses:
            need(isinstance(row, dict) and type(row.get("id")) is int and row["id"] not in status_ids
                 and nonempty(row.get("context")) and nonempty(row.get("created_at")),
                 "I require complete candidate status identities.")
            status_ids.add(row["id"])
            key = row["context"]
            if key not in status_map or (row["created_at"], row["id"]) > (
                    status_map[key]["created_at"], status_map[key]["id"]):
                status_map[key] = row
        need(all(row.get("state") == "success" for row in status_map.values()),
             "I require successful current commit statuses.")
        for name, app in required:
            matches = [row for (label, provider), row in latest.items()
                       if label == name and (app is None or app == provider)]
            need(any(row.get("conclusion") == "success" for row in matches)
                 or app is None and name in status_map,
                 f"I require every live and fixed check on the exact candidate. Missing {name}.")
        active_apps = {app for _, app in latest} | {app for _, app in required if app is not None}
        dormant, suite_ids = [], set()
        for row in suites:
            need(isinstance(row, dict) and type(row.get("id")) is int and row["id"] not in suite_ids
                 and row.get("head_sha") == self.candidate and type(row.get("app", {}).get("id")) is int
                 and type(row.get("latest_check_runs_count")) is int,
                 "I require complete candidate suite identities.")
            suite_ids.add(row["id"])
            need(row["id"] not in suite_apps or suite_apps[row["id"]] == row["app"]["id"],
                 "I refuse a suite/provider identity mismatch.")
            if row["app"]["id"] not in active_apps and row["latest_check_runs_count"] == 0:
                dormant.append(row["id"])
            else:
                need(row.get("status") == "completed" and row["latest_check_runs_count"] > 0,
                     "I refuse pending or empty suites from required or reporting apps.")
                need(run_suites.get(row["id"], 0) >= row["latest_check_runs_count"],
                     "I refuse missing suite check runs.")
        need(set(run_suites) <= suite_ids, "I refuse missing candidate suites.")
        snapshot = {
            "live_required": live_required,
            "required": sorted(required, key=lambda x: (x[0], x[1] or 0)),
            "checks": sorted((k[0], k[1], r["id"], r["status"], r["conclusion"])
                             for k, r in latest.items()),
            "statuses": sorted((k, r["id"], r["state"]) for k, r in status_map.items()),
            "suites": sorted((r["id"], r["status"], r.get("conclusion"),
                              r["latest_check_runs_count"]) for r in suites),
            "non_required_actions_skipped": sorted(skipped),
            "dormant_non_required_zero_output_suites": sorted(dormant),
            "test_quick": self.test_quick(latest[(BUILD_CONTEXT, 15368)]),
        }
        return snapshot

    def test_quick(self, check):
        match = re.fullmatch(
            rf"https://github\.com/{re.escape(self.repo)}/actions/runs/([1-9][0-9]*)/job/([1-9][0-9]*)",
            check.get("details_url", ""))
        need(match, "I require the hosted Build and Test job identity.")
        run_id, job_id = map(int, match.groups())
        run = self.api(f"actions/runs/{run_id}")
        job = self.api(f"actions/jobs/{job_id}")
        need(run["id"] == run_id and run["path"] == ".github/workflows/ci.yml"
             and run["head_sha"] == self.candidate and run["head_branch"] == "main"
             and job["id"] == job_id and job["run_id"] == run_id
             and job["head_sha"] == self.candidate and job["check_run_url"] ==
                 f"https://api.github.com/{self.base}check-runs/{check['id']}"
             and job["name"] == BUILD_CONTEXT and job["conclusion"] == "success"
             and [step["conclusion"] for step in job["steps"] if step["name"] == "Run test suite"]
                 == ["success"],
             "I require the real exact-candidate CI test-quick step to pass.")
        return {"run_id": run_id, "job_id": job_id}

    def validate(self):
        raw, _ = read_handoff(self.path)
        need(raw == self.raw, "I refuse a handoff changed during publication.")
        self.blobs.clear()
        self.local_identity()
        self.version_inputs()
        plan, supplement, claims = self.reviewed_inputs()
        scope = self.scope(plan, supplement, claims)
        checks = self.checks()
        pr = self.landed_release_pr(checks["live_required"])
        examples = self.pre_tag_examples()
        return {"version": self.handoff["version"], "candidate": self.candidate,
                "evidence_commit": self.evidence, "root": self.handoff["root"]["number"],
                "coordination": self.handoff["coordination"]["number"],
                "handoff_sha256": sha(self.raw), "scope_sha256": scope,
                "notes_sha256": sha(self.notes), "assets_sha256": self.assets, "checks": checks,
                "release_pr": pr, "examples": examples}

    def tag_state(self):
        ref = "refs/tags/" + self.tag
        local = self.git("show-ref", "--verify", "--quiet", ref, allowed=(1,))
        if local.returncode == 0:
            need(self.git("cat-file", "-t", ref).stdout.strip() == b"tag"
                 and self.git("rev-parse", ref + "^{commit}").stdout.decode().strip() == self.candidate,
                 "I refuse a lightweight or conflicting local tag.")
        if local.returncode == 0:
            header = self.git("cat-file", "tag", ref).stdout.split(b"\n\n", 1)[0].splitlines()
            need(header[:3] == [("object " + self.candidate).encode(), b"type commit",
                                ("tag " + self.tag).encode()],
                 "I require a direct candidate annotation with my exact tag name.")
        remote = self.api("git/ref/tags/" + self.tag, absent="Not Found")
        if remote is not None:
            need(isinstance(remote, dict) and remote.get("object", {}).get("type") == "tag",
                 "I require an annotated remote tag.")
            obj = self.api("git/tags/" + remote["object"]["sha"])
            need(isinstance(obj, dict) and obj.get("tag") == self.tag
                 and obj.get("object", {}).get("type") == "commit"
                 and obj.get("object", {}).get("sha") == self.candidate,
                 "I refuse a remote tag at another candidate.")
        return local.returncode == 0, remote is not None

    def release_state(self, remote_tag):
        release = self.api("releases/tags/" + self.tag, absent="Not Found")
        if release is not None:
            need(remote_tag and isinstance(release, dict) and type(release.get("id")) is int
                 and release.get("tag_name") == self.tag and release.get("name") == self.tag
                 and release.get("target_commitish") == self.candidate
                 and release.get("draft") is False and release.get("prerelease") is False
                 and isinstance(release.get("body"), str)
                 and normalized_notes(release["body"]).encode() == self.notes,
                 "I refuse a draft, conflicting or unbound existing release.")
            if self.assets:
                assets = release.get("assets")
                need(isinstance(assets, list) and len(assets) == len(self.assets)
                     and all(isinstance(asset, dict) and asset.get("state") == "uploaded"
                             for asset in assets)
                     and {asset["name"]: asset["digest"] for asset in assets}
                     == {name: "sha256:" + digest for name, digest in self.assets.items()},
                     "I refuse missing, extra or changed published patch assets.")
        return release

    def run(self, publish=False):
        before = self.validate()
        with tempfile.TemporaryDirectory(prefix="nano-release-publication-") as temporary:
            directory = Path(temporary)
            assets = self.stage_assets(directory)
            return self.run_publication(publish, before, directory, assets)

    def run_publication(self, publish, before, directory, assets):
        local, remote = self.tag_state()
        release = self.release_state(remote)
        if publish:
            need(self.validate() == before, "I refuse changed readiness before tag publication.")
            if not remote:
                if not local:
                    self.attempted.append("create-annotated-tag")
                    self.git("tag", "-a", self.tag, self.candidate, "-m", "Release " + self.tag)
                self.attempted.append("push-tag")
                self.git("push", "--no-follow-tags", "origin", f"refs/tags/{self.tag}:refs/tags/{self.tag}")
                _, remote = self.tag_state()
                need(remote, "I could not verify the pushed tag.")
            if release is None:
                need(self.validate() == before, "I refuse changed readiness before release publication.")
                notes = directory / "notes.md"
                notes.write_bytes(self.notes)
                notes.chmod(0o600)
                need(sha(notes.read_bytes()) == before["notes_sha256"], "I refuse changed release notes.")
                self.attempted.append("create-release")
                self.command(["gh", "release", "create", self.tag, "--repo", self.repo,
                              "--verify-tag", "--target", self.candidate, "--title", self.tag,
                              "--notes-file", str(notes), *assets])
            _, remote = self.tag_state()
            release = self.release_state(remote)
            need(release is not None, "I could not verify my published release.")
            need(self.validate() == before, "I published, but my final readiness snapshot changed.")
        return {
            "schema": 1, "state": "published" if publish else "verified_for_publication",
            **before, "release_id": release["id"] if release else None,
            "root_closed": False, "coordination_closed": False,
            "semantic_review": "attested, not machine-verified",
            "attempted": list(self.attempted),
            "reviewer_independence": "not machine-verified",
            "atomicity": "I revalidate; GitHub-wide state is not atomic.",
        }


def atomic_receipt(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".nano-publication-",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(data, indent=2).encode() + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
