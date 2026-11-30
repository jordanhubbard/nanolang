"""Tests for the pre-tag release gates.

The load-bearing test is `test_catches_the_contributing_regression`. It replays
the 3.5 -> 4.0 release exactly as it shipped and requires the gate to name
CONTRIBUTING.md, which really did go that whole release untouched while the
verifier, the optimization policy and the fuzzing surfaces changed underneath
it. A gate nobody has watched fail is not evidence of anything.

Stdlib `unittest`, matching `tests/test_nanoisa_schema.py`, so this runs
wherever the rest of my suite runs rather than only where pytest happens to be
installed.
"""

from __future__ import annotations

import os
import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from unittest import mock
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
sys.path.insert(0, str(SKILLS))

from releasing.lib import repo, report, staleness  # noqa: E402
from releasing.lib.report import Finding  # noqa: E402
from releasing.lib.staleness import Watch  # noqa: E402

DOCUMENTATION = SKILLS / "releasing" / "documentation" / "check_documentation.py"
PRESENTATION = SKILLS / "releasing" / "presentation" / "check_presentation.py"


def _run(script: Path, **env: str) -> subprocess.CompletedProcess:
    child_env = dict(os.environ)
    # A release-wide acknowledgement applies only to the current-tree gate.
    # Historical negative controls must still prove that stale prose fails.
    child_env.pop("RELEASE_DOCS_ACK", None)
    child_env.update(env)
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=child_env,
    )


def _has_tag(name: str) -> bool:
    return (
        subprocess.run(
            ["git", "rev-parse", "--verify", f"{name}^{{}}"],
            capture_output=True,
            cwd=str(ROOT),
        ).returncode
        == 0
    )


HAS_HISTORY = _has_tag("v3.5.0") and _has_tag("v4.0.0")
NEEDS_HISTORY = "shallow clone: release tags unavailable"


class ReleaseGateTest(unittest.TestCase):
    def test_git_paths_survive_unstaged_edits_renames_and_special_characters(self):
        with tempfile.TemporaryDirectory(prefix="nano-release-paths-") as tmp:
            root = Path(tmp)
            shutil.copytree(SKILLS / "releasing" / "lib", root / "skills/releasing/lib",
                            ignore=shutil.ignore_patterns("__pycache__"))

            def git(*arguments):
                result = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)

            git("init", "-q")
            (root / "CONTRIBUTING.md").write_text("Original contract\n")
            old, new, extra = "old -> name.md", "new name\r\nwith newline.md", " untracked\rfile.md "
            (root / old).write_text("I retain this content.\n")
            git("add", ".")
            git("-c", "user.name=NanoLang Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "baseline")
            git("tag", "v0.0.0")

            def changed():
                env = {**os.environ, "PYTHONPATH": str(root / "skills"), "PYTHONDONTWRITEBYTECODE": "1"}
                env.pop("RELEASE_HEAD_REF", None)
                result = subprocess.run([sys.executable, "-c", "import json; from releasing.lib import repo; "
                    "print(json.dumps(repo.changed_since('v0.0.0')))"], cwd=root, env=env,
                    capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                return set(json.loads(result.stdout))

            (root / "CONTRIBUTING.md").write_text("Updated contract\n")
            self.assertEqual(changed(), {"CONTRIBUTING.md"})
            git("mv", old, new)
            (root / extra).write_text("I am not tracked yet.\n")
            expected = {"CONTRIBUTING.md", old, new, extra}
            self.assertEqual(changed(), expected)
            git("add", ".")
            git("-c", "user.name=NanoLang Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "changes")
            self.assertEqual(changed(), expected)

    def setUp(self) -> None:
        # Each test picks its own release boundary, and the lookups are cached.
        repo.latest_tag.cache_clear()
        repo.changed_since.cache_clear()

    tearDown = setUp

    @unittest.skipUnless(HAS_HISTORY, NEEDS_HISTORY)
    def test_catches_the_contributing_regression(self):
        """The defect that motivated the gate must trip it."""
        result = _run(DOCUMENTATION, RELEASE_BASE_TAG="v3.5.0", RELEASE_HEAD_REF="v4.0.0")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("CONTRIBUTING.md", result.stdout)
        # A finding has to carry proof, not just an accusation.
        self.assertIn("src/nanoisa/verifier.c", result.stdout)

    @unittest.skipUnless(HAS_HISTORY, NEEDS_HISTORY)
    def test_acknowledgement_requires_a_reason_not_a_boolean(self):
        """`=1` says nothing to a later reader, so it must not unlock the gate."""
        boolean = _run(
            DOCUMENTATION,
            RELEASE_BASE_TAG="v3.5.0",
            RELEASE_HEAD_REF="v4.0.0",
            RELEASE_DOCS_ACK="1",
        )
        self.assertEqual(boolean.returncode, 1)

        reasoned = _run(
            DOCUMENTATION,
            RELEASE_BASE_TAG="v3.5.0",
            RELEASE_HEAD_REF="v4.0.0",
            RELEASE_DOCS_ACK="rules verified unchanged by hand",
        )
        self.assertEqual(reasoned.returncode, 0, reasoned.stdout)
        self.assertIn("rules verified unchanged by hand", reasoned.stdout)

    def test_current_tree_is_releasable(self):
        """Whatever else is true, main must not be shipping stale prose."""
        current_env = {}
        acknowledgement = os.environ.get("RELEASE_DOCS_ACK")
        if acknowledgement:
            current_env["RELEASE_DOCS_ACK"] = acknowledgement
        for script in (DOCUMENTATION, PRESENTATION):
            with self.subTest(gate=script.name):
                result = _run(script, **current_env)
                self.assertEqual(result.returncode, 0, result.stdout)

    def test_deck_matches_its_specification(self):
        """The slide count is a claim the specification makes; check it."""
        sys.path.insert(0, str(PRESENTATION.parent))
        from check_presentation import _implemented_slides, _specified_slides

        specified = _specified_slides(ROOT)
        self.assertIsNotNone(specified, "deck-specification.md lost its slide sequence")
        self.assertEqual(specified, _implemented_slides(ROOT))

    def test_a_document_that_moved_with_its_subject_is_not_reported(self):
        """The gate asks for attention, not for a commit to every file."""
        watch = Watch(document="CONTRIBUTING.md", describes=["src/"], why="test")
        original = repo.changed_since
        try:
            staleness.repo.changed_since = lambda _tag: (
                "CONTRIBUTING.md",
                "src/nanoisa/verifier.c",
            )
            self.assertEqual(staleness.evaluate([watch], tag="v0.0.0"), [])
        finally:
            staleness.repo.changed_since = original

    def test_a_neglected_document_is_reported(self):
        """The same watch, with the document left alone."""
        watch = Watch(document="CONTRIBUTING.md", describes=["src/"], why="test")
        original = repo.changed_since
        try:
            staleness.repo.changed_since = lambda _tag: ("src/nanoisa/verifier.c",)
            findings = staleness.evaluate([watch], tag="v0.0.0")
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].subject, "CONTRIBUTING.md")
        finally:
            staleness.repo.changed_since = original

    def test_report_is_quiet_when_there_is_nothing_to_say(self):
        text, code = report.resolve([], "Documentation freshness")
        self.assertEqual(code, 0)
        self.assertIn("nothing stale", text)

    def test_report_names_the_document_and_its_evidence(self):
        finding = Finding(
            subject="README.md",
            summary="subject moved",
            detail="why it matters",
            evidence=["src/main.c"],
            evidence_total=3,
        )
        with mock.patch.dict(os.environ, {"RELEASE_DOCS_ACK": ""}):
            text, code = report.resolve([finding], "Documentation freshness")
        self.assertEqual(code, 1)
        self.assertIn("README.md", text)
        self.assertIn("src/main.c", text)
        self.assertIn("and 2 more", text)


class ApprovedDeliveryScopeTest(unittest.TestCase):
    """I exercise the real shell gate with recorded identities and fake GitHub I/O."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nano-release-scope-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = json.loads((ROOT / "docs/RELEASE_DELIVERY_PLAN.json").read_text())
        self.plan_path = self.root / "docs/RELEASE_DELIVERY_PLAN.json"
        self.plan_path.parent.mkdir(parents=True)
        self.plan_path.write_text(json.dumps(self.plan))
        for name in ["scripts/release.sh", "skills/releasing/check_scope.py", "skills/releasing/lib/scope.py"]:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        fake = self.tools / "gh"
        fake.write_text('''#!/usr/bin/env python3
import json,os,sys
from pathlib import Path
args=sys.argv[1:]
log=Path(os.environ['NANO_SCOPE_FIXTURES'])/'queries.json'
rows=json.loads(log.read_text());rows.append(args);log.write_text(json.dumps(rows))
if args[:2]==['repo','view']:
 if os.environ.get('NANO_SCOPE_REPO_FAILURE'):sys.exit(7)
 print(os.environ.get('NANO_SCOPE_REPOSITORY','jordanhubbard/nanolang'));sys.exit(0)
if args[:2] in [['issue','list'],['pr','list']]:
 if os.environ.get('NANO_SCOPE_QUERY_FAILURE'):sys.exit(7)
 if os.environ.get('NANO_SCOPE_BAD_JSON'):print('{}');sys.exit(0)
 print((Path(os.environ['NANO_SCOPE_FIXTURES'])/(args[0]+'.json')).read_text());sys.exit(0)
sys.exit(9)
''')
        fake.chmod(0o755)

    def item(self, number, delivery, milestone, *, marker=True):
        body = ("<!-- approved-delivery-split-20261128 -->\n**Current delivery: " + delivery + "**\n" if marker else "")
        return dict(number=number, title="My original v5.1.0 contract", body=body + "I retain historical v5.1.0 acceptance.",
                    url="https://example.invalid/" + str(number), labels=[],
                    milestone=dict(title=delivery, number=milestone))

    def gate(self, issues=(), prs=(), version="5.1.0", **environment):
        (self.root / "queries.json").write_text("[]")
        (self.root / "issue.json").write_text(json.dumps(list(issues)))
        (self.root / "pr.json").write_text(json.dumps(list(prs)))
        # I load the actual functions without calling the publication main.
        script = (self.root / "scripts/release.sh").read_text()
        self.assertIn('\nmain "$@"', script)
        functions = script.rsplit('\nmain "$@"', 1)[0]
        env = dict(os.environ, PATH=str(self.tools) + os.pathsep + os.environ["PATH"], NANO_SCOPE_FIXTURES=str(self.root))
        env.update(environment)
        return subprocess.run(["bash", "-c", functions + '\ncheck_release_github_work "$1"\n', "scope-gate", version],
                              cwd=self.root, env=env, capture_output=True, text=True)

    def test_delegated_shell_queries_complete_open_issues_and_prs(self):
        result = self.gate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads((self.root / "queries.json").read_text()), [
            ["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
            *[[kind, "list", "--repo", "jordanhubbard/nanolang", "--state", "open", "--limit", "1000",
               "--json", "number,title,body,url,labels,milestone"] for kind in ("issue", "pr")],
        ])

    def test_approved_later_contract_with_original_history_is_not_a_5_1_gate(self):
        result = self.gate([self.item(1142, "v5.3.0", 5), self.item(999, "v5.2.0", 4)])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_independent_infrastructure_history_does_not_gate_5_1(self):
        result = self.gate([self.item(1039, "Native lifecycle infrastructure", 6)],
                           [self.item(1040, "Native lifecycle infrastructure", 6)])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_current_loader_and_mixed_pr_still_block(self):
        result = self.gate([self.item(1252, "v5.1.0", 3)], [self.item(1168, "v5.1.0", 3)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("issue #1252", result.stderr)
        self.assertIn("pr #1168", result.stderr)

    def test_wrong_live_destination_blocks_an_approved_later_issue(self):
        result = self.gate([self.item(1142, "v5.2.0", 4)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("milestone mismatch", result.stderr)

    def test_marker_is_required_before_old_history_can_be_overridden(self):
        result = self.gate([self.item(1142, "v5.3.0", 5, marker=False)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("explicit current approved disposition", result.stderr)

    def test_current_release_label_is_never_overridden(self):
        issue = self.item(1142, "v5.3.0", 5)
        issue["labels"] = [dict(name="release/v5.1.0")]
        result = self.gate([issue])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("explicit current release label", result.stderr)

    def test_unregistered_future_milestone_does_not_exempt_work(self):
        result = self.gate([self.item(99999, "v5.3.0", 5)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unregistered work", result.stderr)

    def test_exact_previously_reviewed_non_gate_boundary_is_retained(self):
        original = json.loads((ROOT / "docs/evidence/delivery-split-20261128/snapshots/issues-before.json").read_text())
        issue = next(row for row in original if row["number"] == 1089)
        result = self.gate([issue])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        issue["body"] += " I now report a different current defect."
        result = self.gate([issue])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed non-gate exception", result.stderr)

    def test_missing_plan_prevents_release(self):
        self.plan_path.unlink()
        result = self.gate([self.item(1142, "v5.3.0", 5)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("I could not verify release scope", result.stderr)

    def test_unapproved_or_other_repository_plan_prevents_release(self):
        for field in ["approval", "repository"]:
            with self.subTest(field=field):
                plan = json.loads(json.dumps(self.plan))
                if field == "approval": plan[field]["approved"] = False
                else: plan[field] = "different/repository"
                self.plan_path.write_text(json.dumps(plan))
                result = self.gate([self.item(1142, "v5.3.0", 5)])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("I could not verify release scope", result.stderr)

    def test_query_failure_is_not_an_empty_green_scope(self):
        result = self.gate(NANO_SCOPE_QUERY_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("I could not verify release scope", result.stderr)

    def test_repository_query_failure_prevents_release(self):
        result = self.gate(NANO_SCOPE_REPO_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("could not resolve the GitHub repository", result.stdout)

    def test_malformed_and_capped_lists_prevent_release(self):
        result = self.gate(NANO_SCOPE_BAD_JSON="1")
        self.assertNotEqual(result.returncode, 0)
        result = self.gate([self.item(1142, "v5.3.0", 5)] * 1000)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("capped GitHub list", result.stderr)

    def test_current_blocker_cannot_be_moved_by_changing_one_plan_assignment(self):
        row = next(r for r in self.plan["github_assignments"] if r["kind"] == "issue" and r["number"] == 1252)
        row.update(delivery="v5.3.0", milestone_number=5)
        self.plan_path.write_text(json.dumps(self.plan))
        result = self.gate([self.item(1252, "v5.3.0", 5)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("retain current shipped-path blockers", result.stderr)

    def test_a_later_release_keeps_current_product_failures_blocking(self):
        result = self.gate([self.item(1252, "v5.1.0", 3)], version="5.2.0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("current and mixed shipped-product work", result.stderr)

    def test_ordinary_unmapped_version_matching_uses_literal_boundaries(self):
        issue = self.item(99999, "v15.4.0", 90)
        issue["title"] = "My v15.4.0 work"
        issue["body"] = "I retain an unrelated v15.4.0 contract."
        result = self.gate([issue], version="5.4.0")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def formal_item(self, number=90001):
        return dict(number=number, title="My future formal-assurance theorem",
                    body="I retain a future correspondence proof, with every existing product gate intact.",
                    url="https://example.invalid/" + str(number), labels=[], milestone=None)

    def write_formal_review(self, items):
        data = dict(schema=1, repository="jordanhubbard/nanolang",
                    base_plan_sha256=hashlib.sha256(self.plan_path.read_bytes()).hexdigest(),
                    approval=dict(approved=True, owner_message="I approve this test fixture only.",
                                  source="unit-test fixture", issue_numbers=[row["number"] for row in items]),
                    primary_allocation_changed=False, current_product_defects_waived=False,
                    test_selections_changed=False, assertions_changed=False,
                    timeouts_changed=False, ruleset_changed=False,
                    assignments=[dict(kind="issue", number=row["number"], delivery=None,
                                      milestone_number=None, review_kind="future-formal-assurance",
                                      original_title=row["title"], rationale="I retain future formal work.",
                                      reviewed_body_sha256=hashlib.sha256(row["body"].encode()).hexdigest())
                                 for row in items])
        self.supplement_path = self.plan_path.with_name("RELEASE_SCOPE_SUPPLEMENT.json")
        self.supplement_path.write_text(json.dumps(data))
        return data

    def test_exact_approved_formal_supplement_passes_actual_shell(self):
        issue = self.formal_item()
        self.write_formal_review([issue])
        result = self.gate([issue])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_absent_formal_supplement_keeps_unknown_work_blocking(self):
        result = self.gate([self.formal_item()])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unregistered work", result.stderr)

    def test_changed_formal_identity_or_release_assignment_blocks(self):
        original = self.formal_item()
        self.write_formal_review([original])
        changes = [dict(body=original["body"] + " I now report a product defect."),
                   dict(title="My changed formal contract"),
                   dict(milestone=dict(title="v5.2.0", number=4)),
                   dict(labels=[dict(name="release/v5.1.0")])]
        for change in changes:
            with self.subTest(change=change):
                result = self.gate([{**original, **change}])
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_formal_supplement_requires_approval_and_exact_base(self):
        issue = self.formal_item()
        original = self.write_formal_review([issue])
        mutants = []
        for key, value in [("approved", False), ("owner_message", ""), ("source", ""),
                           ("issue_numbers", [90002])]:
            data = json.loads(json.dumps(original)); data["approval"][key] = value; mutants.append(data)
        for key, value in [("base_plan_sha256", "0" * 64), ("repository", "other/repository")]:
            data = json.loads(json.dumps(original)); data[key] = value; mutants.append(data)
        for key in ("primary_allocation_changed", "current_product_defects_waived",
                    "test_selections_changed", "assertions_changed", "timeouts_changed", "ruleset_changed"):
            data = json.loads(json.dumps(original)); data[key] = True; mutants.append(data)
        for data in mutants:
            with self.subTest(data=data):
                self.supplement_path.write_text(json.dumps(data))
                result = self.gate([issue])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("I could not verify release scope", result.stderr)

    def test_formal_supplement_cannot_override_a_baseline_blocker(self):
        issue = self.formal_item(1252)
        self.write_formal_review([issue])
        result = self.gate([issue])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("baseline overrides", result.stderr)

    def test_formal_supplement_cannot_duplicate_or_expand_the_approved_selection(self):
        issue = self.formal_item()
        original = self.write_formal_review([issue])
        for change in ("duplicate", "new-issue"):
            data = json.loads(json.dumps(original))
            data["assignments"].append(dict(data["assignments"][0]))
            if change == "new-issue": data["assignments"][-1]["number"] = 90002
            with self.subTest(change=change):
                self.supplement_path.write_text(json.dumps(data))
                result = self.gate([issue])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("I could not verify release scope", result.stderr)

    def test_formal_review_preserves_unknown_and_current_product_blockers(self):
        issue = self.formal_item()
        self.write_formal_review([issue])
        for other in (self.formal_item(90002), self.item(1252, "v5.1.0", 3)):
            with self.subTest(number=other["number"]):
                result = self.gate([issue, other])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("issue #" + str(other["number"]), result.stderr)
                self.assertNotIn("issue #90001:", result.stderr)

    def test_formal_review_never_turns_query_failure_or_malformed_review_green(self):
        issue = self.formal_item()
        self.write_formal_review([issue])
        result = self.gate([issue], NANO_SCOPE_QUERY_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.supplement_path.write_text("[]")
        result = self.gate([issue])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("I could not verify release scope", result.stderr)


if __name__ == "__main__":
    unittest.main()
