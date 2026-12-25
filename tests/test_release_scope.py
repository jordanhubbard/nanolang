"""I retain my original approved-delivery scope refusals, unchanged."""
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
