"""Guard the approved v5.2 delivery split (#1277/#1278) in the pinned plan.

I check that the plan JSON keeps its reviewed SHA-256 pin, that the #1278
umbrella holds exactly its 20 primary commitments in v5.2.0, that none of them
is closed or waives shipped 5.1 correctness by the move, and that the Markdown
view stays a faithful rendering of the JSON.
"""

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "docs" / "RELEASE_DELIVERY_PLAN.json"
PINNED_SHA256 = "989aa8288e7a78ee733a2ef0e355e0b8228e3ef0c5d4a3d925703f5d5bac251f"

ISSUE_1278_COMMITMENTS = {
    "9575", "10618", "10623", "10643", "10648", "9538", "10400", "10407",
    "10409", "10419", "9547", "9549", "9551", "9558", "9559", "9560", "9561",
    "9566", "9572", "10669",
}
CHILD_AUTHORITIES = {998, 999, 1001, 990}
# Current-product source/retirement correctness that must stay in 5.1.
SHIPPED_5_1_ISSUES = {978, 979, 981, 985, 986, 987}


def _load_renderer():
    spec = importlib.util.spec_from_file_location(
        "render_release_delivery_plan",
        ROOT / "scripts" / "render_release_delivery_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReleaseDeliveryPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = PLAN.read_bytes()
        cls.plan = json.loads(cls.raw)
        cls.v52 = [e for e in cls.plan["entries"] if e["delivery"] == "v5.2.0"]

    def test_plan_matches_reviewed_pin(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), PINNED_SHA256)

    def test_1278_owns_exactly_its_twenty_commitments(self):
        self.assertEqual(self.plan["follow_on_5_2_issue"], 1278)
        self.assertEqual({e["id"] for e in self.v52}, ISSUE_1278_COMMITMENTS)
        self.assertEqual(self.plan["counts"]["primary_by_delivery"]["v5.2.0"], 20)

    def test_moved_entries_stay_open_and_keep_5_1_correctness(self):
        for e in self.v52:
            with self.subTest(entry=e["id"]):
                self.assertTrue(e["required"])
                self.assertEqual(e["classification"], "required")
                self.assertFalse(e["completed_by_scope_change"])
                self.assertFalse(e["shipped_5_1_correctness_waived"])
                self.assertNotEqual(e["current_state"], "recorded_complete")
                self.assertIn(e["milestone"], {"M2", "M3", "M4"})

    def test_no_entry_anywhere_waives_shipped_correctness(self):
        for e in self.plan["entries"]:
            with self.subTest(entry=e["id"]):
                self.assertFalse(e["shipped_5_1_correctness_waived"])

    def test_v52_milestones_route_through_child_authorities(self):
        ms = [m for m in self.plan["execution_milestones"] if m["delivery"] == "v5.2.0"]
        self.assertEqual({m["id"][:2] for m in ms}, {"M2", "M3", "M4"})
        routed = set().union(*(m["issues"] for m in ms))
        self.assertTrue(CHILD_AUTHORITIES <= routed, CHILD_AUTHORITIES - routed)
        for m in ms:
            with self.subTest(milestone=m["id"]):
                self.assertFalse(m["completion_claimed"])

    def test_shipped_source_retirement_stays_in_5_1(self):
        m13 = next(m for m in self.plan["execution_milestones"] if m["id"] == "M1.3")
        self.assertEqual(m13["delivery"], "v5.1.0")
        self.assertTrue(SHIPPED_5_1_ISSUES <= set(m13["issues"]))

    def test_split_changed_no_product_or_gate_semantics(self):
        for key in ("product_code_changed", "assertions_changed", "timeouts_changed",
                    "test_selections_changed", "ruleset_changed", "release_ready"):
            with self.subTest(key=key):
                self.assertFalse(self.plan[key])

    def test_markdown_view_is_current(self):
        renderer = _load_renderer()
        md = (ROOT / "docs" / "RELEASE_DELIVERY_PLAN.md").read_text(encoding="utf-8")
        self.assertEqual(md, renderer.render(self.raw))
        self.assertIn(PINNED_SHA256, md)
        for cid in ISSUE_1278_COMMITMENTS:
            self.assertIn(f"| {cid} |", md)

    def test_check_mode_detects_drift(self):
        renderer = _load_renderer()
        mutated = json.loads(self.raw)
        mutated["entries"][0]["current_state"] = "forged"
        self.assertNotEqual(renderer.render(json.dumps(mutated).encode()),
                            renderer.render(self.raw))


if __name__ == "__main__":
    unittest.main()
