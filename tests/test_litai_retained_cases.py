"""I check case identity and Make rule coverage before retained policy review."""

import tempfile
import unittest
from pathlib import Path

from scripts.litai_retained_cases import CASE_ID, ORIGINAL_CASES, ROOT, compare_cases, original_cases


class RetainedCasesTest(unittest.TestCase):
    def test_original_inventory_has_483_unique_ordered_ids(self):
        cases = original_cases(ROOT)
        self.assertEqual(len(cases), 483)
        self.assertEqual(cases, tuple(sorted(set(cases))))
        self.assertTrue(all(CASE_ID.fullmatch(case) for case in cases))

    def test_original_inventory_refuses_a_new_case_in_place_of_an_old_case(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / ORIGINAL_CASES
            target.parent.mkdir(parents=True)
            target.write_bytes((ROOT / ORIGINAL_CASES).read_bytes().replace(b"test-release-gates", b"test-replacement"))
            with self.assertRaisesRegex(ValueError, "different original"):
                original_cases(root)

    def test_comparison_keeps_order_and_exposes_missing_and_current_only_cases(self):
        result = compare_cases(("test-b", "test-detached", "test-a", "test-undefined"), """\
.PHONY: test-a test-b test-detached test-new
test: test-a test-undefined
test-impl: | test-b
test-impl-tail: test-new
test-undefined:
test-detached:
""")
        self.assertEqual(result["original_present"], ["test-b", "test-a"])
        self.assertEqual(result["original_missing"], ["test-detached", "test-undefined"])
        self.assertEqual(result["current_additions"], ["test-new"])

    def test_missing_entry_point_cannot_look_like_case_removal(self):
        with self.assertRaisesRegex(ValueError, "test-impl-tail"):
            compare_cases(("test-a",), "test: test-a\ntest-impl:")


if __name__ == "__main__":
    unittest.main()
