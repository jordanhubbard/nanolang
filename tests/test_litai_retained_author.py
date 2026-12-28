import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    from scripts import litai_retained_author as author
except ModuleNotFoundError as error:
    if error.name != "literate_ai":
        raise
    raise unittest.SkipTest("I need the Literate AI interpreter for retained authoring.") from error


class RetainedAuthorTests(unittest.TestCase):
    def test_acceptance_preflight_preserves_prior_outputs(self):
        outputs = (author.INPUT_ROOTS, author.EXCLUDED, author.POLICY,
                   author.ACCEPTANCE, author.PROFILE, author.MANIFEST)
        base_makefile = ".PHONY: test test-impl test-smoke\ntest: test-smoke\ntest-impl:\ntest-smoke:\n\t@true\n"
        with tempfile.TemporaryDirectory() as temp, patch.object(author, "ROOT", Path(temp)):
            root = Path(temp)
            for path in outputs:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(f"prior {path}\n")
            runner = root / author.RUNNER_SOURCE
            runner.parent.mkdir(parents=True)
            runner.write_text("fixture runner\n")
            (root / "literate.project.json").write_text(json.dumps({"test_receipt_policy": {
                "schema": "urn:literate-ai:schema:v1:project-test-receipt-policy",
                "suite_id": "fixture",
                "suite_version": "1.0.0",
                "runner_identity": author.digest(author.RUNNER_SOURCE).to_dict(),
                "required_evidence_kinds": ["test-report", "test-runner"],
                "minimum_test_count": 1,
            }}))
            makefile = root / "Makefile"
            case_digest = hashlib.sha256(b"test-smoke\n").hexdigest()
            with (patch.object(sys, "argv", ["litai_retained_author.py"]),
                  patch.object(author, "ORIGINAL_CASES_SHA256", case_digest),
                  patch.object(author, "complete_roles", return_value=({}, {})),
                  patch.object(author, "require_clean"),
                  patch.object(author, "tracked_native", side_effect=RuntimeError("preflight complete"))):
                for rule in ("", ".PHONY: release-docs-check\n", "release-docs-check: ;\n",
                             "release-docs-check: missing-input\n\t@true\n"):
                    with self.subTest(rule=rule):
                        makefile.write_text(base_makefile + rule)
                        with self.assertRaisesRegex(SystemExit, "release-docs-check"):
                            author.main()
                        for path in outputs:
                            self.assertEqual((root / path).read_text(), f"prior {path}\n")

                makefile.write_text(base_makefile + ".PHONY: release-docs-check docs-assertions\n"
                                    "release-docs-check: docs-assertions\n"
                                    "docs-assertions:\n\t@touch unexpected\n")
                with self.assertRaisesRegex(RuntimeError, "preflight complete"):
                    author.main()
                self.assertFalse((root / "unexpected").exists())


if __name__ == "__main__":
    unittest.main()
