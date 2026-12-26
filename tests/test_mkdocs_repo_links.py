"""Tests for the MkDocs repository-link hook (scripts/mkdocs_repo_links.py)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mkdocs_repo_links", ROOT / "scripts" / "mkdocs_repo_links.py")
HOOK = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(HOOK)

DOCS = ROOT / "docs"
PAGE = DOCS / "README.md"
BLOB = "https://github.com/jordanhubbard/nanolang/blob/main/"
TREE = "https://github.com/jordanhubbard/nanolang/tree/main/"


def rewrite(markdown: str, page: Path = PAGE) -> str:
    return HOOK.rewrite_markdown(markdown, page, DOCS)


class RepoLinkTests(unittest.TestCase):
    def test_file_outside_docs_points_at_github_blob(self) -> None:
        self.assertEqual(rewrite("[x](../CONTRIBUTING.md)\n"), f"[x]({BLOB}CONTRIBUTING.md)\n")

    def test_fragment_and_title_survive(self) -> None:
        self.assertEqual(
            rewrite('[x](../CHANGELOG.md#unreleased "notes")\n'),
            f'[x]({BLOB}CHANGELOG.md#unreleased "notes")\n',
        )

    def test_directory_outside_docs_points_at_github_tree(self) -> None:
        self.assertEqual(rewrite("[x](../examples/)\n"), f"[x]({TREE}examples)\n")

    def test_directory_inside_docs_uses_its_readme(self) -> None:
        self.assertEqual(rewrite("[x](release-gates/)\n"), "[x](release-gates/README.md)\n")

    def test_nested_page_resolves_relative_to_itself(self) -> None:
        page = DOCS / "tutorials" / "README.md"
        self.assertEqual(rewrite("[x](../../CONTRIBUTING.md)\n", page), f"[x]({BLOB}CONTRIBUTING.md)\n")

    def test_existing_doc_file_and_anchor_are_unchanged(self) -> None:
        text = "[a](SPECIFICATION.md#1-introduction) [b](#top) [c](https://example.com/x.md)\n"
        self.assertEqual(rewrite(text), text)

    def test_missing_target_is_left_for_the_strict_build_to_refuse(self) -> None:
        text = "[x](../no-such-file-anywhere.md)\n"
        self.assertEqual(rewrite(text), text)

    def test_archived_evidence_uses_pinned_blobs_and_trees(self) -> None:
        archive = Path("docs/evidence/archive")
        entries = {archive: "tree", archive / "report.md": "blob"}
        page = DOCS / "release-gates" / "README.md"
        base = f"{HOOK.GITHUB_BASE}/"
        pin = HOOK.EVIDENCE_REVISION
        with patch.object(HOOK, "_evidence_entries", return_value=entries):
            self.assertEqual(
                rewrite("[report](../evidence/archive/report.md?plain=1#result)\n", page),
                f"[report]({base}blob/{pin}/{archive.as_posix()}/report.md?plain=1#result)\n",
            )
            self.assertEqual(
                rewrite("[archive](../evidence/archive/)\n", page),
                f"[archive]({base}tree/{pin}/{archive.as_posix()})\n",
            )
            missing = "[missing](../evidence/archive/missing.md)\n"
            self.assertEqual(rewrite(missing, page), missing)

    def test_code_is_not_rewritten(self) -> None:
        text = "```md\n[x](../CONTRIBUTING.md)\n```\nUse `[x](../CONTRIBUTING.md)` here.\n"
        self.assertEqual(rewrite(text), text)

    def test_images_are_rewritten_too(self) -> None:
        self.assertEqual(
            rewrite("![m](../userguide/Nanolang_Mascot.png)\n"),
            f"![m]({BLOB}userguide/Nanolang_Mascot.png)\n",
        )


if __name__ == "__main__":
    unittest.main()
