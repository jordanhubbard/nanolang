"""I check my retained source migration report against real Git trees."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.litai_retained_source_delta import MANIFEST, source_delta


class SourceDeltaTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Test")
        self.git("config", "core.filemode", "true")
        self.git("config", "core.autocrlf", "false")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def write_manifest(self, paths):
        manifest = self.root / MANIFEST
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            "schema": "literate-ai/retained-project-manifest@1",
            "members": [
                {"path": path, "role": "source", "mode": 0o644} for path in paths
            ],
        }), encoding="utf-8")

    def commit(self, name):
        self.git("add", "-A")
        self.git("-c", "core.hooksPath=/dev/null", "commit", "-qm", name)
        return self.git("rev-parse", "HEAD")

    @unittest.skipIf(os.name == "nt", "I need POSIX executable modes and path names")
    def test_git_membership_modes_bytes_and_dirty_tree(self):
        initial = ("code with spaces.c", "mode-only", "removed", "same\tentry")
        for path in initial:
            (self.root / path).write_bytes(b"original\0bytes")
        type_change = self.root / "type-only"
        type_change.write_bytes(b"destination")
        self.write_manifest((*initial, "type-only", "untracked"))
        draft = self.commit("draft")

        (self.root / initial[0]).write_bytes(b"changed")
        (self.root / "mode-only").chmod(0o755)
        (self.root / "removed").unlink()
        type_change.unlink()
        type_change.symlink_to("destination")
        (self.root / "new").touch()
        target = self.commit("target")
        (self.root / initial[-1]).write_text("dirty", encoding="utf-8")
        (self.root / "untracked").touch()
        status = self.git("status", "--porcelain")

        report = source_delta(self.root, draft, target, details=True)
        self.assertEqual(report["paths"], {
            "same_git_entry": ["same\tentry"],
            "changed_git_object": ["code with spaces.c"],
            "changed_git_mode": ["mode-only", "type-only"],
            "missing_from_target": ["removed"],
            "absent_from_draft_git": ["untracked"],
            "draft_manifest_mode_differs_from_git": [],
            "target_tracked_outside_manifest": [MANIFEST, "new"],
        })
        self.assertEqual(report["draft"], draft)
        self.assertEqual(report["target"], target)
        self.assertFalse(report["admitted"])
        self.assertEqual(self.git("status", "--porcelain"), status)

    def test_duplicate_draft_paths_refuse(self):
        self.write_manifest(("source.c", "source.c"))
        self.commit("duplicate member")
        with self.assertRaisesRegex(ValueError, "duplicate retained manifest paths"):
            source_delta(self.root, "HEAD", "HEAD", details=False)

    def test_report_reads_original_commit_despite_git_replacement(self):
        self.write_manifest(("source.c",))
        source = self.root / "source.c"
        source.write_bytes(b"original")
        draft = self.commit("draft")
        source.write_bytes(b"modified")
        target = self.commit("target")
        expected = source_delta(self.root, draft, target, details=True)
        self.assertEqual(expected["paths"]["changed_git_object"], ["source.c"])

        self.git("replace", draft, target)
        self.assertEqual(source_delta(self.root, draft, target, details=True), expected)


if __name__ == "__main__":
    unittest.main()
