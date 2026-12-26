"""I compare observed retained paths, modes and bytes with real Git blobs."""

import hashlib
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from scripts.litai_retained_source_delta import tree
from scripts.litai_retained_source_manifest import check_git_members


@dataclass(frozen=True)
class Member:
    path: str
    mode: int
    size: int
    sha256: str


class ManifestCustodyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        payload = b"original\n"
        path = "tests/fixtures/input with spaces"
        file = self.root / path
        file.parent.mkdir(parents=True)
        file.write_bytes(payload)
        self.git("init", "-q")
        self.git("-c", "core.autocrlf=false", "add", "--", path)
        revision = self.git("write-tree").strip()
        self.entries = tree(self.root, revision)
        self.member = Member(path, 0o644, len(payload), hashlib.sha256(payload).hexdigest())
        self.directories = ("tests", "tests/fixtures")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True)

    def check(self, members, directories):
        return check_git_members(
            self.root, self.entries, SimpleNamespace(members=members, directories=directories),
        )

    def test_exact_git_custody(self):
        self.check((self.member,), self.directories)

    def test_same_size_byte_or_mode_change_refuses(self):
        changed_sha = hashlib.sha256(b"modified\n").hexdigest()
        for changed, problem in (
            (replace(self.member, sha256=changed_sha), "bytes different from Git"),
            (replace(self.member, mode=0o755), "mode different from Git"),
        ):
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, problem):
                self.check((changed,), self.directories)

    def test_missing_or_ambient_paths_refuse(self):
        extra = replace(self.member, path="tests/fixtures/untracked")
        for members in ((), (self.member, extra)):
            with self.subTest(members=members), self.assertRaisesRegex(ValueError, "retained files"):
                self.check(members, self.directories)
        with self.assertRaisesRegex(ValueError, "retained directories"):
            self.check((self.member,), (*self.directories, "tests/extra"))


if __name__ == "__main__":
    unittest.main()
