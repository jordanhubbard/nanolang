#!/usr/bin/env python3
"""I observe my committed retained source through the pinned Literate AI framework."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

from scripts.litai_retained_source_delta import ROOT, git, resolve_commit, tree
from scripts.litai_sdlc import DriverError, litai_version_line, load_pin, venv_paths, version_matches


ROOT_ROLES = {
    ".github": "build-definition",
    "GNUmakefile": "build-definition",
    "Makefile": "build-definition",
    "Makefile.gnu": "build-definition",
    "scripts": "build-definition",
    "tools": "build-definition",
    "bench": "test-definition",
    "examples": "test-definition",
    "formal": "test-definition",
    "tests": "test-definition",
    "CHANGELOG.md": "docs-definition",
    "PROJECT.md": "docs-definition",
    "README.md": "docs-definition",
    "docs": "docs-definition",
    "userguide": "docs-definition",
}
GIT_MODES = {"100644": 0o644, "100755": 0o755}


def require_membership(label, expected, actual):
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"I found different retained {label}. Missing {missing[:5]}, extra {extra[:5]}")


def check_git_members(root, entries, manifest):
    members = {member.path: member for member in manifest.members}
    require_membership("files", entries.keys(), members.keys())
    directories = {
        str(parent) for path in entries for parent in PurePosixPath(path).parents
        if parent != PurePosixPath(".")
    }
    require_membership("directories", directories, set(manifest.directories))

    # Read the raw committed blobs. Git's working-tree diff can normalize text
    # or trust index flags and therefore cannot substitute for byte comparison.
    with subprocess.Popen(
        ["git", "-C", str(root), "cat-file", "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as blobs:
        for path, (mode, oid) in sorted(entries.items()):
            member = members[path]
            if member.mode != GIT_MODES.get(mode):
                raise ValueError(f"I found a retained mode different from Git at {path}")
            blobs.stdin.write(oid.encode("ascii") + b"\n")
            blobs.stdin.flush()
            header = f"{oid} blob {member.size}\n".encode("ascii")
            if blobs.stdout.readline() != header:
                raise ValueError(f"I could not load the exact retained Git blob at {path}")
            payload = blobs.stdout.read(member.size)
            if (len(payload) != member.size or blobs.stdout.read(1) != b"\n"
                    or hashlib.sha256(payload).hexdigest() != member.sha256):
                raise ValueError(f"I found retained bytes different from Git at {path}")
        blobs.stdin.close()
        if blobs.wait():
            raise ValueError("I could not read my retained Git blobs")


def observe(root, commit):
    from literate_ai.adapters.retained_project_inputs import discover_retained_project_inputs
    from literate_ai.contracts.retained_project import RetainedProjectLimits

    entries = tree(root, commit)
    for path, (mode, _) in entries.items():
        if mode not in GIT_MODES:
            raise ValueError(f"I require a regular Git file at {path}, found mode {mode}")
    roots = {
        top: ROOT_ROLES.get(top, "source")
        for top in sorted({path.split("/", 1)[0] for path in entries})
    }
    limits = RetainedProjectLimits(100_000, 128 * 1024**2, 2 * 1024**3)
    executables = tuple(sorted(path for path, (mode, _) in entries.items() if mode == "100755"))
    manifest = discover_retained_project_inputs(root, roots, limits, executable_paths=executables)
    check_git_members(root, entries, manifest)
    if resolve_commit(root, "HEAD") != commit:
        raise ValueError("I found a different HEAD after observing the retained source")
    git(root, "diff", "--cached", "--quiet", commit, "--")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="clean checkout to observe")
    parser.add_argument("--check", type=Path, help="compare with a previously observed framework manifest")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        pin = load_pin(root / "tools/litai/pin.json")
        _, litai = venv_paths(Path(sys.prefix))
        if not version_matches(litai_version_line(litai), pin):
            raise ValueError("I require the pinned Literate AI installation")
        if Path(git(root, "rev-parse", "--show-toplevel").decode().rstrip("\n")) != root:
            raise ValueError("I require the Git checkout root")
        commit = resolve_commit(root, "HEAD")
        manifest = observe(root, commit)
        if args.check:
            if manifest.to_dict() != json.loads(args.check.read_bytes()):
                raise ValueError("I found a retained manifest different from the prior observation")
        else:
            print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
    except (DriverError, ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"I could not observe retained source. {error}", file=sys.stderr)
        return 1
    print(f"I verified {len(manifest.members)} retained files at {commit}, {manifest.identity.uri}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
