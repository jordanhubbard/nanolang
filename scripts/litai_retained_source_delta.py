#!/usr/bin/env python3
"""I compare a draft retained manifest with two committed NanoLang trees."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "literate/verification/retained-manifest.json"


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "--no-replace-objects", "-C", str(root), *args])


def resolve_commit(root: Path, ref: str) -> str:
    output = git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    return output.decode("ascii").strip()


def tree(root: Path, commit: str) -> dict[str, tuple[str, str]]:
    entries = {}
    for record in git(root, "ls-tree", "-rz", "--full-tree", commit).split(b"\0"):
        if record:
            header, path = record.split(b"\t", 1)
            mode, _, oid = header.decode("ascii").split()
            entries[path.decode("utf-8", errors="surrogateescape")] = (mode, oid)
    return entries


def source_delta(root: Path, draft_ref: str, target_ref: str, *, details: bool) -> dict:
    """I compare tracked object IDs and modes, independently of live manifest verification."""
    draft = resolve_commit(root, draft_ref)
    target = resolve_commit(root, target_ref)
    raw = git(root, "show", f"{draft}:{MANIFEST}")
    manifest = json.loads(raw)
    if manifest["schema"] != "literate-ai/retained-project-manifest@1":
        raise ValueError("I require the reviewed v1 retained manifest schema")
    members = {member["path"]: member for member in manifest["members"]}
    if len(members) != len(manifest["members"]):
        raise ValueError("I found duplicate retained manifest paths")

    before = tree(root, draft)
    after = tree(root, target)
    groups = {
        "same_git_entry": [],
        "changed_git_object": [],
        "changed_git_mode": [],
        "missing_from_target": [],
        "absent_from_draft_git": [],
        "draft_manifest_mode_differs_from_git": [],
        "target_tracked_outside_manifest": sorted(after.keys() - members.keys()),
    }
    for path, member in sorted(members.items()):
        old = before.get(path)
        new = after.get(path)
        if old is None:
            groups["absent_from_draft_git"].append(path)
            continue
        mode, oid = old
        if mode not in ("100644", "100755") or (int(mode, 8) & 0o777) != member["mode"]:
            groups["draft_manifest_mode_differs_from_git"].append(path)
        if new is None:
            groups["missing_from_target"].append(path)
            continue
        if old == new:
            groups["same_git_entry"].append(path)
        if new[0] != mode:
            groups["changed_git_mode"].append(path)
        if new[1] != oid:
            groups["changed_git_object"].append(path)

    report = {
        "schema": "nanolang/litai-retained-source-delta@1",
        "draft": draft,
        "target": target,
        "draft_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "draft_tracked_paths": len(before),
        "target_tracked_paths": len(after),
        "manifest_members": len(members),
        "manifest_roles": dict(Counter(member["role"] for member in members.values())),
        "counts": {name: len(paths) for name, paths in groups.items()},
        "admitted": False,
    }
    if details:
        report["paths"] = groups
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", required=True, help="commit carrying the historical manifest")
    parser.add_argument("--target", default="HEAD", help="commit under review")
    parser.add_argument("--details", action="store_true",
                        help="include paths in each group (mode and object changes can overlap)")
    args = parser.parse_args()
    try:
        report = source_delta(ROOT, args.draft, args.target, details=args.details)
    except (KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"I could not compare retained source: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
