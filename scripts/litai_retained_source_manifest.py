#!/usr/bin/env python3
"""I observe my committed retained source through the pinned Literate AI framework."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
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
OWNERSHIP_PATH = "literate/source-ownership.json"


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
        ["git", "--no-replace-objects", "-C", str(root), "cat-file", "--batch"],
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


def ownership_prefixes(nodes, policy):
    """I emit a literal framework path only when ownership changes at that node."""
    file_prefixes = set(policy["file_prefixes"])
    rules = [
        (rule.rstrip("/"), owner, rule.endswith("/"), rule in file_prefixes)
        for owner, prefixes in policy["owners"].items()
        for rule in prefixes
    ]
    selected = {}
    boundaries = {}
    for path in sorted(nodes):
        matches = [
            (len(prefix), owner)
            for prefix, owner, is_prefix, is_file_prefix in rules
            if path == prefix or (is_prefix and path.startswith(prefix + "/"))
            or (is_file_prefix and path.startswith(prefix))
        ]
        depth, owner = max(matches, default=(0, policy["fallback_owner"]))
        if any(length == depth and candidate != owner for length, candidate in matches):
            raise ValueError(f"I found ambiguous retained Component ownership at {path}")
        selected[path] = owner
        if selected.get(path.rpartition("/")[0]) != owner:
            boundaries[path] = owner
    return boundaries


def bind_component_ownership(root, commit, manifest):
    from literate_ai.adapters.component_lock_application import current_project_component_lock_bindings
    from literate_ai.contracts.retained_component_ownership import (
        RetainedComponentOwner,
        require_registered_retained_owners,
    )
    from literate_ai.projects import load_project

    policy = json.loads(git(root, "show", f"{commit}:{OWNERSHIP_PATH}"))
    if policy["schema"] != "nanolang/source-preservation-policy@1":
        raise ValueError("I require my reviewed source ownership policy")
    bindings = current_project_component_lock_bindings(load_project(root))
    revisions = {}
    for lock, _ in bindings:
        revision = next(node.revision for node in lock.nodes if node.revision.identity == lock.root_revision)
        key = revision.coordinate.name
        if revision.coordinate.namespace != "nanolang" or key in revisions:
            raise ValueError(f"I require a unique locked NanoLang Component for {key}")
        revisions[key] = revision
    expected = {*policy["owners"], policy["fallback_owner"]}
    require_membership("locked Components", expected, revisions.keys())
    nodes = set(manifest.directories) | {member.path for member in manifest.members}
    owners = tuple(
        RetainedComponentOwner(path, revisions[name].coordinate, revisions[name].authoring_identity)
        for path, name in ownership_prefixes(nodes, policy).items()
    )
    # The retained planner reopens the same canonical catalog when it consumes
    # this manifest. Check those references before emitting the authoring input.
    catalog = bindings[0][1]
    require_registered_retained_owners(owners, catalog.authorings)
    catalog.require_unchanged()
    return replace(manifest, component_ownership=owners)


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
    manifest = bind_component_ownership(root, commit, manifest)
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
    except (DriverError, RuntimeError, ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"I could not observe retained source. {error}", file=sys.stderr)
        return 1
    print(f"I verified {len(manifest.members)} retained files at {commit}, {manifest.identity.uri}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
