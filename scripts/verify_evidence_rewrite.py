#!/usr/bin/env python3
"""I verify the local heads-and-tags rehearsal for my evidence purge (#1695)."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

EVIDENCE = "docs/evidence"
FIXTURES = "tests/fixtures/legacy-evidence"
REFS = ("refs/heads", "refs/tags")


def git(repo, *args, env=None):
    return subprocess.check_output(("git", "-C", repo, *args), env=env)


def manifest(repo):
    lines = git(repo, "for-each-ref", "--format=%(refname) %(objectname) %(objecttype)",
                *REFS).decode().splitlines()
    return {ref: (oid, kind) for ref, oid, kind in (line.split() for line in lines)}


def commits(repo):
    return {
        oid: (tree, parents)
        for oid, tree, *parents in (
            line.split()
            for line in git(repo, "log", "--branches", "--tags", "--format=%H %T %P")
            .decode().splitlines()
        )
    }


def compare_commits(before, after, mapping):
    old_commits, new_commits = commits(before), commits(after)
    if mapping.keys() != old_commits.keys() or set(mapping.values()) != new_commits.keys():
        raise ValueError("My commit map does not cover both histories.")
    env = os.environ | {"GIT_ALTERNATE_OBJECT_DIRECTORIES": str(after / "objects")}
    checked = set()
    for old, (old_tree, old_parents) in old_commits.items():
        new_tree, new_parents = new_commits[mapping[old]]
        if [mapping[parent] for parent in old_parents] != new_parents:
            raise ValueError(f"My ordered parents changed at {old}.")
        pair = old_tree, new_tree
        if old_tree != new_tree and pair not in checked:
            if git(before, "diff-tree", "--no-commit-id", "--name-only", "-r", "-z",
                   *pair, "--", ".", f":(exclude,top){EVIDENCE}", env=env):
                raise ValueError(f"My retained tree changed at {old}.")
            checked.add(pair)
    return len(old_commits), len(new_commits)


def compare_prs(before, after, mapping, refs, snapshot, output):
    failures = []
    args = ("diff", "--binary", "--full-index", "--no-renames", "--no-color",
            "--no-ext-diff", "--no-textconv", "--ignore-submodules=none")
    for line in snapshot.read_text().splitlines():
        pr = json.loads(line)
        base_tip = refs.get("refs/heads/" + pr["base"]["ref"])
        head_tip = refs.get("refs/heads/" + pr["head"]["ref"])
        if not base_tip or not head_tip or pr["head"]["repo"] != pr["base"]["repo"]:
            pr["comparison"] = "missing from snapshot"
        else:
            base, head = base_tip[0], head_tip[0]
            old = git(before, *args, f"{base}...{head}", "--", ".", f":(exclude,top){EVIDENCE}")
            new = git(after, *args, f"{mapping[base]}...{mapping[head]}", "--", ".")
            comparison = "match" if new else "empty"
            if old != new:
                comparison = "different"
            pr.update(
                pinned_base=base, pinned_head=head,
                mapped_base=mapping[base], mapped_head=mapping[head],
                before_sha256=hashlib.sha256(old).hexdigest(),
                after_sha256=hashlib.sha256(new).hexdigest(),
                comparison=comparison,
            )
        output.write(json.dumps(pr, sort_keys=True) + "\n")
        if pr["comparison"] in ("missing from snapshot", "different"):
            failures.append(pr["number"])
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("open_prs", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    before, after = args.before.resolve(), args.after.resolve()
    old_refs, new_refs = manifest(before), manifest(after)
    if not old_refs or old_refs.keys() != new_refs.keys():
        raise ValueError("My branch or tag names changed.")
    rows = (after / "filter-repo" / "commit-map").read_text().splitlines()[1:]
    mapping = dict(row.split() for row in rows)
    old_count, new_count = compare_commits(before, after, mapping)
    print(f"I checked {old_count} original and {new_count} rewritten commits.")
    with (args.report_dir / "verified-refs.tsv").open("x") as report:
        report.write("ref\told_oid\tnew_oid\told_target\tnew_target\n")
        for ref in sorted(old_refs):
            old_oid, old_type = old_refs[ref]
            new_oid, new_type = new_refs[ref]
            old = git(before, "rev-parse", f"{ref}^{{}}").decode().strip()
            new = git(after, "rev-parse", f"{ref}^{{}}").decode().strip()
            if old_type != new_type or mapping.get(old, old) != new:
                raise ValueError(f"My ref {ref} points at the wrong mapped object.")
            report.write(f"{ref}\t{old_oid}\t{new_oid}\t{old}\t{new}\n")
    if git(after, "log", "--branches", "--tags", "-1", "--format=%H", "--", EVIDENCE):
        raise ValueError(f"My history still reaches {EVIDENCE}.")
    for ref in ("refs/heads/main", "refs/heads/vteam/nanolang-work"):
        old = git(before, "ls-tree", "-r", "-l", "-z", ref, "--", FIXTURES)
        new = git(after, "ls-tree", "-r", "-l", "-z", ref, "--", FIXTURES)
        if not old or old != new:
            raise ValueError(f"My fixture entries are missing or changed at {ref}.")
        entries = old.rstrip(b"\0").split(b"\0")
        size = sum(int(entry.split(b"\t", 1)[0].split()[-1]) for entry in entries)
        print(f"{ref} has {len(entries)} unchanged fixture entries and {size} bytes.")
    with (args.report_dir / "verified-prs.jsonl").open("x") as report:
        failures = compare_prs(before, after, mapping, old_refs, args.open_prs, report)
    if failures:
        raise ValueError(f"I could not verify these PRs against the pinned refs: {failures}")


if __name__ == "__main__":
    main()
