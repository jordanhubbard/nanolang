#!/usr/bin/env python3
"""I compare my original retained case IDs with the current GNU Make graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from scripts.ci_test_shard import ROOT, closure, database, parse_rules


ORIGINAL_CASES = Path("literate/retained/original-case-ids.txt")
# Ordered ID projection of literate/retained/test-policy.json at draft #1052.
ORIGINAL_REVISION = "c23f90213a9a5946198f736d0e22833b50a209d6"
ORIGINAL_CASES_SHA256 = "9a9a73735e46a0c0c6f58a6e62533193f90e505c20f561d8b31edd4fd88f3b86"
CASE_ID = re.compile(r"(?:test-[a-zA-Z0-9_.-]+|shadow-check)")
GOALS = ("test", "test-impl", "test-impl-tail")


def original_cases(root):
    payload = (root / ORIGINAL_CASES).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ORIGINAL_CASES_SHA256:
        raise ValueError("I found a different original retained-case inventory")
    return tuple(payload.decode("ascii").splitlines())


def make_recipe_targets(database_text):
    """I read targets with nonempty recipes from GNU Make's file database."""
    _, _, files = database_text.partition("\n# Files\n")
    files, end, _ = files.partition("\n# files hash-table stats:")
    if not end:
        raise ValueError("I could not find my GNU Make file database")
    targets = set()
    for entry in files.strip("\n").split("\n\n"):
        target, _, rest = entry.removeprefix("# Not a target:\n").partition(":")
        if "\n#  recipe to execute (" in rest and any(
            line.startswith("\t") and line.strip() for line in rest.splitlines()
        ):
            targets.add(target)
    return targets


def compare_cases(cases, database_text):
    dependencies, phony = parse_rules(database_text)
    if missing_goals := sorted(set(GOALS) - dependencies.keys()):
        raise ValueError(f"I could not find my Make goals {', '.join(missing_goals)}")
    reachable = set().union(*(closure(dependencies, goal) for goal in GOALS))
    recipes = make_recipe_targets(database_text)
    # A .PHONY declaration alone succeeds without executing a test.
    current = {
        case for case in reachable & phony
        if CASE_ID.fullmatch(case) and (case in recipes or not recipes.isdisjoint(closure(dependencies, case)))
    }
    historical = set(cases)
    return {
        "schema": "nanolang/retained-case-comparison@1",
        "original_revision": ORIGINAL_REVISION,
        "original_count": len(cases),
        "current_count": len(current),
        "original_present": [case for case in cases if case in current],
        "original_missing": [case for case in cases if case not in current],
        "current_additions": sorted(current - historical),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        cases = original_cases(args.root)
        result = compare_cases(cases, database("Makefile.gnu", "test-impl", root=args.root))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"I could not compare my retained test cases. {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 1 if result["original_missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
