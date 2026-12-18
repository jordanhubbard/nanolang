#!/usr/bin/env python3
"""Freeze and verify my metadata readback counter views (#1357).

My frozen reader readback1356.py snapshots ``count``, ``checks`` and
``unique_check_labels`` at report construction (line 105), and then stores
``check_counts`` as a live reference to ``CHECKS``. The final metadata pin
loop (line 106) then adds 4609 successful pin checks. Only the live map sees
them, so the retained header (1559511 calls / 9843 labels) disagrees with the
retained map (1564120 / 14452).

I build every counter view from one completed state:

* ``freeze_counter_views(checks)`` copies the completed CHECKS map once and
  derives all four views from that copy. Call it only after the final pin loop.
* ``verify_counter_views(report)`` checks that the views agree with each other.
* ``refresh`` (the CLI) reads a retained raw report without changing it and
  writes a *separate* refreshed-views document. It binds the raw report's
  size and sha256, keeps every original field and false authority flag
  unchanged, records the original header views as superseded, and refuses to
  overwrite. It never reruns a target, control, API or worker.

These are metadata bookkeeping counts, not independent assertions. I run the
refresh only with an explicit approval file that names the exact raw report
sha256; without approval I refuse before reading anything else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

COUNTER_FIELDS = ("check_counts", "checks", "count", "unique_check_labels")
APPROVAL_KIND = "metadata-counter-refresh-approval-1357"
REFRESH_KIND = "metadata-counter-refresh-1357"
MAX_REPORT_BYTES = 256 * 1024 ** 2


class CounterViewError(ValueError):
    """Raised when I refuse to build, verify or refresh counter views."""


def _validate_checks(checks: Mapping[str, Any]) -> None:
    if not isinstance(checks, Mapping):
        raise CounterViewError("I require a CHECKS mapping.")
    for label, calls in checks.items():
        if not isinstance(label, str) or not label:
            raise CounterViewError("I require nonempty string check labels.")
        if isinstance(calls, bool) or not isinstance(calls, int) or calls < 1:
            raise CounterViewError(
                "I require a positive integer call count for " + repr(label))


def freeze_counter_views(checks: Mapping[str, int]) -> dict[str, Any]:
    """Derive all counter views from one completed snapshot of ``checks``.

    I copy the map first, so later mutation of the caller's dictionary cannot
    reach the returned views.
    """
    _validate_checks(checks)
    frozen = {label: int(checks[label]) for label in sorted(checks)}
    return dict(
        check_counts=frozen,
        checks=list(frozen),
        count=sum(frozen.values()),
        unique_check_labels=len(frozen),
    )


def counter_view_problems(report: Mapping[str, Any]) -> list[str]:
    """Return every inconsistency among the counter views in ``report``."""
    missing = [f for f in COUNTER_FIELDS if f not in report]
    if missing:
        return ["missing counter fields: " + ", ".join(missing)]
    counts = report["check_counts"]
    try:
        _validate_checks(counts)
    except CounterViewError as exc:
        return [str(exc)]
    problems = []
    if report["checks"] != sorted(counts):
        problems.append("checks list differs from sorted check_counts labels")
    if report["count"] != sum(counts.values()):
        problems.append("count %r != check_counts total %d"
                        % (report["count"], sum(counts.values())))
    if report["unique_check_labels"] != len(counts):
        problems.append("unique_check_labels %r != check_counts labels %d"
                        % (report["unique_check_labels"], len(counts)))
    return problems


def verify_counter_views(report: Mapping[str, Any]) -> None:
    problems = counter_view_problems(report)
    if problems:
        raise CounterViewError("; ".join(problems))


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _strict_json(raw: bytes) -> Any:
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise CounterViewError("I refuse duplicate JSON key " + repr(key))
            out[key] = value
        return out

    def constant(value):
        raise CounterViewError("I refuse nonfinite JSON constant " + value)

    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                      parse_constant=constant)


def _read_bounded(path: Path, cap: int) -> bytes:
    with path.open("rb") as handle:
        raw = handle.read(cap + 1)
    if len(raw) > cap:
        raise CounterViewError("I refuse an oversized input: " + str(path))
    return raw


def check_approval(approval: Mapping[str, Any], raw_sha256: str) -> None:
    if approval.get("kind") != APPROVAL_KIND:
        raise CounterViewError("I require an approval of kind " + APPROVAL_KIND)
    if approval.get("approved") is not True:
        raise CounterViewError("I require approved=true.")
    if approval.get("raw_report_sha256") != raw_sha256:
        raise CounterViewError(
            "I require the approval to name this exact raw report sha256.")
    if approval.get("target_or_worker_replay_authorized") is not False:
        raise CounterViewError(
            "I require the approval to deny target/worker replay explicitly.")
    reviewer = approval.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise CounterViewError("I require a named independent reviewer.")


def refresh_report(raw: bytes) -> dict[str, Any]:
    """Build the separate refreshed-views document for retained ``raw`` bytes."""
    report = _strict_json(raw)
    if not isinstance(report, dict):
        raise CounterViewError("I require a JSON object report.")
    if report.get("metadata_check_count_is_not_independent_assertion_count") is not True:
        raise CounterViewError(
            "I refuse a report that does not mark its counts as metadata bookkeeping.")
    original = {f: report.get(f) for f in COUNTER_FIELDS}
    if "check_counts" not in report:
        raise CounterViewError("I require the retained check_counts map.")
    views = freeze_counter_views(report["check_counts"])
    verify_counter_views(views)
    if views["check_counts"] != report["check_counts"]:
        raise CounterViewError("I refuse to change any retained check_counts entry.")
    refreshed = dict(report)
    refreshed.update(views)
    verify_counter_views(refreshed)
    # Everything except the derived counter views stays byte-for-byte equal.
    for key in report:
        if key not in COUNTER_FIELDS and refreshed[key] != report[key]:
            raise CounterViewError("I refuse to change non-counter field " + key)
    return dict(
        kind=REFRESH_KIND,
        metadata_only=True,
        metadata_check_count_is_not_independent_assertion_count=True,
        target_reexecuted=False,
        worker_replayed=False,
        raw_report=dict(bytes=len(raw), sha256=_sha256(raw)),
        superseded_header_views=dict(
            checks_len=len(original["checks"]) if isinstance(original["checks"], list) else None,
            count=original["count"],
            unique_check_labels=original["unique_check_labels"],
            consistent=not counter_view_problems(report),
        ),
        late_counter_delta=dict(
            calls=views["count"] - original["count"]
            if isinstance(original["count"], int) else None,
            labels=views["unique_check_labels"] - original["unique_check_labels"]
            if isinstance(original["unique_check_labels"], int) else None,
        ),
        refreshed_report=refreshed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--approval", type=Path, required=True,
                        help="approval JSON naming the raw report sha256")
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() == args.raw_report.resolve():
            raise CounterViewError("I never overwrite the retained raw report.")
        raw = _read_bounded(args.raw_report, MAX_REPORT_BYTES)
        check_approval(_strict_json(_read_bounded(args.approval, 1024 ** 2)),
                       _sha256(raw))
        document = refresh_report(raw)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(document, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
        if _read_bounded(args.raw_report, MAX_REPORT_BYTES) != raw:
            raise CounterViewError("The raw report changed while I read it.")
    except (CounterViewError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print("metadata_counter_views: " + str(exc), file=sys.stderr)
        return 1
    summary = {k: document[k] for k in ("raw_report", "late_counter_delta")}
    summary["count"] = document["refreshed_report"]["count"]
    summary["unique_check_labels"] = document["refreshed_report"]["unique_check_labels"]
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
