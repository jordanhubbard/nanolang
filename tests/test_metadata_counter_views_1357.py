"""Focused #1357 regression: my metadata counter views come from one state.

I exercise the real final statements of ``main()`` from the frozen
readback1356 reader and from the corrected readback1357 candidate with
synthetic CHECKS and pin inputs. I run no target, control, API or worker and
read no retained raw report.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "tests/fixtures/legacy-evidence/metadata-counter-views-1357"
FROZEN = EVIDENCE / "readback1356.frozen.py.txt"
CANDIDATE = EVIDENCE / "readback1357.candidate.py.txt"
FROZEN_SHA256 = "293efbf0d399fb2910d1a90bafaad5a402c7646f84c12a27612e3b3ad6d2bb38"

spec = importlib.util.spec_from_file_location(
    "metadata_counter_views", ROOT / "scripts/metadata_counter_views.py")
mcv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mcv)


def _tail(source: str, first_line_prefix: str) -> ast.Module:
    """Return main()'s statements from the first one whose source starts with
    ``first_line_prefix`` through the end of main()."""
    tree = ast.parse(source)
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    lines = source.split("\n")
    for index, stmt in enumerate(main.body):
        if lines[stmt.lineno - 1].strip().startswith(first_line_prefix):
            return ast.Module(body=main.body[index:], type_ignores=[])
    raise AssertionError("no statement starts with " + first_line_prefix)


def _run_tail(source: str, prefix: str, pre_checks: dict, pins: int):
    """Exec ``source``'s main() tail with ``pins`` final pin inputs."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checks = dict(pre_checks)

        def need(ok, label):
            if not ok:
                raise RuntimeError(label)
            checks[label] = checks.get(label, 0) + 1

        meta_before = {"input-%04d.json" % i: "d%04d" % i for i in range(pins)}
        namespace = dict(
            CHECKS=checks, need=need, META_BEFORE=meta_before,
            META_INVOCATION_SHA="0" * 64, file_sha=lambda p: meta_before[p.name],
            R=root, root=root, json=json, iraw=b"review",
            sha=lambda raw: hashlib.sha256(raw).hexdigest(),
            before={"a": 1}, storage_projection=[], worker_hashes={})
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exec(compile(_tail(source, prefix), str(prefix), "exec"), namespace)
        report = json.loads((root / "readback.json").read_text())
        return report, checks, json.loads(stdout.getvalue())


PRE = {"I bind label %d." % i: (i % 3) + 1 for i in range(50)}
PINS = 37


class FrozenReaderReproduction(unittest.TestCase):
    def test_frozen_source_is_byte_identical(self):
        self.assertEqual(hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
                         FROZEN_SHA256)

    def test_frozen_tail_reproduces_exact_late_pin_discrepancy(self):
        report, checks, stdout = _run_tail(FROZEN.read_text(), "report=dict(", PRE, PINS)
        pre_calls = sum(PRE.values())
        # Header views are the pre-pin snapshot; the live map has every pin.
        self.assertEqual(report["count"], pre_calls)
        self.assertEqual(report["unique_check_labels"], len(PRE))
        self.assertEqual(report["checks"], sorted(PRE))
        self.assertEqual(sum(report["check_counts"].values()), pre_calls + PINS)
        self.assertEqual(len(report["check_counts"]), len(PRE) + PINS)
        self.assertEqual(stdout["count"], pre_calls + PINS)
        problems = mcv.counter_view_problems(report)
        self.assertEqual(len(problems), 3, problems)


class CorrectedCandidate(unittest.TestCase):
    def test_candidate_changes_only_the_report_tail(self):
        frozen = FROZEN.read_text().split("\n")
        candidate = CANDIDATE.read_text().split("\n")
        self.assertEqual(candidate[:104], frozen[:104])
        self.assertEqual(candidate[-2:], frozen[-2:])
        # The serialization still refuses to overwrite.
        self.assertIn("open('x')", CANDIDATE.read_text())

    def test_candidate_builds_views_after_final_pins(self):
        source = CANDIDATE.read_text()
        main = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        lines = source.split("\n")
        pin = next(s.lineno for s in main.body
                   if lines[s.lineno - 1].strip().startswith("for name,digest in META_BEFORE"))
        report = next(s.lineno for s in main.body
                      if lines[s.lineno - 1].strip().startswith("report=dict("))
        self.assertLess(pin, report)
        self.assertNotIn("check_counts=CHECKS", source)

    def test_candidate_tail_produces_consistent_views(self):
        report, checks, stdout = _run_tail(
            CANDIDATE.read_text(), "for name,digest in META_BEFORE", PRE, PINS)
        mcv.verify_counter_views(report)
        # Pre-existing + every pin + the one view-consistency check.
        self.assertEqual(report["count"], sum(PRE.values()) + PINS + 1)
        self.assertEqual(report["unique_check_labels"], len(PRE) + PINS + 1)
        self.assertEqual(report["check_counts"], dict(sorted(checks.items())))
        self.assertEqual(stdout["count"], report["count"])
        self.assertEqual(stdout["unique_check_labels"], report["unique_check_labels"])
        for flag in ("target_reexecuted", "native_execution", "source_host_authenticated",
                     "clock_authenticated", "independent_full_reader_checked",
                     "whole_main_approved", "release_accepted"):
            self.assertIs(report[flag], False, flag)
        self.assertIs(report["metadata_check_count_is_not_independent_assertion_count"], True)

    def test_candidate_fails_closed_on_a_bad_pin(self):
        source = CANDIDATE.read_text()
        tree = _tail(source, "for name,digest in META_BEFORE")
        with tempfile.TemporaryDirectory() as tmp:
            checks = {}

            def need(ok, label):
                if not ok:
                    raise RuntimeError(label)
                checks[label] = checks.get(label, 0) + 1

            ns = dict(CHECKS=checks, need=need, META_BEFORE={"x": "good"},
                      file_sha=lambda p: "bad", R=Path(tmp), root=Path(tmp))
            with self.assertRaises(RuntimeError):
                exec(compile(tree, "candidate", "exec"), ns)
            self.assertFalse((Path(tmp) / "readback.json").exists())


class FreezeAndVerify(unittest.TestCase):
    def test_freeze_is_isolated_from_later_mutation(self):
        live = {"b": 2, "a": 1}
        views = mcv.freeze_counter_views(live)
        live["c"] = 5
        live["a"] = 9
        self.assertEqual(views, dict(check_counts={"a": 1, "b": 2}, checks=["a", "b"],
                                     count=3, unique_check_labels=2))
        mcv.verify_counter_views(views)

    def test_freeze_rejects_invalid_counts(self):
        for bad in ({"a": 0}, {"a": True}, {"a": 1.0}, {"": 1}, {1: 1}):
            with self.subTest(bad=bad), self.assertRaises(mcv.CounterViewError):
                mcv.freeze_counter_views(bad)

    def test_verify_reports_each_inconsistency(self):
        base = mcv.freeze_counter_views({"a": 1, "b": 2})
        for field, value in (("count", 2), ("unique_check_labels", 1), ("checks", ["a"])):
            with self.subTest(field=field):
                bad = dict(base, **{field: value})
                self.assertEqual(len(mcv.counter_view_problems(bad)), 1)
        self.assertTrue(mcv.counter_view_problems({"count": 1}))


def _retained_shape_report() -> bytes:
    """A synthetic report with the retained #1357 shape and magnitudes."""
    pre = {"I pre %05d." % i: 1 for i in range(9843)}
    pre["I pre 00000."] += 1559511 - 9843
    live = dict(pre)
    for i in range(4609):
        live["I preserve every metadata review input through full readback %04d" % i] = 1
    report = dict(complete=True, metadata_only=True, checks=sorted(pre), check_counts=live,
                  count=sum(pre.values()), unique_check_labels=len(pre),
                  metadata_check_count_is_not_independent_assertion_count=True,
                  target_reexecuted=False, native_execution=False,
                  source_host_authenticated=False, clock_authenticated=False,
                  independent_full_reader_checked=False, whole_main_approved=False,
                  release_accepted=False, review_invocation_sha256="r" * 64)
    return (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()


class RefreshCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.raw_path = self.dir / "readback.json"
        self.raw = _retained_shape_report()
        self.raw_path.write_bytes(self.raw)
        self.sha = hashlib.sha256(self.raw).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def approval(self, **overrides):
        body = dict(kind=mcv.APPROVAL_KIND, approved=True, raw_report_sha256=self.sha,
                    target_or_worker_replay_authorized=False, reviewer="result review")
        body.update(overrides)
        path = self.dir / ("approval-%d.json" % len(list(self.dir.iterdir())))
        path.write_text(json.dumps(body))
        return path

    def run_cli(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = mcv.main([str(a) for a in args])
        return code, err.getvalue()

    def test_refresh_matches_retained_magnitudes_and_preserves_raw(self):
        out = self.dir / "refreshed.json"
        code, err = self.run_cli(self.raw_path, out, "--approval", self.approval())
        self.assertEqual(code, 0, err)
        self.assertEqual(self.raw_path.read_bytes(), self.raw)
        doc = json.loads(out.read_text())
        self.assertEqual(doc["raw_report"], dict(bytes=len(self.raw), sha256=self.sha))
        self.assertEqual(doc["superseded_header_views"],
                         dict(checks_len=9843, count=1559511, unique_check_labels=9843,
                              consistent=False))
        self.assertEqual(doc["late_counter_delta"], dict(calls=4609, labels=4609))
        refreshed = doc["refreshed_report"]
        mcv.verify_counter_views(refreshed)
        self.assertEqual((refreshed["count"], refreshed["unique_check_labels"]),
                         (1564120, 14452))
        original = json.loads(self.raw)
        for key, value in original.items():
            if key not in mcv.COUNTER_FIELDS:
                self.assertEqual(refreshed[key], value, key)
        self.assertEqual(refreshed["check_counts"], original["check_counts"])
        self.assertIs(doc["target_reexecuted"], False)
        self.assertIs(doc["worker_replayed"], False)

    def test_refresh_refuses_without_matching_approval(self):
        cases = [dict(approved=False), dict(raw_report_sha256="0" * 64),
                 dict(target_or_worker_replay_authorized=True), dict(reviewer=""),
                 dict(kind="other")]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                out = self.dir / "never.json"
                code, err = self.run_cli(self.raw_path, out, "--approval",
                                         self.approval(**overrides))
                self.assertEqual(code, 1)
                self.assertTrue(err)
                self.assertFalse(out.exists())
        self.assertEqual(self.raw_path.read_bytes(), self.raw)

    def test_refresh_never_overwrites(self):
        code, _ = self.run_cli(self.raw_path, self.raw_path, "--approval", self.approval())
        self.assertEqual(code, 1)
        existing = self.dir / "existing.json"
        existing.write_text("keep")
        code, _ = self.run_cli(self.raw_path, existing, "--approval", self.approval())
        self.assertEqual(code, 1)
        self.assertEqual(existing.read_text(), "keep")
        self.assertEqual(self.raw_path.read_bytes(), self.raw)

    def test_refresh_refuses_reports_not_marked_as_bookkeeping(self):
        report = json.loads(self.raw)
        report["metadata_check_count_is_not_independent_assertion_count"] = False
        raw = json.dumps(report).encode()
        with self.assertRaises(mcv.CounterViewError):
            mcv.refresh_report(raw)
        with self.assertRaises(mcv.CounterViewError):
            mcv.refresh_report(b'{"a":1,"a":2}')


if __name__ == "__main__":
    unittest.main()
