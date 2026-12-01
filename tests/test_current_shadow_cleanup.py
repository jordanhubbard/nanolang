"""I keep failed observations distinct from completed original-deadline controls."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import ci_current_shadow_cleanup as observer


def trace(*, journal=False, complete=True):
    names = ['dispatch-start', 'report-start', 'report-returned', 'cleanup-start',
             'cleanup-index-done', 'cleanup-arrays-done', 'cleanup-bindings-done']
    if journal:
        names += ['cleanup-journal-start', 'cleanup-journal-progress',
                  'cleanup-journal-retire-done', 'cleanup-journal-free-done']
    names += ['cleanup-end', 'dispatch-returned', 'completion-written']
    if not complete:
        names = ['dispatch-start']
    rows = [{'event': 'cseed-shadow-phase', 'phase': name, 'pid': 22,
             'clock_ok': True, 'monotonic_seconds': 1,
             'monotonic_nanoseconds': (i + 1) * 10, 'value': 0}
            for i, name in enumerate(names)]
    if journal and complete:
        position = next(i for i, row in enumerate(rows)
                        if row['phase'] == 'cleanup-journal-start') + 1
        rows.insert(position, {'event': 'cseed-cleanup-gc', 'pid': 22,
                               'num_objects': 3, 'current_usage': 91})
    rows.append({'event': 'cseed-shadow-phase', 'phase': 'supervisor-status',
                 'pid': 11, 'child_pid': 22, 'clock_ok': True,
                 'monotonic_seconds': 1, 'monotonic_nanoseconds': 1000,
                 'parent_start_clock_ok': True, 'parent_start_seconds': 1,
                 'parent_start_nanoseconds': 0, 'reaped': True,
                 'deadline_seconds': 10, 'completed': complete,
                 'parent_timeout': not complete,
                 'exit_code': 0 if complete else -1, 'signal': 0 if complete else 9})
    return rows


class ObservationReader(unittest.TestCase):
    def read(self, rows, *, calibration=False, suffix=''):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'stderr'
            path.write_text(''.join(json.dumps(r, separators=(',', ':')) + '\n'
                                    for r in rows) + suffix)
            return observer.phase_readback(path, 11, calibration=calibration)

    def test_complete_cleanup_and_gc_counter(self):
        result = self.read(trace(journal=True), calibration=True)
        self.assertEqual(result['gc_rows'][0]['num_objects'], 3)
        self.assertEqual(result['phases'][-1]['phase'], 'completion-written')
        self.assertFalse(result['whole_release'])

    def test_partial_failure_has_no_cleanup_interval(self):
        result = self.read(trace(complete=False))
        self.assertEqual(result['consecutive_observed_intervals_seconds'], [])
        self.assertEqual(result['gc_rows'], [])
        self.assertFalse(result['supervisor']['completed'])
        with self.assertRaises(AssertionError):
            self.read(trace(complete=False), calibration=True)

    def test_child_can_emit_before_parent_starts_timer(self):
        rows = trace()
        rows[-1]['parent_start_nanoseconds'] = 30
        result = self.read(rows, calibration=True)
        self.assertAlmostEqual(result['dispatch_minus_parent_start_seconds'], -20e-9)

    def test_wrong_child_and_clock_refused(self):
        for label in ('child', 'clock'):
            with self.subTest(label=label):
                rows = trace()
                if label == 'child':
                    rows[-1]['child_pid'] = 23
                else:
                    rows[0]['clock_ok'] = False
                with self.assertRaises(AssertionError):
                    self.read(rows, calibration=True)

    def test_missing_cleanup_and_bad_order_refused(self):
        rows = trace()
        without_end = [r for r in rows if r.get('phase') != 'cleanup-end']
        with self.assertRaises(AssertionError):
            self.read(without_end, calibration=True)
        rows[1]['phase'], rows[2]['phase'] = rows[2]['phase'], rows[1]['phase']
        with self.assertRaises(AssertionError):
            self.read(rows, calibration=True)

    def test_wrong_gc_identity_duplicate_and_negative_refused(self):
        for label in ('child', 'duplicate', 'negative', 'after-retirement'):
            with self.subTest(label=label):
                rows = trace(journal=True)
                gc_row = next(r for r in rows if r['event'] == 'cseed-cleanup-gc')
                if label == 'child':
                    gc_row['pid'] = 23
                elif label == 'duplicate':
                    rows.insert(-1, copy.deepcopy(gc_row))
                elif label == 'negative':
                    gc_row['num_objects'] = -1
                else:
                    rows.remove(gc_row)
                    rows.insert(-1, gc_row)
                with self.assertRaises(AssertionError):
                    self.read(rows, calibration=True)

    def test_truncated_event_refused(self):
        with self.assertRaises(AssertionError):
            self.read(trace(), calibration=True, suffix='{"event":"cseed-shadow-phase"')


class SourceEquivalence(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ('src/env.c', 'src/main.c', 'src/eval/value_journal.inc'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / name).read_bytes())
        self.env = (self.root / 'src/env.c').read_text()
        self.journal = (self.root / 'src/eval/value_journal.inc').read_text()

    def test_actual_generator_preserves_ordinary_cleanup(self):
        proof = observer.instrument(self.root)
        self.assertTrue(proof['journal_include_unchanged'])
        self.assertTrue(proof['no_constructor_wrapper_or_census'])
        self.assertEqual(len(proof['ordinary_and_normalized_clone_source_sha256']), 3)
        self.assertEqual(observer.phases.hashes(self.root, observer.CHANGED),
                         observer.EXPECTED_DERIVATIVE)

    def test_changed_destructor_call_refused(self):
        observer.instrument(self.root)
        env = (self.root / 'src/env.c').read_text()
        clone = observer.function_source(env, 'observer_journal_clear')
        wrong = clone.replace('journal_retire_entry(env, handle);',
                              'journal_retire_entry(NULL, handle);', 1)
        self.assertNotEqual(wrong, clone)
        with self.assertRaises(AssertionError):
            observer.audit_clones(self.env, self.journal,
                                  env.replace(clone, wrong, 1), self.journal)


if __name__ == '__main__':
    unittest.main()
