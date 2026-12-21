"""I project fields of a module-qualified call result from its own record (#1259).

Before this, NanoVirt could not infer the record of `(module.fn)` and fell back
to the first record that contained the field name, so an earlier imported
`Decoy` record shifted the field index and BOOL_NOT/I64_EQ saw the wrong value.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

DECOY = '''pub struct Decoy { padding: bool, valid: bool, status: bool, inner: bool }
pub fn decoy() -> Decoy { return Decoy { padding: true, valid: false, status: false, inner: false } }
shadow decoy { assert (not (decoy).valid) }
'''
QUERY = '''pub struct Inner { flag: bool, count: int }
pub struct Query { valid: bool, value: int, inner: Inner }
pub struct Outcome { status: int, required: bool }
pub fn query() -> Query { return Query { valid: true, value: 42, inner: Inner { flag: true, count: 7 } } }
shadow query { assert (query).valid }
pub fn outcome(status: int) -> Outcome { return Outcome { status: status, required: true } }
shadow outcome { assert (== (outcome 3).status 3) }
'''
MAIN = '''import "decoy.nano" as decoy
import "query.nano" as query
fn invalid() -> bool { return (not (query.query).valid) }
shadow invalid { assert (not (invalid)) }
fn status_is(expected: int) -> bool { return (== (query.outcome expected).status expected) }
shadow status_is { assert (status_is 5) }
fn inner_count() -> int { return (query.query).inner.count }
shadow inner_count { assert (== (inner_count) 7) }
fn main() -> int {
  if (invalid) { return 1 } else {}
  if (not (status_is 9)) { return 2 } else {}
  if (not (query.query).inner.flag) { return 3 } else {}
  if (!= (inner_count) 7) { return 4 } else {}
  if (!= (query.query).value 42) { return 5 } else {}
  return 0
}
shadow main { assert (== (main) 0) }
'''


class QualifiedCallProjection(unittest.TestCase):
    def test_decoy_record_does_not_shift_qualified_projection(self):
        work = Path(tempfile.mkdtemp(prefix='nano-qualified-projection-'))
        print('I retain qualified-projection evidence at', work, flush=True)
        (work / 'decoy.nano').write_text(DECOY)
        (work / 'query.nano').write_text(QUERY)
        (work / 'main.nano').write_text(MAIN)
        module = work / 'main.nvm'
        for args in ([ROOT / 'bin/nano_virt', 'main.nano', '--emit-nvm', '-o', module],
                     [ROOT / 'bin/nano_vm', '--verify-only', module],
                     [ROOT / 'bin/nano_vm', module]):
            result = subprocess.run(list(map(str, args)), cwd=work, text=True,
                                    capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0,
                             str(args) + '\n' + result.stdout + result.stderr)
            self.assertNotIn('requires a', result.stderr)


if __name__ == '__main__':
    unittest.main()
