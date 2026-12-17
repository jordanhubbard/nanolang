"""#1153: I keep the declared nominal record identity at return boundaries.

A function declared to return `library.Function` must not return the caller's
same-shaped `Function`. I refuse before any C or NanoISA artifact is written,
and I keep valid imported, anonymous, local and opaque-null returns working.
"""
from pathlib import Path
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = '''module witness_library
pub struct Function { value: int }
pub fn make() -> Function { return Function { value: 42 } }
shadow make { assert (== (make).value 42) }
'''
HEADER = 'module witness_caller\nmodule "lib.nano" as library\nstruct Function { value: int }\n'
REFUSALS = {
    'literal': 'fn wrong() -> library.Function { return Function { value: 42 } } shadow wrong { assert true }',
    'local': 'fn wrong() -> library.Function { let value: Function = Function { value: 42 } return value } shadow wrong { assert true }',
    'forwarded_call': 'fn other() -> Function { return Function { value: 42 } } shadow other { assert true } '
                      'fn wrong() -> library.Function { return (other) } shadow wrong { assert true }',
    'if_arm': 'fn wrong(flag: bool) -> library.Function { return (if flag { (library.make) } else { Function { value: 42 } }) } '
              'shadow wrong { assert true }',
    'cond_arm': 'fn wrong(flag: bool) -> library.Function { return (cond (flag (library.make)) (else Function { value: 42 })) } '
                'shadow wrong { assert true }',
    'reverse_owner': 'fn wrong() -> Function { return (library.make) } shadow wrong { assert true }',
}
TAIL = '\nfn main() -> int { return 0 }\nshadow main { assert (== (main) 0) }\n'
VALID = '''module witness_caller
module "lib.nano" as library
pub struct Function { other: int, marker: int }
opaque type Handle
fn literal() -> library.Function { return library.Function { value: 42 } }
shadow literal { assert (== (literal).value 42) }
fn forwarded() -> library.Function { return (library.make) }
shadow forwarded { assert (== (forwarded).value 42) }
fn anonymous() -> library.Function { return { value: 42 } }
shadow anonymous { assert (== (anonymous).value 42) }
fn local() -> library.Function { let value: library.Function = (library.make) return value }
shadow local { assert (== (local).value 42) }
fn own() -> Function { return Function { other: 1, marker: 2 } }
shadow own { assert (== (own).marker 2) }
fn nothing() -> Handle { return 0 }
fn many() -> array<Function> { return [(own), Function { other: 3, marker: 4 }] }
shadow many { assert (== (at (many) 1).marker 4) }
fn items() -> List<int> { let values: List<int> = (list_int_new) (list_int_push values 42) return values }
shadow items { assert (== (list_int_get (items) 0) 42) }
fn main() -> int { (println (+ (+ (literal).value (forwarded).value) (- (local).value (anonymous).value))) return 0 }
shadow main { assert (== (main) 0) }
'''
PRODUCERS = [('c', 'bin/nanoc_c', []), ('vm', 'bin/nano_virt', ['--emit-nvm'])]
PRIOR = b'prior artifact\0'


class ReturnRecordIdentity(unittest.TestCase):
    def compile(self, producer, flags, source, output):
        return run_captured([ROOT / producer, source, *flags, '-o', output], build=True, timeout=120, cwd=ROOT)

    def test_distinct_record_returns_refuse_before_publication(self):
        with tempfile.TemporaryDirectory(prefix='return-identity-') as directory:
            root = Path(directory)
            (root / 'lib.nano').write_text(LIBRARY)
            source, output = root / 'main.nano', root / 'prior'
            for case, snippet in REFUSALS.items():
                source.write_text(HEADER + snippet + TAIL)
                for name, producer, flags in PRODUCERS:
                    with self.subTest(case=case, producer=name):
                        output.write_bytes(PRIOR)
                        result = self.compile(producer, flags, source, output)
                        text = (result.stdout + result.stderr).decode(errors='replace')
                        self.assertNotEqual(result.returncode, 0, text)
                        self.assertEqual(output.read_bytes(), PRIOR)
                        self.assertIn('declared nominal record type at this return', text)
                        self.assertNotIn('C compilation failed', text)

    def test_valid_imported_anonymous_array_list_and_opaque_returns_publish(self):
        with tempfile.TemporaryDirectory(prefix='return-identity-') as directory:
            root = Path(directory)
            (root / 'lib.nano').write_text(LIBRARY)
            source, output = root / 'main.nano', root / 'main.nvm'
            source.write_text(VALID)
            result = self.compile('bin/nano_virt', ['--emit-nvm'], source, output)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr).decode(errors='replace'))
            run = run_captured([ROOT / 'bin/nano_vm', output], timeout=60, cwd=ROOT)
            self.assertEqual(run.returncode, 0)
            self.assertEqual(run.stdout.decode(), '84\n')


if __name__ == '__main__':
    unittest.main()
