"""I keep the declared nominal record identity at return boundaries (#1153 and #1666).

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
CONTAINERS = HEADER + '''fn collect() -> array<library.Function> {
    return [(library.make), library.Function { value: 42 }]
}
shadow collect { assert (== (at (collect) 0).value 42) }
fn main() -> int {
    let values: array<library.Function> = [(library.make)]
    assert (== (at values 0).value 42)
    (println (at (collect) 1).value)
    return 0
}
shadow main { assert (== (main) 0) }
'''
BRANCHES = HEADER + '''fn choose(use_call: bool) -> library.Function {
    return (if use_call { (library.make) } else { library.Function { value: 41 } })
}
shadow choose {
    assert (== (choose true).value 42)
    assert (== (choose false).value 41)
}
fn main() -> int {
    (println (choose true).value)
    return 0
}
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

    def test_valid_imported_record_products_publish(self):
        with tempfile.TemporaryDirectory(prefix='return-identity-') as directory:
            root = Path(directory)
            (root / 'lib.nano').write_text(LIBRARY)
            source = root / 'main.nano'
            for case, program, expected in (
                ('scalar_returns', VALID, b'84\n'),
                ('imported_arrays', CONTAINERS, b'42\n'),
                ('if_expression', BRANCHES, b'42\n'),
            ):
                source.write_text(program)
                for name, producer, flags in PRODUCERS:
                    with self.subTest(case=case, producer=name):
                        output = root / f'{case}-{name}'
                        result = self.compile(producer, flags, source, output)
                        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr).decode(errors='replace'))
                        command = [output] if name == 'c' else [ROOT / 'bin/nano_vm', output]
                        run = run_captured(command, timeout=60, cwd=ROOT)
                        self.assertEqual(run.returncode, 0, (run.stdout + run.stderr).decode(errors='replace'))
                        self.assertEqual(run.stdout, expected)


if __name__ == '__main__':
    unittest.main()
