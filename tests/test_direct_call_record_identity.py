"""#1146: I keep the declared nominal record identity on direct-call arguments.

A distinct same-named record passed to an imported forwarding function used to
pass the C checker, which compared only the TYPE_STRUCT category. The C seed
then failed in the C compiler on generated code, and `nano_virt` published a
module. I refuse before any C or NanoISA artifact is written, and I keep
accepted imported forwarding, lexical-owner records, anonymous literals,
opaque null and generic calls working. I give every continuing `cond` arm
the declared record context and check their joined identity.

When `NANOLANG_SOURCE_COMPILER` names a NanoLang producer that writes NanoISA
for `<source> -o <output>` (for example a script running
`bin/nano_vm seed.nvm -- "$@" --emit-nvm`, where `seed.nvm` comes from
`bin/nano_virt src_nano/nanoc_v06.nano --emit-nvm`), I also require it to
refuse the same wrong arguments before publication and run the valid control.
"""
import os
from pathlib import Path
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
LEFT = 'module left_owner\npub struct Record { value: int }\n'
RIGHT = 'module right_owner\npub struct Record { value: int }\n'
BRIDGE = ('module declared_bridge\nmodule "left.nano" as p\n'
          'pub fn forward(value: p.Record) -> p.Record { return value }\n'
          'shadow forward { assert (== (forward p.Record { value: 7 }).value 7) }\n')
HEADER = ('module "left.nano" as l\nmodule "right.nano" as r\nmodule "bridge.nano" as b\n'
          'struct Record { value: int }\n'
          'fn take_left(value: l.Record) -> int { return value.value }\n'
          'shadow take_left { assert (== (take_left l.Record { value: 3 }) 3) }\n'
          'fn take_own(value: Record) -> int { return value.value }\n'
          'shadow take_own { assert (== (take_own Record { value: 4 }) 4) }\n')
# Every refusal is runtime-correct, so only the nominal check can reject it.
REFUSALS = {
    'imported_forwarding': 'let other: r.Record = r.Record { value: 9 } assert (== (b.forward other).value 9)',
    'imported_forwarding_literal': 'assert (== (b.forward r.Record { value: 9 }).value 9)',
    'local_to_imported': 'let own: Record = Record { value: 9 } assert (== (take_left own) 9)',
    'local_literal_to_imported': 'assert (== (take_left Record { value: 9 }) 9)',
    'imported_to_local': 'let left: l.Record = l.Record { value: 9 } assert (== (take_own left) 9)',
    'sibling_import': 'let other: r.Record = r.Record { value: 9 } assert (== (take_left other) 9)',
}
CONDITIONAL_REFUSALS = {
    'distinct_clause': ('let other: r.Record = r.Record { value: 9 } '
                        'assert (== (b.forward (cond (true l.Record { value: 9 }) (false other) '
                        '(else l.Record { value: 9 }))).value 9)'),
    'distinct_else': ('let other: r.Record = r.Record { value: 9 } '
                      'assert (== (b.forward (cond (true l.Record { value: 9 }) (else other))).value 9)'),
}
TAIL = ' return 0 }\nshadow main { assert (== (main) 0) }\n'
VALID = HEADER + '''opaque type Handle
fn handle_value(token: Handle) -> int { return 5 }
shadow handle_value { assert (== (handle_value 0) 5) }
fn same(value: T) -> T { return value }
shadow same { assert (== (same 2) 2) }
fn main() -> int {
    let value: l.Record = l.Record { value: 7 }
    let own: Record = Record { value: 8 }
    let forwarded: l.Record = (b.forward value)
    let generic: l.Record = (same value)
    let records: int = (+ forwarded.value (take_left value))
    let locals: int = (+ (take_own own) (take_own { value: 1 }))
    let others: int = (+ (handle_value 0) generic.value)
    (println (+ (+ records locals) others))
    return 0
}
shadow main { assert (== (main) 0) }
'''
# The NanoLang parser has no anonymous record literal; I keep the same total.
VALID_NAMED = VALID.replace('(take_own { value: 1 })', '(take_own Record { value: 1 })')
VALID_CONDITIONAL = HEADER + '''fn main() -> int {
    let value: l.Record = l.Record { value: 7 }
    let forwarded: l.Record = (b.forward (cond (false l.Record { value: 99 }) (else value)))
    let own: Record = Record { value: 8 }
    let locals: int = (take_own (cond (true own) (else Record { value: 99 })))
    let anonymous: int = (take_own (cond (true { value: 20 }) (else Record { value: 99 })))
    (println (+ (+ forwarded.value locals) anonymous))
    return 0
}
shadow main { assert (== (main) 0) }
'''
PRODUCERS = [('c', ROOT / 'bin/nanoc_c', []), ('vm', ROOT / 'bin/nano_virt', ['--emit-nvm'])]
PRIOR = b'I retain this prior product.\0'


def write_modules(root):
    (root / 'left.nano').write_text(LEFT)
    (root / 'right.nano').write_text(RIGHT)
    (root / 'bridge.nano').write_text(BRIDGE)


class DirectCallRecordIdentity(unittest.TestCase):
    def compile(self, producer, flags, source, output):
        return run_captured([producer, source, *flags, '-o', output], build=True, timeout=600, cwd=ROOT)

    def refuse(self, producers, expected, cases=REFUSALS):
        with tempfile.TemporaryDirectory(prefix='call-identity-') as directory:
            root = Path(directory)
            write_modules(root)
            source, output = root / 'main.nano', root / 'prior'
            for case, body in cases.items():
                source.write_text(HEADER + 'fn main() -> int { ' + body + TAIL)
                for name, producer, flags in producers:
                    with self.subTest(case=case, producer=name):
                        output.write_bytes(PRIOR)
                        result = self.compile(producer, flags, source, output)
                        text = (result.stdout + result.stderr).decode(errors='replace')
                        self.assertNotEqual(result.returncode, 0, text)
                        self.assertEqual(output.read_bytes(), PRIOR, text)
                        self.assertNotIn('C compilation failed', text)
                        self.assertNotIn('incompatible type for argument', text)
                        self.assertIn(expected, text)

    def test_distinct_record_arguments_refuse_before_publication(self):
        self.refuse(PRODUCERS, 'I require the declared nominal record argument')

    def test_distinct_record_cond_arms_refuse_before_publication(self):
        self.refuse(PRODUCERS, 'I require the declared nominal record argument', CONDITIONAL_REFUSALS)

    @unittest.skipUnless(os.environ.get('NANOLANG_SOURCE_COMPILER'), 'NANOLANG_SOURCE_COMPILER is not set')
    def test_nanolang_producer_refuses_before_publication(self):
        producer = Path(os.environ['NANOLANG_SOURCE_COMPILER'])
        # The NanoLang checker names both canonical module records in its E0010 diagnostic.
        self.refuse([('nanolang', producer, [])], '_type_Record, got __nano_module_')
        self.accept(producer, [], VALID_NAMED)

    def accept(self, producer, flags, valid=VALID):
        with tempfile.TemporaryDirectory(prefix='call-identity-') as directory:
            root = Path(directory)
            write_modules(root)
            source, module = root / 'main.nano', root / 'main.nvm'
            source.write_text(valid)
            result = self.compile(producer, flags, source, module)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr).decode(errors='replace'))
            run = run_captured([ROOT / 'bin/nano_vm', module], timeout=60, cwd=ROOT)
            self.assertEqual((run.returncode, run.stdout.decode()), (0, '35\n'))

    def accept_c_routes(self, valid):
        with self.subTest(producer='c'), tempfile.TemporaryDirectory(prefix='call-identity-') as directory:
            root = Path(directory)
            write_modules(root)
            source, native = root / 'main.nano', root / 'main'
            source.write_text(valid)
            result = self.compile(ROOT / 'bin/nanoc_c', [], source, native)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr).decode(errors='replace'))
            run = run_captured([native], timeout=60, cwd=root)
            self.assertEqual((run.returncode, run.stdout.decode()), (0, '35\n'))
        with self.subTest(producer='vm'):
            self.accept(ROOT / 'bin/nano_virt', ['--emit-nvm'], valid)

    def test_accepted_forwarding_and_adjacent_controls_execute(self):
        self.accept_c_routes(VALID)

    def test_same_record_cond_arguments_execute(self):
        self.accept_c_routes(VALID_CONDITIONAL)


if __name__ == '__main__':
    unittest.main()
