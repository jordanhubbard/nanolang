"""#1145: I bind nominal annotations in the declared module namespace.

A file `module.nano` that declares `module nvm2c_module` and returns an
imported `payload.PayloadTable` used to pass the checker, and then fail native
object publication with invalid C (`nl_payload.PayloadTable
nvm2c_module__decode(...)`). The import loader registered the alias under the
declared owner, but `bind_nominal_records` resolved qualified annotations
under the inferred filename owner (`module`), so the alias stayed unbound.

I execute forwarded return, parameter and container controls, beside a
same-named distinct imported record, through the C native seed and through
NanoISA (`nano_virt --emit-nvm`) on `nano_vm` and on `nvm2c` native code. I
keep nominal and visibility refusals before publication.

`NANOLANG_ORIGINAL_DECODER_ROOT` points to the translator checkout at
`d75f8c423e48e0d1a33e7b06060445695198ab6a`. I replay its original decoder
through both C producers.
"""
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = '''module payload
pub struct PayloadTable { count: int, width: int }
pub fn make_table(count: int) -> PayloadTable { return PayloadTable { count: count, width: 4 } }
shadow make_table { assert (== (make_table 2).count 2) }
'''
# A distinct owner declares the same record name and shape.
OTHER = '''module other_payload
pub struct PayloadTable { count: int, width: int }
struct HiddenTable { count: int }
pub fn make_table(count: int) -> PayloadTable { return PayloadTable { count: count, width: 100 } }
shadow make_table { assert (== (make_table 2).width 100) }
'''
# The file name infers owner `module`; the declaration says `nvm2c_module`.
HEADER = ('module nvm2c_module\nmodule "payload.nano" as payload\n'
          'module "other.nano" as other\n')
FORWARDING = '''shadow decode { assert (== (decode 3).count 3) }
pub fn forward(table: payload.PayloadTable) -> payload.PayloadTable { return table }
shadow forward { assert (== (forward (decode 2)).count 2) }
pub fn width(table: payload.PayloadTable) -> int {
    let imported: payload.PayloadTable = table
    return imported.width
}
shadow width { assert (== (width (payload.make_table 1)) 4) }
pub fn tables(count: int) -> array<payload.PayloadTable> {
    let mut out: array<payload.PayloadTable> = []
    set out (array_push out (decode count))
    set out (array_push out (forward (decode (+ count 1))))
    return out
}
shadow tables { assert (== (array_length (tables 1)) 2) }
pub fn foreign(count: int) -> other.PayloadTable { return (other.make_table count) }
shadow foreign { assert (== (foreign 1).width 100) }
'''
MODULE = HEADER + '''struct PayloadTable { local_count: int }
pub fn decode(count: int) -> payload.PayloadTable {
    let local: PayloadTable = PayloadTable { local_count: count }
    return (payload.make_table local.local_count)
}
''' + FORWARDING
ENUM_MODULE = HEADER + '''enum PayloadTable { Pending, Ready }
fn ready_count(state: PayloadTable) -> int {
    if (== state PayloadTable.Ready) { return 1 }
    return 0
}
shadow ready_count {
    assert (== (ready_count PayloadTable.Pending) 0)
    assert (== (ready_count PayloadTable.Ready) 1)
}
pub fn decode(count: int) -> payload.PayloadTable {
    let ready: int = (ready_count PayloadTable.Ready)
    return (payload.make_table (- (+ count ready) 1))
}
''' + FORWARDING
MAIN = '''module "module.nano" as m
module "payload.nano" as payload
module "other.nano" as other
fn main() -> int {
    let table: payload.PayloadTable = (m.decode 5)
    let forwarded: payload.PayloadTable = (m.forward table)
    let all: array<payload.PayloadTable> = (m.tables 6)
    let last: payload.PayloadTable = (at all 1)
    let distinct: other.PayloadTable = (m.foreign 1)
    (println (+ (+ (+ forwarded.count (m.width table)) (+ (at all 0).count last.count)) distinct.width))
    return 0
}
shadow main { assert (== (main) 0) }
'''
EXPECTED = b'122\n'  # 5 + 4 + 6 + 7 + 100
DECODER_MAIN = '''module "src_nano/nvm2c/module.nano" as decoder
fn main() -> int {
    let view: decoder.ModuleView = (decoder.decode_core [])
    let payload = (decoder.table view 0)
    (println (+ view.status payload.status))
    return 0
}
shadow main { assert (== (main) 0) }
'''
DISTINCT_ARRAY = HEADER + (
    'pub fn tables() -> array<payload.PayloadTable> { '
    'let out: array<payload.PayloadTable> = [other.PayloadTable { count: 1, width: 4 }] '
    'return out }\nshadow tables { assert (== (array_length (tables)) 1) }\n'
)
PRIVATE_RECORD = HEADER + (
    'pub fn leak(table: other.HiddenTable) -> other.HiddenTable { return table }\n'
    'shadow leak { assert true }\n'
)
PRIVATE = HEADER + 'fn hidden() -> int { return 1 }\nshadow hidden { assert (== (hidden) 1) }\n'
PRIVATE_MAIN = 'module "module.nano" as m\nfn main() -> int { (println (m.hidden)) return 0 }\nshadow main { assert (== (main) 0) }\n'
ROOT_MAIN = 'module "module.nano" as m\nfn main() -> int { return 0 }\nshadow main { assert (== (main) 0) }\n'
PRIOR = b'I retain this prior product.\0'
PRODUCERS = [('c', ROOT / 'bin/nanoc_c', []), ('vm', ROOT / 'bin/nano_virt', ['--emit-nvm'])]


def write(directory, module, main):
    (directory / 'payload.nano').write_text(PAYLOAD)
    (directory / 'other.nano').write_text(OTHER)
    (directory / 'module.nano').write_text(module)
    (directory / 'main.nano').write_text(main)
    return directory / 'main.nano'


class DeclaredModuleAnnotationOwner(unittest.TestCase):
    def run_checked(self, command, *, cwd=ROOT, **options):
        result = run_captured(command, cwd=cwd, **options)
        self.assertEqual(result.returncode, 0, msg=(command, result.stdout, result.stderr))
        return result

    def native_nvm(self, module, work):
        """I translate verified NanoISA with nvm2c and run the native product."""
        self.run_checked([ROOT / 'bin/nano_vm', '--verify-only', module], timeout=60)
        source = work / (module.stem + '.c')
        self.run_checked([ROOT / 'bin/nvm2c', module, '-o', source], timeout=120)
        binary = work / (module.stem + '-native')
        flags = ['-ldl', '-rdynamic'] if sys.platform.startswith('linux') else []
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc'))
        self.run_checked([*cc, '-std=c11', '-O1', source, ROOT / 'bin/nano_aot_runtime.o',
                          '-lm', *flags, '-o', binary], timeout=300)
        return self.run_checked([binary], timeout=60).stdout

    def check_c_producer_routes(self, main, work, expected):
        native = work / 'main-c'
        result = self.run_checked([ROOT / 'bin/nanoc_c', main, '-o', native], cwd=work,
                                  build=True, timeout=600)
        self.assertNotIn(b'nl_payload.', result.stderr)
        self.assertEqual(self.run_checked([native], timeout=60).stdout, expected)
        module = work / 'main.nvm'
        self.run_checked([ROOT / 'bin/nano_virt', main, '--emit-nvm', '-o', module], timeout=600)
        self.assertEqual(self.run_checked([ROOT / 'bin/nano_vm', module], timeout=60).stdout, expected)
        self.assertEqual(self.native_nvm(module, work), expected)

    def test_declared_owner_publishes_imported_annotations_on_every_route(self):
        with tempfile.TemporaryDirectory(prefix='declared-owner-') as name:
            work = Path(name)
            self.check_c_producer_routes(write(work, MODULE, MAIN), work, EXPECTED)

    def test_local_enum_keeps_qualified_record_annotations(self):
        with tempfile.TemporaryDirectory(prefix='declared-owner-enum-') as name:
            work = Path(name)
            self.check_c_producer_routes(write(work, ENUM_MODULE, MAIN), work, EXPECTED)

    @unittest.skipUnless(os.environ.get('NANOLANG_ORIGINAL_DECODER_ROOT'), 'no pinned decoder named')
    def test_original_decoder_c_producer_routes(self):
        original = Path(os.environ['NANOLANG_ORIGINAL_DECODER_ROOT']).resolve()
        with tempfile.TemporaryDirectory(prefix='declared-owner-decoder-', dir=original) as name:
            work = Path(name)
            main = work / 'driver.nano'
            main.write_text(DECODER_MAIN)
            self.check_c_producer_routes(main, work, b'1\n')

    def test_nominal_and_visibility_refusals_keep_prior_products(self):
        cases = [
            ('distinct_array', DISTINCT_ARRAY, ROOT_MAIN, 'I require the declared nominal record type for this array.'),
            ('private_annotation', PRIVATE_RECORD, ROOT_MAIN, "E009 PRIVATE ACCESS: I cannot name private record 'other.HiddenTable'."),
            ('private_function', PRIVATE, PRIVATE_MAIN, "Function 'hidden' is private to module 'nvm2c_module'."),
        ]
        for key, module, main_source, message in cases:
            for producer_name, producer, flags in PRODUCERS:
                with self.subTest(case=key, producer=producer_name), \
                        tempfile.TemporaryDirectory(prefix='declared-owner-refuse-') as name:
                    work = Path(name)
                    main = write(work, module, main_source)
                    output = work / 'product'
                    output.write_bytes(PRIOR)
                    result = run_captured([producer, main, *flags, '-o', output], build=True,
                                          timeout=600, cwd=ROOT)
                    text = result.stdout + result.stderr
                    self.assertNotEqual(result.returncode, 0, msg=text)
                    self.assertIn(message.encode(), text)
                    self.assertNotIn(b'C compilation failed', text)
                    self.assertNotIn(b'nl_payload.', text)
                    self.assertEqual(output.read_bytes(), PRIOR)


if __name__ == '__main__':
    unittest.main()
