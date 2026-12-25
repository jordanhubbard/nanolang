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

Under #1835 I exercise both sibling import orders and root-owned records
beside same-named union and opaque declarations on those same routes.
I also use a C header to check an imported extern record beside an opaque
declaration in both import orders.

When `NANOLANG_SOURCE_COMPILER` names a NanoLang producer that writes NanoISA
for `<source> -o <output>` (for example a script running
`bin/nano_vm seed.nvm -- "$@" --emit-nvm`, where `seed.nvm` comes from
`bin/nano_virt src_nano/nanoc_v06.nano --emit-nvm`), I also run the valid
module through it on `nano_vm` and `nvm2c`, and require its refusals.

`NANOLANG_ORIGINAL_DECODER_ROOT` points to the translator checkout at
`d75f8c423e48e0d1a33e7b06060445695198ab6a`. I replay its original decoder
through both C producers. When the NanoLang producer is configured as well,
I verify its decoder module and execute it in NanoVM and through nvm2c.
"""
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_DECLARATIONS = '''pub struct PayloadTable { count: int, width: int }
pub fn make_table(count: int) -> PayloadTable { return PayloadTable { count: count, width: 4 } }
shadow make_table { assert (== (make_table 2).count 2) }
'''
PAYLOAD = 'module payload\n' + PAYLOAD_DECLARATIONS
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
UNION_DECLARATION = '''union PayloadTable { Pending {} Ready {} }
fn ready_count(state: PayloadTable) -> int {
    match state {
        Pending(_) => { return 0 }
        Ready(_) => { return 1 }
    }
}
shadow ready_count {
    assert (== (ready_count PayloadTable.Pending {}) 0)
    assert (== (ready_count PayloadTable.Ready {}) 1)
}
'''
UNION_MODULE = HEADER + UNION_DECLARATION + '''
pub fn decode(count: int) -> payload.PayloadTable {
    let ready: PayloadTable = PayloadTable.Ready {}
    assert (== (ready_count ready) 1)
    return (payload.make_table count)
}
''' + FORWARDING
OPAQUE_DECLARATION = '''opaque type PayloadTable
fn empty_handle() -> PayloadTable { return 0 }
shadow empty_handle { assert (== (empty_handle) 0) }
fn is_empty(ptr: PayloadTable) -> bool { return (== ptr 0) }
shadow is_empty { assert (is_empty (empty_handle)) }
'''
OPAQUE_MODULE = HEADER + OPAQUE_DECLARATION + '''
pub fn decode(count: int) -> payload.PayloadTable {
    assert (is_empty (empty_handle))
    return (payload.make_table count)
}
''' + FORWARDING
COLLIDING_MODULES = {
    'union': UNION_DECLARATION + '''pub fn check() -> bool {
    return (== (ready_count PayloadTable.Ready {}) 1)
}
shadow check { assert (check) }
''',
    'opaque': OPAQUE_DECLARATION + '''pub fn check() -> bool {
    return (is_empty (empty_handle))
}
shadow check { assert (check) }
''',
}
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
BYTE_CALL_MAIN = '''fn take(value: int) -> int { return (+ value 1) }
shadow take { assert (== (take 255) 256) }
fn main() -> int {
    let bytes: array<u8> = [255]
    (println (take (at bytes 0)))
    return 0
}
shadow main { assert (== (main) 0) }
'''
# Each refusal is runtime-correct, so only a nominal or visibility rule rejects it.
REFUSALS = {
    'distinct_return': ('pub fn decode(count: int) -> payload.PayloadTable { '
                        'return other.PayloadTable { count: count, width: 4 } }\n'
                        'shadow decode { assert (== (decode 3).count 3) }\n',
                        'I require the declared nominal record type at this return.'),
    'distinct_parameter': ('pub fn width(table: payload.PayloadTable) -> int { return table.width }\n'
                           'shadow width { assert (== (width (payload.make_table 1)) 4) }\n'
                           'pub fn wrong() -> int { let table: other.PayloadTable = (other.make_table 1) '
                           'return (width table) }\nshadow wrong { assert (== (wrong) 100) }\n',
                           'I require the declared nominal record argument.'),
    'distinct_container': ('pub fn tables() -> array<payload.PayloadTable> { '
                           'let out: array<payload.PayloadTable> = [other.PayloadTable { count: 1, width: 4 }] '
                           'return out }\nshadow tables { assert (== (array_length (tables)) 1) }\n',
                           'I require every record array element to retain its declared nominal identity.'),
}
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

    def test_local_union_and_opaque_keep_qualified_record_annotations(self):
        for kind, source in [('union', UNION_MODULE), ('opaque', OPAQUE_MODULE)]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix='declared-owner-') as name:
                work = Path(name)
                self.check_c_producer_routes(write(work, source, MAIN), work, EXPECTED)

    def test_record_collisions_across_module_load_orders(self):
        record_import = 'module "payload.nano" as payload\n'
        collision_import = 'module "collision.nano" as collision\n'
        orders = {
            'record first': (record_import + collision_import, 'payload.'),
            'collision first': (collision_import + record_import, 'payload.'),
            'root record': (collision_import + PAYLOAD_DECLARATIONS, ''),
        }
        for kind, collision in COLLIDING_MODULES.items():
            for order, (header, qualifier) in orders.items():
                with self.subTest(kind=kind, order=order), \
                        tempfile.TemporaryDirectory(prefix='record-collision-') as name:
                    work = Path(name)
                    (work / 'payload.nano').write_text(PAYLOAD)
                    (work / 'collision.nano').write_text(collision)
                    self.check_record_collision(work, header, qualifier)

    def test_extern_record_keeps_c_abi_beside_opaque_in_both_orders(self):
        imports = ['module "foreign/payload.nano" as payload\n', 'module "collision.nano" as collision\n']
        for order in (imports, imports[::-1]):
            with self.subTest(first=order[0].strip()), \
                    tempfile.TemporaryDirectory(prefix='extern-record-collision-') as name:
                work = Path(name)
                foreign = work / 'foreign'
                foreign.mkdir()
                (foreign / 'payload.nano').write_text(PAYLOAD.replace('pub struct', 'pub extern struct', 1))
                (foreign / 'payload.h').write_text(
                    '#pragma once\n#include <stdint.h>\n'
                    'typedef struct { int64_t count, width; } nl_PayloadTable;\n')
                (foreign / 'module.json').write_text(json.dumps({
                    'name': 'payload', 'headers': ['payload.h'], 'include_dirs': ['.'],
                }))
                (work / 'collision.nano').write_text(COLLIDING_MODULES['opaque'])
                self.check_record_collision(work, ''.join(order), 'payload.')

    def check_record_collision(self, work, header, qualifier):
        record = qualifier + 'PayloadTable'
        main = work / 'main.nano'
        main.write_text(header + f'''
fn decode(count: int) -> {record} {{ return ({qualifier}make_table count) }}
shadow decode {{ assert (== (decode 3).count 3) }}
fn width(table: {record}) -> int {{ return table.width }}
shadow width {{ assert (== (width (decode 1)) 4) }}
fn main() -> int {{
    assert (collision.check)
    let tables: array<{record}> = [(decode 6), (decode 7)]
    let last: {record} = (at tables 1)
    (println (+ (+ (at tables 0).count last.count) (width last)))
    return 0
}}
shadow main {{ assert (== (main) 0) }}
''')
        self.check_c_producer_routes(main, work, b'17\n')

    @unittest.skipUnless(os.environ.get('NANOLANG_ORIGINAL_DECODER_ROOT'), 'no pinned decoder named')
    def test_original_decoder_c_producer_routes(self):
        original = Path(os.environ['NANOLANG_ORIGINAL_DECODER_ROOT']).resolve()
        with tempfile.TemporaryDirectory(prefix='declared-owner-decoder-', dir=original) as name:
            work = Path(name)
            main = work / 'driver.nano'
            main.write_text(DECODER_MAIN)
            self.check_c_producer_routes(main, work, b'1\n')

    @unittest.skipUnless(os.environ.get('NANOLANG_ORIGINAL_DECODER_ROOT'), 'no pinned decoder named')
    @unittest.skipUnless(os.environ.get('NANOLANG_SOURCE_COMPILER'), 'no NanoLang producer named')
    def test_original_decoder_nanolang_producer_routes(self):
        original = Path(os.environ['NANOLANG_ORIGINAL_DECODER_ROOT']).resolve()
        producer = os.environ['NANOLANG_SOURCE_COMPILER']
        with tempfile.TemporaryDirectory(prefix='declared-owner-decoder-', dir=original) as name:
            work = Path(name)
            main = work / 'driver.nano'
            main.write_text(DECODER_MAIN)
            self.check_nanolang_producer_routes(producer, main, work, b'1\n')

    def check_nanolang_producer_routes(self, producer, main, work, expected):
        module = work / 'source-product.nvm'
        self.run_checked([producer, main, '-o', module], timeout=900)
        self.assertEqual(self.run_checked([ROOT / 'bin/nano_vm', module], timeout=60).stdout, expected)
        self.assertEqual(self.native_nvm(module, work), expected)

    @unittest.skipUnless(os.environ.get('NANOLANG_SOURCE_COMPILER'), 'no NanoLang producer named')
    def test_nanolang_producer_converts_byte_element_at_direct_call(self):
        producer = os.environ['NANOLANG_SOURCE_COMPILER']
        with tempfile.TemporaryDirectory(prefix='declared-owner-byte-call-') as name:
            work = Path(name)
            main = work / 'main.nano'
            main.write_text(BYTE_CALL_MAIN)
            self.check_nanolang_producer_routes(producer, main, work, b'256\n')

    def test_nominal_and_visibility_refusals_keep_prior_products(self):
        cases = [(key, HEADER + body, ROOT_MAIN, message) for key, (body, message) in REFUSALS.items()]
        cases.append(('private_record', PRIVATE_RECORD, ROOT_MAIN,
                      "E009 PRIVATE ACCESS: I cannot name private record 'other.HiddenTable'."))
        cases.append(('private_function', PRIVATE, PRIVATE_MAIN, "Function 'hidden' is private to module 'nvm2c_module'."))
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

    @unittest.skipUnless(os.environ.get('NANOLANG_SOURCE_COMPILER'), 'no NanoLang producer named')
    def test_nanolang_producer_routes(self):
        producer = os.environ['NANOLANG_SOURCE_COMPILER']
        with tempfile.TemporaryDirectory(prefix='declared-owner-nanolang-') as name:
            work = Path(name)
            self.check_nanolang_producer_routes(producer, write(work, MODULE, MAIN), work, EXPECTED)
        with tempfile.TemporaryDirectory(prefix='declared-owner-nanolang-enum-') as name:
            work = Path(name)
            self.check_nanolang_producer_routes(producer, write(work, ENUM_MODULE, MAIN), work, EXPECTED)
        for key, (body, _message) in REFUSALS.items():
            with self.subTest(case=key), tempfile.TemporaryDirectory(prefix='declared-owner-nanolang-') as name:
                work = Path(name)
                output = work / 'product.nvm'
                output.write_bytes(PRIOR)
                result = run_captured([producer, write(work, HEADER + body, ROOT_MAIN), '-o', output],
                                      timeout=900, cwd=ROOT)
                self.assertNotEqual(result.returncode, 0, msg=result.stdout + result.stderr)
                self.assertEqual(output.read_bytes(), PRIOR)


if __name__ == '__main__':
    unittest.main()
