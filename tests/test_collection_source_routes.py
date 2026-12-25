"""I qualify the standard collection wrappers through both NanoISA producers."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bin'
ADVANCED = ROOT / 'tests/test_hashmap_set_advanced.nano'
FIXTURE_SHA = '37391f22f0c564b0fae9e39b5aa3118abf87cdc1652dedb5ec668b5200ef41c9'
IMPORTS = '''from "std/collections/hashmap.nano" import HashMap, map_new, map_put, map_get, map_has, map_size, map_keys, map_values, map_remove, map_clear, map_free
from "std/collections/set.nano" import Set, set_new, set_add, set_has, set_size, set_values, set_remove, set_clear, set_free
'''
SIGNATURES = {
    'nl_hm_new': 'opaque', 'nl_hm_put': 'void opaque string string',
    'nl_hm_has': 'bool opaque string', 'nl_hm_get': 'string opaque string',
    'nl_hm_size': 'int opaque', 'nl_hm_keys': 'array opaque', 'nl_hm_values': 'array opaque',
    'nl_hm_remove': 'void opaque string', 'nl_hm_clear': 'void opaque', 'nl_hm_free': 'void opaque',
    'nl_set_new': 'opaque', 'nl_set_add': 'void opaque string', 'nl_set_has': 'bool opaque string',
    'nl_set_size': 'int opaque', 'nl_set_values': 'array opaque', 'nl_set_remove': 'void opaque string',
    'nl_set_clear': 'void opaque', 'nl_set_free': 'void opaque',
}
PRIOR = b'I preserve my prior collection product.\n'


class CollectionSourceRoutes(unittest.TestCase):
    def setUp(self):
        output = ROOT / '.test_output/collection-source-routes'
        output.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix=self._testMethodName + '-', dir=output))
        module = os.environ.get('NANOLANG_TRANSLATOR_SOURCE_MODULE', BIN / 'nanoc_seed.nvm')
        self.producers = {'c': [BIN / 'nano_virt'], 'pure': [BIN / 'nano_vm', module, '--']}
        self.number = 0

    def command(self, argv, *, accepted=True, build=False):
        self.number += 1
        label = self.work / f'{self.number:03d}'
        argv = list(map(str, argv))
        result = run_captured(argv, cwd=ROOT, text=True, timeout=30, build=build)
        label.with_suffix('.stdout').write_text(result.stdout)
        label.with_suffix('.stderr').write_text(result.stderr)
        label.with_suffix('.json').write_text(json.dumps(dict(argv=argv, status=result.returncode)) + '\n')
        details = result.stdout + result.stderr
        if accepted:
            self.assertEqual(result.returncode, 0, details)
        else:
            self.assertGreater(result.returncode, 0, details)
        return result

    def source(self, name, text):
        source = self.work / (name + '.nano')
        source.write_text(text)
        return source

    def compile(self, command, source, product, *, accepted=True):
        return self.command([*command, source, '--emit-nvm', '-o', product],
                            accepted=accepted, build=True)

    def execute(self, product):
        generated = product.with_suffix('.c')
        native = product.with_suffix('.native')
        self.command([BIN / 'nano_vm', '--verify-only', product])
        self.command([BIN / 'nano_vm', product])
        self.command([BIN / 'nvm2c', product, '-o', generated], build=True)
        cc = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'clang'))
        self.command([*cc, '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                      '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                      generated, BIN / 'nano_aot_runtime.o', '-lm', *native_link_flags(),
                      *(['-Wl,--export-dynamic', '-ldl'] if sys.platform.startswith('linux') else []),
                      '-o', native], build=True)
        self.command([native])
        for path in (product, generated, native):
            path.with_name(path.name + '.sha256').write_text(
                f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n')

    def assemble(self, assembly, text):
        product = assembly.with_suffix('.nvm')
        assembly.write_text(text)
        self.command([BIN / 'nanoisa', 'asm', assembly, '-o', product])
        return product

    def exercise(self, source):
        for label, command in self.producers.items():
            with self.subTest(source=source.name, producer=label):
                product = self.work / (label + '.nvm')
                self.compile(command, source, product)
                self.execute(product)

    def test_original_complete_advanced_source(self):
        self.assertEqual(hashlib.sha256(ADVANCED.read_bytes()).hexdigest(), FIXTURE_SHA)
        self.exercise(ADVANCED)

    def test_original_advanced_shadow_as_active_main(self):
        imports, rest = ADVANCED.read_text().split('fn main() -> int { return 0 }', 1)
        body = rest.lstrip().removeprefix('shadow main {').rstrip()
        self.assertTrue(rest.lstrip().startswith('shadow main {') and body.endswith('}'))
        self.exercise(self.source('advanced-active', imports + 'fn main() -> int {' + body[:-1]
                                  + '    return 0\n}\nshadow main { assert (== (main) 0) }\n'))

    def test_alias_retirement_snapshot_lifetimes_and_artifact_signatures(self):
        source = self.source('lifetime', IMPORTS + '''
struct Both { mapping: HashMap, members: Set }

fn copy(value: Both) -> Both { return value }
shadow copy {
    let hm: HashMap = (map_new)
    let st: Set = (set_new)
    let wrapped: Both = (copy Both { mapping: hm, members: st })
    assert (== (map_size wrapped.mapping) 0)
    assert (== (set_size wrapped.members) 0)
    (map_free hm)
    (set_free st)
}

fn main() -> int {
    let hm: HashMap = (map_new)
    let st: Set = (set_new)
    let initial: Both = Both { mapping: hm, members: st }
    let copies: array<Both> = [initial, (copy initial)]
    let alias: Both = (at copies 1)
    let mapping: HashMap = (map_put alias.mapping "key" "value")
    let members: Set = (set_add alias.members "member")
    assert (map_has hm "key")
    assert (set_has st "member")
    let keys: array<string> = (map_keys mapping)
    let values: array<string> = (map_values mapping)
    let snapshot: array<string> = (set_values members)
    let after_remove: HashMap = (map_remove hm "key")
    let after_clear: HashMap = (map_clear after_remove)
    assert (== (map_size after_clear) 0)
    let after_set_remove: Set = (set_remove st "member")
    let after_set_clear: Set = (set_clear after_set_remove)
    assert (== (set_size after_set_clear) 0)
    (map_free mapping)
    (set_free members)
    assert (== (map_get hm "key") "")
    assert (== (map_size hm) 0)
    assert (not (set_has st "member"))
    assert (== (set_size st) 0)
    (map_free hm)
    (set_free st)
    let fresh: HashMap = (map_new)
    let fresh_members: Set = (set_new)
    let changed: HashMap = (map_put fresh "new" "live")
    let added: Set = (set_add fresh_members "new")
    assert (not (map_has hm "new"))
    assert (not (set_has st "new"))
    assert (map_has changed "new")
    assert (set_has added "new")
    (map_free changed)
    (set_free added)
    assert (== (at keys 0) "key")
    assert (== (at values 0) "value")
    assert (== (at snapshot 0) "member")
    return 0
}
shadow main { assert (== (main) 0) }
''')
        for label, command in self.producers.items():
            with self.subTest(producer=label):
                product = self.work / (label + '.nvm')
                self.compile(command, source, product)
                dump = self.command([BIN / 'nanoisa', 'dump', product]).stdout
                imports = [line for line in dump.splitlines()
                           if line.startswith('.import ') and ('"nl_hm_' in line or '"nl_set_' in line)]
                provider_lines = [line.split('"') for line in imports]
                self.assertEqual(len(provider_lines), len(SIGNATURES))
                self.assertEqual({parts[3]: parts[4].strip() for parts in provider_lines}, SIGNATURES)
                providers = {Path(parts[1]) for parts in provider_lines}
                self.assertEqual(len(providers), 1)
                provider, = providers
                self.assertTrue(provider.is_absolute() and provider.is_file())
                self.assertIn(provider.name, ('libstd_collections.so', 'libstd_collections.dylib'))
                self.assertEqual(dump.count(' artifact\n'), len(SIGNATURES))
                (self.work / (label + '-provider.sha256')).write_text(
                    f'{hashlib.sha256(provider.read_bytes()).hexdigest()}  {provider}\n')
                self.execute(product)
                self.exercise_wrong_kind(provider, label)

    def exercise_wrong_kind(self, provider, label):
        names = ('nl_set_new', 'nl_hm_size', 'nl_hm_free', 'nl_set_add', 'nl_set_has', 'nl_set_free')
        imports = ''.join(f'.import {json.dumps(str(provider))} "{name}" {SIGNATURES[name]}\n'
                          f'.import_kind {index} artifact\n' for index, name in enumerate(names))
        product = self.assemble(self.work / (label + '-wrong-kind.nasm'), imports + '''
.string member "member"
.entry main
.function main 0 1 0 int 1
CALL_EXTERN 0
STORE_LOCAL 0
LOAD_LOCAL 0
CALL_EXTERN 1
PUSH_I64 0
I64_EQ
ASSERT
LOAD_LOCAL 0
CALL_EXTERN 2
LOAD_LOCAL 0
PUSH_STR member
CALL_EXTERN 3
LOAD_LOCAL 0
PUSH_STR member
CALL_EXTERN 4
ASSERT
LOAD_LOCAL 0
CALL_EXTERN 5
PUSH_I64 0
RET
.end
''')
        self.execute(product)

    def test_distinct_handle_families_preserve_prior_output(self):
        for raw, expected in [('hm.raw', 'Set'), ('st.raw', 'HashMap')]:
            source = self.source(expected, IMPORTS + f'''
fn main() -> int {{
    let hm: HashMap = (map_new)
    let st: Set = (set_new)
    let wrong: {expected} = {expected} {{ raw: {raw} }}
    return 0
}}
shadow main {{ assert true }}
''')
            for label, command in self.producers.items():
                with self.subTest(expected=expected, producer=label):
                    product = self.work / (label + '.nvm')
                    product.write_bytes(PRIOR)
                    result = self.compile(command, source, product, accepted=False)
                    diagnostics = result.stdout + result.stderr
                    if label == 'c':
                        self.assertIn('expects named type', diagnostics)
                    else:
                        self.assertIn('I require the declared type for record field raw', diagnostics)
                    self.assertEqual(product.read_bytes(), PRIOR)

    def test_noncanonical_collection_owner_preserves_prior_output(self):
        for filename, opaque, symbol in [('hashmap', 'NLHashMap', 'nl_hm_new'),
                                         ('set', 'NLStringSet', 'nl_set_new')]:
            with self.subTest(opaque=opaque):
                source = self.source(filename, f'''opaque type {opaque}
extern fn {symbol}() -> {opaque}
fn main() -> int {{
    unsafe {{ let raw: {opaque} = ({symbol}) }}
    return 0
}}
shadow main {{ assert true }}
''')
                target = self.work / (filename + '.nvm')
                target.write_bytes(PRIOR)
                refused = self.compile(self.producers['pure'], source, target, accepted=False)
                self.assertIn('I require the canonical collection declaration and provider owner',
                              refused.stdout + refused.stderr)
                self.assertEqual(target.read_bytes(), PRIOR)

    def test_malformed_artifact_signatures_preserve_prior_output(self):
        for name, signature in SIGNATURES.items():
            result, *parameters = signature.split()
            wrong_result = 'string' if result == 'int' else 'int'
            controls = [[wrong_result, *parameters], [result, *parameters, 'int']]
            if parameters:
                controls.append([result, 'int', *parameters[1:]])
            for index, fields in enumerate(controls):
                with self.subTest(symbol=name, signature=fields):
                    assembly = self.work / f'{name}-{index}.nasm'
                    target = assembly.with_suffix('.c')
                    product = self.assemble(assembly,
                        f'.import "/absent/never-loaded.so" "{name}" {" ".join(fields)}\n'
                        '.import_kind 0 artifact\n.entry main\n'
                        '.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    self.command([BIN / 'nano_vm', '--verify-only', product])
                    target.write_bytes(PRIOR)
                    refused = self.command([BIN / 'nvm2c', product, '-o', target],
                                           accepted=False, build=True)
                    self.assertIn('typed value adapter', refused.stderr)
                    self.assertEqual(target.read_bytes(), PRIOR)


if __name__ == '__main__':
    unittest.main()
