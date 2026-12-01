"""I panic at checked source reads while retaining raw missing-value behavior."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import unittest

from tests.native_process import native_compile_timeout, run_captured

ROOT = Path(__file__).resolve().parents[1]
MARKER = b'BOUNDARY-CONTINUED'
FAMILIES = {
    'int': ('', 'int', '7', 'assert (== sample 7)'),
    'u8': ('', 'u8', '7', 'assert (== (cast_int sample) 7)'),
    'float': ('', 'float', '1.5', 'assert (== sample 1.5)'),
    'bool': ('', 'bool', 'true', 'assert sample'),
    'string': ('', 'string', '"kept"', 'assert (== sample "kept")'),
    'nested': ('', 'array<int>', '[7]', 'assert (== (at sample 0) 7)'),
    'record': ('struct Entry { value: int }\n', 'Entry', 'Entry { value: 7 }',
               'assert (== sample.value 7)'),
}


class SourceArrayBounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = Path(os.environ.get('NANO_SOURCE_BOUNDS_EVIDENCE', ROOT / '.test_output/source-array-bounds'))
        parent.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        cls.producers = os.environ.get('NANO_SOURCE_BOUNDS_PRODUCERS', 'nano_virt').split(',')
        if not cls.producers or any(n not in ('nano_virt', 'nanoisa_emit', 'nanoc_stage1', 'nanoc_stage2') for n in cls.producers):
            raise AssertionError('I require explicit supported source producers.')
        cls.seed = ROOT / 'bin/nanoc_c'
        cls.commands = []
        paths = [cls.seed, *[ROOT / 'bin' / n for n in [*cls.producers, 'nano_vm', 'nvm2c', 'nanoisa']],
                 Path(__file__), ROOT / 'tests/native_process.py',
                 *[ROOT / p for p in ('src/nanovirt/codegen.c', 'src/nanovirt/borrow_array_codegen.inc',
                                      'src/nanovirt/borrow_codegen.inc',
                                      'src_nano/compiler/nanoisa_codegen.nano', 'src_nano/compiler/nanoisa_borrows.nano')]]
        cls.guards = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (cls.work / 'inputs.json').write_text(json.dumps(cls.guards, indent=2) + '\n')

    @classmethod
    def tearDownClass(cls):
        after = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in cls.guards}
        (cls.work / 'guards.json').write_text(json.dumps({
            'unchanged': after == cls.guards, 'after': after, 'release_accepted': False}, indent=2) + '\n')
        if after != cls.guards:
            raise AssertionError('I require unchanged source and provider inputs.')

    def command(self, args, expected=0, build=False):
        index = len(self.commands)
        row = {'argv': list(map(str, args)), 'limit_seconds': native_compile_timeout() if build else 60,
               'build': build, 'expected': expected}
        self.commands.append(row)
        try:
            result = run_captured(args, timeout=60, build=build, cwd=ROOT, env={
                **os.environ, 'LC_ALL': 'C', 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1:abort_on_error=1',
                'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'})
            row['returncode'] = result.returncode
            (self.work / f'{index}.stdout').write_bytes(result.stdout)
            (self.work / f'{index}.stderr').write_bytes(result.stderr)
            if expected is None:
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            else:
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assertNotIn(b'ERROR: AddressSanitizer', result.stderr)
            self.assertNotIn(b'runtime error:', result.stderr)
            return result
        except subprocess.TimeoutExpired as error:
            row['timed_out'] = True
            row['cleanup_helper'] = 'tests/native_process.py::run_captured'
            (self.work / f'{index}.stdout').write_bytes(error.stdout or b'')
            (self.work / f'{index}.stderr').write_bytes(error.stderr or b'')
            raise
        finally:
            (self.work / 'commands.json').write_text(json.dumps(self.commands, indent=2) + '\n')

    def native(self, source, name, sanitized, objects=()):
        binary = self.work / name
        flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if sanitized else []
        self.command([*shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc'))),
                      '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror', *flags,
                      source, *objects, '-o', binary, '-lm'], build=True)
        return binary

    def program(self, name, source, accepted, stdout=MARKER + b'\n', checked_native=False, max_main_locals=None, reference_seed=True):
        path = self.work / (name + '.nano')
        path.write_text(source)
        if reference_seed:
            seed_output = self.work / (name + '-seed')
            self.command([self.seed, path, '-o', seed_output])
            reference = self.command([seed_output], expected=0 if accepted else None)
            if accepted:
                self.assertEqual(reference.stdout, stdout)
            else:
                self.assertNotIn(MARKER, reference.stdout)
                self.assertIn(b'Index out of bounds', reference.stderr)
        for producer in self.producers:
            module = self.work / f'{name}-{producer}.nvm'
            c = module.with_suffix('.c')
            self.command([ROOT / 'bin' / producer, path, '--emit-nvm', '-o', module])
            self.command([ROOT / 'bin/nano_vm', '--verify-only', module])
            if max_main_locals is not None:
                dumped = self.command([ROOT / 'bin/nanoisa', 'dump', module]).stdout
                frames = [line.split() for line in dumped.splitlines() if line.startswith(b'.function main ')]
                self.assertEqual(len(frames), 1, dumped)
                self.assertLessEqual(int(frames[0][3]), max_main_locals, dumped)
            vm = self.command([ROOT / 'bin/nano_vm', module], expected=0 if accepted else 1)
            if accepted:
                self.assertEqual(vm.stdout, stdout)
            else:
                self.assertNotIn(MARKER, vm.stdout)
                self.assertIn(b'Assertion failed', vm.stderr)
            self.command([ROOT / 'bin/nvm2c', module, '-o', c])
            harness = self.work / f'{name}-{producer}-status.c'
            if checked_native:
                expected_status, expected_result = (0, 0) if accepted else (2, 7919)
                harness.write_text('#include <stdint.h>\n' +
                    'extern int nvm_test_generated_main(void);\nextern int nvm_owned_entry(int64_t *);\n' +
                    'int main(int argc, char **argv) { (void)argv; if(argc==1) return nvm_test_generated_main();\n' +
                    'if(argc!=2) return 73;\nint64_t result=7919; int status=nvm_owned_entry(&result);\n' +
                    f'if(status!={expected_status}) return 71;\nif(result!={expected_result}) return 72;\nreturn 0; }}\n')
            for sanitized in (False, True):
                if checked_native:
                    # I compile unchanged generated code once, renaming only its
                    # public main symbol. My separate harness calls that exact
                    # wrapper or its existing direct entry in fresh processes.
                    obj = self.work / f'{name}-{producer}-{sanitized}.o'
                    flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if sanitized else []
                    self.command([*shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc'))),
                        '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror', *flags,
                        '-Dmain=nvm_test_generated_main', '-c', c, '-o', obj], build=True)
                    binary = self.native(harness, f'{name}-{producer}-{sanitized}', sanitized, (obj,))
                else:
                    binary = self.native(c, f'{name}-{producer}-{"san" if sanitized else "normal"}', sanitized)
                failure = 1 if checked_native else -signal.SIGABRT
                native = self.command([binary], expected=0 if accepted else failure)
                if accepted:
                    self.assertEqual(native.stdout, stdout)
                else:
                    self.assertNotIn(MARKER, native.stdout)
                    if checked_native:
                        self.assertEqual(native.stderr, b'')
                    else:
                        self.assertIn(b'native invariant', native.stderr)
                if checked_native:
                    status_run = self.command([binary, '--entry-status'])
                    if not accepted:
                        self.assertEqual(status_run.stdout, b'')
                        self.assertEqual(status_run.stderr, b'')

    def test_unused_read_panics_for_each_element_family(self):
        for family, (declarations, element, value, check) in FAMILIES.items():
            for label, index, empty in [('present', 0, False), ('negative', -1, False),
                                        ('upper', 1, False), ('empty', 0, True)]:
                with self.subTest(family=family, index=index, empty=empty):
                    literal = '[]' if empty else f'[{value}]'
                    source = declarations + f'''fn main() -> int {{
    let values: array<{element}> = {literal}
    let selected: {element} = (at values {index})
    (println "BOUNDARY-CONTINUED")
    return 0
}}
shadow main {{
    let values: array<{element}> = [{value}]
    let sample: {element} = (at values 0)
    {check}
}}
'''
                    self.program(f'{family}-{label}', source, label == 'present')

    def test_full_signed_index_and_array_get_alias(self):
        for operation in ('at', 'array_get'):
            for index in (0, -1, 1, 2, 4294967296, -9223372036854775808, 9223372036854775807):
                with self.subTest(operation=operation, index=index):
                    source = f'''fn main() -> int {{
    let values: array<int> = [7]
    let selected: int = ({operation} values {index})
    (println "BOUNDARY-CONTINUED")
    return 0
}}
shadow main {{ assert (== ({operation} [7] 0) 7) }}
'''
                    self.program(f'{operation}-index-{index}', source, index == 0)

    def test_index_growth_runs_once_after_receiver(self):
        source = '''fn receive(values: array<int>) -> array<int> { (println "RECEIVER") return values }
shadow receive { assert (== (array_length (receive [7])) 1) }
fn grow(values: array<int>) -> int { (println "INDEX") (array_push values 9) return 1 }
shadow grow { let values: array<int> = [7] assert (== (grow values) 1) assert (== (array_length values) 2) }
fn main() -> int {
    let values: array<int> = [7]
    let selected: int = (at (receive values) (grow values))
    assert (== selected 9)
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== (at [7] 0) 7) }
'''
        # I retain the legacy C-order failure under #1086; my canonical order is exact.
        self.program('index-growth', source, True, b'RECEIVER\nINDEX\n' + MARKER + b'\n', reference_seed=False)

    def test_index_shrink_is_checked_before_unused_read(self):
        source = '''fn shrink(values: array<int>) -> int { let removed: int = (array_pop values) return 0 }
shadow shrink { let values: array<int> = [7] assert (== (shrink values) 0) assert (== (array_length values) 0) }
fn main() -> int {
    let values: array<int> = [7]
    let selected: int = (at values (shrink values))
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== (at [7] 0) 7) }
'''
        self.program('index-shrink', source, False)

    def test_failed_shadow_retains_previous_output(self):
        path = self.work / 'failed-shadow.nano'
        path.write_text('''fn main() -> int { return 0 }
shadow main { let values: array<int> = [7] let ignored: int = (at values 1) assert true }
''')
        # My standalone assembly emitter does not supervise source shadows.
        # I exercise this publication contract through actual compiler drivers.
        for producer in ['nanoc_c', *[p for p in self.producers if p != 'nanoisa_emit']]:
            output = self.work / (producer + '-retained')
            output.write_bytes(b'I retain my previous output.\n')
            args = [ROOT / 'bin' / producer, path, '-o', output]
            if producer != 'nanoc_c':
                args.append('--emit-nvm')
            result = self.command(args, expected=None)
            self.assertIn(b'shadow', result.stderr.lower())
            self.assertTrue(b'out of bounds' in result.stderr.lower() or b'Assertion failed' in result.stderr,
                            result.stdout + result.stderr)
            self.assertEqual(output.read_bytes(), b'I retain my previous output.\n')

    def test_checked_float_profiles_preserve_bounds_and_owner_use(self):
        declarations = '''resource struct Handle { fd: int }
fn close(owner: Handle) -> int { let Handle { fd } = owner return fd }
shadow close { assert (== (close Handle { fd: 9 }) 9) }
'''
        for profile in ('mixed', 'owner'):
            for index in (0, -1, 1, 4294967296):
                with self.subTest(profile=profile, index=index):
                    if profile == 'mixed':
                        types = 'struct Samples { values: array<float> }\n'
                        body = f'''let record: Samples = Samples {{ values: [1.5] }}
    let alias = record.values
    (at alias {index})
    return 0'''
                    else:
                        types = 'resource struct Bundle { values: array<float>, file: Handle }\n'
                        body = f'''let owned: Bundle = Bundle {{ values: [1.5], file: Handle {{ fd: 9 }} }}
    (at owned.values {index})
    let Bundle {{ values, file }} = owned
    return (- (close file) 9)'''
                    source = declarations + types + 'fn main() -> int {\n    ' + body + '\n}\n'
                    source += 'shadow main { assert (== (close Handle { fd: 9 }) 9) }\n'
                    self.program(f'checked-{profile}-{index}', source, index == 0, b'', checked_native=True)

    def test_checked_nonfloat_schema_boundary_is_preserved(self):
        declarations = '''resource struct Handle { fd: int }
fn close(owner: Handle) -> int { let Handle { fd } = owner return fd }
shadow close { assert (== (close Handle { fd: 9 }) 9) }
'''
        for profile in ('mixed', 'owner'):
            for index in (0, -1, 1, 4294967296):
                with self.subTest(profile=profile, index=index):
                    if profile == 'mixed':
                        types = 'struct Samples { values: array<int> }\n'
                        body = f'''let record: Samples = Samples {{ values: [7] }}
    let alias = record.values
    (at alias {index})
    return 0'''
                    else:
                        types = 'resource struct Bundle { values: array<int>, file: Handle }\n'
                        body = f'''let owned: Bundle = Bundle {{ values: [7], file: Handle {{ fd: 9 }} }}
    (at owned.values {index})
    let Bundle {{ values, file }} = owned
    return (- (close file) 9)'''
                    source = declarations + types + 'fn main() -> int {\n    ' + body + '\n}\n'
                    source += 'shadow main { assert (== (close Handle { fd: 9 }) 9) }\n'
                    path = self.work / f'checked-int-refused-{profile}-{index}.nano'
                    path.write_text(source)
                    for producer in self.producers:
                        output = path.with_name(path.stem + '-' + producer + '.nvm')
                        refused = self.command([ROOT / 'bin' / producer, path, '--emit-nvm', '-o', output], expected=1)
                        self.assertIn(b'earlier resource child declarations', refused.stderr + refused.stdout)
                        self.assertFalse(output.exists())

    def test_empty_checked_arrays_trap_for_literal_and_dynamic_zero(self):
        self.program('ordinary-dynamic-empty', '''fn main() -> int {
    let values: array<int> = []
    let position: int = 0
    let ignored: int = (at values position)
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== (at [7] 0) 7) }
''', False)
        declarations = ('resource struct Handle { fd: int }\n' +
                        'fn close(owner: Handle) -> int { let Handle { fd } = owner return fd }\n' +
                        'shadow close { assert (== (close Handle { fd: 9 }) 9) }\n')
        for profile in ('mixed', 'owner'):
            for dynamic in (False, True):
                if profile == 'mixed':
                    types = 'struct Samples { values: array<float> }\n'
                    setup = 'let record: Samples = Samples { values: [] }\n    let values = record.values\n'
                    selected, finish = 'values', 'return 0'
                else:
                    types = 'resource struct Bundle { values: array<float>, file: Handle }\n'
                    setup = 'let owned: Bundle = Bundle { values: [], file: Handle { fd: 9 } }\n'
                    selected = 'owned.values'
                    finish = 'let Bundle { values, file } = owned\n    return (- (close file) 9)'
                index = 'position' if dynamic else '0'
                position = 'let position: int = 0\n    ' if dynamic else ''
                source = (declarations + types + 'fn main() -> int {\n    ' + setup + '    ' + position +
                          '(at ' + selected + ' ' + index + ')\n    ' + finish +
                          '\n}\nshadow main { assert (== (close Handle { fd: 9 }) 9) }\n')
                self.program(f'empty-{profile}-{dynamic}', source, False, b'', checked_native=True)

    def test_nested_reads_and_loop_preserve_scratch_values(self):
        self.program('nested-loop', '''fn main() -> int {
    let values: array<int> = [7]
    let indices: array<int> = [0]
    let mut index: int = 0
    let mut total: int = 0
    while (< index 3) {
        set total (+ total (at values (at indices 0)))
        set index (+ index 1)
    }
    assert (== total 21)
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== (at [7] 0) 7) }
''', True)

    def test_u8_index_remains_a_valid_source_integer(self):
        self.program('u8-index', '''fn main() -> int {
    let values: array<int> = [7]
    let index: u8 = 0
    assert (== (at values index) 7)
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== (at [7] 0) 7) }
''', True)

    def test_lexical_function_bindings_are_not_builtin_reads(self):
        for spelling in ('at', 'array_get'):
            source = f'''fn fallback(values: array<int>, index: int) -> int {{ return 41 }}
shadow fallback {{ assert (== (fallback [7] 99) 41) }}
fn main() -> int {{
    let {spelling}: fn(array<int>, int) -> int = fallback
    assert (== ({spelling} [7] 99) 41)
    (println "BOUNDARY-CONTINUED")
    return 0
}}
shadow main {{ assert true }}
'''
            self.program('binding-' + spelling, source, True)

    def test_many_zero_reads_fit_original_instruction_budget(self):
        reads = '    (at values 0)\n' * 300
        ordinary = ('fn main() -> int {\n    let values: array<int> = [7]\n' + reads +
                    '    assert (== (at values 0) 7)\n    (println "BOUNDARY-CONTINUED")\n    return 0\n}\n' +
                    'shadow main { assert (== (at [7] 0) 7) }\n')
        self.program('many-ordinary', ordinary, True, max_main_locals=1)
        declarations = ('resource struct Handle { fd: int }\n' +
                        'fn close(owner: Handle) -> int { let Handle { fd } = owner return fd }\n' +
                        'shadow close { assert (== (close Handle { fd: 9 }) 9) }\n')
        for profile in ('mixed', 'owner'):
            if profile == 'mixed':
                types = 'struct Samples { values: array<float> }\n'
                setup = 'let record: Samples = Samples { values: [1.5] }\n    let values = record.values\n'
                finish = 'return 0'
            else:
                types = 'resource struct Bundle { values: array<float>, file: Handle }\n'
                setup = 'let owned: Bundle = Bundle { values: [1.5], file: Handle { fd: 9 } }\n'
                finish = 'let Bundle { values, file } = owned\n    return (- (close file) 9)'
            selected = 'values' if profile == 'mixed' else 'owned.values'
            # I restore the original300-read stress at unchanged instruction/build limits.
            body = ('    (at ' + selected + ' 0)\n') * 300
            source = (declarations + types + 'fn main() -> int {\n    ' + setup + body +
                      '    ' + finish + '\n}\nshadow main { assert (== (close Handle { fd: 9 }) 9) }\n')
            self.program('many-' + profile, source, True, b'', checked_native=True, max_main_locals=16)

    def test_many_dynamic_reads_keep_one_bounded_scratch(self):
        reads = '    (at values position)\n' * 100
        ordinary = ('fn main() -> int {\n    let values: array<int> = [7]\n    let position: int = 0\n' + reads +
                    '    (println "BOUNDARY-CONTINUED")\n    return 0\n}\nshadow main { assert (== (at [7] 0) 7) }\n')
        self.program('dynamic-ordinary', ordinary, True, max_main_locals=4)
        declarations = ('resource struct Handle { fd: int }\n' +
                        'fn close(owner: Handle) -> int { let Handle { fd } = owner return fd }\n' +
                        'shadow close { assert (== (close Handle { fd: 9 }) 9) }\n')
        for profile in ('mixed', 'owner'):
            if profile == 'mixed':
                types = 'struct Samples { values: array<float> }\n'
                setup = 'let record: Samples = Samples { values: [1.5] }\n    let values = record.values\n'
                finish, selected = 'return 0', 'values'
            else:
                types = 'resource struct Bundle { values: array<float>, file: Handle }\n'
                setup = 'let owned: Bundle = Bundle { values: [1.5], file: Handle { fd: 9 } }\n'
                finish = 'let Bundle { values, file } = owned\n    return (- (close file) 9)'
                selected = 'owned.values'
            body = ('    (at ' + selected + ' position)\n') * 100
            source = (declarations + types + 'fn main() -> int {\n    ' + setup +
                      '    let position: int = 0\n' + body + '    ' + finish +
                      '\n}\nshadow main { assert (== (close Handle { fd: 9 }) 9) }\n')
            self.program('dynamic-' + profile, source, True, b'', checked_native=True, max_main_locals=16)

    def test_global_reads_and_nested_scopes_keep_distinct_frames(self):
        # My named nested-function C-seed compatibility gap is retained in #1089.
        # I keep the global/inner-scope reference case and exercise nested frames
        # through my canonical source-to-NanoISA producers.
        self.program('globals-reference', '''let first: int = (at [7] 0)
let second: int = (at [9] 0)
fn main() -> int {
    let values: array<int> = [first, second]
    let first_index: int = 0
    if true { (at values first_index) }
    let preserved: int = 41
    assert (== (at values 1) 9)
    assert (== preserved 41)
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== first 7) assert (== second 9) }
''', True)
        self.program('globals-scopes', '''let first: int = (at [7] 0)
let second: int = (at [9] 0)
fn main() -> int {
    let values: array<int> = [first, second]
    let first_index: int = 0
    if true { (at values first_index) }
    let preserved: int = 41
    fn inner(items: array<int>) -> int { let padding: int = 3 return (at items 0) }
    assert (== (inner [0]) 0)
    assert (== (at values (inner [0])) 7)
    assert (== (at values 1) 9)
    assert (== preserved 41)
    (println "BOUNDARY-CONTINUED")
    return 0
}
shadow main { assert (== first 7) assert (== second 9) }
''', True, reference_seed=False)

    def test_raw_missing_read_still_returns_void(self):
        assembly, module, c = [self.work / ('raw.' + suffix) for suffix in ('nasm', 'nvm', 'c')]
        assembly.write_text('.entry main\n.function main 0 0 0 int 1\n'
                            'PUSH_I64 7\nARR_LITERAL 1 1\nPUSH_I64 1\nARR_GET\n'
                            'TYPE_CHECK 0\nASSERT\nPUSH_I64 0\nRET\n.end\n')
        self.command([ROOT / 'bin/nanoisa', 'asm', assembly, '-o', module])
        self.command([ROOT / 'bin/nano_vm', '--verify-only', module])
        self.command([ROOT / 'bin/nano_vm', module])
        self.command([ROOT / 'bin/nvm2c', module, '-o', c])
        for sanitized in (False, True):
            self.command([self.native(c, 'raw-' + str(sanitized), sanitized)])


if __name__ == '__main__':
    unittest.main()
