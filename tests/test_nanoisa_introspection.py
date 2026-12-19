"""I retain source-level module introspection in VM and native products."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get("NANOLANG_INTROSPECTION_COMPILER", ROOT / "bin/nano_virt")).resolve()


CALLABLE_FIXTURE = ROOT / "tests/fixtures/module_introspection_callables.nano.txt"
ROOT_FIXTURE = ROOT / "tests/test_module_introspection.nano"


def root_source(header, dependency=None):
    declarations = []
    for name, result in [('is_unsafe', 'bool'), ('has_ffi', 'bool'),
                         ('name', 'string'), ('path', 'string'),
                         ('function_count', 'int'), ('struct_count', 'int'),
                         ('function_name', 'string'), ('struct_name', 'string')]:
        parameter = 'index: int' if name in ('function_name', 'struct_name') else ''
        declarations.append(f'extern fn ___module_{name}_root_probe({parameter}) -> {result}\n')
    imported = f'import {json.dumps(str(dependency))} as dep\n' if dependency else ''
    return (header + '\n' + imported +
            'pub struct Visible { value: int }\nstruct Hidden { value: int }\n'
            'pub fn answer() -> int { return 42 }\nshadow answer { assert (== (answer) 42) }\n'
            'fn private_value() -> int { return 9 }\nshadow private_value { assert (== (private_value) 9) }\n'
            + ''.join(declarations) +
            'fn show(flag: bool) -> string { return (cond (flag "true") (else "false")) }\n'
            'shadow show { assert (== (show true) "true") }\n'
            'fn main() -> int { unsafe {\n'
            '(println (show (___module_is_unsafe_root_probe)))\n'
            '(println (show (___module_has_ffi_root_probe)))\n'
            '(println (___module_name_root_probe))\n'
            '(println (___module_path_root_probe))\n'
            '(println (int_to_string (___module_function_count_root_probe)))\n'
            '(println (int_to_string (___module_struct_count_root_probe)))\n'
            '(println (___module_function_name_root_probe 0))\n'
            '(println (___module_struct_name_root_probe 0))\n'
            '(println (+ "[" (+ (___module_function_name_root_probe 1) "]")))\n'
            '(println (+ "[" (+ (___module_function_name_root_probe -1) "]")))\n'
            '(println (+ "[" (+ (___module_struct_name_root_probe 1) "]")))\n'
            '(println (+ "[" (+ (___module_struct_name_root_probe -1) "]")))\n'
            '} return 0 }\nshadow main { assert (== (main) 0) }\n')


class NanoisaIntrospection(unittest.TestCase):
    def checked(self, args):
        result = subprocess.run([str(x) for x in args], cwd=ROOT,
                                capture_output=True, timeout=120,
                                env={**os.environ})
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-6000:])
        return result

    def exercise(self, empty):
        with tempfile.TemporaryDirectory(prefix='nano-module-facts-') as directory:
            work = Path(directory).resolve()
            dependency = work / 'reflection_probe.nano'
            dependency.write_text('module reflection_probe\n' + ('' if empty else
                'pub struct Visible { value: int }\nstruct Hidden { value: int }\n'
                'pub fn answer() -> int { return 42 }\nshadow answer { assert true }\n'
                'fn private_value() -> int { return 9 }\nshadow private_value { assert true }\n'))
            declarations = []
            for name, result in [('is_unsafe', 'bool'), ('has_ffi', 'bool'),
                                 ('name', 'string'), ('path', 'string'),
                                 ('function_count', 'int'), ('struct_count', 'int'),
                                 ('function_name', 'string'), ('struct_name', 'string')]:
                parameter = 'index: int' if name in ('function_name', 'struct_name') else ''
                declarations.append(f'extern fn ___module_{name}_reflection_probe({parameter}) -> {result}\n')
            expected_function, expected_struct = ('', '') if empty else ('answer', 'Visible')
            source = work / 'main.nano'
            source.write_text(f'module {json.dumps(str(dependency))} as probe\n' + ''.join(declarations) +
                'fn count() -> int { return (___module_function_count_reflection_probe) }\n'
                'shadow count { assert true }\n'
                'let mut evaluations: int = 0\n'
                'fn index() -> int { set evaluations (+ evaluations 1) return 0 }\n'
                'shadow index { assert true }\nfn main() -> int { unsafe {\n'
                'assert (not (___module_is_unsafe_reflection_probe))\n'
                'assert (not (___module_has_ffi_reflection_probe))\n'
                'assert (== (___module_name_reflection_probe) "reflection_probe")\n'
                f'assert (== (___module_path_reflection_probe) {json.dumps(str(dependency))})\n'
                f'assert (== (___module_function_count_reflection_probe) {0 if empty else 1})\n'
                f'assert (== (count) {0 if empty else 1})\n'
                f'assert (== (___module_struct_count_reflection_probe) {0 if empty else 1})\n'
                f'assert (== (___module_function_name_reflection_probe (index)) {json.dumps(expected_function)})\n'
                f'assert (== (___module_struct_name_reflection_probe 0) {json.dumps(expected_struct)})\n'
                'assert (== (___module_function_name_reflection_probe -1) "")\n'
                'assert (== (___module_function_name_reflection_probe 1) "")\n'
                'assert (== (___module_struct_name_reflection_probe -1) "")\n'
                'assert (== (___module_struct_name_reflection_probe 99) "")\n'
                '} assert (== evaluations 1) return 0 }\nshadow main { assert true }\n')
            self.exercise_product(source, work)

    def exercise_product(self, source, work):
        module, c_file, binary = (work / name for name in ('program.nvm', 'program.c', 'program'))
        self.checked([COMPILER, source, '--emit-nvm', '-o', module])
        self.checked([ROOT / 'bin/nano_vm', '--verify-only', module])
        vm_output = self.checked([ROOT / 'bin/nano_vm', module]).stdout
        self.checked([ROOT / 'bin/nvm2c', module, '-o', c_file])
        flags = ['-rdynamic', '-ldl'] if sys.platform.startswith('linux') else []
        self.checked([os.environ.get('NANO_NATIVE_TEST_CC', 'cc'), '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                      '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                      c_file, ROOT / 'bin/nano_aot_runtime.o', '-lm', *flags, '-o', binary])
        native_output = self.checked([binary]).stdout
        self.assertEqual(vm_output, native_output)
        return vm_output.decode()

    def test_owned_operations_and_refusals(self):
        with tempfile.TemporaryDirectory(prefix='nano-owned-facts-') as directory:
            work = Path(directory).resolve()
            dependency = work / 'different_filename.nano'
            dependency.write_text('module callable_probe\npub struct Visible { value: int }\n'
                                  'pub fn answer() -> int { return 7 }\n'
                                  'shadow answer { assert (== (answer) 7) }\n')
            fixture = (ROOT / 'tests/fixtures/module_introspection_owned.nano.txt').read_text()
            fixture = fixture.replace('@MODULE_PATH@', json.dumps(str(dependency)))
            source = work / 'main.nano'
            source.write_text(fixture)
            self.exercise_product(source, work)
            controls = {
                'leak': fixture.replace('assert (== (consume h) 7)', ''),
                'moved': fixture.replace('assert (== (consume h) 7)',
                                         'assert (== (consume h) 7) assert (== (consume h) 7)'),
                'signature': fixture + '\nextern fn ___module_name_unused() -> int\n',
            }
            for name, text in controls.items():
                with self.subTest(refusal=name):
                    source.write_text(text)
                    module = work / 'previous.nvm'
                    module.write_bytes(b'previous module')
                    result = subprocess.run([COMPILER, source, '--emit-nvm', '-o', module],
                                            cwd=ROOT, capture_output=True, timeout=120)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(module.read_bytes(), b'previous module')
                    diagnostic = result.stdout + result.stderr
                    if name == 'signature':
                        self.assertIn(b'module introspection signature', diagnostic)
                    else:
                        self.assertIn(b'resource remains live' if name == 'leak' else b'moved value', diagnostic)

    def test_original_root_fixture(self):
        with tempfile.TemporaryDirectory(prefix='nano-root-fixture-') as directory:
            output = self.exercise_product(ROOT_FIXTURE, Path(directory).resolve())
            self.assertIn('Exported functions count: 3\n', output)
            self.assertIn('Exported structs count: 2\n', output)
            self.assertIn('Module is unsafe: false\n', output)
            self.assertIn('Module has FFI: true\n', output)
            self.assertIn('All module introspection tests passed!', output)

    def root_lines(self, header):
        with tempfile.TemporaryDirectory(prefix='nano-root-facts-') as directory:
            work = Path(directory).resolve()
            source = work / 'root_file.nano'
            source.write_text(root_source(header))
            return source, self.exercise_product(source, work).splitlines()

    def test_declared_root_all_operations(self):
        _, lines = self.root_lines('module root_probe')
        self.assertEqual(lines[1:3], ['true', 'root_probe'])
        self.assertEqual(lines[4:], ['1', '1', 'answer', 'Visible', '[]', '[]', '[]', '[]'])

    def test_declared_root_path_and_unsafe_marker(self):
        source, lines = self.root_lines('unsafe module root_probe')
        self.assertEqual(lines[0], 'true')
        self.assertEqual(lines[3], str(source))
        source, lines = self.root_lines('module root_probe')
        self.assertEqual(lines[0], 'false')
        self.assertEqual(lines[3], str(source))

    def test_declared_root_takes_precedence_over_dependency_filename(self):
        with tempfile.TemporaryDirectory(prefix='nano-root-filename-') as directory:
            work = Path(directory).resolve()
            dependency = work / 'root_probe.nano'
            dependency.write_text('module different_identity\n')
            source = work / 'main.nano'
            source.write_text(root_source('unsafe module root_probe', dependency))
            lines = self.exercise_product(source, work).splitlines()
            self.assertEqual(lines[:8], ['true', 'true', 'root_probe', str(source),
                                         '1', '1', 'answer', 'Visible'])

    def test_undeclared_root_gains_no_filename_identity(self):
        with tempfile.TemporaryDirectory(prefix='nano-root-undeclared-') as directory:
            work = Path(directory).resolve()
            source, module = work / 'root_probe.nano', work / 'previous.nvm'
            source.write_text(root_source('# no module declaration'))
            module.write_bytes(b'previous module')
            result = subprocess.run([COMPILER, source, '--emit-nvm', '-o', module],
                                    cwd=ROOT, capture_output=True, timeout=120)
            if result.returncode == 0:
                lines = self.checked([ROOT / 'bin/nano_vm', module]).stdout.decode().splitlines()
                self.assertEqual(lines[2:6], ['root_probe', '', '0', '0'])
            else:
                self.assertEqual(module.read_bytes(), b'previous module')

    def test_root_dependency_identity_collision_preserves_output(self):
        with tempfile.TemporaryDirectory(prefix='nano-root-collision-') as directory:
            work = Path(directory).resolve()
            dependency = work / 'dependency.nano'
            dependency.write_text('module root_probe\npub fn other() -> int { return 1 }\n'
                                  'shadow other { assert (== (other) 1) }\n')
            source, module = work / 'main.nano', work / 'previous.nvm'
            source.write_text(root_source('module root_probe', dependency))
            module.write_bytes(b'previous module')
            result = subprocess.run([COMPILER, source, '--emit-nvm', '-o', module],
                                    cwd=ROOT, capture_output=True, timeout=120)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(b'ambiguous module introspection identity', result.stdout + result.stderr)
            self.assertEqual(module.read_bytes(), b'previous module')

    def test_all_operations_and_single_index_evaluation(self):
        self.exercise(False)

    def test_empty_export_sets(self):
        self.exercise(True)

    def test_function_values_and_declared_module_path(self):
        with tempfile.TemporaryDirectory(prefix='nano-module-callables-') as directory:
            work = Path(directory).resolve()
            dependency = work / 'different_filename.nano'
            dependency.write_text('module callable_probe\n'
                'pub struct Visible { value: int }\n'
                'pub fn answer() -> int { return 7 }\n'
                'shadow answer { assert (== (answer) 7) }\n')
            source = work / 'main.nano'
            source.write_text(CALLABLE_FIXTURE.read_text().replace('@MODULE_PATH@', json.dumps(str(dependency))))
            self.exercise_product(source, work)

    def test_repository_metadata_programs(self):
        with tempfile.TemporaryDirectory(prefix='nano-module-regressions-') as directory:
            module = Path(directory).resolve() / 'program.nvm'
            for name in ('nl_functions_module_metadata', 'nl_functions_module_introspection_flags',
                         'test_module_introspection_exports', 'test_module_introspection_import'):
                with self.subTest(name=name):
                    self.checked([COMPILER, ROOT / 'tests' / (name + '.nano'), '--emit-nvm', '-o', module])
                    self.checked([ROOT / 'bin/nano_vm', '--verify-only', module])
                    self.checked([ROOT / 'bin/nano_vm', module])

    def test_ambiguous_module_identity_preserves_output(self):
        with tempfile.TemporaryDirectory(prefix='nano-module-collision-') as directory:
            module = Path(directory).resolve() / 'previous.nvm'
            module.write_bytes(b'previous module')
            result = subprocess.run([str(COMPILER), str(ROOT / 'tests/negative/neg_module_introspection_identity.nano'),
                                     '--emit-nvm', '-o', str(module)], cwd=ROOT, capture_output=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'I reject ambiguous module introspection identity: duplicate_identity',
                          result.stdout + result.stderr)
            self.assertEqual(module.read_bytes(), b'previous module')

    def test_ordinary_function_with_similar_name_keeps_its_body(self):
        with tempfile.TemporaryDirectory(prefix='nano-module-function-') as directory:
            work = Path(directory).resolve()
            source, module = work / 'main.nano', work / 'main.nvm'
            source.write_text('fn ___module_name_local() -> string { return "ordinary" }\n'
                              'shadow ___module_name_local { assert true }\n'
                              'fn main() -> int { assert (== (___module_name_local) "ordinary") return 0 }\n'
                              'shadow main { assert true }\n')
            self.checked([COMPILER, source, '--emit-nvm', '-o', module])
            self.checked([ROOT / 'bin/nano_vm', module])

    def test_intrinsic_signature_is_required_before_publication(self):
        with tempfile.TemporaryDirectory(prefix='nano-module-signature-') as directory:
            work = Path(directory).resolve()
            source, module = work / 'main.nano', work / 'previous.nvm'
            for declaration in (
                'extern fn ___module_function_name_probe(index: string) -> string',
                'extern fn ___module_struct_name_probe() -> string',
                'extern fn ___module_name_probe() -> int',
                'extern fn ___module_path_probe() -> bool',
                'extern fn ___module_is_unsafe_probe() -> int',
                'extern fn ___module_has_ffi_probe(index: int) -> bool',
                'extern fn ___module_function_count_probe() -> string',
                'extern fn ___module_struct_count_probe(index: int) -> int',
                'extern fn ___module_struct_name_probe(index: bool) -> string',
            ):
                with self.subTest(declaration=declaration):
                    source.write_text(declaration + '\nfn main() -> int { return 0 }\nshadow main { assert true }\n')
                    module.write_bytes(b'previous module')
                    result = subprocess.run([COMPILER, source, '--emit-nvm', '-o', module],
                                            cwd=ROOT, capture_output=True, timeout=120)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(b'I require the declared module introspection signature', result.stdout + result.stderr)
                    self.assertEqual(module.read_bytes(), b'previous module')


if __name__ == '__main__':
    unittest.main()
