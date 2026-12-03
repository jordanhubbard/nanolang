"""I preserve accepted generic compounds and ordinary declared callables."""
import json
import os
import shlex
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CompoundListDispatch(unittest.TestCase):
    def check(self, source, *, reject=None):
        parent = os.environ.get('NANO_COMPOUND_OUTPUT_ROOT')
        if parent:
            folder = Path(tempfile.mkdtemp(prefix=self._testMethodName + '-', dir=parent))
        else:
            temporary = tempfile.TemporaryDirectory(prefix='nano-compound-')
            self.addCleanup(temporary.cleanup)
            folder = Path(temporary.name)
        path = folder / 'main.nano'
        path.write_text(source)
        output, report = folder / 'program', folder / 'shadows.json'
        sentinel = b'I retain my previous compound-list product.\n'
        output.write_bytes(sentinel)
        env = dict(os.environ, NANO_SHADOW_TRACE='1')
        self.assertNotIn('NANO_SHADOW_TIMEOUT_SECONDS', env)
        result = subprocess.run([ROOT/'bin/nanoc_c', path, '-o', output,
                                 '--llm-shadow-json', report], cwd=ROOT, env=env,
                                capture_output=True, timeout=300)
        (folder/'compiler.stdout').write_bytes(result.stdout)
        (folder/'compiler.stderr').write_bytes(result.stderr)
        if reject:
            self.assertNotEqual(result.returncode, 0, result.stderr)
            self.assertIn(reject.encode(), result.stderr)
            self.assertEqual(output.read_bytes(), sentinel)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(report.read_text())
        self.assertIs(row['completed'], True)
        self.assertIs(row['success'], True)
        self.assertGreater(row['test_count'], 0)
        native = subprocess.run([output], cwd=ROOT, capture_output=True, timeout=10)
        (folder/'native.stdout').write_bytes(native.stdout)
        (folder/'native.stderr').write_bytes(native.stderr)
        self.assertEqual(native.returncode, 0, native.stderr)
        return row

    def check_vm(self, source, *, reject=None, assembly=False):
        parent = os.environ.get('NANO_COMPOUND_OUTPUT_ROOT')
        if parent:
            folder = Path(tempfile.mkdtemp(prefix=self._testMethodName + '-vm-', dir=parent))
        else:
            temporary = tempfile.TemporaryDirectory(prefix='nano-compound-vm-')
            self.addCleanup(temporary.cleanup)
            folder = Path(temporary.name)
        path, module = folder/('main.nasm' if assembly else 'main.nano'), folder/'program.nvm'
        path.write_text(source)
        sentinel = b'I retain my previous compound-list module.\n'
        module.write_bytes(sentinel)
        env = dict(os.environ)
        self.assertNotIn('NANO_SHADOW_TIMEOUT_SECONDS', env)
        producer = ([ROOT/'bin/nanoisa', 'asm', path, '-o', module] if assembly else
                    [ROOT/'bin/nano_virt', path, '--emit-nvm', '-o', module])
        commands = [
            producer,
            [ROOT/'bin/nano_vm', '--verify-only', module],
            [ROOT/'bin/nano_vm', module],
        ]
        if os.environ.get('NANO_COMPOUND_NATIVE') == '1':
            native_c, native = folder/'program.c', folder/'native-program'
            commands += [
                [ROOT/'bin/nvm2c', module, '-o', native_c],
                shlex.split(os.environ.get('CC', 'cc')) + [
                    '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic-errors',
                    '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                    '-fno-omit-frame-pointer', native_c, '-lm', '-o', native],
                [native],
            ]
        for index, command in enumerate(commands):
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                    timeout=30 if assembly and index == 0 else 300 if index in (0, 3, 4) else 10)
            (folder/f'command-{index}.stdout').write_bytes(result.stdout)
            (folder/f'command-{index}.stderr').write_bytes(result.stderr)
            (folder/f'command-{index}.json').write_text(json.dumps(dict(
                argv=list(map(str, command)), exit_code=result.returncode), indent=2)+'\n')
            if index == 0 and reject:
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn(reject.encode(), result.stderr)
                self.assertEqual(module.read_bytes(), sentinel)
                return
            self.assertEqual(result.returncode, 0, result.stderr)
            if index == 0:
                self.assertNotEqual(module.read_bytes(), sentinel)

    def test_vm_empty_transitions(self):
        for element, definition, value in [
            ('int', '', '42'), ('bool', '', 'true'),
            ('Audit_Point', 'struct Audit_Point { value:int }', 'Audit_Point { value:42 }'),
        ]:
            with self.subTest(element=element):
                source = definition + '\n' + '''fn main()->int {
 let items:List<ELEMENT> = (list_ELEMENT_new)
 assert (list_ELEMENT_is_empty items)
 (list_ELEMENT_push items VALUE)
 assert (not (list_ELEMENT_is_empty items))
 (list_ELEMENT_free items)
 return 0
}
shadow main { assert (== (main) 0) }
'''.replace('ELEMENT', element).replace('VALUE', value)
                self.check_vm(source)

    def test_record_reservation_and_empty_transitions(self):
        for element in ['Point', 'Audit_Point', 'Point_with', 'Point_is']:
            with self.subTest(element=element):
                source = '''struct ELEMENT { value:int }
fn probe()->int {
 let items:List<ELEMENT> = (list_ELEMENT_with_capacity 9)
 assert (== (list_ELEMENT_capacity items) 9)
 assert (list_ELEMENT_is_empty items)
 (list_ELEMENT_push items ELEMENT { value:42 })
 assert (not (list_ELEMENT_is_empty items))
 let item:ELEMENT = (list_ELEMENT_get items 0)
 let result:int = item.value
 (list_ELEMENT_free items)
 return result
}
shadow probe { assert (== (probe) 42) }
fn main()->int { return (- (probe) 42) }
shadow main { assert (== (main) 0) }
'''.replace('ELEMENT', element)
                self.check(source)
                self.check_vm(source)

    def test_primitive_default_capacity(self):
        for element in ['bool', 'int', 'string']:
            with self.subTest(element=element):
                source = '''fn main()->int {
 let items:List<ELEMENT> = (list_ELEMENT_new)
 assert (== (list_ELEMENT_capacity items) 8)
 assert (list_ELEMENT_is_empty items)
 (list_ELEMENT_free items)
 return 0
}
shadow main { assert (== (main) 0) }
'''.replace('ELEMENT', element)
                self.check(source)
                self.check_vm(source)

    def test_unreachable_list_imports(self):
        for name, signature, body in [
            ('vm_list_reserve_empty', 'void array int',
             'ARR_NEW 1\nDUP\nPUSH_I64 9\nCALL_EXTERN 0\nPOP\n'),
            ('vm_list_capacity', 'int array',
             'ARR_NEW 1\nCALL_EXTERN 0\nPOP\n'),
        ]:
            with self.subTest(name=name):
                assembly = ('.import "" "'+name+'" '+signature+'\n.entry main\n'
                            '.function main 0 0 0 int 1\nPUSH_BOOL 0\nJMP_FALSE done\n'
                            +body+'done:\nPUSH_I64 0\nRET\n.end\n')
                self.check_vm(assembly, assembly=True)

    def test_reserved_constructor_without_observers(self):
        for element, definition, value, check in [
            ('int', '', '42', '(== selected 42)'),
            ('bool', '', 'true', 'selected'),
            ('string', '', '"retained"', '(str_equals selected "retained")'),
            ('Point', 'struct Point { value:int }', 'Point { value:42 }',
             '(== selected.value 42)'),
        ]:
            with self.subTest(element=element):
                source = definition + '\n' + """fn main()->int {
 let items:List<ELEMENT> = (list_ELEMENT_with_capacity 9)
 (list_ELEMENT_push items VALUE)
 let selected:ELEMENT = (list_ELEMENT_get items 0)
 assert CHECK
 (list_ELEMENT_free items)
 return 0
}
shadow main { assert (== (main) 0) }
""".replace('ELEMENT', element).replace('VALUE', value).replace('CHECK', check)
                self.check(source)
                self.check_vm(source)

    def test_primitive_reserved_capacity(self):
        for element, value, expected in [('bool', 'true', '(list_bool_get items 0)'),
                                         ('int', '42', '(== (list_int_get items 0) 42)'),
                                         ('string', '"retained"', '(str_equals (list_string_get items 0) "retained")')]:
            for capacity in [0, 1, 9, 17]:
                with self.subTest(element=element, capacity=capacity):
                    source = '''struct int_with { value:int }
struct bool_with { value:int }
struct string_with { value:int }
fn main()->int {
 let capacity:int = CAPACITY
 let items:List<ELEMENT> = (list_ELEMENT_with_capacity capacity)
 assert (== (list_ELEMENT_capacity items) capacity)
 assert (list_ELEMENT_is_empty items)
 (list_ELEMENT_push items VALUE)
 assert (not (list_ELEMENT_is_empty items))
 assert EXPECTED
 assert (== (list_ELEMENT_capacity items) AFTER_PUSH)
 (list_ELEMENT_free items)
 return 0
}
shadow main { assert (== (main) 0) }
'''.replace('ELEMENT', element).replace('VALUE', value).replace('EXPECTED', expected).replace('CAPACITY', str(capacity)).replace('AFTER_PUSH', str(capacity if capacity else 8))
                    self.check(source)
                    self.check_vm(source)

    def test_original_boolean_list_fixture(self):
        source = (ROOT/'tests/nl_types_bool_list.nano').read_text()
        report = self.check(source)
        self.assertEqual(report['test_count'], 6)
        self.check_vm(source)

    def test_callable_binding_is_selected_before_arguments(self):
        source = '''struct Point { value:int }
fn first(value:int)->int { return (+ value 1) }
shadow first { assert (== (first 41) 42) }
fn second(value:int)->int { return 7 }
shadow second { assert (== (second 0) 7) }
let mut list_Point_with_capacity:fn(int)->int = first
fn retarget()->int { set list_Point_with_capacity second return 41 }
shadow retarget {
 assert (== (retarget) 41)
 assert (== (list_Point_with_capacity 0) 7)
}
fn main()->int {
 set list_Point_with_capacity first
 let selected:int = (list_Point_with_capacity (retarget))
 assert (== selected 42)
 assert (== (list_Point_with_capacity 0) 7)
 return 0
}
shadow main { assert (== (main) 0) }
'''
        self.check(source)
        self.check_vm(source)

    def test_capacity_expression_runs_once(self):
        source = '''let mut requests:int = 0
fn requested()->int { set requests (+ requests 1) return 9 }
shadow requested {
 let before:int = requests
 assert (== (requested) 9)
 assert (== requests (+ before 1))
}
fn main()->int {
 set requests 0
 let items:List<int> = (list_int_with_capacity (requested))
 assert (== requests 1)
 assert (== (list_int_capacity items) 9)
 (list_int_free items)
 return 0
}
shadow main { assert (== (main) 0) }
'''
        self.check(source)
        self.check_vm(source)

    def test_enum_reserved_list(self):
        source = '''enum Mode { Zero, Gap=17, Low=-3 }
fn probe()->int {
 let items:List<Mode> = (list_Mode_with_capacity 0)
 assert (list_Mode_is_empty items)
 assert (== (list_Mode_capacity items) 0)
 (list_Mode_push items Mode.Low)
 assert (== (list_Mode_capacity items) 8)
 let result:Mode = (list_Mode_get items 0)
 assert (not (list_Mode_is_empty items))
 (list_Mode_free items)
 return result
}
shadow probe { assert (== (probe) -3) }
fn main()->int { return (+ (probe) 3) }
shadow main { assert (== (main) 0) }
'''
        self.check(source)
        self.check_vm(source)

    def test_declared_compound_names_and_indirect_target(self):
        self.check('''struct Point { value:int }
fn list_Point_with_capacity(value:int)->int { return (+ value 1) }
shadow list_Point_with_capacity { assert (== (list_Point_with_capacity 41) 42) }
fn list_Point_is_empty(value:int)->bool { return (== value 42) }
shadow list_Point_is_empty { assert (list_Point_is_empty 42) }
fn main()->int {
 let items:List<Point> = (list_Point_new)
 (list_Point_push items Point { value:7 })
 assert (== (list_Point_length items) 1)
 (list_Point_free items)
 let saved:fn(int)->int = list_Point_with_capacity
 assert (== (saved 41) 42)
 assert (list_Point_is_empty (list_Point_with_capacity 41))
 return 0
}
shadow main { assert (== (main) 0) }
''')

    def test_compounds_refuse_wrong_arity_and_types(self):
        for call, diagnostic in [
            ('(list_Point_with_capacity)', 'E003'),
            ('(list_Point_with_capacity 1 2)', 'E003'),
            ('(list_Point_with_capacity true)', 'E001'),
            ('(list_Point_is_empty)', 'E003'),
            ('(list_Point_is_empty 42)', 'E001'),
            ('(list_Point_capacity 42)', 'E001'),
            ('(list_Point_is_empty (list_Other_new))', 'E001'),
        ]:
            with self.subTest(call=call):
                source = ('struct Point { value:int }\nstruct Other { value:int }\n'
                          'fn main()->int { '+call+' return 0 }\nshadow main { assert true }\n')
                self.check(source, reject=diagnostic)
                self.check_vm(source, reject=diagnostic)

    def test_failing_declared_shadow_preserves_output(self):
        self.check('''fn list_Point_with_capacity(value:int)->int { return value }
shadow list_Point_with_capacity { assert (== (list_Point_with_capacity 41) 42) }
fn main()->int { return 0 }
shadow main { assert true }
''', reject='Shadow tests failed')


if __name__ == '__main__':
    unittest.main()
