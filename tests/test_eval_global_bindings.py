"""I retain checked global identity across caller-local collisions and producers (#1147)."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT/'bin'

WITNESS = '''let slots: array<int> = [41]
fn fetch() -> int { return (at slots 0) }
shadow fetch { assert (== (fetch) 41) }
fn caller() -> int {
    let slots: array<int> = []
    return (fetch)
}
shadow caller { assert (== (caller) 41) }
fn main() -> int { return 0 }
'''

OWNER = '''module owned_globals
pub let mut count: int = 41
pub let mut text: string = "global"
fn add_one(value: int) -> int { return (+ value 1) }
shadow add_one { assert (== (add_one 1) 2) }
fn add_many(value: int) -> int { return (+ value 100) }
shadow add_many { assert (== (add_many 1) 101) }
pub let mut apply: fn(int) -> int = add_one
pub fn swap() -> int { set apply add_many return 1 }
shadow swap { set apply add_one assert (== (swap) 1) assert (== (apply 1) 101) }
pub fn reset() -> void { set count 41 set text "global" set apply add_one }
shadow reset { (reset) assert (== count 41) assert (== text "global") assert (== (apply 1) 2) }
'''

MODULE_MAIN = '''module "owner.nano" as globals
fn read_and_write() -> int {
    set globals.count (+ globals.count 1)
    assert (== globals.text "global")
    set globals.text "changed"
    let retained: fn(int) -> int = globals.apply
    let answer: int = (globals.apply (globals.swap))
    assert (== (retained 1) 2)
    assert (== answer 2)
    assert (== (globals.apply 1) 101)
    assert (== globals.text "changed")
    return globals.count
}
shadow read_and_write { (globals.reset) assert (== (read_and_write) 42) }
fn caller() -> int {
    (globals.reset)
    let count: int = -7
    let text: string = "caller"
    let answer: int = (read_and_write)
    assert (== count -7)
    assert (== text "caller")
    return answer
}
shadow caller { assert (== (caller) 42) }
fn main() -> int { (println (caller)) return 0 }
'''


def run(command, timeout=180):
    result = subprocess.run([str(part) for part in command], cwd=ROOT,
                            capture_output=True, text=True, timeout=timeout)
    return result


class EvalGlobalBindings(unittest.TestCase):
    def checked(self, command, timeout=180):
        result = run(command, timeout)
        self.assertEqual(result.returncode, 0,
                         f'{shlex.join(map(str, command))}\n{result.stdout}{result.stderr}')
        return result.stdout

    def routes(self, source, directory, seed_native=True):
        """I yield (route, stdout) for every producer/runtime pair I qualify."""
        if seed_native:
            # The C seed runs every shadow in the C interpreter before publication.
            product = directory/'seed-native'
            product.write_bytes(b'prior')
            self.checked([BIN/'nanoc_c', source, '-o', product])
            yield 'c-interpreter+seed-native', self.checked([product])
        module = directory/'main.nvm'
        self.checked([BIN/'nano_virt', source, '--emit-nvm', '-o', module])
        yield 'nanoisa-vm', self.checked([BIN/'nano_vm', module])
        generated, native = directory/'nvm2c.c', directory/'nvm2c.native'
        self.checked([BIN/'nvm2c', module, '-o', generated])
        runtime = [BIN/'nano_aot_runtime.o', *native_link_flags(), '-lm']
        if sys.platform.startswith('linux'):
            runtime += ['-Wl,--export-dynamic', '-ldl']
        self.checked([*shlex.split(os.environ.get('CC', 'cc')), '-std=c11', '-Wall', '-Wextra',
                      '-Werror', generated, '-o', native, *runtime])
        yield 'nanoisa-nvm2c-native', self.checked([native])

    def test_unchanged_witness_publishes(self):
        with tempfile.TemporaryDirectory(prefix='nano-1147-witness-') as name:
            directory = Path(name)
            source = directory/'fixture.nano'
            source.write_text(WITNESS)
            seen = []
            for route, output in self.routes(source, directory):
                with self.subTest(route=route):
                    self.assertEqual(output, '')
                seen.append(route)
            self.assertEqual(len(seen), 3)

    def test_annotated_record_spread_publishes(self):
        with tempfile.TemporaryDirectory(prefix='nano-1805-') as name:
            directory = Path(name)
            source = directory/'spread.nano'
            product = directory/'seed-native'
            source.write_text('''struct Item { value: int }
struct Pair { value: int, extra: int }
let initial: Item = {..Item { value: 0 }, value: 7}
let inherited: Item = {..Pair { value: 7, extra: 9 }}
fn main() -> int { assert (== inherited.value 7) (println initial.value) return 0 }
shadow main { assert (== initial.value 7) assert (== inherited.value 7) }
''')
            self.checked([BIN/'nanoc_c', source, '-o', product])
            self.assertEqual(self.checked([product]), '7\n')

            previous = product.read_bytes()
            for declaration, diagnostic in (
                ('let initial = {..Item { value: 0 }, value: 7}',
                 'I require a declared type for an anonymous record literal.'),
                ('let initial: Item = {..0, value: 7}',
                 'I require a declared record source for a spread.'),
                ('let initial: Item = {..Flag { value: true }}',
                 "I require the spread source to supply field 'value' with its declared type."),
                ('let initial: Item = {..Other { extra: 7 }}',
                 "I require the spread source to supply field 'value' with its declared type."),
            ):
                with self.subTest(declaration=declaration):
                    source.write_text('struct Item { value: int }\n'
                                      'struct Flag { value: bool }\n'
                                      'struct Other { extra: int }\n' + declaration +
                                      '\nfn main() -> int { return 0 }\n')
                    result = run([BIN/'nanoc_c', source, '-o', product])
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(diagnostic, result.stderr)
                    self.assertEqual(product.read_bytes(), previous)

    def test_runtime_collisions(self):
        with tempfile.TemporaryDirectory(prefix='nano-1147-runtime-') as name:
            directory = Path(name)
            for route, output in self.routes(ROOT/'tests/eval_global_bindings.nano', directory):
                with self.subTest(route=route):
                    self.assertEqual(output, '42\n')

    def test_qualified_global_storage_and_callee_order(self):
        with tempfile.TemporaryDirectory(prefix='nano-1147-module-') as name:
            directory = Path(name)
            (directory/'owner.nano').write_text(OWNER)
            source = directory/'main.nano'
            source.write_text(MODULE_MAIN)
            for route, output in self.routes(source, directory, seed_native=False):
                with self.subTest(route=route):
                    self.assertEqual(output, '42\n')
            # The C interpreter runs every shadow before legacy AST-to-C emission.
            # That emission still refuses qualified globals under #986; I keep the
            # refusal explicit and prove the shadows themselves passed.
            product = directory/'seed-native'
            product.write_bytes(b'prior')
            result = run([BIN/'nanoc_c', source, '-o', product])
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('Shadow tests failed', result.stderr)
            self.assertNotIn('Runtime Error', result.stderr)
            self.assertIn('C compilation failed', result.stderr)
            self.assertEqual(product.read_bytes(), b'prior')
            # Control: a caller-local assertion change is observed by the interpreter.
            source.write_text(MODULE_MAIN.replace('(== count -7)', '(== count -8)'))
            result = run([BIN/'nanoc_c', source, '-o', product])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Shadow tests failed', result.stderr)
            self.assertEqual(product.read_bytes(), b'prior')

if __name__ == '__main__':
    unittest.main()
