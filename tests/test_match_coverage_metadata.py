"""I retain checked match sites without making advisory claims execution authority."""
import ast
import os
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = [Path(p) for p in os.environ.get('NANOLANG_MATCH_COMPILERS', str(ROOT/'bin/nano_virt')).split(os.pathsep) if p]


RESOURCE_MATCH = """resource struct Handle { fd: int }
union Choice { Some { item: Handle }, None {} }

fn statement(value: Choice) -> int {
    match value {
        Some(payload) => {
            let Choice.Some { item } = payload
            let Handle { fd } = item
            return fd
        }
        None(payload) => { return 0 }
    }
}
shadow statement {
    assert (== (statement Choice.Some { item: Handle { fd: 3 } }) 3)
    assert (== (statement Choice.None {}) 0)
}

fn expression(value: Choice) -> int {
    return match value {
        Some(payload) => {
            let Choice.Some { item } = payload
            let Handle { fd } = item
            fd
        }
        None(payload) => 0
    }
}
shadow expression {
    assert (== (expression Choice.Some { item: Handle { fd: 4 } }) 4)
    assert (== (expression Choice.None {}) 0)
}

fn main() -> int {
    assert (== (statement Choice.None {}) 0)
    assert (== (statement Choice.Some { item: Handle { fd: 7 } }) 7)
    assert (== (expression Choice.None {}) 0)
    assert (== (expression Choice.Some { item: Handle { fd: 8 } }) 8)
    return 0
}
shadow main { assert (== (main) 0) }
"""


class MatchCoverageMetadata(unittest.TestCase):
    def run_checked(self, argv, expected=0):
        result = subprocess.run(list(map(str, argv)), cwd=ROOT, text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout

    def test_checked_sites_and_advisory_transport(self):
        source = '''module "other.nano" as other
union Choice { Yes {value:int}, No {} }
fn choose(c:Choice)->int { return match c { Yes(v) if false => 99 Yes(v) => v.value No(n) => 0 } }
fn select(n:int)->int { return match n { 1 if true => 1 _ => 2 } }
fn main()->int { assert (== (choose Choice.Yes {value:7}) 7) assert (== (select 9) 2) assert (== (other.pick 4) 8) return 0 }
'''
        with tempfile.TemporaryDirectory(prefix='nano-match-facts-') as directory:
            work = Path(directory)
            src = work/'case.nano'
            src.write_text(source)
            (work/'other.nano').write_text('pub fn pick(n:int)->int { return match n { _ if true => 8 } }\n')
            self.check_transport(work, src, [
                ('choose', 2, 'case.nano'),
                ('select', 1, 'case.nano'),
                ('pick', 1, 'other.nano'),
            ])

    def test_checked_resource_match_sites_and_advisory_transport(self):
        with tempfile.TemporaryDirectory(prefix='nano-resource-match-facts-') as directory:
            work = Path(directory)
            src = work/'resource.nano'
            src.write_text(RESOURCE_MATCH)
            self.check_transport(work, src, [
                ('statement', 2, 'resource.nano'),
                ('expression', 2, 'resource.nano'),
            ])

    def test_resource_profile_checks_concrete_generic_union_layouts(self):
        src = ROOT/'tests/nanoisa/fixtures/affine_scalar_union_instances.nano'
        with tempfile.TemporaryDirectory(prefix='nano-concrete-match-facts-') as directory:
            self.check_transport(Path(directory), src, [
                (name, 2, src.name) for name in
                ('statement_int', 'match_int', 'statement_float', 'match_float', 'main')
            ])

    def test_checked_imported_resource_match_sites(self):
        with tempfile.TemporaryDirectory(prefix='nano-imported-match-facts-') as directory:
            work = Path(directory)
            dep = work/'owned_dep.nano'
            dep.write_text(RESOURCE_MATCH.replace('fn main()', 'pub fn exercise()')
                           .replace('shadow main', 'shadow exercise').replace('(main)', '(exercise)'))
            src = work/'root.nano'
            src.write_text('''module "owned_dep.nano" as dep
fn main() -> int { assert (== (dep.exercise) 0) return 0 }
shadow main { assert (== (main) 0) }
''')
            self.check_transport(work, src, [
                ('statement', 2, dep.name),
                ('expression', 2, dep.name),
            ])

    def test_initializer_matches_retain_their_declaring_files(self):
        for owned_profile in (False, True):
            with self.subTest(owned_profile=owned_profile), tempfile.TemporaryDirectory(
                    prefix='nano-initializer-match-facts-') as directory:
                work = Path(directory)
                initializer = 'let value{suffix}: int = match {scrutinee} {{ {arms} }}\n'
                expected = []
                for suffix, result in (('A', 3), ('B', 4), ('C', 5)):
                    path = work/f'unit{suffix}.nano'
                    if owned_profile:
                        declaration = f'union Choice{suffix} {{ Yes {{}}, No {{}} }}\n'
                        declaration += f'let selected{suffix}: Choice{suffix} = Choice{suffix}.Yes {{}}\n'
                        scrutinee = f'selected{suffix}'
                        arms = f'Yes(p) => {result} No(p) => 0'
                    else:
                        declaration = '\n\n'
                        scrutinee = '1'
                        arms = f'_ => {result}'
                    source = declaration + initializer.format(suffix=suffix, scrutinee=scrutinee, arms=arms)
                    if suffix == 'C':
                        source += 'module "unitA.nano" as a\nmodule "unitB.nano" as b\n'
                        if owned_profile:
                            source += 'resource struct Handle { fd: int }\n'
                        source += 'fn main() -> int {\n'
                        if owned_profile:
                            source += '''    let owned: Handle = Handle { fd: 6 }
    let Handle { fd } = owned
    assert (== fd 6)
'''
                        source += '''    assert (== (a.readA) 3)
    assert (== (b.readB) 4)
    assert (== valueC 5)
    return 0
}
shadow main { assert (== (main) 0) }
'''
                    else:
                        source += f'pub fn read{suffix}() -> int {{ return value{suffix} }}\n'
                        source += f'shadow read{suffix} {{ assert (== (read{suffix}) {result}) }}\n'
                    path.write_text(source)
                    expected.append(('main' if owned_profile else '__init__',
                                     2 if owned_profile else 1, path.name))
                self.check_transport(work, work/'unitC.nano', expected, original_position=(3, 19))

    def check_transport(self, work, src, expected, original_position=None):
        for driver in DRIVERS:
            with self.subTest(driver=driver):
                module = work/'case.nvm'
                self.run_checked([driver, src, '--emit-nvm', '-o', module])
                canonical = self.run_checked([ROOT/'bin/nanoisa', 'dump', module])
                lines = canonical.splitlines()
                strings = [ast.literal_eval(line[8:]).encode('latin1') for line in lines
                           if line.startswith('.string ')]
                functions = [shlex.split(line)[1] for line in lines if line.startswith('.function ')]
                entries = [line for line in lines if line.startswith('.metadata ')
                           and strings[int(line.split()[1])] == b'nano.match.v1']
                self.assertEqual(len(entries), len(expected), canonical)
                facts = []
                original_positions = set()
                for entry in entries:
                    data = strings[int(entry.split()[2])]
                    function, line, column, coverage, coordinates, reserved, length = struct.unpack('<IIIBBHI', data[:20])
                    self.assertLess(function, len(functions))
                    self.assertGreater(line, 0)
                    self.assertGreater(column, 0)
                    self.assertEqual(reserved, 0)
                    self.assertEqual(length, len(data)-20)
                    self.assertIn(coordinates, (1, 2))
                    if coordinates == 1:
                        original_positions.add((line, column))
                    name = functions[function].removeprefix('__nano_module_0_')
                    path = Path(os.fsdecode(data[20:])).name
                    facts.append((name, coverage, path))
                self.assertCountEqual(facts, expected)
                if original_position is not None and original_positions:
                    self.assertEqual(original_positions, {original_position})
                assembly = work/'cycle.nasm'
                rebuilt = work/'cycle.nvm'
                assembly.write_text(canonical)
                self.run_checked([ROOT/'bin/nanoisa', 'asm', assembly, '-o', rebuilt])
                self.assertEqual(module.read_bytes(), rebuilt.read_bytes())
                self.run_checked([ROOT/'bin/nano_vm', module])
                native = work/'case.c'
                binary = work/'case'
                self.run_checked([ROOT/'bin/nvm2c', module, '-o', native])
                original_c = native.read_bytes()
                self.run_checked(shlex.split(os.environ.get('CC', 'cc')) + [
                    '-std=c11', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                    '-fno-sanitize-recover=all', native, '-lm', '-o', binary,
                ])
                self.run_checked([binary])
                # I reuse pooled values safely while forging a different positive claim.
                forged = lines.copy()
                entry = entries[0]
                value = bytearray(strings[int(entry.split()[2])])
                value[12] = 2 if value[12] == 1 else 1
                value = bytes(value)
                if value in strings:
                    replacement = strings.index(value)
                else:
                    replacement = len(strings)
                    first_metadata = next(i for i, text in enumerate(forged) if text.startswith('.metadata '))
                    forged.insert(first_metadata, '.string "' + ''.join('\\x%02x' % b for b in value) + '"')
                forged[forged.index(entry)] = f'.metadata {entry.split()[1]} {replacement}'
                variants = [[line for line in lines if line not in entries], forged, lines + [entries[0]]]
                for changed in variants:
                    assembly.write_text('\n'.join(changed)+'\n')
                    self.run_checked([ROOT/'bin/nanoisa', 'asm', assembly, '-o', rebuilt])
                    self.run_checked([ROOT/'bin/nano_vm', rebuilt])
                    self.run_checked([ROOT/'bin/nvm2c', rebuilt, '-o', native])
                    self.assertEqual(original_c, native.read_bytes())

    def test_owned_global_inline_union_scrutinee(self):
        source = '''union Choice { Yes {}, No {} }
let selected: int = match Choice.Yes {} { Yes(p) => 3 No(p) => 0 }
resource struct Handle { fd: int }
fn main() -> int {
    let owned: Handle = Handle { fd: 6 }
    let Handle { fd } = owned
    assert (== fd 6)
    assert (== selected 3)
    return 0
}
shadow main { assert (== (main) 0) }
'''
        with tempfile.TemporaryDirectory(prefix='nano-owned-global-match-') as directory:
            work = Path(directory)
            src = work / 'inline.nano'
            src.write_text(source)
            self.check_transport(work, src, [('main', 2, src.name)], original_position=(2, 21))

    def test_generic_templates_remain_unknown(self):
        with tempfile.TemporaryDirectory(prefix='nano-match-generic-') as directory:
            work = Path(directory); src = work/'generic.nano'; output = work/'generic.nvm'
            src.write_text('fn tally(value:T)->int {return match 1 {_ => 7}}\n'
                           'fn main()->int {assert (== (tally true) 7) assert (== (tally 9) 7) return 0}\n')
            for driver in DRIVERS:
                with self.subTest(driver=driver):
                    self.run_checked([driver, src, '--emit-nvm', '-o', output])
                    lines = self.run_checked([ROOT/'bin/nanoisa', 'dump', output]).splitlines()
                    strings = [ast.literal_eval(line[8:]).encode('latin1') for line in lines if line.startswith('.string ')]
                    values = [strings[int(line.split()[2])] for line in lines if line.startswith('.metadata ')
                              and strings[int(line.split()[1])] == b'nano.match.v1']
                    self.assertGreaterEqual(len(values), 2)
                    self.assertTrue(all(value[12] == 0 for value in values), values)
                    self.run_checked([ROOT/'bin/nano_vm', output])
                    native = work/'generic.c'; binary = work/'generic'
                    self.run_checked([ROOT/'bin/nvm2c', output, '-o', native])
                    self.run_checked(shlex.split(os.environ.get('CC', 'cc')) + ['-std=c11', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined', str(native), '-lm', '-o', str(binary)])
                    self.run_checked([binary])

    def test_refusal_preserves_output(self):
        sources = [
            'fn main()->int { return match 1 { 1 => 2 } }',
            'fn main()->int { return match 1 { _ if false => 2 } }',
            'fn main()->int { return match 1 { _ => 2 1 => 3 } }',
            'union Choice { Yes {}, No {} } fn main()->int { return match Choice.Yes {} { Yes(y) => 2 } }',
            RESOURCE_MATCH.replace('        None(payload) => { return 0 }\n', ''),
            RESOURCE_MATCH.replace('        None(payload) => 0\n', ''),
            '''union Choice { Yes {}, No {} }
let selected: int = match Choice.Yes {} { Yes(p) => 3 }
resource struct Handle { fd: int }
fn main() -> int {
    let owned: Handle = Handle { fd: 6 }
    let Handle { fd } = owned
    assert (== fd 6)
    return selected
}
shadow main { assert (== (main) 3) }
''',
        ]
        with tempfile.TemporaryDirectory(prefix='nano-match-refuse-') as directory:
            work = Path(directory); src = work/'bad.nano'; output = work/'keep.nvm'
            for driver in DRIVERS:
                for source in sources:
                    with self.subTest(driver=driver, source=source):
                        src.write_text(source); output.write_bytes(b'previous product')
                        p = subprocess.run([str(driver), str(src), '--emit-nvm', '-o', str(output)], cwd=ROOT, text=True, capture_output=True, timeout=180)
                        self.assertNotEqual(p.returncode, 0, p.stdout+p.stderr)
                        self.assertEqual(output.read_bytes(), b'previous product')


if __name__ == '__main__':
    unittest.main()
