"""I check nominal identity at declared record array boundaries."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
DECL='struct First { a: int } struct Second { a: int } struct Holder { values: array<First> } union Values { Some { values: array<First> } }\n'
END='\nshadow main { assert (== (main) 0) }\n'
SELFHOST = os.environ.get('NANO_NOMINAL_ARRAY_SELFHOST')
ARRAY_TYPE_DIAGNOSTIC = 'declared nominal record type'
ARRAY_ELEMENT_DIAGNOSTIC = 'I require every record array element to retain its declared nominal identity.'

class NominalRecordArrays(unittest.TestCase):
    def compile(self, compiler, source, output):
        cmd = [ROOT/'bin/nano_vm', Path(SELFHOST).resolve(), '--'] if compiler == 'selfhost' else [ROOT/'bin'/compiler]
        cmd.extend([source, '-o', output])
        if compiler != 'nanoc_c':
            cmd.append('--emit-nvm')
        return subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=120)

    def mutation_compilers(self):
        compilers = ['nanoc_c', 'nano_virt']
        if SELFHOST:
            subprocess.run(
                [ROOT/'bin/nano_vm', '--verify-only', Path(SELFHOST).resolve()],
                cwd=ROOT, check=True, timeout=30,
            )
            compilers.append('selfhost')
        return compilers
    def test_wrong_nominal_contexts(self):
        programs = [
            ('fn main() -> int { let values: array<First> = (array_push [] Second { a: 2 }) return 0 }',
             ARRAY_TYPE_DIAGNOSTIC),
            ('fn main() -> int { let values: array<First> = (array_push (array_push [] First { a: 1 }) Second { a: 2 }) return 0 }',
             ARRAY_TYPE_DIAGNOSTIC),
            ('fn main() -> int { let initial: array<First> = [First { a: 1 }] let values: array<First> = (array_push initial Second { a: 2 }) return 0 }',
             ARRAY_TYPE_DIAGNOSTIC),
            ("fn main() -> int { let value: Values = Values.Some { values: [Second { a: 2 }] } return 0 }",
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('fn main() -> int { let values: array<First> = (array_new 2 Second { a: 2 }) return 0 }',
             ARRAY_TYPE_DIAGNOSTIC),
            ('fn main() -> int { let wrong: array<Second> = [Second { a: 2 }] let values: array<First> = (array_slice wrong 0 1) return 0 }',
             ARRAY_TYPE_DIAGNOSTIC),
            ('fn main() -> int { let mut values: array<First> = [] set values [Second { a: 2 }] return 0 }',
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('fn main() -> int { let values: array<First> = [Second { a: 2 }] return 0 }',
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('let values: array<First> = [Second { a: 2 }] fn main() -> int { return 0 }',
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('fn main() -> int { let holder: Holder = Holder { values: [Second { a: 2 }] } return 0 }',
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('fn values() -> array<First> { return [Second { a: 2 }] } shadow values { assert true } fn main() -> int { return 0 }',
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('fn take(values: array<First>) -> int { return 0 } shadow take { assert true } fn main() -> int { return (take [Second { a: 2 }]) }',
             ARRAY_ELEMENT_DIAGNOSTIC),
            ('fn main() -> int { let wrong: array<Second> = [Second { a: 2 }] let values: array<First> = wrong return 0 }',
             ARRAY_TYPE_DIAGNOSTIC),
        ]
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'bad.nano';output=root/'prior'
          for i, (program, diagnostic) in enumerate(programs):
            source.write_text(DECL+program+END)
            for compiler in compilers:
              with self.subTest(case=i,compiler=compiler):
                output.write_text('prior-output');p=self.compile(compiler,source,output)
                self.assertNotEqual(p.returncode,0)
                if compiler == 'selfhost':
                    self.assertIn('NSType checking failed', p.stdout+p.stderr)
                else:
                    self.assertIn(diagnostic, p.stdout + p.stderr)
                self.assertEqual(output.read_text(),'prior-output')
    def test_matching_and_empty_contexts_execute(self):
        source_text=DECL+'''let initial: array<First> = [First { a: 7 }]
fn take(values: array<First>) -> int { return (array_length values) }
shadow take { assert (== (take []) 0) }
fn values() -> array<First> { return [First { a: 2 }] }
shadow values { assert (== (take (values)) 1) }
fn main() -> int {
 let filled: array<First> = (array_new 2 First { a: 8 })
 let sliced: array<First> = (array_slice filled 0 1)
 assert (== (array_length sliced) 1)
 let empty: array<First> = []
 let entries: List<First> = (list_First_new)
 (list_First_push entries First { a: 12 })
 let from_list: array<First> = (array_push [] (list_First_get entries 0))
 assert (== (at from_list 0).a 12)
 let pushed: array<First> = (array_push (array_push [] First { a: 4 }) First { a: 9 })
 assert (== (array_length pushed) 2)
 assert (== (+ (at pushed 0).a (at pushed 1).a) 13)
 let holder: Holder = Holder { values: initial }
 assert (== (take holder.values) 1)
 assert (== (take empty) 0)
 assert (== (at (values) 0).a 2)
 return 0
}'''+END
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'good.nano';source.write_text(source_text)
          for compiler in self.mutation_compilers():
            with self.subTest(compiler=compiler):
              output=root/compiler;p=self.compile(compiler,source,output)
              self.assertEqual(p.returncode,0,p.stdout+p.stderr)
              cmd=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
              p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=30)
              self.assertEqual(p.returncode,0,p.stdout+p.stderr)
    def test_imported_record_identity(self):
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'left.nano').write_text('''module Left
pub struct Entry { a: int }
pub fn entries() -> array<Entry> { return [Entry { a: 7 }] }
shadow entries { assert (== (array_length (entries)) 1) }
pub fn take(values: array<Entry>) -> int { return (array_length values) }
shadow take { assert (== (take []) 0) }
''')
            (root / 'right.nano').write_text('module Right\npub struct Entry { a: int }\n')
            for owners in (('left',), ('right',), ('left', 'right')):
                source = root / 'main.nano'
                elements = ', '.join(f'{owner}.Entry {{ a: 3 }}' for owner in owners)
                source.write_text(f'''module "left.nano" as left
module "right.nano" as right
fn main() -> int {{
    let values: array<left.Entry> = (left.entries)
    assert (== (left.take values) 1)
    assert (== (left.take [{elements}]) {len(owners)})
    return 0
}}
''' + END)
                for compiler in compilers:
                    with self.subTest(owners=owners, compiler=compiler):
                        output = root / compiler
                        prior = b'prior-output\0'
                        output.write_bytes(prior)
                        result = self.compile(compiler, source, output)
                        diagnostics = result.stdout + result.stderr
                        if 'right' in owners:
                            self.assertNotEqual(result.returncode, 0, diagnostics)
                            if compiler == 'selfhost':
                                self.assertIn('NSType checking failed', diagnostics)
                                self.assertIn(
                                    'I require each array literal element to match its declared storage type.',
                                    diagnostics,
                                )
                            else:
                                self.assertIn(ARRAY_ELEMENT_DIAGNOSTIC, diagnostics)
                            self.assertEqual(output.read_bytes(), prior)
                        else:
                            self.assertEqual(result.returncode, 0, diagnostics)
                            command = [output] if compiler == 'nanoc_c' else [ROOT / 'bin/nano_vm', output]
                            run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
                            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_declared_push_keeps_its_result_identity(self):
        text=DECL+'''fn array_push(ignored: array<First>, item: First) -> array<Second> {
 return [Second { a: item.a }]
}
shadow array_push { assert (== (at (array_push [] First { a: 42 }) 0).a 42) }
fn main() -> int {
 let values: array<Second> = (array_push [] First { a: 42 })
 assert (== (at values 0).a 42)
 return 0
}'''+END
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'declared.nano';source.write_text(text)
            for compiler in self.mutation_compilers():
                with self.subTest(compiler=compiler):
                    output=root/compiler;compiled=self.compile(compiler,source,output)
                    self.assertEqual(compiled.returncode,0,compiled.stdout+compiled.stderr)
                    command=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                    run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
                    self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_imported_push_identity(self):
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for module in ('Left','Right'):
                (root/(module.lower()+'.nano')).write_text('module '+module+'\npub struct Entry { a: int }\n')
            for wrong in (False,True):
                source=root/'main.nano';output=root/'result'
                stored='right' if wrong else 'left'
                source.write_text('module "left.nano" as left\nmodule "right.nano" as right\n'
                    'fn main() -> int { let values: array<left.Entry> = '
                    '(array_push [] '+stored+'.Entry { a: 42 }) '
                    'assert (== (at values 0).a 42) return 0 }'+END)
                for compiler in compilers:
                    with self.subTest(wrong=wrong,compiler=compiler):
                        output.write_text('prior-output');p=self.compile(compiler,source,output)
                        if wrong:
                            self.assertNotEqual(p.returncode,0)
                            if compiler == 'selfhost':
                                self.assertIn('NSType checking failed', p.stdout+p.stderr)
                            else:
                                self.assertIn('declared nominal record type',p.stdout+p.stderr)
                            self.assertEqual(output.read_text(),'prior-output')
                        else:
                            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                            command=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                            run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
                            self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    # Issue #1179: array_set/array_push must refuse a distinct nominal record
    # through every receiver shape, including control-flow receivers.
    SET_BODY='fn pick(c: bool) -> int {\n let mut items: array<First> = [First { a: 1 }]\n let other: array<First> = [First { a: 5 }]\n %s\n return (at items 0).a\n}\nshadow pick { assert (== (pick true) %s) }\nfn main() -> int { return (- (pick true) %s) }'
    def set_program(self, statement, expected):
        return DECL+'fn make() -> Second { return Second { a: 3 } }\nshadow make { assert (== (make).a 3) }\n'+(self.SET_BODY % (statement, expected, expected))+END
    def test_array_set_refuses_distinct_records_through_receivers(self):
        statements=[
          '(array_set items 0 Second { a: 2 })',
          '(array_set (if true { items } else { items }) 0 Second { a: 2 })',
          '(array_set (if c { items } else { other }) 0 Second { a: 2 })',
          '(array_set (if false { other } else { items }) 0 Second { a: 2 })',
          '(array_set (if c { items } else { return 9 }) 0 Second { a: 2 })',
          '(array_set (if c { let alias: array<First> = items alias } else { other }) 0 Second { a: 2 })',
          '(array_set (cond (c items) (else other)) 0 Second { a: 2 })',
          '(array_set (cond ((not c) other) (c items) (else other)) 0 Second { a: 2 })',
          '(array_set (match 1 { 1 => items, _ => other }) 0 Second { a: 2 })',
          '(array_set { let alias: array<First> = items alias } 0 Second { a: 2 })',
          '(array_set (array_new 1 First { a: 1 }) 0 Second { a: 2 })',
          '(array_set (array_slice items 0 1) 0 Second { a: 2 })',
          'let wrong: Second = Second { a: 2 } (array_set (if c { items } else { items }) 0 wrong)',
          '(array_set (if c { items } else { items }) 0 (make))',
          '(array_set items 0 (cond (true First { a: 2 }) (else Second { a: 9 })))',
          '(array_set items 0 (match 1 { 1 => First { a: 2 }, _ => Second { a: 9 } }))',
          '(array_push (if c { items } else { other }) Second { a: 2 })',
        ]
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'bad.nano';output=root/'prior'
          for statement in statements:
            source.write_text(self.set_program(statement,'1'))
            for compiler in compilers:
              with self.subTest(case=statement,compiler=compiler):
                output.write_text('prior-output');p=self.compile(compiler,source,output)
                self.assertNotEqual(p.returncode,0,p.stdout+p.stderr)
                diagnostics = p.stdout+p.stderr
                if compiler == 'selfhost':
                    self.assertIn('NSType checking failed', diagnostics)
                    self.assertRegex(diagnostics, r'I require the array mutation value|'
                                     r'value arms of an if expression to have the same type|'
                                     r'match arms must return same type')
                else:
                    self.assertIn('declared nominal record type', diagnostics)
                self.assertEqual(output.read_text(),'prior-output')
    def test_array_set_matching_receivers_pass_source_check(self):
        executed=[
          '(array_set items 0 First { a: 2 })',
          'let alias: array<First> = items (array_set alias 0 First { a: 2 })',
          'let value: First = First { a: 2 } (array_set items 0 value)',
          '(array_set (if c { items } else { other }) 0 First { a: 2 })',
          '(array_set (if c { items } else { return 9 }) 0 First { a: 2 })',
          '(array_set (cond (c items) (else other)) 0 First { a: 2 })',
          '(array_set (match 1 { 1 => items, _ => other }) 0 First { a: 2 })',
          '(array_set (cond (else items)) 0 First { a: 2 })',
          '(array_set (cond ' + ' '.join(['(false other)'] * 64)
          + ' (c items) (else other)) 0 First { a: 2 })',
          '(array_set (match 64 { ' + ', '.join(f'{i} => other' for i in range(64))
          + ', 64 => items, _ => other }) 0 First { a: 2 })',
        ]
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'good.nano'
          for statement in executed:
            source.write_text(self.set_program(statement,'2'))
            for compiler in compilers:
              with self.subTest(case=statement,compiler=compiler):
                output=root/compiler;p=self.compile(compiler,source,output)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                cmd=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=30)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)

    def test_array_set_joins_every_continuing_receiver_arm(self):
        receivers = {
            'if': '(if true { items } else { alternate })',
            'cond': '(cond (false alternate) (else items))',
            'match': '(match 1 { 1 => items, _ => alternate })',
            'block': '{ let alias = items (if true { alias } else { alternate }) }',
            'nested': '(if true { items } else { (if true { items } else { alternate }) })',
        }
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for form, receiver in receivers.items():
                for alternate_type, initial, stored, diagnostic in (
                    ('First', 'First { a: 5 }', '{ a: 2 }', None),
                    ('First', 'First { a: 5 }', 'Second { a: 2 }', 'declared nominal record type'),
                    ('Second', 'Second { a: 5 }', 'First { a: 2 }', 'same nominal array element type'),
                    ('int', '5', 'First { a: 2 }', 'same nominal array element type'),
                ):
                    source = root / 'receiver.nano'
                    untouched = '(at alternate 0)' if alternate_type == 'int' else '(at alternate 0).a'
                    source.write_text(DECL + f"""
fn main() -> int {{
    let items: array<First> = [First {{ a: 1 }}]
    let alternate: array<{alternate_type}> = [{initial}]
    (array_set {receiver} 0 {stored})
    assert (== (at items 0).a 2)
    assert (== {untouched} 5)
    return 0
}}
""" + END)
                    for compiler in compilers:
                        with self.subTest(form=form, stored=stored, alternate=alternate_type, compiler=compiler):
                            output = root / compiler
                            prior = b'prior-output\n\0'
                            output.write_bytes(prior)
                            compiled = self.compile(compiler, source, output)
                            if diagnostic:
                                if compiler == 'selfhost':
                                    self.assertIn('NSType checking failed', compiled.stdout + compiled.stderr)
                                    expected_diagnostic = {
                                        'declared nominal record type': 'I require the array mutation value',
                                        'same nominal array element type': (
                                            'match arms must return same type' if form == 'match'
                                            else 'value arms of an if expression to have the same type'
                                        ),
                                    }[diagnostic]
                                else:
                                    expected_diagnostic = diagnostic
                                self.assertNotEqual(compiled.returncode, 0)
                                self.assertIn(expected_diagnostic, compiled.stdout + compiled.stderr)
                                self.assertEqual(output.read_bytes(), prior)
                            else:
                                self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                                command = [output] if compiler == 'nanoc_c' else [ROOT / 'bin/nano_vm', output]
                                run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
                                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_array_set_rejects_the_reported_source_before_publication(self):
        source_text = """struct First { a: int }
struct Second { a: int }
fn main() -> int {
    let items: array<First> = [First { a: 1 }]
    (array_set (if true { items } else { items }) 0 Second { a: 2 })
    return 0
}
shadow main { assert (== (main) 0) }
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'reported.nano'
            source.write_text(source_text)
            for compiler in self.mutation_compilers():
                with self.subTest(compiler=compiler):
                    output = root / compiler
                    prior = b'prior-output\n\0'
                    output.write_bytes(prior)
                    compiled = self.compile(compiler, source, output)
                    self.assertNotEqual(compiled.returncode, 0)
                    diagnostics = compiled.stdout + compiled.stderr
                    if compiler == 'selfhost':
                        self.assertIn('NSType checking failed', diagnostics)
                        self.assertIn('I require the array mutation value', diagnostics)
                    else:
                        self.assertIn('declared nominal record type', diagnostics)
                    self.assertEqual(output.read_bytes(), prior)

    def test_array_set_uses_the_continuing_nonlocal_return_receiver(self):
        source_text = """struct Entry { value: int }
fn replace(entries: array<Entry>, leave: bool) -> int {
    (array_set (if leave { return 9 } else { let alias = entries alias }) 0 { value: 7 })
    return 0
}
shadow replace {
    let entries: array<Entry> = [Entry { value: 1 }]
    assert (== (replace entries true) 9)
    assert (== (at entries 0).value 1)
    assert (== (replace entries false) 0)
    assert (== (at entries 0).value 7)
}
fn main() -> int {
    let entries: array<Entry> = [Entry { value: 1 }]
    assert (== (replace entries true) 9)
    assert (== (at entries 0).value 1)
    assert (== (replace entries false) 0)
    return (- (at entries 0).value 7)
}
shadow main { assert (== (main) 0) }
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'exits.nano'
            source.write_text(source_text)
            for compiler in self.mutation_compilers():
                with self.subTest(compiler=compiler):
                    output = root / compiler
                    compiled = self.compile(compiler, source, output)
                    self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                    command = [output] if compiler == 'nanoc_c' else [ROOT / 'bin/nano_vm', output]
                    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_control_flow_mutations_evaluate_only_the_selected_receiver(self):
        receivers = {
            'if': 'if (== (mark trace 1) choice) { (mark trace 2) items } else { (mark trace 6) other }',
            'cond': 'cond ((== (mark trace 1) choice) (select trace 2 items)) (else (select trace 6 other))',
            'match': 'match (+ (mark trace 1) choice) { 0 => (select trace 2 items), _ => (select trace 6 other) }',
            'match_block': 'match (+ (mark trace 1) choice) { 0 => { let alias: array<First> = items (mark trace 2) alias }, _ => { let alias: array<First> = other (mark trace 6) alias } }',
            'block': '{ let alias: array<First> = (if (== (mark trace 1) choice) { (mark trace 2) items } else { (mark trace 6) other }) alias }',
            'block_return': '{ (mark trace 1) if (!= choice 0) { return 9 } (mark trace 2) items }',
            'cond_return': 'cond ((!= (mark trace 1) choice) { return 9 }) (else { (mark trace 2) items })',
            'if_return': 'if (!= (mark trace 1) choice) { return 9 } else { (mark trace 2) items }',
            'match_return': 'match (+ (mark trace 1) choice) { 1 => { return 9 }, _ => { (mark trace 2) items } }',
        }
        helpers = '''
fn mark(trace: array<int>, token: int) -> int {
    (array_push trace token)
    return 0
}
shadow mark {
    let trace: array<int> = []
    assert (== (mark trace 3) 0)
    assert (== (at trace 0) 3)
}
fn select(trace: array<int>, token: int, entries: array<First>) -> array<First> {
    (mark trace token)
    return entries
}
shadow select {
    let trace: array<int> = []
    assert (== (at (select trace 2 [First { a: 5 }]) 0).a 5)
    assert (== (at trace 0) 2)
}
fn stored(trace: array<int>) -> First {
    (mark trace 4)
    return First { a: 8 }
}
shadow stored {
    let trace: array<int> = []
    assert (== (stored trace).a 8)
    assert (== (at trace 0) 4)
}
'''
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'mutation.nano'
            for form, receiver in receivers.items():
                for operation in ('array_set', 'array_push'):
                    push = operation == 'array_push'
                    exits = form.endswith('_return')
                    index = '' if push else '(mark trace 3) '
                    position = int(push)
                    alternate_length = 1 if exits else (3 if push else 4)
                    statement = f'({operation} ({receiver}) {index}(stored trace))'
                    if push:
                        statement = f'assert (== (array_length {statement}) 2)'
                    source.write_text(DECL + helpers + f'''
fn mutate(choice: int, trace: array<int>) -> int {{
    let mut items: array<First> = [First {{ a: 1 }}]
    let mut other: array<First> = [First {{ a: 5 }}]
    let alias: int = 7
    {statement}
    assert (== alias 7)
    assert (== (at trace 0) 1)
    assert (== (at trace 1) (if (== choice 0) {{ 2 }} else {{ 6 }}))
    {'assert (== (at trace 2) 3)' if not push else ''}
    assert (== (at trace {2 if push else 3}) 4)
    assert (== (array_length trace) {3 if push else 4})
    if (== choice 0) {{
        assert (== (at items {position}).a 8)
        assert (== (at other 0).a 5)
        assert (== (array_length other) 1)
    }} else {{
        assert (== (at other {position}).a 8)
        assert (== (at items 0).a 1)
        assert (== (array_length items) 1)
    }}
    return 0
}}
shadow mutate {{
    let selected: array<int> = []
    let alternate: array<int> = []
    assert (== (mutate 0 selected) 0)
    assert (== (mutate 1 alternate) {9 if exits else 0})
    assert (== (array_length alternate) {alternate_length})
}}
fn main() -> int {{
    let selected: array<int> = []
    let alternate: array<int> = []
    assert (== (mutate 0 selected) 0)
    assert (== (mutate 1 alternate) {9 if exits else 0})
    assert (== (array_length alternate) {alternate_length})
    return 0
}}
''' + END)
                    for compiler in compilers:
                        with self.subTest(form=form, operation=operation, compiler=compiler):
                            output = root / compiler
                            compiled = self.compile(compiler, source, output)
                            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                            command = [output] if compiler == 'nanoc_c' else [ROOT / 'bin/nano_vm', output]
                            run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
                            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_control_flow_mutations_use_float_storage(self):
        program = '''
fn main() -> int {
    let mut first: array<float> = [1.5]
    let mut second: array<float> = [2.5]
    (array_set (if false { first } else { second }) 0 3.5)
    (array_set { let alias: array<float> = first alias } 0 4.5)
    (array_push (cond (false second) (else first)) 5.5)
    (array_push (match 1 { 0 => first, _ => second }) 6.5)
    assert (== (at first 0) 4.5)
    assert (== (at first 1) 5.5)
    assert (== (at second 0) 3.5)
    assert (== (at second 1) 6.5)
    return 0
}
''' + END
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'float.nano'
            source.write_text(program)
            for compiler in self.mutation_compilers():
                with self.subTest(compiler=compiler):
                    output = root / compiler
                    compiled = self.compile(compiler, source, output)
                    self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                    command = [output] if compiler == 'nanoc_c' else [ROOT / 'bin/nano_vm', output]
                    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_array_set_imported_record_identity(self):
        compilers = self.mutation_compilers()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for module in ('Left','Right'):
                (root/(module.lower()+'.nano')).write_text('module '+module+'\npub struct Entry { a: int }\n')
            for wrong in (False,True):
                source=root/'main.nano';output=root/'result'
                stored='right' if wrong else 'left'
                source.write_text('module "left.nano" as left\nmodule "right.nano" as right\n'
                    'fn main() -> int { let mut values: array<left.Entry> = [left.Entry { a: 1 }] '
                    '(array_set values 0 '+stored+'.Entry { a: 42 }) '
                    'assert (== (at values 0).a 42) return 0 }'+END)
                for compiler in compilers:
                    with self.subTest(wrong=wrong,compiler=compiler):
                        output.write_text('prior-output');p=self.compile(compiler,source,output)
                        if wrong:
                            self.assertNotEqual(p.returncode,0)
                            if compiler == 'selfhost':
                                self.assertIn('NSType checking failed', p.stdout+p.stderr)
                                self.assertIn('I require the array mutation value', p.stdout+p.stderr)
                            else:
                                self.assertIn('declared nominal record type',p.stdout+p.stderr)
                            self.assertEqual(output.read_text(),'prior-output')
                        else:
                            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                            command=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                            run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
                            self.assertEqual(run.returncode,0,run.stdout+run.stderr)

if __name__=='__main__':unittest.main()
