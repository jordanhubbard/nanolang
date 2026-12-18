"""I check nominal array identity at declared C-frontend boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
DECL='struct First { a: int } struct Second { a: int } struct Holder { values: array<First> } union Values { Some { values: array<First> } }\n'
END='\nshadow main { assert (== (main) 0) }\n'
class NominalRecordArrays(unittest.TestCase):
    def compile(self, compiler, source, output):
        cmd=[ROOT/'bin'/compiler,source,'-o',output]
        if compiler=='nano_virt':cmd.append('--emit-nvm')
        return subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=120)
    def test_wrong_nominal_contexts(self):
        programs=[
          'fn main() -> int { let values: array<First> = (array_push [] Second { a: 2 }) return 0 }',
          'fn main() -> int { let values: array<First> = (array_push (array_push [] First { a: 1 }) Second { a: 2 }) return 0 }',
          'fn main() -> int { let initial: array<First> = [First { a: 1 }] let values: array<First> = (array_push initial Second { a: 2 }) return 0 }',
          "fn main() -> int { let value: Values = Values.Some { values: [Second { a: 2 }] } return 0 }",
          'fn main() -> int { let values: array<First> = (array_new 2 Second { a: 2 }) return 0 }',
          'fn main() -> int { let wrong: array<Second> = [Second { a: 2 }] let values: array<First> = (array_slice wrong 0 1) return 0 }',
          'fn main() -> int { let mut values: array<First> = [] set values [Second { a: 2 }] return 0 }',
          'fn main() -> int { let values: array<First> = [Second { a: 2 }] return 0 }',
          'let values: array<First> = [Second { a: 2 }] fn main() -> int { return 0 }',
          'fn main() -> int { let holder: Holder = Holder { values: [Second { a: 2 }] } return 0 }',
          'fn values() -> array<First> { return [Second { a: 2 }] } shadow values { assert true } fn main() -> int { return 0 }',
          'fn take(values: array<First>) -> int { return 0 } shadow take { assert true } fn main() -> int { return (take [Second { a: 2 }]) }',
          'fn main() -> int { let wrong: array<Second> = [Second { a: 2 }] let values: array<First> = wrong return 0 }',
        ]
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'bad.nano';output=root/'prior'
          for i,program in enumerate(programs):
            source.write_text(DECL+program+END)
            for compiler in ('nanoc_c','nano_virt'):
              with self.subTest(case=i,compiler=compiler):
                output.write_text('prior-output');p=self.compile(compiler,source,output)
                self.assertNotEqual(p.returncode,0)
                self.assertIn('declared nominal record type',p.stdout+p.stderr)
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
          for compiler in ('nanoc_c','nano_virt'):
            with self.subTest(compiler=compiler):
              output=root/compiler;p=self.compile(compiler,source,output)
              self.assertEqual(p.returncode,0,p.stdout+p.stderr)
              cmd=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
              p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=30)
              self.assertEqual(p.returncode,0,p.stdout+p.stderr)
    def test_imported_record_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp)
          (root/'left.nano').write_text('module Left\npub struct Entry { a: int }\npub fn entries() -> array<Entry> { return [Entry { a: 7 }] }\nshadow entries { assert (== (array_length (entries)) 1) }\npub fn take(values: array<Entry>) -> int { return (array_length values) }\nshadow take { assert (== (take []) 0) }\n')
          (root/'right.nano').write_text('module Right\npub struct Entry { a: int }\n')
          for wrong in (False,True):
            source=root/'main.nano';output=root/'result'
            source.write_text('module "left.nano" as left\nmodule "right.nano" as right\nfn main() -> int { let values: array<left.Entry> = (left.entries) assert (== (left.take values) 1) assert (== (left.take ['+('right' if wrong else 'left')+'.Entry { a: 3 }]) 1) return 0 }'+END)
            for compiler in ('nanoc_c','nano_virt'):
              with self.subTest(wrong=wrong,compiler=compiler):
                output.write_text('prior-output');p=self.compile(compiler,source,output)
                if wrong:
                  self.assertNotEqual(p.returncode,0)
                  self.assertIn('declared nominal record type',p.stdout+p.stderr)
                  self.assertEqual(output.read_text(),'prior-output')
                else:
                  self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                  cmd=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                  p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=30)
                  self.assertEqual(p.returncode,0,p.stdout+p.stderr)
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
            for compiler in ('nanoc_c','nano_virt'):
                with self.subTest(compiler=compiler):
                    output=root/compiler;compiled=self.compile(compiler,source,output)
                    self.assertEqual(compiled.returncode,0,compiled.stdout+compiled.stderr)
                    command=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                    run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
                    self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_imported_push_identity(self):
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
                for compiler in ('nanoc_c','nano_virt'):
                    with self.subTest(wrong=wrong,compiler=compiler):
                        output.write_text('prior-output');p=self.compile(compiler,source,output)
                        if wrong:
                            self.assertNotEqual(p.returncode,0)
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
          'let wrong: Second = Second { a: 2 } (array_set (if c { items } else { items }) 0 wrong)',
          '(array_set (if c { items } else { items }) 0 (make))',
          '(array_push (if c { items } else { other }) Second { a: 2 })',
        ]
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'bad.nano';output=root/'prior'
          for i,statement in enumerate(statements):
            source.write_text(self.set_program(statement,'1'))
            for compiler in ('nanoc_c','nano_virt'):
              with self.subTest(case=statement,compiler=compiler):
                output.write_text('prior-output');p=self.compile(compiler,source,output)
                self.assertNotEqual(p.returncode,0,p.stdout+p.stderr)
                self.assertIn('declared nominal record type',p.stdout+p.stderr)
                self.assertEqual(output.read_text(),'prior-output')
    def test_array_set_matching_receivers_pass_source_check(self):
        # Matching direct/alias/anonymous controls execute on both routes.
        executed=[
          '(array_set items 0 First { a: 2 })',
          'let alias: array<First> = items (array_set alias 0 First { a: 2 })',
          'let value: First = First { a: 2 } (array_set items 0 value)',
        ]
        # Matching control-flow receivers pass the source check; their C and
        # NanoVirt lowering is a separate pre-existing backend limitation
        # (tracked in #1660), so I only require that no type check refuses them.
        checked=[
          '(array_set (if c { items } else { other }) 0 First { a: 2 })',
          '(array_set (if c { items } else { return 9 }) 0 First { a: 2 })',
          '(array_set (cond (c items) (else other)) 0 First { a: 2 })',
          '(array_set (match 1 { 1 => items, _ => other }) 0 First { a: 2 })',
        ]
        with tempfile.TemporaryDirectory() as tmp:
          root=Path(tmp);source=root/'good.nano'
          for statement in executed:
            source.write_text(self.set_program(statement,'2'))
            for compiler in ('nanoc_c','nano_virt'):
              with self.subTest(case=statement,compiler=compiler):
                output=root/compiler;p=self.compile(compiler,source,output)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                cmd=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=30)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
          for statement in checked:
            source.write_text(self.set_program(statement,'2'))
            for compiler in ('nanoc_c','nano_virt'):
              with self.subTest(case=statement,compiler=compiler):
                p=self.compile(compiler,source,root/compiler)
                text=p.stdout+p.stderr
                self.assertNotIn('declared nominal record type',text)
                self.assertNotIn('Type checking failed',text)
                self.assertNotIn('type check failed',text)
    def test_array_set_imported_record_identity(self):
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
                for compiler in ('nanoc_c','nano_virt'):
                    with self.subTest(wrong=wrong,compiler=compiler):
                        output.write_text('prior-output');p=self.compile(compiler,source,output)
                        if wrong:
                            self.assertNotEqual(p.returncode,0)
                            self.assertIn('declared nominal record type',p.stdout+p.stderr)
                            self.assertEqual(output.read_text(),'prior-output')
                        else:
                            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
                            command=[output] if compiler=='nanoc_c' else [ROOT/'bin/nano_vm',output]
                            run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
                            self.assertEqual(run.returncode,0,run.stdout+run.stderr)

if __name__=='__main__':unittest.main()
