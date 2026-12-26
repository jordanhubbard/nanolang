"""I retain bare print statements and ordinary declared prefix-call identity."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured
from tests.native_test_tools import BIN

ROOT = Path(__file__).resolve().parents[1]
PRODUCERS = os.environ.get('NANO_PRINT_STATEMENT_COMPILERS',
    'nanoc_c,nano_virt,nanoc_stage1,nanoc_stage2').split(',')
PRINTED_CAPTURE = '''fn outer(value:int)->fn()->int {
 return fn()->int {println value return value}
}
shadow outer {let call:fn()->int=(outer 3) assert (== (call) 3)}
fn main()->int{let call:fn()->int=(outer 7) assert (== (call) 7) return 0}
shadow main {assert (== (main) 0)}
'''


class LegacyPrintStatements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        allowed = {'nanoc_c', 'nano_virt', 'nanoc_stage1', 'nanoc_stage2'}
        if not PRODUCERS or len(set(PRODUCERS)) != len(PRODUCERS) or set(PRODUCERS)-allowed:
            raise AssertionError('I require explicit unique actual source providers.')
        missing = [name for name in PRODUCERS if not (BIN/name).is_file()]
        if missing:
            raise AssertionError('I require actual source providers: '+', '.join(missing))

    def command(self, work, label, argv, *, build=False, accepted=True):
        env = {**os.environ, 'NANO_BUILD_CACHE': str(work/'cache')}
        result = run_captured(argv, cwd=ROOT, env=env, text=True, timeout=60, build=build)
        (work/(label+'.stdout')).write_text(result.stdout)
        (work/(label+'.stderr')).write_text(result.stderr)
        with (work/'commands.jsonl').open('a') as log:
            log.write(json.dumps({'label':label, 'argv':list(map(str,argv)),
                'returncode':result.returncode})+'\n')
        if accepted:
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return result

    def exercise(self, source, expected=None, *, refusal=None, providers=None, files=None):
        output=ROOT/'.test_output/legacy-print-statements'
        output.mkdir(parents=True,exist_ok=True)
        selected = PRODUCERS if providers is None else providers
        self.assertTrue(selected, 'I require actual selected source providers.')
        for provider in selected:
            with self.subTest(provider=provider):
                work=Path(tempfile.mkdtemp(prefix=self._testMethodName+'-'+provider+'-',dir=output))
                path=work/'main.nano'
                path.write_text(source)
                for name, text in (files or {}).items():
                    (work/name).write_text(text)
                compiler=BIN/provider
                before=hashlib.sha256(compiler.read_bytes()).hexdigest()
                native=work/'native'
                product=native if provider=='nanoc_c' else work/'module.nvm'
                argv=[compiler,path,'-o',product]
                if provider!='nanoc_c':argv.append('--emit-nvm')
                if expected is None:
                    original=b'I retain my prior program.\n'
                    product.write_bytes(original)
                    result=self.command(work,'refusal',argv,build=True,accepted=False)
                    self.assertGreater(result.returncode,0,result.stdout+result.stderr)
                    self.assertIsNotNone(refusal)
                    self.assertRegex(result.stdout+result.stderr,refusal)
                    self.assertEqual(product.read_bytes(),original)
                else:
                    if provider == 'nanoc_c':
                        product.write_bytes(b'I retain my prior program.\n')
                        shadow_report = work/'shadows.json'
                        argv.extend(['--llm-shadow-json', shadow_report])
                    self.command(work,'source-build',argv,build=True)
                    if provider == 'nanoc_c':
                        report = json.loads(shadow_report.read_text())
                        self.assertTrue(report['completed'])
                        self.assertTrue(report['success'])
                        self.assertGreater(report['test_count'], 0)
                    if provider!='nanoc_c':
                        self.command(work,'verify',[BIN/'nano_vm','--verify-only',product])
                        vm=self.command(work,'vm',[BIN/'nano_vm',product])
                        self.assertEqual(vm.stdout,expected)
                        generated=work/'native.c'
                        self.command(work,'aot',[BIN/'nvm2c',product,'-o',generated],build=True)
                        self.command(work,'native-build',[
                            *shlex.split(os.environ.get('NANO_NATIVE_TEST_CC','cc')),
                            '-std=c11','-O1','-Wall','-Wextra','-Werror',
                            '-fsanitize=address,undefined','-fno-sanitize-recover=all',
                            generated,BIN/'nano_aot_runtime.o','-lm',*native_link_flags(),
                            *(['-Wl,--export-dynamic','-ldl'] if sys.platform.startswith('linux') else []),
                            '-o',native],build=True)
                    digest = hashlib.sha256(native.read_bytes()).hexdigest()
                    (work/'native.sha256').write_text(digest + '\n')
                    result=self.command(work,'native',[native])
                    self.assertEqual(result.stdout,expected)
                    self.assertEqual(hashlib.sha256(native.read_bytes()).hexdigest(), digest)
                after=hashlib.sha256(compiler.read_bytes()).hexdigest()
                (work/'provider.json').write_text(json.dumps({'path':str(compiler),
                    'before':before,'after':after},indent=2)+'\n')
                self.assertEqual(before,after)

    def test_bare_statements_and_lexical_prefix_calls_keep_their_identity(self):
        self.exercise('''fn hundred(value:int)->int{return (+ value 100)}
shadow hundred { assert (== (hundred 7) 107) }
fn two_hundred(value:int)->int{return (+ value 200)}
shadow two_hundred { assert (== (two_hundred 7) 207) }
fn main()->int {
 let print:fn(int)->int=hundred
 let println:fn(int)->int=two_hundred
 print 1
 println 2
 println (print 3)
 println (println 4)
 return 0
}
shadow main { assert (== (main) 0) }
''','12\n103\n204\n')

    def test_print_arguments_run_once_in_source_order(self):
        self.exercise('''let mut count:int=0
fn next()->int{set count (+ count 1) return count}
shadow next {set count 0 assert (== (next) 1) set count 0}
fn main()->int{set count 0 print (next) println (next) assert (== count 2) return 0}
shadow main {assert (== (main) 0)}
''','12\n')

    def test_printed_lexical_capture_remains_visible(self):
        # My release contract requires both NanoISA frontends and C AOT.
        # I retain the legacy AST-to-C diagnostic with the same assertions
        # behind an explicit selection; it is not a new 5.1 release gate.
        compatibility = os.environ.get('NANO_PRINT_LEGACY_CAPTURE', '0')
        self.assertIn(compatibility, ('0', '1'))
        selected = PRODUCERS if compatibility == '1' else [p for p in PRODUCERS if p != 'nanoc_c']
        self.exercise(PRINTED_CAPTURE, '7\n', providers=selected)

    def require_legacy_capture(self):
        if os.environ.get('NANO_PRINT_LEGACY_CAPTURE') != '1' or 'nanoc_c' not in PRODUCERS:
            self.skipTest('I run this legacy capture check with the explicit C-seed opt-in.')

    def test_silent_lexical_capture_remains_visible(self):
        self.require_legacy_capture()
        self.exercise(PRINTED_CAPTURE.replace('println value ', '', 1), '', providers=['nanoc_c'])

    def test_returned_closures_keep_independent_lexical_values(self):
        self.require_legacy_capture()
        self.exercise('''fn make(base: int) -> fn(int) -> int {
    let offset: int = (+ base 1)
    return fn(n: int) -> int { return (+ offset n) }
}
shadow make { assert (== ((make 30) 11) 42) }
fn main() -> int {
    let first: fn(int) -> int = (make 8)
    let second: fn(int) -> int = (make 19)
    let alias: fn(int) -> int = first
    assert (== (first 1) 10)
    assert (== (second 2) 22)
    assert (== (alias 3) 12)
    return 0
}
shadow main { assert (== (main) 0) }
''', '', providers=['nanoc_c'])

    def test_captured_local_shadows_imported_alias(self):
        self.require_legacy_capture()
        self.exercise('''from "a.nano" import answer as value
fn make(value: int)->fn()->int{return fn()->int{return value}}
shadow make {let read: fn()->int = (make 7) assert (== (read) 7)}
fn main()->int{let read: fn()->int = (make 13) assert (== (read) 13) return 0}
shadow main {assert (== (main) 0)}
''', '', providers=['nanoc_c'], files={'a.nano': 'pub let answer: int = 41\n'})

    def test_nested_closure_retains_string_and_callable(self):
        self.require_legacy_capture()
        self.exercise('''fn make(prefix: string) -> fn() -> fn(bool) -> bool {
    let matches: fn(string) -> bool = fn(value: string) -> bool { return (== value prefix) }
    return fn() -> fn(bool) -> bool {
        return fn(check: bool) -> bool { return (and check (matches "kept")) }
    }
}
shadow make {
    let middle: fn() -> fn(bool) -> bool = (make "kept")
    let inner: fn(bool) -> bool = (middle)
    assert (inner true)
    assert (not (inner false))
}
fn main() -> int {
    let local: string = (+ "ke" "pt")
    let middle: fn() -> fn(bool) -> bool = (make local)
    let inner: fn(bool) -> bool = (middle)
    assert (inner true)
    return 0
}
shadow main { assert (== (main) 0) }
''', '', providers=['nanoc_c'])

    def test_imported_global_retains_returned_capture(self):
        self.require_legacy_capture()
        self.exercise('''module "a.nano" as first
fn main()->int{assert (== (first.apply 4) 11) return 0}
shadow main {assert (== (main) 0)}
''', '', providers=['nanoc_c'], files={'a.nano': '''fn make(base:int)->fn(int)->int{return fn(value:int)->int{return (+ base value)}}
shadow make {let f:fn(int)->int=(make 3) assert (== (f 4) 7)}
pub let apply:fn(int)->int=(make 7)
'''})

    def test_legacy_mutable_capture_preserves_prior_output(self):
        self.require_legacy_capture()
        self.exercise('''fn make() -> fn() -> int {
    let mut count: int = 0
    return fn() -> int { set count (+ count 1) return count }
}
shadow make {
    let next: fn() -> int = (make)
    assert (== (next) 1)
    assert (== (next) 2)
}
fn main() -> int { return 0 }
shadow main { assert (== (main) 0) }
''', refusal=r'legacy evaluator requires an immutable capture', providers=['nanoc_c'])

    def test_missing_values_unknown_names_and_false_purity_preserve_output(self):
        sources=[
            ('fn print(value:int)->int{return (+ value 100)} shadow print{assert (== (print 7) 107)} '
             'fn println(value:int)->int{return (+ value 200)} shadow println{assert (== (println 7) 207)} '
             'fn main()->int{print 1 println 2 println (print 3) println (println 4) return 0} '
             'shadow main{assert (== (main) 0)}', r"(?i)cannot redefine built-in function"),
            ('fn main()->int{println missing return 0} shadow main{assert true}', r'(?i)(undefined|unknown|unresolved|not defined|cannot find)'),
            ('fn main()->int{print} shadow main{assert true}', r'(?i)(parse|expected|unexpected|syntax)'),
            ('pure fn show()->int{println 7 return 0} shadow show{assert (== (show) 0)} '
             'fn main()->int{return 0} shadow main{assert (== (main) 0)}', r'(?i)(pure|effect summary)'),
        ]
        for source, pattern in sources:
            with self.subTest(source=source):self.exercise(source,refusal=pattern)
