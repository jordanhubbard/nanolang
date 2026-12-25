"""I refuse calls through nonfunction lexical bindings in the pure source checker (#1184).

A nearer scalar, record, array or string binding shadows a same-named function,
and `(name)` is a zero-argument call (docs/CANONICAL_STYLE.md). I require an
explicit diagnostic and byte-identical prior output for those calls, including
in dead functions and dead branches. I keep named, first-class, captured,
imported and lexically shadowing callables, plus grouped non-identifier
expressions, executing in both the NanoVM and native products.

NANOLANG_SELFHOST_COMPILER selects a native compiler.
NANOLANG_SELFHOST_SOURCE_MODULE selects a NanoVM compiler module instead.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
VM = ROOT / 'bin/nano_vm'
SOURCE_MODULE = os.environ.get('NANOLANG_SELFHOST_SOURCE_MODULE')
COMPILER = ([str(VM), str(Path(SOURCE_MODULE).resolve()), '--'] if SOURCE_MODULE else
            [str(Path(os.environ.get('NANOLANG_SELFHOST_COMPILER', ROOT / 'bin/nanoc_stage2')).resolve())])
PRIOR = b'prior module\x00'
TAIL = 'fn main()->int{return 0}\nshadow main{assert true}\n'

REFUSALS = {
    'bool_parameter_shadows_function': (
        'fn compute(value:bool)->bool{return value}\n'
        'shadow compute{assert (compute true)}\n'
        'fn forward(compute:bool)->bool{return (compute true)}\n'
        'shadow forward{assert true}\n' + TAIL),
    'zero_argument_builtin_name': (
        'fn probe(array_length:bool)->int{return (array_length)}\nshadow probe{assert true}\n' + TAIL),
    'nonzero_argument_builtin_name': (
        'fn probe(array_length:bool)->int{return (array_length [1, 2, 3])}\nshadow probe{assert true}\n' + TAIL),
    'typed_builtin_name': (
        'fn probe(at:bool)->int{return (at [7] 0)}\nshadow probe{assert true}\n' + TAIL),
    'generated_list_helper_name': (
        'fn probe(list_int_length:bool)->int{return (list_int_length)}\nshadow probe{assert true}\n' + TAIL),
    'zero_argument_bool_local': (
        'fn probe(flag:bool)->bool{return (flag)}\nshadow probe{assert true}\n' + TAIL),
    'int_local_in_dead_function': (
        'fn unused()->int{let n:int = 4 return (n 1)}\nshadow unused{assert true}\n' + TAIL),
    'string_parameter_zero_arity': (
        'fn text(s:string)->string{return (s)}\nshadow text{assert true}\n' + TAIL),
    'record_local_in_dead_branch': (
        'struct P{x:int}\n'
        'fn main()->int{let p:P = P{x:1} if false {(p)} return 0}\nshadow main{assert true}\n'),
    'array_local_in_dead_branch': (
        'fn main()->int{let xs:array<int> = [1] if false {(xs 0)} return 0}\nshadow main{assert true}\n'),
}

ACCEPTED = (
    'fn inc(n:int)->int{return (+ n 1)}\n'
    'shadow inc{assert (== (inc 1) 2)}\n'
    'fn compute(value:bool)->bool{return value}\n'
    'shadow compute{assert (compute true)}\n'
    'fn negate(value:bool)->bool{return (not value)}\n'
    'shadow negate{assert (negate false)}\n'
    '# I keep the nearest binding: this callable parameter shadows compute.\n'
    'fn forward(compute:fn(bool)->bool)->bool{return (compute true)}\n'
    'shadow forward{assert (not (forward negate))}\n'
    'fn make(n:int)->fn()->int{return fn()->int{return (+ n 2)}}\n'
    'shadow make{let g:fn()->int = (make 1) assert (== (g) 3)}\n'
    'fn main()->int{\n'
    '    let f:fn(int)->int = inc\n'
    '    let g:fn()->int = (make 40)\n'
    '    let grouped:int = ((+ 1 2))\n'
    '    (println (inc 1))\n'
    '    (println (f 2))\n'
    '    (println (g))\n'
    '    (println grouped)\n'
    '    if (forward negate) {(println "wrong")} else {(println "nearest")}\n'
    '    if (compute true) {(println "named")}\n'
    '    (println (chosen 41))\n'
    '    return 0\n'
    '}\n'
    'shadow main{assert (== (main) 0)}\n')
ACCEPTED_OUTPUT = b'2\n3\n42\n3\nnearest\nnamed\n42\n'


BUILTIN_CALLABLE = '''fn invert(value: bool) -> bool { return (not value) }
shadow invert { assert (invert false) }
fn invoke(array_length: fn(bool) -> bool) -> bool {
    let captured: fn() -> bool = fn() -> bool { return (array_length false) }
    return (captured)
}
shadow invoke { assert (invoke invert) }
fn main() -> int {
    assert (invoke invert)
    assert (== (array_length [1, 2, 3]) 3)
    assert (== ((+ 1 2)) 3)
    return 0
}
shadow main { assert (== (main) 0) }
'''

class VMNonfunctionCalls(unittest.TestCase):
    product_options = ['--emit-nvm']

    def build(self, directory, text):
        source, output = directory / 'input.nano', directory / 'program'
        source.write_text(text)
        output.write_bytes(PRIOR)
        result = subprocess.run([*COMPILER, str(source), *self.product_options, '-o', str(output)],
                                cwd=ROOT, capture_output=True, timeout=300)
        return result, output

    def run_product(self, output):
        if self.product_options:
            check = subprocess.run([str(VM), '--verify-only', str(output)], capture_output=True, timeout=30)
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
            command = [str(VM), str(output)]
        else:
            command = [str(output)]
        return subprocess.run(command, capture_output=True, timeout=30)

    def test_nonfunction_bindings_are_refused_before_publication(self):
        for name, text in REFUSALS.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory(prefix='nano-nonfunction-') as tmp:
                result, output = self.build(Path(tmp), text)
                diagnostic = (result.stdout + result.stderr).decode(errors='replace')
                self.assertGreater(result.returncode, 0, diagnostic)
                self.assertIn('E0010', diagnostic)
                self.assertRegex(diagnostic, r'I cannot call `\w+`: its nearest binding is a \S+ value, not a function')
                self.assertEqual(output.read_bytes(), PRIOR)

    def test_builtin_name_keeps_callable_and_captured_signatures(self):
        with tempfile.TemporaryDirectory(prefix='nano-builtin-binding-') as tmp:
            result, output = self.build(Path(tmp), BUILTIN_CALLABLE)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run = self.run_product(output)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_imported_call_diagnostics_use_source_spelling(self):
        cases = (
            ('from "values.nano" import flag as chosen', 'chosen',
             'I cannot call `chosen`: its nearest binding is a bool value'),
            ('module "values.nano" as lib', 'lib.flag true',
             'I cannot call `lib.flag`: its nearest binding is a bool value'),
            ('from "values.nano" import callback as chosen', 'chosen',
             'The function value `chosen` expects 1 argument(s)'),
            ('module "values.nano" as lib', 'lib.callback',
             'The function value `lib.callback` expects 1 argument(s)'),
            ('from "values.nano" import answer as chosen', 'chosen',
             'The function `chosen` expects 1 argument(s)'),
            ('from "values.nano" import answer as chosen', 'chosen true',
             "Argument 1 to 'chosen': expected int, got bool"),
        )
        with tempfile.TemporaryDirectory(prefix='nano-imported-call-') as tmp:
            directory = Path(tmp)
            (directory / 'values.nano').write_text(
                'pub let flag: bool = true\n'
                'pub let callback: fn(int)->int = fn(n:int)->int{return (+ n 1)}\n'
                'pub fn answer(n:int)->int{return (+ n 1)}\n'
                'shadow answer {assert (== (answer 41) 42)}\n'
            )
            for imports, call, expected in cases:
                with self.subTest(imports=imports, call=call):
                    text = (f'{imports}\nfn probe()->int{{ ({call}) return 0 }}\n'
                            'shadow probe{assert true}\n' + TAIL)
                    result, output = self.build(directory, text)
                    diagnostic = (result.stdout + result.stderr).decode(errors='replace')
                    self.assertEqual(output.read_bytes(), PRIOR)
                    self.assertGreater(result.returncode, 0, diagnostic)
                    self.assertIn('E0010', diagnostic)
                    self.assertIn(expected, diagnostic)
                    self.assertNotIn('__nano_module_', diagnostic)

    def test_callables_precedence_captures_imports_and_grouping_execute(self):
        with tempfile.TemporaryDirectory(prefix='nano-callable-') as tmp:
            directory = Path(tmp)
            dependency = directory / 'values.nano'
            dependency.write_text('pub fn answer(n:int)->int{return (+ n 1)}\n'
                                  'shadow answer {assert (== (answer 41) 42)}\n')
            text = 'from "' + str(dependency) + '" import answer as chosen\n' + ACCEPTED
            result, output = self.build(directory, text)
            self.assertEqual(result.returncode, 0, (result.stdout + result.stderr).decode(errors='replace'))
            run = self.run_product(output)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(run.stdout, ACCEPTED_OUTPUT)


class NativeNonfunctionCalls(VMNonfunctionCalls):
    product_options = []


if __name__ == '__main__':
    unittest.main()
