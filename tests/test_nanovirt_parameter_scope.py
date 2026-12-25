"""I keep NanoVirt emission-time parameter and local metadata in its source scope (#1183).

Code generation rechecks expression types against bindings it stamps with a
source start. Before #1183 those parameter and top-level body bindings had no
source end, so `forward(compute: bool)` hid a later `fn compute() -> float`:
NanoVirt printed false "bound call" diagnostics, lowered `(+ (compute)
(compute))` to I64_ADD and failed the shadow with "I64_ADD requires two
integers". I require each accepted program to run with no diagnostics through
C-native, NanoVirt --run and NanoVirt bytecode on nano_vm, and the invalid
lexical call to be refused on every route with prior output preserved.

Nested functions and returned captures are VM-only here: the legacy C-native
route does not retain them (#1089).
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NANOC_C = ROOT / 'bin/nanoc_c'
NANO_VIRT = ROOT / 'bin/nano_virt'
NANO_VM = ROOT / 'bin/nano_vm'
PRIOR = b'prior output\x00'
FALSE_DIAGNOSTICS = ('bound call', 'I64_ADD', 'TYPE MISMATCH', 'Arithmetic expects')

COMPUTE = ('fn compute()->float{return 3.5}\n'
           'shadow compute{assert (== (compute) 3.5)}\n')

ACCEPTED = {
    # The exact red control from #1183.
    'parameter_hides_later_float_function': (
        'fn forward(compute:bool)->bool{return compute}\n'
        'shadow forward{assert (forward true)}\n' + COMPUTE +
        'fn main()->int{assert (== (+ (compute) (compute)) 7.0) (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', True),
    # The related record-return control: it ran, but printed false diagnostics.
    'parameter_hides_later_record_function': (
        'struct P{x:float}\n'
        'fn forward(compute:bool)->bool{return compute}\n'
        'shadow forward{assert (forward true)}\n'
        'fn compute()->P{return P{x:3.5}}\n'
        'shadow compute{assert (== (compute).x 3.5)}\n'
        'fn main()->int{let p:P = (compute) assert (== (+ p.x p.x) 7.0) (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', True),
    'body_local_hides_later_function': (
        'fn forward(flag:bool)->bool{let compute:bool = flag return compute}\n'
        'shadow forward{assert (forward true)}\n' + COMPUTE +
        'fn main()->int{assert (== (+ (compute) (compute)) 7.0) (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', True),
    'shadows_on_both_sides_of_parameter_on_same_line': (
        'fn compute()->float{return 3.5}\n'
        'shadow compute{assert (== (+ (compute) (compute)) 7.0)} '
        'fn forward(compute:bool)->bool{return compute} '
        'shadow forward{assert (forward true) assert (== (+ (compute) (compute)) 7.0)}\n'
        'fn main()->int{(println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', True),
    'nested_parameter_on_same_line': (
        COMPUTE +
        'fn outer()->float{let before:float = (+ (compute) (compute)) '
        'fn inner(compute:bool)->float{if compute {return before} else {return 0.0}} '
        'return (+ (inner true) (compute))}\n'
        'shadow outer{assert (== (outer) 10.5)}\n'
        'fn main()->int{assert (== (outer) 10.5) (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', False),
    'nested_parameter_with_capture': (
        'fn outer(n:int)->int{\n'
        '    fn inner(compute:bool)->int{if compute {return n} else {return 0}}\n'
        '    return (inner true)\n'
        '}\n'
        'shadow outer{assert (== (outer 4) 4)}\n' + COMPUTE +
        'fn main()->int{assert (== (+ (compute) (compute)) 7.0) assert (== (outer 2) 2)'
        ' (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', False),
    'callback_parameter_and_float_capture': (
        'fn half(v:float)->float{return (/ v 2.0)}\n'
        'shadow half{assert (== (half 7.0) 3.5)}\n'
        'fn apply(compute:fn(float)->float, v:float)->float{return (compute v)}\n'
        'shadow apply{assert (== (apply half 7.0) 3.5)}\n'
        'fn make(k:float)->fn()->float{return fn()->float{return (+ k 1.0)}}\n'
        'shadow make{let g:fn()->float = (make 2.5) assert (== (g) 3.5)}\n' + COMPUTE +
        'fn main()->int{let g:fn()->float = (make 2.5)'
        ' assert (== (+ (compute) (apply half 7.0)) 7.0)'
        ' assert (== (+ (g) (compute)) 7.0) (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', False),
    'callback_parameter_on_every_route': (
        'fn half(v:float)->float{return (/ v 2.0)}\n'
        'shadow half{assert (== (half 7.0) 3.5)}\n'
        'fn apply(compute:fn(float)->float, v:float)->float{return (compute v)}\n'
        'shadow apply{assert (== (apply half 7.0) 3.5)}\n' + COMPUTE +
        'fn main()->int{assert (== (+ (compute) (apply half 7.0)) 7.0) (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', True),
    'imported_parameter_owner': (
        'from "DEP" import forward\n' + COMPUTE +
        'fn main()->int{assert (forward true) assert (== (+ (compute) (compute)) 7.0)'
        ' (println "ok") return 0}\n'
        'shadow main{assert (== (main) 0)}\n', True),
}

DEPENDENCY = ('pub fn forward(compute:bool)->bool{return compute}\n'
              'shadow forward{assert (forward true)}\n')

REFUSED = {
    # The parameter stays the nearest binding inside its own function.
    'bool_parameter_call': (
        'fn forward(compute:bool)->bool{return (compute true)}\n'
        'shadow forward{assert true}\n' + COMPUTE +
        'fn main()->int{return 0}\nshadow main{assert true}\n'),
    'nested_bool_parameter_call': (
        'fn outer()->bool{fn inner(compute:bool)->bool{return (compute)} return (inner true)}\n'
        'shadow outer{assert true}\n' + COMPUTE +
        'fn main()->int{return 0}\nshadow main{assert true}\n'),
}


class NanoVirtParameterScope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='nano-param-scope-')
        self.dir = Path(self.tmp.name)
        (self.dir / 'dep.nano').write_text(DEPENDENCY)

    def tearDown(self):
        self.tmp.cleanup()

    def source(self, name, text):
        path = self.dir / (name + '.nano')
        path.write_text(text.replace('DEP', str(self.dir / 'dep.nano')))
        return path

    def run_cmd(self, command):
        return subprocess.run([str(c) for c in command], cwd=ROOT, capture_output=True,
                              text=True, timeout=300)

    def assertClean(self, result, route):
        diagnostic = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, route + ': ' + diagnostic)
        for marker in FALSE_DIAGNOSTICS:
            self.assertNotIn(marker, diagnostic, route + ': ' + diagnostic)

    def routes(self, path):
        nvm = self.dir / (path.stem + '.nvm')
        native = self.dir / (path.stem + '.bin')
        return nvm, native

    def test_accepted_programs_run_without_false_diagnostics(self):
        for name, (text, native_route) in ACCEPTED.items():
            with self.subTest(case=name):
                path = self.source(name, text)
                nvm, native = self.routes(path)
                run = self.run_cmd([NANO_VIRT, path, '--run'])
                self.assertClean(run, 'nano_virt --run')
                self.assertTrue(run.stdout.endswith('ok\n'), run.stdout)
                build = self.run_cmd([NANO_VIRT, path, '--emit-nvm', '-o', nvm])
                self.assertClean(build, 'nano_virt --emit-nvm')
                self.assertClean(self.run_cmd([NANO_VM, '--verify-only', nvm]), 'nano_vm --verify-only')
                vm = self.run_cmd([NANO_VM, nvm])
                self.assertClean(vm, 'nano_vm')
                self.assertEqual(vm.stdout, 'ok\n')
                if native_route:
                    self.assertClean(self.run_cmd([NANOC_C, path, '-o', native]), 'nanoc_c')
                    out = self.run_cmd([native])
                    self.assertClean(out, 'C-native')
                    self.assertEqual(out.stdout, 'ok\n')

    def test_nonfunction_parameter_calls_are_refused_with_prior_output(self):
        for name, text in REFUSED.items():
            with self.subTest(case=name):
                path = self.source(name, text)
                nvm, native = self.routes(path)
                run = self.run_cmd([NANO_VIRT, path, '--run'])
                self.assertGreater(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn('bound call', run.stdout + run.stderr)
                self.assertNotIn('I64_ADD', run.stdout + run.stderr)
                commands = [[NANO_VIRT, path, '--emit-nvm', '-o', nvm]]
                if name == 'bool_parameter_call':
                    commands.append([NANOC_C, path, '-o', native])
                for command, output in zip(commands, (nvm, native)):
                    output.write_bytes(PRIOR)
                    result = self.run_cmd(command)
                    self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(output.read_bytes(), PRIOR)


if __name__ == '__main__':
    unittest.main()
