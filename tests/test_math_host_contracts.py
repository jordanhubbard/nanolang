"""I retain exact scalar libm imports and unchanged whole math fixtures."""
import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests import test_numeric_builtin_selection as numeric
from tests.native_process import native_link_flags

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / '.test_output/math-host-contracts'
PROVIDERS = ('nano_virt', 'nanoc_seed.nvm', 'nanoc_stage1', 'nanoc_stage2')


@patch.dict(os.environ, {'NANO_SHADOW_TRACE': '1'})
class MathHostContracts(unittest.TestCase):
    command = numeric.NumericBuiltinSelection.command

    @classmethod
    def setUpClass(cls):
        cls.providers = os.environ.get('NANO_MATH_PROVIDERS', 'nano_virt').split(',')
        if not set(cls.providers) <= set(PROVIDERS) or len(set(cls.providers)) != len(cls.providers):
            raise AssertionError('I require explicit unique math source providers.')
        for provider in cls.providers:
            if not (ROOT / 'bin' / provider).is_file():
                raise AssertionError(f'I cannot find my math source provider {provider}.')
        OUTPUT.mkdir(parents=True, exist_ok=True)

    def work(self, label):
        return Path(tempfile.mkdtemp(prefix=label + '-', dir=OUTPUT))

    def emit(self, work, provider, path, module, refused=False):
        command = [ROOT / 'bin' / provider]
        if provider == 'nanoc_seed.nvm':
            command = [ROOT / 'bin/nano_vm', *command, '--']
        return self.command(work, 'source-build', [*command, path, '--emit-nvm', '-o', module],
                            build=True, accepted=not refused)

    def exercise(self, source, *, refused=False):
        for provider in self.providers:
            with self.subTest(provider=provider):
                work = self.work(self._testMethodName + '-' + provider)
                path = source
                if not isinstance(source, Path):
                    path = work / 'main.nano'
                    path.write_text(source)
                module, generated = work / 'module.nvm', work / 'native.c'
                if refused:
                    prior = b'I retain my prior NanoISA program.\n'
                    module.write_bytes(prior)
                    result = self.emit(work, provider, path, module, refused=True)
                    self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                    self.assertRegex(result.stdout + result.stderr,
                                     r'(?i)argument|arity|operand|parameter|unsupported extern|undefined function')
                    self.assertEqual(module.read_bytes(), prior)
                    continue
                emitted = self.emit(work, provider, path, module)
                trace = emitted.stdout + emitted.stderr
                for shadow in re.findall(r'^shadow (\w+)\s*\{', path.read_text(), re.MULTILINE):
                    self.assertRegex(trace, rf'(?m)^I am testing shadow (?:\$shadow_\d+_)?{shadow}$'
                                           rf'|"event":"shadow-complete","name":"{shadow}"')
                self.command(work, 'verify', [ROOT / 'bin/nano_vm', '--verify-only', module])
                self.assertEqual(self.command(work, 'vm', [ROOT / 'bin/nano_vm', module]).stdout, '')
                self.command(work, 'aot', [ROOT / 'bin/nvm2c', module, '-o', generated], build=True)
                for optimization in ('-O0', '-O2'):
                    native = work / (optimization[1:] + '.native')
                    self.command(work, optimization + '-build', [
                        *shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc')),
                        '-std=c11', optimization, '-Wall', '-Wextra', '-Werror',
                        '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                        generated, ROOT / 'bin/nano_aot_runtime.o', '-lm', *native_link_flags(),
                        *(['-Wl,--export-dynamic', '-ldl'] if sys.platform.startswith('linux') else []),
                        '-o', native], build=True)
                    self.assertEqual(self.command(work, optimization + '-native', [native]).stdout, '')

    def original(self, name, sha256):
        path = ROOT / 'tests' / name
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha256)
        self.exercise(path)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha256)

    def test_original_extended_math(self):
        self.original('test_std_math_extended.nano',
                      '8b52e1131f0ffde29208edcd5574e67361491ddb8d43425bc5b8ed79c78ae41b')

    def test_original_complete_extended_math(self):
        self.original('test_std_math_extended_full.nano',
                      'a4cf2382487ebfa8c10cea784b98f4a0607a393a70c2da55aef0394eb726308b')

    def test_original_vector2d(self):
        self.original('test_vector2d.nano',
                      '65c17d99d22d1ee32c772be659c864bbc59c750b9c0df9c5fb28256ae841fa28')

    def test_original_complex(self):
        self.original('test_complex.nano',
                      'eab08bb134fd4aa9af5849e56d419d0ed3bd4cc1b31d0daf9f50f3d0a9145bb3')

    def test_core_values_once_order_and_function_bindings(self):
        self.exercise('''let mut trace:int=0
fn next(value:float, digit:int)->float{set trace (+ (* trace 10) digit) return value}
shadow next{set trace 0 assert (== (next 2.0 1) 2.0) assert (== trace 1) set trace 0}
fn kept(value:string)->string{return value}
shadow kept{assert (== (kept "kept") "kept")}
fn atan(value:string)->string{return value}
shadow atan{assert (== (atan "declared") "declared")}
fn main()->int{
 set trace 0 assert (== (pow (next 2.0 1) (next 3.0 2)) 8.0) assert (== trace 12)
 assert (== (sqrt 16.0) 4.0) assert (== (floor 2.8) 2.0)
 assert (== (ceil 2.2) 3.0) assert (== (round -2.5) -3.0)
 assert (== (sin 0.0) 0.0) assert (== (cos 0.0) 1.0)
 assert (== (tan 0.0) 0.0) assert (== (atan2 0.0 1.0) 0.0)
 assert (== (atan "declared") "declared")
 let negative_zero:float = (float_from_bits (- -9223372036854775807 1))
 assert (== (float_to_bits (sin negative_zero)) (float_to_bits negative_zero))
 assert (== (float_to_bits (sqrt negative_zero)) (float_to_bits negative_zero))
 let sqrt:fn(string)->string=kept assert (== (sqrt "lexical") "lexical")
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def test_every_extended_math_symbol_executes_in_the_product(self):
        calls = [
            ('asin 0.0', '0.0'), ('acos 1.0', '0.0'), ('atan 0.0', '0.0'),
            ('log 1.0', '0.0'), ('log10 1.0', '0.0'), ('log2 1.0', '0.0'),
            ('log1p 0.0', '0.0'), ('exp 0.0', '1.0'), ('exp2 3.0', '8.0'),
            ('expm1 0.0', '0.0'), ('sinh 0.0', '0.0'), ('cosh 0.0', '1.0'),
            ('tanh 0.0', '0.0'), ('asinh 0.0', '0.0'), ('acosh 1.0', '0.0'),
            ('atanh 0.0', '0.0'), ('fmod 7.0 2.0', '1.0'), ('fabs -2.0', '2.0'),
            ('cbrt 27.0', '3.0'), ('hypot 3.0 4.0', '5.0'), ('trunc -2.9', '-2.0'),
            ('rint 2.3', '2.0'), ('nearbyint -1.2', '-1.0'),
            ('remainder 7.0 2.0', '-1.0'), ('fmin 3.0 4.0', '3.0'),
            ('fmax 3.0 4.0', '4.0'), ('copysign 1.0 -2.0', '-1.0'),
        ]
        body = ''.join(' assert (< (abs (- (math.'+call+') '+expected+')) 0.00001)\n'
                       for call, expected in calls)
        self.exercise('module "modules/std/math/extended.nano" as math\nfn main()->int{\n unsafe {\n'+
                      body+' }\n return 0\n}\nshadow main{assert (== (main) 0)}\n')

    def test_wrong_math_source_operands_preserve_output(self):
        for expression in ['(sqrt)', '(pow 2.0)', '(sqrt true)', '(pow "bad" "bad")']:
            with self.subTest(expression=expression):
                self.exercise('fn main()->int{let result = '+expression+
                              ' return 0} shadow main{assert true}', refused=True)

    def test_selected_same_name_artifact_stays_bound(self):
        for provider in self.providers:
            with self.subTest(provider=provider):
                work = self.work('math-selected-artifact-' + provider)
                provider_dir = work / ('provider-path-' + 'x' * 170) / 'provider'
                provider_dir.mkdir(parents=True)
                api = provider_dir/'api.nano'
                api.write_text('pub extern fn exp(value:float)->float\n')
                (provider_dir/'module.json').write_text(json.dumps({'name':'math-selected-provider',
                    'c_sources':['api.c']}))
                (provider_dir/'api.c').write_text('double exp(double value) { return value + 41.0; }\n')
                source, module, generated = work/'main.nano', work/'module.nvm', work/'prior.c'
                source.write_text('module '+json.dumps(str(api))+' as foreign\n'
                    'fn main()->int{unsafe{assert (== (foreign.exp 1.0) 42.0)} return 0}\n'
                    'shadow main{assert (== (main) 0)}\n')
                self.emit(work, provider, source, module)
                self.command(work, 'verify', [ROOT/'bin/nano_vm','--verify-only',module])
                self.command(work, 'vm', [ROOT/'bin/nano_vm',module])
                dump = self.command(work, 'dump', [ROOT/'bin/nanoisa','dump',module]).stdout
                self.assertRegex(dump, r'(?m)^\.import_kind [0-9]+ artifact$')
                self.assertNotIn('.import "" "exp"', dump)
                artifact = re.search(r'(?m)^\.import "([^"]+)" "exp" float float$', dump)
                self.assertIsNotNone(artifact, dump)
                artifact_path = Path(artifact.group(1))
                self.assertGreater(len(os.fsencode(artifact_path)), 300)
                self.assertTrue(artifact_path.is_file())
                self.assertTrue(artifact_path.is_relative_to(provider_dir))
                (work / 'artifact.sha256').write_text(hashlib.sha256(artifact_path.read_bytes()).hexdigest() + '\n')
                prior = b'I retain my prior translation.\n'
                generated.write_bytes(prior)
                result = self.command(work, 'refusal', [ROOT/'bin/nvm2c',module,'-o',generated], accepted=False)
                self.assertGreater(result.returncode, 0, result.stdout+result.stderr)
                self.assertEqual(generated.read_bytes(), prior)

    def test_wrong_import_signatures_and_libraries_preserve_output(self):
        cases = [
            ('', 'sqrt', 'float', 'int', 'PUSH_I64 4'),
            ('', 'pow', 'float', 'float', 'PUSH_F64 2.0'),
            ('', 'pow', 'float', 'float int', 'PUSH_F64 2.0\nPUSH_I64 3'),
            ('', 'pow', 'int', 'float float', 'PUSH_F64 2.0\nPUSH_F64 3.0'),
            ('libm.so', 'sqrt', 'float', 'float', 'PUSH_F64 4.0'),
            ('', 'sqrt_other', 'float', 'float', 'PUSH_F64 4.0'),
        ]
        for library, name, result_type, parameters, body in cases:
            with self.subTest(library=library, symbol=name, parameters=parameters):
                work = self.work('math-import-refusal')
                assembly, module, source = work/'main.nasm', work/'module.nvm', work/'prior.c'
                assembly.write_text('.entry main\n.import "'+library+'" "'+name+'" '+
                    result_type+' '+parameters+'\n.function main 0 0 0 int 1\n'+body+
                    '\nCALL_EXTERN 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
                self.command(work, 'assemble', [ROOT/'bin/nanoisa', 'asm', assembly, '-o', module])
                self.command(work, 'verify', [ROOT/'bin/nano_vm', '--verify-only', module])
                prior = b'I preserve my prior math translation.\n'
                source.write_bytes(prior)
                result = self.command(work, 'refusal', [ROOT/'bin/nvm2c', module,
                    '-o', source], accepted=False)
                self.assertGreater(result.returncode, 0, result.stdout+result.stderr)
                self.assertTrue(result.stderr, 'I require the actual refusal diagnostic.')
                self.assertEqual(source.read_bytes(), prior)
