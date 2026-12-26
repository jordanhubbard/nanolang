"""I execute grouped union alternatives through actual VM and sanitized native routes."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from tests.native_process import native_link_flags, run_captured

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
ORIGINAL_FIXTURE = ROOT / "tests/unit/test_match_orpatterns.nano"
ORIGINAL_SHA256 = "82b85e11f7cb88d32431db859adb16b01e26778db319fe8cb6675102ab8702f2"


class OrPatternContracts:
    direct_seed = False

    def command(self, work, label, argv, *, build=False, accepted=True):
        result = run_captured(argv, cwd=ROOT, text=True, timeout=60, build=build)
        (work / (label + ".stdout")).write_text(result.stdout)
        (work / (label + ".stderr")).write_text(result.stderr)
        with (work / "commands.jsonl").open("a") as log:
            log.write(json.dumps({"label": label, "argv": list(map(str, argv)),
                                  "returncode": result.returncode}) + "\n")
        if accepted:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def exercise(self, source, expected='', *, source_path=None, check_direct=False,
                 expected_opcode=None, expected_opcodes=(), native_flags=()):
        if expected_opcode is not None:
            expected_opcodes = (*expected_opcodes, expected_opcode)
        output = ROOT/'.test_output'/self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=self._testMethodName+'-', dir=output))
        path = work/'main.nano' if source_path is None else source_path
        if source_path is None:
            path.write_text(source)
        providers = [path, self.compiler, ROOT/'bin/nano_vm', ROOT/'bin/nvm2c',
                     ROOT/'bin/nano_aot_runtime.o']
        if expected_opcodes:
            providers.append(BIN / 'nanoisa')
        run_direct = check_direct and self.direct_seed
        if run_direct:
            providers.append(BIN / "nanoc_c")
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in providers}
        module, generated = work/'program.nvm', work/'program.c'
        products = []
        try:
            self.command(work, 'emit', [providers[1], path, '--emit-nvm', '-o', module], build=True)
            self.command(work, 'verify', [providers[2], '--verify-only', module])
            if expected_opcodes:
                dump = self.command(work, 'dump', [BIN / 'nanoisa', 'dump', module])
                for opcode in expected_opcodes:
                    self.assertRegex(dump.stdout, rf'(?m)^\s+{opcode}(?:\s|$)')
            vm = self.command(work, 'vm', [providers[2], module])
            self.assertEqual(vm.stdout, expected)
            self.command(work, 'translate', [providers[3], module, '-o', generated], build=True)
            for optimization in ['-O0', '-O2']:
                product = work/('native'+optimization)
                self.command(work, 'build'+optimization, [*shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', 'cc')),
                    '-std=c11', optimization, '-Wall', '-Wextra', '-Werror',
                    '-fsanitize=address,undefined', '-fno-sanitize-recover=all', *native_flags,
                    generated, providers[4], '-lm', *native_link_flags(),
                    *(['-Wl,--export-dynamic', '-ldl'] if sys.platform.startswith('linux') else []),
                    '-o', product], build=True)
                pin = hashlib.sha256(product.read_bytes()).hexdigest()
                result = self.command(work, 'run'+optimization, [product])
                self.assertEqual(result.stdout, expected)
                after = hashlib.sha256(product.read_bytes()).hexdigest()
                self.assertEqual(pin, after)
                products.append({'path': str(product), 'before': pin, 'after': after})
            if run_direct:
                product = work / "direct-native"
                self.command(work, "build-direct", [BIN / "nanoc_c", path, "-o", product], build=True)
                pin = hashlib.sha256(product.read_bytes()).hexdigest()
                result = self.command(work, "run-direct", [product])
                self.assertEqual(result.stdout, expected)
                after = hashlib.sha256(product.read_bytes()).hexdigest()
                self.assertEqual(pin, after)
                products.append({'path': str(product), 'before': pin, 'after': after})
        finally:
            after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in providers}
            (work/'inputs.json').write_text(json.dumps({'scope':
                self.scope,
                'before': before, 'after': after, 'native_products': products,
                'module_sha256': hashlib.sha256(module.read_bytes()).hexdigest() if module.exists() else None,
                'generated_sha256': hashlib.sha256(generated.read_bytes()).hexdigest() if generated.exists() else None}, indent=2)+'\n')
            self.assertEqual(before, after)

    def test_unchanged_complete_original_fixture(self):
        self.assertEqual(hashlib.sha256(ORIGINAL_FIXTURE.read_bytes()).hexdigest(), ORIGINAL_SHA256)
        self.exercise(None, source_path=ORIGINAL_FIXTURE, check_direct=True)

    def test_group_guard_once_order_and_duplicate_alternatives(self):
        self.exercise('''union Choice{First{value:int} Second{} Third{}}
let mut trace:int=0
let mut reads:int=0
fn select(value:Choice)->Choice{set reads (+ reads 1) set trace (+ (* trace 10) 1) return value}
shadow select{set reads 0 set trace 0 let value:Choice=(select Choice.Second{}) assert (== reads 1) assert (== trace 1)}
fn gate(value:bool)->bool{set trace (+ (* trace 10) 2) return value}
shadow gate{set trace 0 assert (not (gate false)) assert (== trace 2)}
fn body(value:int)->int{set trace (+ (* trace 10) 3) return value}
shadow body{set trace 0 assert (== (body 7) 7) assert (== trace 3)}
fn choose(value:Choice)->int{
 return match (select value){
  First | First | Second if (gate false) => (body 100)
  First | Second if (gate true) => (body 7)
  Third(t) => (body 9)
  _ => (body 19)
 }
}
shadow choose{
 set reads 0 set trace 0
 assert (== (choose Choice.First{value:1}) 7)
 assert (== reads 1) assert (== trace 1223)
}
fn main()->int{
 set reads 0 set trace 0
 assert (== (choose Choice.First{value:1}) 7)
 assert (== reads 1) assert (== trace 1223)
 set reads 0 set trace 0
 assert (== (choose Choice.Second{}) 7)
 assert (== reads 1) assert (== trace 1223)
 set reads 0 set trace 0
 assert (== (choose Choice.Third{}) 9)
 assert (== reads 1) assert (== trace 13)
 return 0
}
shadow main{assert (== (main) 0)}
''', check_direct=True)

    def test_underscore_member_is_exact_variant_and_expression_results(self):
        self.exercise('''union Choice<T>{First{} _{} Other{}}
fn choose(value:Choice<int>)->int{return match value{First | _ => 7 _ => 9}}
shadow choose{assert (== (choose Choice<int>.Other{}) 9) assert (== (choose Choice<int>._{}) 7)}
fn text(value:Choice<int>)->string{return match value{First | _ => "group" _ => "fallback"}}
shadow text{assert (== (text Choice<int>.First{}) "group") assert (== (text Choice<int>.Other{}) "fallback")}
fn main()->int{
 assert (== (choose Choice<int>.First{}) 7)
 assert (== (choose Choice<int>._{}) 7)
 assert (== (choose Choice<int>.Other{}) 9)
 assert (== (text Choice<int>._{}) "group")
 assert (== (text Choice<int>.Other{}) "fallback")
 return 0
}
shadow main{assert (== (main) 0)}
''')

    def refuse(self, label, text, *, direct=False):
        output = ROOT/'.test_output'/self.artifact_directory
        output.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=label+'-', dir=output))
        path, module = work/'main.nano', work/'program.nvm'
        path.write_text(text+'\n')
        previous = b'I retain my prior grouped match program.\n'
        module.write_bytes(previous)
        compiler = BIN / "nanoc_c" if direct else self.compiler
        options = [] if direct else ["--emit-nvm"]
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [path, compiler]}
        try:
            result = self.command(work, 'refuse', [compiler, path, *options, '-o', module],
                                  build=True, accepted=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stdout+result.stderr, r'(?i)(parse|type|expected|error|match|coverage|guard|unknown)')
            self.assertEqual(module.read_bytes(), previous)
        finally:
            after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [path, compiler]}
            (work/'inputs.json').write_text(json.dumps({'scope': self.scope, 'before': before,
                'after': after, 'prior_output_preserved': module.is_file() and module.read_bytes() == previous},
                indent=2)+'\n')
            self.assertEqual(before, after)
        return result

    def test_ordinary_patterns_and_exact_scrutinee_domain(self):
        self.exercise("""union Choice { First { value: int }, Second {}, Third { value: int } }
fn choose(value: Choice) -> int {
    return match value { First(payload) => payload.value Second() => 2 Third(_) => 3 }
}
shadow choose {
    assert (== (choose Choice.First { value: 7 }) 7)
    assert (== (choose Choice.Second {}) 2)
    assert (== (choose Choice.Third { value: 8 }) 3)
}
fn integer(value: int) -> int { return match value { 1 => 10 _ => 20 } }
shadow integer { assert (== (integer 1) 10) assert (== (integer 2) 20) }
fn main() -> int {
    assert (== (choose Choice.First { value: 7 }) 7)
    assert (== (choose Choice.Second {}) 2)
    assert (== (choose Choice.Third { value: 8 }) 3)
    assert (== (integer 1) 10)
    assert (== (integer 2) 20)
    return 0
}
shadow main { assert (== (main) 0) }
""")
        self.refuse("integer-domain",
                    "fn main()->int{return match 1 {First | Second => 1 _ => 0}}\n"
                    "shadow main{assert true}")

    def test_malformed_types_and_conditional_coverage_preserve_output(self):
        for label, arms in {
            'missing-alternative': 'First | => 1 _ => 2',
            'integer-alternative': 'First | 1 => 1 _ => 2',
            'first-binding': 'First(x) | Second => 1 _ => 2',
            'second-binding': 'First | Second(x) => 1 _ => 2',
            'wildcard-head': '_ | First => 1',
            'wrong-guard': 'First | Second if 7 => 1 _ => 2',
            'conditional-missing': 'First | Second if false => 1',
            'duplicate-missing': 'First | First => 1',
            'wrong-result': 'First | Second => true',
        }.items():
            with self.subTest(case=label):
                self.refuse(label, 'union Choice{First{} Second{}} fn main()->int{return match Choice.First{} {'+arms+'}}\nshadow main{assert true}')


    def test_existing_exact_source_domain_refusals(self):
        long_prefix = ' | '.join(['First'] * 90)
        for label, arms in {
            'unknown-variant': 'First | Missing => 1 _ => 2',
            'underscore-not-wildcard': 'First | _ => 1 _ => 2',
            'foreign-union': 'First | Foreign => 1 _ => 2',
            'long-foreign-tail': f'{long_prefix} | Foreign => 1 _ => 2',
        }.items():
            with self.subTest(case=label):
                source = ('union Choice{First{} Second{}} union Other{Foreign{}}\n'
                          'fn main()->int{return match Choice.First{} {' + arms + '}}\n'
                          'shadow main{assert true}')
                result = self.refuse(label, source)
                self.assertRegex(result.stdout + result.stderr, r"exact match domain|scrutinee's union")
                if self.direct_seed:
                    result = self.refuse(label + '-direct', source, direct=True)
                    self.assertIn("scrutinee's union", result.stdout + result.stderr)

    def test_long_unguarded_groups_keep_order_and_tail(self):
        alternatives = ' | '.join(['First'] * 90 + ['Second'])
        self.exercise('''union Choice { First {}, Second {}, Third {} }
fn value(choice: Choice) -> int {
    return match choice {
        ''' + alternatives + ''' => 10
        First | Third => 20
    }
}
shadow value {
    assert (== (value Choice.First{}) 10)
    assert (== (value Choice.Second{}) 10)
    assert (== (value Choice.Third{}) 20)
}
fn statement(choice: Choice) -> int {
    let mut selected: int = 0
    match choice {
        ''' + alternatives + ''' => { set selected 30 }
        Second | Third => { set selected 40 }
    }
    return selected
}
shadow statement {
    assert (== (statement Choice.First{}) 30)
    assert (== (statement Choice.Second{}) 30)
    assert (== (statement Choice.Third{}) 40)
}
fn main() -> int {
    assert (== (value Choice.First{}) 10)
    assert (== (value Choice.Second{}) 10)
    assert (== (value Choice.Third{}) 20)
    assert (== (statement Choice.First{}) 30)
    assert (== (statement Choice.Second{}) 30)
    assert (== (statement Choice.Third{}) 40)
    return 0
}
shadow main { assert (== (main) 0) }
''', check_direct=True)


    def test_grouped_syntax_does_not_admit_discarded_resource_payloads(self):
        source = '''resource struct Token{fd:int}
union Owned{First{token:Token} Second{}}
fn inspect(value:Owned)->int{return match value{First | Second => 1}}
shadow inspect{assert true}
fn main()->int{
 let owned:Owned=Owned.First{token:Token{fd:1}}
 return (inspect owned)
}
shadow main{assert true}
'''
        result = self.refuse('resource-payload', source)
        if self.direct_seed:
            self.assertIn('I require an exhaustive unguarded owned match', result.stdout + result.stderr)
            result = self.refuse('resource-payload-direct', source, direct=True)
            self.assertIn('I require an exhaustive unguarded owned match', result.stdout + result.stderr)
        else:
            self.assertIn('[E0036] I cannot verify ownership:', result.stdout + result.stderr)


class CSeedOrPatternContracts(OrPatternContracts, unittest.TestCase):
    compiler = ROOT/'bin/nano_virt'
    direct_seed = True
    artifact_directory = 'match-or-cseed-contracts'
    scope = 'I execute C-created modules, sanitized native products, and direct C-seed controls.'


class SourceOrPatternContracts(OrPatternContracts, unittest.TestCase):
    artifact_directory = 'match-or-source-contracts'
    scope = 'I execute actual source-created grouped union match modules and sanitized native products.'
    compiler = Path(os.environ.get("NANO_MATCH_OR_COMPILER", BIN / "nanoc_match_or_source")).resolve()
