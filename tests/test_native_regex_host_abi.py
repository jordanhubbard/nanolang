"""I bind the std/regex runtime in canonical C AOT only by exact builtin ABI (#1187).

Both producers (C `nano_virt` and the pure self-hosted compiler) give the nine
declared std/regex externs the empty builtin namespace; nvm2c binds exactly
those signatures (opaque Regex identity, int vs string array families) to the
linked runtime in bin/nano_aot_runtime.o. Anything else -- another namespace,
an artifact or coprocess import, a wrong arity/tag, an unknown nl_regex_
symbol, an explicit provider manifest, a wrong array family or a non-opaque
Regex -- stays refused and leaves my prior output bytes unchanged.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CC = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc')))
STAGE1 = ROOT / 'bin' / 'nanoc_stage1.nvm'
SPLIT_OUTPUT = 'Parts: 3\nPart 0: a\nPart 1: b\nPart 2: c\n'
CONTRACTS = [
    ('nl_regex_compile', 'opaque', ['string']),
    ('nl_regex_match', 'int', ['opaque', 'string']),
    ('nl_regex_find', 'int', ['opaque', 'string']),
    ('nl_regex_find_all', 'array', ['opaque', 'string']),
    ('nl_regex_groups', 'array', ['opaque', 'string']),
    ('nl_regex_replace', 'string', ['opaque', 'string', 'string']),
    ('nl_regex_replace_all', 'string', ['opaque', 'string', 'string']),
    ('nl_regex_split', 'array', ['opaque', 'string']),
    ('nl_regex_free', 'void', ['opaque']),
]
SANITIZER = ('AddressSanitizer', 'UndefinedBehaviorSanitizer', 'runtime error:')
FAMILY = '''from "std/regex/regex.nano" import Regex, compile, matches, find, find_all, groups, replace, replace_all, split, free, is_null
fn regex_compile()->int{return 17}
shadow regex_compile{assert (== (regex_compile) 17)}
fn main()->int{
 assert (== (regex_compile) 17)
 let re: Regex = (compile "(a)(b)")
 assert (not (is_null re))
 assert (matches re "zabz")
 assert (== (find re "zabz") 1)
 let positions: array<int> = (find_all re "ab ab")
 assert (== (array_length positions) 2)
 assert (== (at positions 0) 0)
 assert (== (at positions 1) 3)
 let captures: array<string> = (groups re "ab")
 let first: string = (replace re "ab ab" "long")
 let all: string = (replace_all re "ab ab" "long")
 let pieces: array<string> = (split re "leftabright")
 (free re)
 assert (== (at captures 0) "ab")
 assert (== (at captures 1) "a")
 assert (== (at captures 2) "b")
 assert (== first "long ab")
 assert (== all "long long")
 assert (== (array_length pieces) 2)
 assert (== (at pieces 0) "left")
 assert (== (at pieces 1) "right")
 let invalid: Regex = (compile "[")
 assert (is_null invalid)
 assert (not (matches invalid "text"))
 assert (== (find invalid "text") -1)
 assert (== (array_length (find_all invalid "text")) 0)
 assert (== (array_length (groups invalid "text")) 0)
 assert (== (replace invalid "text" "long") "text")
 assert (== (replace_all invalid "text" "long") "text")
 assert (== (array_length (split invalid "text")) 0)
 (free invalid)
 (println "family ok")
 return 0
}
shadow main{assert (== (main) 0)}
'''


def import_line(library, name, result, parameters):
    return ('.import ' + json.dumps(library) + ' ' + json.dumps(name) + ' ' + result +
            (' ' + ' '.join(parameters) if parameters else ''))


class NativeRegexHostAbi(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='nano-regex-abi-')
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cmd(self, args, ok=True, timeout=300):
        result = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                                timeout=timeout, cwd=ROOT)
        if ok:
            self.assertEqual(result.returncode, 0, ' '.join(map(str, args)) + '\n' + result.stdout + result.stderr)
        for marker in SANITIZER:
            self.assertNotIn(marker, result.stdout + result.stderr)
        return result

    PRODUCER = 'c'

    def producers(self):
        if self.PRODUCER == 'pure':
            return [('pure', [ROOT / 'bin/nano_vm', STAGE1, '--'])]
        return [('c', [ROOT / 'bin/nano_virt'])]

    def native(self, module, name='program'):
        generated, binary = self.work / (name + '.c'), self.work / name
        self.run_cmd([ROOT / 'bin/nvm2c', module, '-o', generated])
        self.run_cmd([*CC, '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                      '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                      generated, ROOT / 'bin/nano_aot_runtime.o', '-o', binary, '-lm',
                      *(['-ldl'] if sys.platform.startswith('linux') else [])])
        return self.run_cmd([binary], timeout=30), generated.read_text()

    def assemble(self, text, name='program'):
        assembly, module = self.work / (name + '.nasm'), self.work / (name + '.nvm')
        assembly.write_text(text)
        self.run_cmd([ROOT / 'bin/nanoisa', 'asm', assembly, '-o', module])
        self.run_cmd([ROOT / 'bin/nano_vm', '--verify-only', module])
        return module

    def emit(self, command, source, module, ok=True):
        return self.run_cmd([*command, source, '--emit-nvm', '-o', module], ok=ok)

    def regex_imports(self, module):
        dump = self.run_cmd([ROOT / 'bin/nanoisa', 'dump', module]).stdout
        return dump, [line for line in dump.splitlines()
                      if line.startswith('.import ') and '"nl_regex_' in line]

    def refuses_natively(self, module):
        generated = self.work / 'prior.c'
        prior = b'I preserve my prior regex translation.\n'
        generated.write_bytes(prior)
        observed = self.run_cmd([ROOT / 'bin/nvm2c', module, '-o', generated], ok=False)
        self.assertGreater(observed.returncode, 0, observed.stdout + observed.stderr)
        self.assertEqual(generated.read_bytes(), prior)
        return observed.stdout + observed.stderr

    # --- assembly-level ABI controls -------------------------------------------------

    def test_wrong_namespace_kind_and_signatures_preserve_output(self):
        cases = []
        for name, result, parameters in CONTRACTS:
            cases.append(('', name, 'string' if result == 'int' else 'int', parameters, None))
            for index in range(len(parameters)):
                wrong = list(parameters)
                wrong[index] = 'int' if wrong[index] != 'int' else 'string'
                cases.append(('', name, result, wrong, None))
            cases.append(('', name, result, parameters[:-1], None))
            cases.append(('libregex.so', name, result, parameters, None))
            cases.append(('./std/regex/regex.nano', name, result, parameters, None))
            cases.append(('/tmp/regex-provider.so', name, result, parameters, 'artifact'))
            cases.append(('', name, result, parameters, 'coprocess'))
        cases.append(('', 'nl_regex_other', 'int', ['string'], None))
        self.assertEqual(len(cases), 73)
        for index, (library, name, result, parameters, kind) in enumerate(cases):
            with self.subTest(library=library, name=name, result=result, parameters=parameters, kind=kind):
                module = self.assemble('.entry main\n' + import_line(library, name, result, parameters) + '\n' +
                                       ('.import_kind 0 ' + kind + '\n' if kind else '') +
                                       '.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n', 'refusal%d' % index)
                self.refuses_natively(module)

    def test_original_path_bearing_split_module_stays_refused(self):
        """I run the exact pre-repair module in the VM and retain its C-AOT refusal."""
        module = ROOT / 'tests/fixtures/native-regex/test_split2-806668bb3.nvm'
        self.assertEqual(hashlib.sha256(module.read_bytes()).hexdigest(),
                         '7d51fa0ffe3d783e5dd7342fa3d9151f7834baf9cab9a589bf3d9814d7c6fc18')
        self.run_cmd([ROOT / 'bin/nano_vm', '--verify-only', module])
        self.assertEqual(self.run_cmd([ROOT / 'bin/nano_vm', module], timeout=60).stdout, SPLIT_OUTPUT)
        self.assertIn('import 0 (nl_regex_compile) requires an exact builtin host ABI; nvm2c refuses CALL_EXTERN',
                      self.refuses_natively(module))

    def test_duplicate_exact_builtin_imports_execute(self):
        module = self.assemble('''.entry main
.import "" "nl_regex_compile" opaque string
.import "" "nl_regex_free" void opaque
.import "" "nl_regex_compile" opaque string
.string pattern "a"
.function main 0 0 0 int 1
PUSH_STR pattern
CALL_EXTERN 2
CALL_EXTERN 1
PUSH_I64 0
RET
.end
''')
        native, generated = self.native(module)
        self.assertEqual((native.stdout, native.stderr), ('', ''))
        self.assertIn('extern void * nl_regex_compile(const char *);', generated)
        self.assertNotIn('dlopen', generated)

    # --- source routes through both producers ------------------------------------------

    def five_routes(self, source, expected):
        """C native, C/pure NanoISA on the VM, and C/pure NanoISA through sanitized C AOT."""
        source_path = self.work / 'main.nano'
        source_path.write_text(source)
        self.check_source_routes(source_path, expected)

    def check_source_routes(self, source_path, expected):
        legacy = self.work / 'legacy'
        self.run_cmd([ROOT / 'bin/nanoc_c', source_path, '-o', legacy])
        self.assertEqual(self.run_cmd([legacy], timeout=30).stdout, expected)
        for label, command in self.producers():
            with self.subTest(producer=label):
                module = self.work / (label + '.nvm')
                self.emit(command, source_path, module)
                dump, imports = self.regex_imports(module)
                for line in imports:
                    self.assertTrue(line.startswith('.import "" "nl_regex_'), line)
                self.assertNotRegex(dump, r'(?m)^\.import_kind \d+ artifact$')
                self.assertEqual(self.run_cmd([ROOT / 'bin/nano_vm', module], timeout=60).stdout, expected)
                native, _ = self.native(module, label)
                self.assertEqual(native.stdout, expected)

    def test_original_split_and_groups_all_source_routes(self):
        for name, expected in [('test_split2.nano', SPLIT_OUTPUT),
                               ('test_std_regex_groups_uaf.nano', '')]:
            with self.subTest(source=name):
                self.check_source_routes(ROOT / 'tests' / name, expected)

    def test_complete_regex_family_and_result_lifetimes(self):
        self.five_routes(FAMILY, 'family ok\n')

    def test_all_nine_runtime_descriptors(self):
        source = self.work / 'descriptors.nano'
        source.write_text('from "std/regex/regex.nano" import Regex, compile, matches, find, find_all, groups, replace, replace_all, split, free\n'
                          'fn main()->int{let re:Regex=(compile "a")\n'
                          'assert (matches re "a") assert (== (find re "a") 0)\n'
                          'let positions:array<int> = (find_all re "a")\n'
                          'let captures:array<string> = (groups re "a")\n'
                          'let first:string=(replace re "a" "b")\n'
                          'let all:string=(replace_all re "a" "b")\n'
                          'let pieces:array<string> = (split re "a")\n'
                          '(free re) return 0}\nshadow main{assert (== (main) 0)}\n')
        expected = [import_line('', name, result, parameters) for name, result, parameters in CONTRACTS]
        for label, command in self.producers():
            with self.subTest(producer=label):
                module = self.work / (label + '-descriptors.nvm')
                self.emit(command, source, module)
                self.assertEqual(self.regex_imports(module)[1], expected)
                generated = self.work / (label + '-descriptors.c')
                self.run_cmd([ROOT / 'bin/nvm2c', module, '-o', generated])
                text = generated.read_text()
                self.assertIn('#define NANO_DYN_ARRAY_ABI_TYPES_DEFINED 1', text)
                for name in ('nl_regex_find_all', 'nl_regex_groups', 'nl_regex_split'):
                    self.assertIn(f'extern DynArray * {name}(void *, const char *);', text)

    def test_ordinary_regex_spelled_functions_keep_their_identity(self):
        names = [name.removeprefix('nl_') for name, _, _ in CONTRACTS]
        declarations = ''.join('fn ' + name + '()->int{return ' + str(index + 11) + '}\n'
                               'shadow ' + name + '{assert (== (' + name + ') ' + str(index + 11) + ')}\n'
                               for index, name in enumerate(names))
        body = ''.join('assert (== (' + name + ') ' + str(index + 11) + ')\n' for index, name in enumerate(names))
        self.five_routes('from "std/regex/regex.nano" import Regex, compile, matches, free\n' + declarations +
                         'fn apply(callback:fn()->int)->int{return (callback)}\n'
                         'shadow apply{assert (== (apply regex_compile) 11)}\n'
                         'fn main()->int{\n' + body +
                         'let chosen:fn()->int=regex_compile\nassert (== (chosen) 11)\n'
                         'assert (== (apply regex_compile) 11)\n'
                         'let re:Regex=(compile "a")\nassert (matches re "a")\n(free re)\n'
                         '(println "ordinary ok")\nreturn 0}\nshadow main{assert (== (main) 0)}\n', 'ordinary ok\n')

    # --- providers that must not become the runtime ------------------------------------

    def provider_refusal(self, label, command, api_text, use, manifest=None, compile_refusal=False,
                         retained=None):
        provider = self.work / ('provider-' + label)
        provider.mkdir()
        api = provider / 'api.nano'
        api.write_text(api_text)
        if manifest is not None:
            (provider / 'module.json').write_text(json.dumps(manifest))
            (provider / 'api.c').write_text('void *nl_regex_compile(const char *pattern) { return (void *)pattern; }\n')
        source, module = self.work / (label + '-main.nano'), self.work / (label + '-main.nvm')
        source.write_text('from ' + json.dumps(str(api)) + ' import ' + use + '\n')
        prior = b'I retain my prior source product.\n'
        module.write_bytes(prior)
        result = self.emit(command, source, module, ok=False)
        if result.returncode:
            self.assertTrue(compile_refusal, result.stdout + result.stderr)
            self.assertEqual(module.read_bytes(), prior)
            return result
        dump, imports = self.regex_imports(module)
        self.assertTrue(imports)
        for line in imports:
            if retained is None or '"' + retained + '"' in line:
                self.assertFalse(line.startswith('.import ""'), line)
        self.refuses_natively(module)
        return result

    def test_explicit_providers_never_fall_back_to_runtime(self):
        api = 'opaque type Regex\npub extern fn nl_regex_compile(pattern:string)->Regex\n'
        use = ('Regex, nl_regex_compile\nfn main()->int{unsafe{let compiled:Regex=(nl_regex_compile "a")} return 0}\n'
               'shadow main{assert (== (main) 0)}')
        for choice, manifest in [('artifact', {'name': 'regex-selected-provider', 'c_sources': ['api.c']}),
                                 ('missing-source', {'name': 'regex-selected-provider', 'c_sources': ['missing.c']}),
                                 ('library-only', {'name': 'regex-selected-provider', 'system_libs': ['m']})]:
            for label, command in self.producers():
                with self.subTest(provider=choice, producer=label):
                    self.provider_refusal(choice + '-' + label, command, api, use, manifest,
                                          compile_refusal=choice != 'artifact')

    def test_wrong_array_family_does_not_select_the_runtime(self):
        api = ('opaque type Regex\npub extern fn nl_regex_compile(pattern:string)->Regex\n'
               'pub extern fn nl_regex_find_all(re:Regex,text:string)->array<string>\n')
        use = ('Regex, nl_regex_compile, nl_regex_find_all\nfn main()->int{unsafe{let re:Regex=(nl_regex_compile "a") '
               'let positions:array<string> = (nl_regex_find_all re "a")} return 0}\nshadow main{assert (== (main) 0)}')
        for label, command in self.producers():
            with self.subTest(producer=label):
                self.provider_refusal('family-' + label, command, api, use, compile_refusal=label == 'pure',
                                      retained='nl_regex_find_all')

    def test_same_spelling_struct_is_not_the_opaque_runtime_type(self):
        api = 'struct Regex{code:int}\npub extern fn nl_regex_compile(pattern:string)->Regex\n'
        use = ('Regex, nl_regex_compile\nfn main()->int{unsafe{let compiled:Regex=(nl_regex_compile "a")} return 0}\n'
               'shadow main{assert (== (main) 0)}')
        for label, command in self.producers():
            with self.subTest(producer=label):
                result = self.provider_refusal('struct-' + label, command, api, use, compile_refusal=label == 'pure')
                if label == 'pure':
                    self.assertIn('Regex opaque type', result.stdout + result.stderr)


@unittest.skipUnless(STAGE1.is_file() or os.environ.get('NANO_REQUIRE_PURE_PRODUCER'),
                     'pure Stage1 is absent; make test-native-regex-host-abi-pure builds and requires it')
class PureRegexHostAbi(NativeRegexHostAbi):
    """I run every source route again through the pure self-hosted producer."""
    PRODUCER = 'pure'

    def setUp(self):
        self.assertTrue(STAGE1.is_file(), 'I require the pure Stage1 compiler product.')
        super().setUp()

    # The assembly controls do not depend on a producer; the C class owns them.
    test_wrong_namespace_kind_and_signatures_preserve_output = None
    test_original_path_bearing_split_module_stays_refused = None
    test_duplicate_exact_builtin_imports_execute = None


if __name__ == '__main__':
    unittest.main()
