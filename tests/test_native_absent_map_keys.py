"""I preserve raw absent-key misses without admitting malformed present keys."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from tests.native_process import run_captured
from tests.test_map_scalar_runtime import HARNESS

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1:abort_on_error=1',
       'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
PROFILES = {'normal': [], 'san': ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']}
BOUNDARY = r'''
#undef main
int main(int argc, char **argv) {
    if (argc > 1) {
        int mode = atoi(argv[1]);
        nmap_t map = nmap_new_pair(1, 1);
        nmap_value key = {0};
        if (mode == 1) key = (nmap_value){5, 0, "wrong"};
        if (mode == 2) key = (nmap_value){2, 1, NULL};
        if (mode == 3) key = (nmap_value){3, 0, NULL};
        if (mode == 4) { map->key_kind = 5; key = (nmap_value){5, 0, NULL}; }
        if (mode == 5) { map->key_kind = 5; key = (nmap_value){1, 0, NULL}; }
        if (mode == 6) map->key_kind = 3;
        if (mode == 7) { nmap_destroy(map); map = NULL; }
        int operation = atoi(argv[2]);
        if (operation == 0) (void)nmap_get_key(map, key);
        if (operation == 1) (void)nmap_has_key(map, key);
        if (operation == 2) (void)nmap_delete_key(map, key);
        if (operation == 3) (void)nmap_set_key(map, key, (nmap_value){1, 9, NULL});
        return 1;
    }
    for (uint8_t k = 1; k <= 5; k += 4) {
        for (uint8_t v = 1; v <= 5; v += 4) {
            nmap_t map = nmap_new_pair(k, v), alias = map;
            nmap_value key = k == 1 ? (nmap_value){1, 7, NULL} : (nmap_value){5, 0, "key"};
            nmap_value value = v == 1 ? (nmap_value){1, 19, NULL} : (nmap_value){5, 0, "value"};
            nmap_set_key(map, key, value);
            size_t calls = ntest_calls, live = ntest_live, bytes = ntest_bytes, debt = nmap_live_bytes;
            assert(nmap_get_key(map, (nmap_value){0}).kind == 0);
            assert(!nmap_has_key(map, (nmap_value){0}));
            assert(nmap_delete_key(map, (nmap_value){0}) == alias);
            assert(nmap_len(alias) == 1 && nmap_has_key(alias, key));
            assert(ntest_calls == calls && ntest_live == live && ntest_bytes == bytes && nmap_live_bytes == debt);
            nmap_value held = nmap_get_key(alias, key);
            nmap_destroy(map);
            assert(held.kind == v);
            if (v == 1) assert(held.integer == 19);
            else assert(strcmp(held.text, "value") == 0);
            nmap_release_value(held);
            assert(ntest_live == 0 && ntest_bytes == 0 && nmap_live_bytes == 0);
        }
    }
    return 0;
}
'''


class NativeAbsentMapKeys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = ROOT / '.test_output/absent-map-keys'
        parent.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        cls.commands = []
        paths = [Path(__file__), ROOT / 'tests/native_process.py',
                 ROOT / 'tests/test_map_scalar_runtime.py',
                 ROOT / 'tests/nanoisa/native_map_alloc_probe.h',
                 ROOT / 'src/nanoisa/nvm2c.c', ROOT / 'src/nanoisa/nvm2c_map_runtime.inc',
                 *[ROOT / 'bin' / name for name in ('nanoisa', 'nano_vm', 'nvm2c')]]
        cls.guards = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (cls.work / 'inputs.json').write_text(json.dumps(cls.guards, indent=2) + '\n')

    @classmethod
    def tearDownClass(cls):
        after = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in cls.guards}
        (cls.work / 'guards.json').write_text(json.dumps({
            'unchanged': after == cls.guards, 'after': after, 'release_accepted': False}, indent=2) + '\n')
        if after != cls.guards:
            raise AssertionError('I require unchanged sources and actual providers.')

    def command(self, args, expected=0):
        index = len(self.commands)
        row = {'argv': list(map(str, args)), 'limit_seconds': 60, 'expected': expected}
        self.commands.append(row)
        try:
            result = run_captured(args, timeout=60, cwd=ROOT, env=ENV)
            row['returncode'] = result.returncode
            (self.work / f'{index}.stdout').write_bytes(result.stdout)
            (self.work / f'{index}.stderr').write_bytes(result.stderr)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assertNotIn(b'ERROR: AddressSanitizer', result.stderr)
            self.assertNotIn(b'runtime error:', result.stderr)
            return result
        except subprocess.TimeoutExpired as error:
            row['timeout'] = True
            (self.work / f'{index}.stdout').write_bytes(error.output or b'')
            (self.work / f'{index}.stderr').write_bytes(error.stderr or b'')
            raise
        finally:
            (self.work / 'commands.json').write_text(json.dumps(self.commands, indent=2) + '\n')

    def compile(self, source, profile):
        binary = source.with_suffix('.' + profile)
        self.command([*shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc'))),
                      '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                      *PROFILES[profile], '-I', ROOT, source, '-o', binary])
        return binary

    def test_runtime_absence_preserves_custody_and_rejects_malformed_keys(self):
        runtime = ''.join(json.loads(line) for line in
                          (ROOT / 'src/nanoisa/nvm2c_map_runtime.inc').read_text().splitlines()
                          if line.startswith('"'))
        source = self.work / 'boundary.c'
        source.write_text('#define main original_map_controls\n' +
                          HARNESS.replace('@RUNTIME@', runtime) + BOUNDARY)
        for profile in PROFILES:
            binary = self.compile(source, profile)
            self.command([binary])
            for mode in range(1, 8):
                for operation in range(3):
                    with self.subTest(profile=profile, mode=mode, operation=operation):
                        self.command([binary, mode, operation], expected=70)
            self.command([binary, 0, 3], expected=70)

    def test_raw_missing_key_producers_match_vm(self):
        for key_tag in (1, 5):
            key = 'PUSH_I64 7\n' if key_tag == 1 else 'PUSH_STR key\n'
            for value_tag in (1, 5):
                value = 'PUSH_I64 19\n' if value_tag == 1 else 'PUSH_STR value\n'
                missing_array = key + f'ARR_LITERAL {key_tag} 1\nPUSH_I64 1\nARR_GET\n'
                producers = {
                    'array': missing_array,
                    'map': f'HM_NEW {key_tag} {key_tag}\n' + key + 'HM_GET\n',
                    'field': missing_array + 'AGG_PACK 0 0 0 1\nAGG_GET 0\n',
                    'call-branch': 'PUSH_BOOL 0\nJMP_FALSE missing\n' + key +
                                   'JMP joined\nmissing:\n' + missing_array +
                                   'joined:\nAGG_PACK 0 0 0 1\nCALL relay\nAGG_GET 0\n',
                }
                for name, producer in producers.items():
                    with self.subTest(key=key_tag, value=value_tag, producer=name):
                        stem = f'{key_tag}-{value_tag}-{name}'
                        assembly, module, source = [self.work / (stem + suffix)
                                                    for suffix in ('.nasm', '.nvm', '.c')]
                        body = f'HM_NEW {key_tag} {value_tag}\n' + key + value + 'HM_SET\nSTORE_LOCAL 0\n'
                        body += producer + 'STORE_LOCAL 1\nLOAD_LOCAL 1\nTYPE_CHECK 0\nASSERT\n'
                        body += 'LOAD_LOCAL 0\nLOAD_LOCAL 1\nHM_GET\nTYPE_CHECK 0\nASSERT\n'
                        body += 'LOAD_LOCAL 0\nLOAD_LOCAL 1\nHM_HAS\nBOOL_NOT\nASSERT\n'
                        body += 'LOAD_LOCAL 0\nLOAD_LOCAL 1\nHM_DELETE\nSTORE_LOCAL 2\n'
                        body += 'LOAD_LOCAL 2\nHM_LEN\nPUSH_I64 1\nEQ\nASSERT\n'
                        body += 'LOAD_LOCAL 0\n' + key + 'HM_GET\n' + value + 'EQ\nASSERT\n'
                        body += 'LOAD_LOCAL 2\n' + key + 'HM_DELETE\nPOP\n'
                        body += 'LOAD_LOCAL 0\nHM_LEN\nPUSH_I64 0\nEQ\nASSERT\nPUSH_I64 0\nRET\n'
                        assembly.write_text('.entry main\n.types 1 0 0\n.string key "key"\n.string value "value"\n'
                                            '.function main 0 3 0 int 1\n' + body + '.end\n'
                                            '.function relay 1 1 0 struct 1\n'
                                            'LOAD_LOCAL 0\nRET\n.end\n')
                        self.command([ROOT / 'bin/nanoisa', 'asm', assembly, '-o', module])
                        self.command([ROOT / 'bin/nano_vm', '--verify-only', module])
                        self.command([ROOT / 'bin/nano_vm', module])
                        self.command([ROOT / 'bin/nvm2c', module, '-o', source])
                        for profile in PROFILES:
                            self.command([self.compile(source, profile)])

    def test_present_boxed_call_branch_preserves_key_and_aliases(self):
        for key_tag in (1, 5):
            key = 'PUSH_I64 7\n' if key_tag == 1 else 'PUSH_STR key\n'
            for value_tag in (1, 5):
                value = 'PUSH_I64 19\n' if value_tag == 1 else 'PUSH_STR value\n'
                stem = self.work / f'present-{key_tag}-{value_tag}'
                assembly, module, source = [stem.with_suffix(suffix) for suffix in ('.nasm', '.nvm', '.c')]
                body = f'HM_NEW {key_tag} {value_tag}\n' + key + value + 'HM_SET\nSTORE_LOCAL 0\n'
                body += 'PUSH_BOOL 1\nJMP_FALSE missing\n' + key + 'JMP joined\nmissing:\n'
                body += key + f'ARR_LITERAL {key_tag} 1\nPUSH_I64 1\nARR_GET\n'
                body += 'joined:\nAGG_PACK 0 0 0 1\nCALL relay\nAGG_GET 0\nSTORE_LOCAL 1\n'
                body += 'LOAD_LOCAL 1\n' + key + 'EQ\nASSERT\n'
                body += 'LOAD_LOCAL 0\nLOAD_LOCAL 1\nHM_GET\n' + value + 'EQ\nASSERT\n'
                body += 'LOAD_LOCAL 0\nLOAD_LOCAL 1\nHM_HAS\nASSERT\n'
                body += 'LOAD_LOCAL 0\nLOAD_LOCAL 1\nHM_DELETE\nSTORE_LOCAL 2\n'
                body += 'LOAD_LOCAL 0\nHM_LEN\nPUSH_I64 0\nEQ\nASSERT\n'
                body += 'LOAD_LOCAL 2\nHM_LEN\nPUSH_I64 0\nEQ\nASSERT\nPUSH_I64 0\nRET\n'
                assembly.write_text('.entry main\n.types 1 0 0\n.string key "key"\n.string value "value"\n'
                                    '.function main 0 3 0 int 1\n' + body + '.end\n'
                                    '.function relay 1 1 0 struct 1\nLOAD_LOCAL 0\nRET\n.end\n')
                self.command([ROOT / 'bin/nanoisa', 'asm', assembly, '-o', module])
                self.command([ROOT / 'bin/nano_vm', '--verify-only', module])
                self.command([ROOT / 'bin/nano_vm', module])
                self.command([ROOT / 'bin/nvm2c', module, '-o', source])
                for profile in PROFILES:
                    self.command([self.compile(source, profile)])

    def test_raw_absent_set_still_refuses(self):
        for key_tag in (1, 5):
            with self.subTest(key=key_tag):
                stem = self.work / f'set-{key_tag}'
                assembly, module, source = [stem.with_suffix(suffix) for suffix in ('.nasm', '.nvm', '.c')]
                key = 'PUSH_I64 7\n' if key_tag == 1 else 'PUSH_STR key\n'
                assembly.write_text('.entry main\n.string key "key"\n.function main 0 0 0 int 1\n'
                                    f'HM_NEW {key_tag} 1\n' + key +
                                    f'ARR_LITERAL {key_tag} 1\nPUSH_I64 1\nARR_GET\n'
                                    'PUSH_I64 9\nHM_SET\nPOP\nPUSH_I64 0\nRET\n.end\n')
                self.command([ROOT / 'bin/nanoisa', 'asm', assembly, '-o', module])
                self.command([ROOT / 'bin/nano_vm', '--verify-only', module])
                result = self.command([ROOT / 'bin/nano_vm', module], expected=1)
                self.assertIn(b'HM_SET', result.stderr)
                self.command([ROOT / 'bin/nvm2c', module, '-o', source])
                for profile in PROFILES:
                    self.command([self.compile(source, profile)], expected=-6)


if __name__ == '__main__':
    unittest.main()
