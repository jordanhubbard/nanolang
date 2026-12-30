"""I retain projected record fields when executable code has no constructors."""
import json
import os
from pathlib import Path
import shlex
import signal
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = 'nl_control_match: All match arm binding tests passed!\n'


class NativeProjectionWidth(unittest.TestCase):
    @classmethod
    def checked(cls, command, *, expected=0, **kwargs):
        result = run_captured(command, cwd=ROOT, timeout=120, text=True, **kwargs)
        number = len(list(cls.work.glob('command-*.json')))
        record = cls.work/('command-'+str(number).zfill(3))
        record.with_suffix('.stdout').write_text(result.stdout)
        record.with_suffix('.stderr').write_text(result.stderr)
        record.with_suffix('.json').write_text(json.dumps({
            'argv': list(map(str, command)), 'exit_code': result.returncode,
            'timeout_seconds': 120}, indent=2)+'\n')
        if expected is not None and result.returncode != expected:
            raise AssertionError(str(command)+'\n'+result.stdout+result.stderr)
        return result

    @classmethod
    def compile(cls, source, output):
        cls.checked([*shlex.split(os.environ.get('CC', 'cc')), '-std=c11', '-O1', '-g',
                     '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                     '-fno-sanitize-recover=all', source, ROOT/'bin/nano_aot_runtime.o',
                     '-lm', '-o', output])

    @classmethod
    def setUpClass(cls):
        (ROOT/'.test_output').mkdir(exist_ok=True)
        retained = os.environ.get('NANO_AGG_WIDTH_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='projection-width-', dir=ROOT/'.test_output')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)
        module = cls.work/'original.nvm'
        cls.checked([ROOT/'bin/nano_virt', ROOT/'tests/nl_control_match.nano', '--emit-nvm', '-o', module])
        cls.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        cls.checked([ROOT/'bin/nano_vm', module])
        cls.generated = cls.work/'original.c'
        cls.checked([ROOT/'bin/nvm2c', module, '-o', cls.generated])
        cls.compile(cls.generated, cls.work/'original')
        probe = cls.work/'probe.c'
        probe.write_text('''#define main original_main
#include "original.c"
#undef main
#include <assert.h>
int main(int argc, char **argv) {
    nrec_t value = {.kind = 1, .n = 1, .tag = 0};
    value.f[0] = 42;
    assert(nl_unwrap_or_zero(&value) == 42);
    assert(nl_double_if_some(&value) == 84);
    value.f[0] = 10;
    assert(nl_combine_binding(&value) == 31);
    value.n = 0; value.tag = 1;
    assert(nl_unwrap_or_zero(&value) == 0);
    assert(nl_combine_binding(&value) == -1);
    value.tag = 0; value.n = 1; value.f[0] = 7;
    assert(nl_result_code(&value) == 7);
    value.tag = 1; value.n = 2; value.f[0] = 404;
    value.k[1] = 1; value.s[1] = "not found";
    assert(nl_result_code(&value) == 404);
    memset(&value, 0, sizeof value); value.kind = 1;
    for (unsigned tag = 0; tag != 3; ++tag) {
        value.tag = tag;
        assert(nl_color_score(&value) == (int64_t)tag + 1);
    }
    value.tag = 3; value.n = 3;
    value.f[0] = 100; value.f[1] = 150; value.f[2] = 200;
    if (argc == 2 && !strcmp(argv[1], "width")) value.n = 2;
    if (argc == 2 && !strcmp(argv[1], "kind")) {
        value.k[2] = 1; value.s[2] = "wrong";
    }
    assert(nl_color_score(&value) == 450);
    return original_main();
}
''')
        cls.compile(probe, cls.work/'probe')

    def test_original_source_and_native_runtime(self):
        result = self.checked([self.work/'original'], env={**os.environ, 'NANO_VM':'/absent'})
        self.assertEqual(result.stdout, EXPECTED)

    def test_every_original_union_helper_executes_with_sanitizers(self):
        self.assertEqual(self.checked([self.work/'probe']).stdout, EXPECTED)

    def test_actual_width_and_kind_guards_still_abort(self):
        for fault in ['width','kind']:
            with self.subTest(fault=fault):
                result = self.checked([self.work/'probe', fault], expected=None)
                self.assertEqual(result.returncode, -signal.SIGABRT, result.stderr)
                self.assertIn('native invariant', result.stderr)
                self.assertNotIn('runtime error:', result.stderr)
                self.assertNotIn('ERROR: AddressSanitizer', result.stderr)

    def test_high_field_without_any_runtime_constructor(self):
        source, module, output = [self.work/('high-field'+suffix) for suffix in ['.nasm','.nvm','.c']]
        source.write_text('.entry main\n.types 1 0 0\n'
            '.function project 1 1 0 int 1\nLOAD_LOCAL 0\nAGG_GET 7\n'
            'PUSH_I64 1\nI64_ADD\nRET\n.end\n'
            '.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
        self.checked([ROOT/'bin/nanoisa', 'asm', source, '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        self.checked([ROOT/'bin/nvm2c', module, '-o', output])
        probe = self.work/'high-probe.c'
        probe.write_text('#define main original_main\n#include "high-field.c"\n'
            '#undef main\n#include <assert.h>\nint main(void) {\n'
            'nrec_t value = {.n = 8}; value.f[7] = 41;\n'
            'assert(nl_project(&value) == 42); return original_main(); }\n')
        self.compile(probe,self.work/'high-probe')
        self.checked([self.work/'high-probe'])

    def test_checked_array_projection_preserves_alias_and_rejects_wrong_tags(self):
        source, module, output = [self.work / ('array-field' + suffix)
                                  for suffix in ['.nano', '.nvm', '.c']]
        source.write_text('''struct Owner { values: array<int> }

fn write(owner: Owner) -> int {
    (array_set owner.values 0 23)
    return (at owner.values 0)
}

shadow write {
    let values: array<int> = [5]
    assert (== (write Owner { values: values }) 23)
    assert (== (at values 0) 23)
}

fn main() -> int {
    let values: array<int> = [5]
    assert (== (write Owner { values: values }) 23)
    assert (== (at values 0) 23)
    return 0
}
''')
        self.checked([ROOT/'bin/nano_virt', source, '--emit-nvm', '-o', module])
        self.checked([ROOT/'bin/nano_vm', module])
        self.checked([ROOT/'bin/nvm2c', module, '-o', output])
        probe = self.work/'array-field-probe.c'
        probe.write_text('''#define main original_main
#include "array-field.c"
#undef main
#include <assert.h>
int main(int argc, char **argv) {
    int64_t item = 5;
    narr_s values = {.len = 1, .data = &item};
    nrec_t owner = {.n = 1, .k = {8}, .vk = {7}, .f = {3}, .s = {(char *)&values}};
    if (argc == 2 && !strcmp(argv[1], "tag")) owner.vk[0] = 5;
    if (argc == 2 && !strcmp(argv[1], "storage")) owner.f[0] = 5;
    if (argc == 2 && !strcmp(argv[1], "null")) owner.s[0] = NULL;
    assert(nl_write(&owner) == 23);
    assert(item == 23);
    return original_main();
}
''')
        binary = self.work/'array-field-probe'
        self.compile(probe, binary)
        self.checked([binary])
        for fault in ['tag', 'storage', 'null']:
            with self.subTest(fault=fault):
                result = self.checked([binary, fault], expected=None)
                self.assertEqual(result.returncode, -signal.SIGABRT, result.stderr)
                self.assertIn('native invariant', result.stderr)

    def test_unrepresentable_field_preserves_prior_output(self):
        source, module, output = [self.work/('too-wide'+suffix) for suffix in ['.nasm','.nvm','.c']]
        source.write_text('.entry main\n.types 1 0 0\n'
            '.function project 1 1 0 int 1\nLOAD_LOCAL 0\nAGG_GET 65535\n'
            'PUSH_I64 1\nI64_ADD\nRET\n.end\n'
            '.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
        self.checked([ROOT/'bin/nanoisa', 'asm', source, '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        prior = b'prior output\0\xff\n'
        output.write_bytes(prior)
        result = self.checked([ROOT/'bin/nvm2c', module, '-o', output], expected=None)
        self.assertGreater(result.returncode, 0)
        self.assertIn('AGG_GET field is out of range', result.stderr)
        self.assertEqual(output.read_bytes(), prior)

    def test_unadmitted_mutation_preserves_prior_output(self):
        source, module, output = [self.work/('mutation'+suffix) for suffix in ['.nasm','.nvm','.c']]
        source.write_text('.entry main\n.function main 0 0 0 int 1\n'
            'PUSH_I64 1\nPUSH_I64 2\nAGG_PACK 0 0 0 2\nPUSH_I64 9\n'
            'AGG_SET 0\nPOP\nPUSH_I64 0\nRET\n.end\n')
        self.checked([ROOT/'bin/nanoisa', 'asm', source, '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        output.write_text('prior output\n')
        result = self.checked([ROOT/'bin/nvm2c', module, '-o', output], expected=None)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('canonical record field mutation', result.stderr)
        self.assertEqual(output.read_text(),'prior output\n')


if __name__ == '__main__':
    unittest.main()
