"""I preserve my VM timing units, clock selectors and explicit failure results."""
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from tests import test_collection_aot as collections
from tests import test_native_projection_width as support
from tests import test_native_stringbuilder as builder

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['nl_timing_get_microseconds', 'nl_timing_get_nanoseconds', 'nl_get_time_ms']


class NativeTiming(unittest.TestCase):
    checked = classmethod(support.NativeProjectionWidth.checked.__func__)
    compile = classmethod(builder.NativeStringBuilder.compile.__func__)
    command = collections.CollectionAot.command
    module = collections.CollectionAot.module
    translate = collections.CollectionAot.translate

    @classmethod
    def setUpClass(cls):
        retained = os.environ.get('NANO_TIMING_EVIDENCE')
        if retained:
            cls.work = Path(retained).resolve()
            cls.work.mkdir(parents=True, exist_ok=False)
        else:
            cls.temporary = tempfile.TemporaryDirectory(prefix='native-timing-')
            cls.addClassCleanup(cls.temporary.cleanup)
            cls.work = Path(cls.temporary.name)
        cls.operations = []
        cls.cc = shlex.split(os.environ.get('CC', 'cc'))

    def test_original_logging_coverage_source(self):
        module = self.work/'original.nvm'
        source = ROOT/'tests/user_guide/ug_patterns_logging_trace_coverage.nano'
        self.checked([ROOT/'bin/nano_virt', source, '--emit-nvm', '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        vm = self.checked([ROOT/'bin/nano_vm', module])
        output = self.work/'original'
        self.compile(self.translate('original', module), output)
        native = self.checked([output], env={**os.environ, 'NANO_VM':'/absent', 'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})
        self.assertEqual(native.stdout, vm.stdout)
        self.assertIn('Total coverage points: 1', native.stdout)
        self.assertIn('Total events: 1', native.stdout)

    def test_ordinary_source_clocks(self):
        source = self.work/'ordinary.nano'
        source.write_text('''extern fn nl_timing_get_microseconds() -> int
extern fn nl_timing_get_nanoseconds() -> int
extern fn nl_get_time_ms() -> int
fn main() -> int {
    unsafe {
    let us: int = (nl_timing_get_microseconds)
    let ns: int = (nl_timing_get_nanoseconds)
    let ms: int = (nl_get_time_ms)
    assert (> us 0)
    assert (>= ns 0)
    assert (> ms 0)
    return 0
    }
}
shadow main { assert (== (main) 0) }
''')
        module = self.work/'ordinary.nvm'
        self.checked([ROOT/'bin/nano_virt', source, '--emit-nvm', '-o', module])
        self.checked([ROOT/'bin/nano_vm', '--verify-only', module])
        self.checked([ROOT/'bin/nano_vm', module])
        native = self.work/'ordinary'
        self.compile(self.translate('ordinary', module), native)
        self.checked([native], env={**os.environ, 'NANO_VM':'/absent'})

    def test_exact_declaration_and_namespace_refusals(self):
        for name in NAMES:
            for number, declaration in enumerate([
                '.import "" '+json.dumps(name)+' string\n',
                '.import "" '+json.dumps(name)+' int int\n',
                '.import "/absent/provider.so" '+json.dumps(name)+' int\n.import_kind 0 artifact\n',
                '.import "foreign" '+json.dumps(name)+' int\n',
            ]):
                with self.subTest(name=name, mutation=number):
                    label = name+'-'+str(number)
                    module = self.module(label, declaration+'.entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n')
                    output = self.work/(label+'.c')
                    output.write_bytes(b'prior C\0')
                    result = self.command(label+'-refuse', [ROOT/'bin/nvm2c', module, '-o', output], expected=None)
                    self.assertIn(b'refuses CALL_EXTERN', result.stderr)
                    self.assertEqual(output.read_bytes(), b'prior C\0')

    def test_controlled_clock_matches_actual_vm_functions(self):
        declarations = ''.join('.import "" '+json.dumps(name)+' int\n' for name in NAMES)
        body = ''
        for index, expected in enumerate([2123456, 7987654321, 2123]):
            body += 'CALL_EXTERN '+str(index)+'\nPUSH_I64 '+str(expected)+'\nEQ\nASSERT\n'
        module = self.module('controlled', declarations+'.entry main\n.function main 0 0 0 int 1\n'+body+'PUSH_I64 0\nRET\n.end\n')
        generated = self.translate('controlled', module)
        probe = self.work/'controlled-probe.c'
        probe.write_text('''#define _GNU_SOURCE 1
#include <time.h>
#include <stdint.h>
#include <assert.h>
static int mode, calls;
static clockid_t last_clock;
int nano_controlled_clock(clockid_t which, struct timespec *out) {
    ++calls; last_clock = which;
    if (mode == 1) return -1;
    if (mode == 2) { out->tv_sec = -1; out->tv_nsec = 500000000; return 0; }
    assert(which == CLOCK_REALTIME || which == CLOCK_MONOTONIC);
    out->tv_sec = which == CLOCK_REALTIME ? 2 : 7;
    out->tv_nsec = which == CLOCK_REALTIME ? 123456789 : 987654321;
    return 0;
}
#define clock_gettime nano_controlled_clock
#define main product_main
#include "controlled.c"
#undef main
extern int64_t nl_timing_get_microseconds(void);
extern int64_t nl_timing_get_nanoseconds(void);
extern int64_t nl_get_time_ms(void);
int main(void) {
    assert(product_main(0, NULL) == 0);
    assert(calls == 3);
    for (mode = 0; mode != 3; ++mode) {
        assert(nhost_time_us() == nl_timing_get_microseconds());
        assert(last_clock == CLOCK_REALTIME);
        assert(nhost_time_ns() == nl_timing_get_nanoseconds());
        assert(last_clock == CLOCK_MONOTONIC);
        assert(nhost_time_ms() == nl_get_time_ms());
        assert(last_clock == CLOCK_REALTIME);
    }
    assert(calls == 21);
    return 0;
}
''')
        vm = self.work/'actual-vm-builtins.o'
        self.command('actual-vm-build', [*self.cc, '-std=c99', '-D_GNU_SOURCE', '-O1', '-g',
            '-Wall', '-Wextra', '-Werror', '-Isrc', '-ffunction-sections', '-fdata-sections',
            '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
            '-Dclock_gettime=nano_controlled_clock', '-c', ROOT/'src/nanovm/vm_builtins.c', '-o', vm])
        for optimization in ['-O0', '-O2']:
            native = self.work/('controlled'+optimization)
            self.command('controlled-build'+optimization, [*self.cc, '-std=c11', optimization, '-g',
                '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                '-ffunction-sections', '-fdata-sections', probe, vm,
                '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections', '-lm', '-o', native])
            self.command('controlled-run'+optimization, [native],
                env={**os.environ, 'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1'})


if __name__ == '__main__':
    unittest.main()
