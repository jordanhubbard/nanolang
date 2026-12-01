"""I clamp raw signed STRING lengths without overflowing their range check."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include "runtime/nl_string.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int fail_next, failures;
void *nano_cstr_test_malloc(size_t size) {
    if (fail_next) { fail_next=0; failures++; return NULL; }
    return malloc(size);
}
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"I fail STRING bounds at line %d.\n",__LINE__); return 1; } } while(0)
int main(void) {
    struct Case { const char *text; int64_t start,length; const char *expected; } cases[] = {
        {"abcdef",1,INT64_MAX,"bcdef"}, {"abcdef",5,INT64_MAX,"f"},
        {"abcdef",0,INT64_MAX,"abcdef"}, {"abcdef",INT64_MIN,INT64_MAX,"abcdef"},
        {"abcdef",INT64_MAX,INT64_MAX,""}, {"abcdef",6,INT64_MAX,""},
        {"abcdef",7,1,""}, {"abcdef",1,INT64_MIN,""}, {"abcdef",1,-1,""},
        {"abcdef",1,0,""}, {"abcdef",1,1,"b"}, {"abcdef",1,4,"bcde"},
        {"abcdef",1,5,"bcdef"}, {"abcdef",1,6,"bcdef"}, {"abcdef",-1,2,"ab"},
        {"",0,INT64_MAX,""}, {NULL,INT64_MIN,INT64_MAX,""},
        {"A\xc3\xa9\xe8\x8c\xb6",1,INT64_MAX,"\xc3\xa9\xe8\x8c\xb6"},
        {"A\xc3\xa9\xe8\x8c\xb6",2,1,"\xa9"}
    };
    for (size_t i=0;i<sizeof(cases)/sizeof(cases[0]);i++) {
        char *result=nl_cstr_substring(cases[i].text,cases[i].start,cases[i].length);
        CHECK(result && !strcmp(result,cases[i].expected)); free(result);
    }
    char caller[]="abcdef";
    fail_next=1;
    char *empty=nl_cstr_substring(caller,1,INT64_MAX);
    CHECK(empty && !strcmp(empty,"") && !fail_next && failures==1); free(empty);
    CHECK(!strcmp(caller,"abcdef"));
    char *recovered=nl_cstr_substring(caller,1,INT64_MAX);
    CHECK(recovered && !strcmp(recovered,"bcdef") && recovered!=caller+1);
    recovered[0]='B'; CHECK(!strcmp(caller,"abcdef")); free(recovered);
    puts("CSTR-BOUNDS-OK"); return 0;
}
'''


class CstrSubstringBounds(unittest.TestCase):
    def test_signed_extremes_byte_slices_and_allocation_recovery(self):
        parent = Path(os.environ.get('NANO_CSTR_BOUNDS_EVIDENCE', ROOT / '.test_output/cstr-substring-bounds'))
        parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        paths = [ROOT / p for p in ('src/runtime/nl_string.c', 'src/runtime/nl_string.h',
                 'src/runtime/string_search.h', 'src/utf8.c', 'src/utf8.h',
                 'tests/native_process.py', 'tests/test_cstr_substring_bounds.py')]
        guards = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (work / 'inputs.json').write_text(json.dumps(guards, indent=2) + '\n')
        source = work / 'bounds.c'
        source.write_text(SOURCE)
        commands = []
        compiler = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc')))
        def run(args):
            row = {'argv': list(map(str, args)), 'limit_seconds': 60}
            commands.append(row)
            try:
                result = run_captured(args, timeout=60, cwd=ROOT, env={**os.environ,
                    'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1:abort_on_error=1',
                    'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'})
                row['returncode'] = result.returncode
                (work / f'{len(commands)}.stdout').write_bytes(result.stdout)
                (work / f'{len(commands)}.stderr').write_bytes(result.stderr)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result
            finally:
                (work / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        try:
            for sanitized in (False, True):
                flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if sanitized else []
                common = [*compiler, '-std=c11', '-O1', '-g', '-Wall', '-Wextra', '-Werror', '-Isrc', *flags]
                obj = work / f'string-{sanitized}.o'
                run([*common, '-Dmalloc=nano_cstr_test_malloc', '-c', 'src/runtime/nl_string.c', '-o', obj])
                binary = work / f'bounds-{sanitized}'
                run([*common, source, obj, 'src/utf8.c', '-o', binary])
                self.assertEqual(run([binary]).stdout, b'CSTR-BOUNDS-OK\n')
        finally:
            after = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in guards}
            (work / 'guards.json').write_text(json.dumps({'unchanged': after == guards,
                'after': after, 'release_accepted': False}, indent=2) + '\n')
            self.assertEqual(after, guards)


if __name__ == '__main__':
    unittest.main()
