"""I declare every exported http_server function in my public C header (#1366).

My transpiler skips its own nl_* prototypes when a module's header is included,
so a header that lacks a prototype leaves strict callers with an implicit
declaration. GCC 14+ refuses that, and an implicit `int` return breaks the
opaque `void *` handles.
"""
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / 'modules/http_server'
# I force the GCC 14+ defaults on any compiler so an older GCC gives the same refusal.
STRICT = ['-std=c99', '-Wall', '-Wextra', '-Werror', '-D_GNU_SOURCE',
          '-Werror=implicit-function-declaration', '-Werror=int-conversion',
          '-Werror=incompatible-pointer-types']
DEF_RE = re.compile(r'^(?:const\s+char\s*\*|void\s*\*|void|int64_t)\s*(nl_http_\w+)\s*\(([^)]*)\)\s*\{', re.M)


def compiler():
    for name in ('cc', 'gcc', 'clang'):
        if shutil.which(name):
            return name
    raise unittest.SkipTest('I need a C compiler')


def exports():
    return json.loads((MODULE / 'module.json').read_text())['exports']


def caller_source(names):
    """I call every export from a plain translation unit that only sees the header."""
    defs = {m.group(1): m.group(2) for m in DEF_RE.finditer((MODULE / 'http_server.c').read_text())}
    lines = ['#include "http_server.h"', 'int main(void) {',
             '    nl_HttpServer s = nl_http_server_create(0);']
    for name in names:
        if name == 'nl_http_server_create':
            continue
        args = []
        for param in [p.strip() for p in defs[name].split(',')]:
            args.append('s' if param.startswith('void') else '1' if param.startswith('int64_t') else '"x"')
        call = f'{name}({", ".join(args)})'
        if name.startswith('nl_http_request_'):
            lines.append(f'    {{ const char *r = {call}; (void)r; }}')
        elif re.search(r'^int64_t\s+' + name + r'\b', (MODULE / 'http_server.c').read_text(), re.M):
            lines.append(f'    {{ int64_t r = {call}; (void)r; }}')
        else:
            lines.append(f'    {call};')
    lines += ['    return 0;', '}', '']
    return '\n'.join(lines)


class HttpServerHeader(unittest.TestCase):
    def setUp(self):
        self.cc = compiler()
        self.work = Path(tempfile.mkdtemp(prefix='nano-http-header-'))
        self.addCleanup(shutil.rmtree, self.work, True)

    def compile(self, include_dir, source_name='caller.c'):
        return run_captured([self.cc, *STRICT, f'-I{include_dir}', '-fsyntax-only',
                             str(self.work / source_name)], timeout=60)

    def test_header_declares_each_export_once_matching_implementation(self):
        header = (MODULE / 'http_server.h').read_text()
        defs = {m.group(1) for m in DEF_RE.finditer((MODULE / 'http_server.c').read_text())}
        names = exports()
        self.assertEqual(len(names), 15)
        self.assertEqual(set(names), defs, 'module.json exports and C definitions differ')
        for name in names:
            self.assertEqual(len(re.findall(r'\b' + name + r'\s*\(', header)), 1, name)
        # The implementation includes its header, so any signature mismatch is a conflicting-types error.
        self.assertIn('#include "http_server.h"', (MODULE / 'http_server.c').read_text())

    def test_strict_caller_compiles_against_header(self):
        (self.work / 'caller.c').write_text(caller_source(exports()))
        result = self.compile(MODULE)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))

    def test_implementation_matches_header_under_strict_flags(self):
        pkg = run_captured(['pkg-config', '--cflags', 'libuv'], timeout=30) if shutil.which('pkg-config') else None
        if not pkg or pkg.returncode != 0:
            self.skipTest('I need libuv headers to compile http_server.c')
        # I check declarations only; general -Wextra hygiene of the implementation is #1367's scope.
        result = run_captured([self.cc, '-std=gnu11', '-Werror=implicit-function-declaration',
                               '-Werror=int-conversion', '-Werror=incompatible-pointer-types',
                               '-Werror=missing-prototypes',
                               *pkg.stdout.decode().split(), f'-I{MODULE}', '-fsyntax-only',
                               str(MODULE / 'http_server.c')], timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))

    def test_typedef_only_header_refuses(self):
        """My control: the pre-#1366 typedef-only header must fail the same caller."""
        header = (MODULE / 'http_server.h').read_text()
        opaque = [l for l in header.splitlines() if not re.search(r'\bnl_http_\w+\s*\(', l)
                  and not l.startswith((' ', '\t')) or l.startswith('#')]
        (self.work / 'http_server.h').write_text('\n'.join(opaque) + '\n')
        (self.work / 'caller.c').write_text(caller_source(exports()))
        result = self.compile(self.work)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('nl_http_server_create', result.stderr.decode(errors='replace'))


if __name__ == '__main__':
    unittest.main()
