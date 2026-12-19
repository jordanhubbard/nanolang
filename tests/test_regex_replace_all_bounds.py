"""I keep regex replace_all growth within the original input bounds (#1189).

My replace_all loop advanced through the mutated result but measured and
copied its suffix from the original text. After a growing replacement those
coordinates diverged and the next copy overran its allocation. I compile both
of my POSIX regex implementations (the shared runtime and the std/regex module
copy) plain and under ASan/UBSan with leak detection, and check growing,
shrinking, empty, no-match, multiple-match and zero-width replacements, the
ownership of the returned string, and split/groups/replace alongside them.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]
# The shared runtime is the linked implementation. The unreferenced std/regex
# module copy carries the same replace_all loop; I hold it to the replace_all
# contract only (its separate split defect is tracked on its own issue).
IMPLEMENTATIONS = ('src/runtime/regex.c', 'std/regex/regex_impl.c')
REPLACE_ONLY = {'std/regex/regex_impl.c'}
SUPPORT = ('src/runtime/dyn_array.c', 'src/runtime/gc.c', 'src/runtime/gc_struct.c')
SOURCE = r'''
#include "runtime/dyn_array.h"
#include "runtime/gc.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void *nl_regex_compile(const char *pattern);
void nl_regex_free(void *regex);
const char *nl_regex_replace(void *regex, const char *text, const char *replacement);
const char *nl_regex_replace_all(void *regex, const char *text, const char *replacement);
DynArray *nl_regex_split(void *regex, const char *text);
DynArray *nl_regex_groups(void *regex, const char *text);
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "I fail regex bounds at line %d.\n", __LINE__); return 1; } } while (0)

static int replace_all_is(const char *pattern, const char *text, const char *replacement, const char *expected) {
    void *re = nl_regex_compile(pattern);
    if (!re) return 0;
    char *copy = strdup(text);
    const char *out = nl_regex_replace_all(re, copy, replacement);
    int ok = out && out != copy && strcmp(out, expected) == 0 && strcmp(copy, text) == 0;
    if (!ok) fprintf(stderr, "replace_all(/%s/, \"%s\", \"%s\") = \"%s\", expected \"%s\"\n",
                     pattern, text, replacement, out ? out : "(null)", expected);
    if (out && out != copy) free((void *)out);
    free(copy);
    nl_regex_free(re);
    return ok;
}

/* Literal non-overlapping reference for my deterministic differential cases. */
static char *literal_replace(const char *text, const char *needle, const char *replacement) {
    size_t n = strlen(needle), r = strlen(replacement), count = 0;
    for (const char *p = strstr(text, needle); p; p = strstr(p + n, needle)) count++;
    char *out = malloc(strlen(text) + count * r + 1), *w = out;
    const char *p = text, *hit;
    while ((hit = strstr(p, needle))) {
        memcpy(w, p, (size_t)(hit - p)); w += hit - p;
        memcpy(w, replacement, r); w += r;
        p = hit + n;
    }
    strcpy(w, p);
    return out;
}

/* Returned string arrays own their element copies; I release both. */
static void release_strings(DynArray *arr) {
    for (int64_t i = 0; i < dyn_array_length(arr); i++) free(dyn_array_get_string(arr, i));
    gc_release(arr);
}

int main(void) {
    struct { const char *pattern, *text, *replacement, *expected; } cases[] = {
        {"a", "a a", "long", "long long"},                       /* the #1189 probe */
        {"a", "aaaa", "xyz", "xyzxyzxyzxyz"},                    /* growing, adjacent */
        {"a", "a-a-a-a-a", "LONGER", "LONGER-LONGER-LONGER-LONGER-LONGER"},
        {"abc", "abc-abc-abc", "Z", "Z-Z-Z"},                    /* shrinking */
        {"o", "foo boo", "", "f b"},                             /* empty replacement */
        {"[0-9]+", "a1b22c333d", "#", "a#b#c#d"},                /* shrinking variable */
        {"[0-9]+", "1x22", "<num>", "<num>x<num>"},              /* growing variable */
        {"q", "hello", "x", "hello"},                            /* no match */
        {"a", "", "xyz", ""},                                    /* empty text */
        {"a", "a", "", ""},                                      /* whole text removed */
        {"world$", "hello world", "there", "hello there"},       /* anchored tail */
        {"x*", "abc", "-", "-abc"},                              /* zero-width at start stops */
        {"b*", "bbc", "X", "XXc"},                               /* zero-width after growth */
        {"(ab)+", "ababxab", "[$]", "[$]x[$]"},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        CHECK(replace_all_is(cases[i].pattern, cases[i].text, cases[i].replacement, cases[i].expected));

    /* Deterministic differential growth/shrink over many match positions. */
    const char *replacements[] = {"", "Q", "QQ", "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ"};
    uint32_t seed = 1189;
    for (int round = 0; round < 200; round++) {
        char text[96];
        size_t len = (size_t)(round % 90);
        for (size_t i = 0; i < len; i++) { seed = seed * 1103515245u + 12345u; text[i] = "ab "[(seed >> 16) % 3]; }
        text[len] = '\0';
        const char *rep = replacements[round % 4];
        char *expected = literal_replace(text, "ab", rep);
        CHECK(replace_all_is("ab", text, rep, expected));
        free(expected);
    }

    void *re = nl_regex_compile("a");
    CHECK(re);
    const char *first = nl_regex_replace(re, "a a", "long");
    CHECK(first && strcmp(first, "long a") == 0);
    free((void *)first);
    const char *text = "a a";
    CHECK(nl_regex_replace_all(re, text, NULL) == text);
    CHECK(nl_regex_replace_all(NULL, text, "x") == text);
    nl_regex_free(re);

#ifndef REPLACE_ONLY
    re = nl_regex_compile(",");
    DynArray *parts = nl_regex_split(re, "a,b,c");
    CHECK(dyn_array_length(parts) == 3);
    CHECK(!strcmp(dyn_array_get_string(parts, 0), "a") && !strcmp(dyn_array_get_string(parts, 2), "c"));
    release_strings(parts);
    nl_regex_free(re);

    re = nl_regex_compile("([a-z]+)@([a-z]+)");
    DynArray *groups = nl_regex_groups(re, "mail me@host now");
    CHECK(dyn_array_length(groups) == 3);
    CHECK(!strcmp(dyn_array_get_string(groups, 0), "me@host"));
    CHECK(!strcmp(dyn_array_get_string(groups, 1), "me") && !strcmp(dyn_array_get_string(groups, 2), "host"));
    release_strings(groups);
    nl_regex_free(re);
#endif
    gc_shutdown();
    puts("REGEX-BOUNDS-OK");
    return 0;
}
'''


class RegexReplaceAllBounds(unittest.TestCase):
    def test_replace_all_growth_shrink_and_ownership_under_sanitizers(self):
        parent = Path(os.environ.get('NANO_REGEX_BOUNDS_EVIDENCE', ROOT / '.test_output/regex-replace-all-bounds'))
        parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        paths = [ROOT / p for p in (*IMPLEMENTATIONS, *SUPPORT, 'tests/native_process.py',
                                    'tests/test_regex_replace_all_bounds.py')]
        guards = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (work / 'inputs.json').write_text(json.dumps(guards, indent=2) + '\n')
        source = work / 'bounds.c'
        source.write_text(SOURCE)
        commands = []
        compiler = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc')))

        def run(args):
            row = {'argv': list(map(str, args)), 'limit_seconds': 120}
            commands.append(row)
            try:
                result = run_captured(args, timeout=120, cwd=ROOT, env={**os.environ,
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
            for implementation in IMPLEMENTATIONS:
                for sanitized in (False, True):
                    with self.subTest(implementation=implementation, sanitized=sanitized):
                        flags = (['-U_FORTIFY_SOURCE', '-fsanitize=address,undefined',
                                  '-fno-sanitize-recover=all'] if sanitized else [])
                        common = [*compiler, '-std=gnu11', '-O1', '-g', '-Isrc', '-Isrc/runtime', *flags,
                                  *(['-DREPLACE_ONLY'] if implementation in REPLACE_ONLY else [])]
                        tag = f'{Path(implementation).stem}-{"san" if sanitized else "plain"}'
                        binary = work / f'bounds-{tag}'
                        run([*common, source, implementation, *SUPPORT, '-o', binary])
                        self.assertEqual(run([binary]).stdout, b'REGEX-BOUNDS-OK\n')
        finally:
            after = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in guards}
            (work / 'guards.json').write_text(json.dumps({'unchanged': after == guards,
                'after': after, 'release_accepted': False}, indent=2) + '\n')
            self.assertEqual(after, guards)


if __name__ == '__main__':
    unittest.main()
