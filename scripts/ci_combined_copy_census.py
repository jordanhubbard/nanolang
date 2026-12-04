"""I generate a two-file diagnostic overlay without changing copy or allocation policy."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PRODUCT = '6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'
PATHS = ('src/env.c', 'src/main.c')
FEATURE = '#ifndef _POSIX_C_SOURCE\n#define _POSIX_C_SOURCE 200809L\n#endif\n'
COUNTERS = r'''
/* I retain individual completed observations across the original child deadline. */
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>
enum { NL_COPY_PACKED, NL_COPY_ORDINARY, NL_COPY_ALLOCATION, NL_COPY_RAW,
       NL_COPY_STRING, NL_COPY_FUNCTION, NL_COPY_STRUCT, NL_COPY_KINDS };
#define NL_COPY_LIMIT 16384u
typedef struct {
    unsigned long long sizes[3][NL_COPY_LIMIT + 2];
    unsigned long long fields[4];
} NLCopyCensus;
#if !defined(__GCC_ATOMIC_LLONG_LOCK_FREE) || __GCC_ATOMIC_LLONG_LOCK_FREE != 2
#error I require always-lock-free long-long atomics for my diagnostic counters.
#endif
typedef char NLCopyAtomicWidth[sizeof(unsigned long long) == 8 ? 1 : -1];
static NLCopyCensus *nl_copy_census;
static bool nl_copy_active;
void nl_copy_census_prepare(void) {
    int saved = errno;
    if (nl_copy_census) abort();
    FILE *file = tmpfile();
    if (!file || ftruncate(fileno(file), (off_t)sizeof(NLCopyCensus))) abort();
    void *mapping = mmap(NULL, sizeof(NLCopyCensus), PROT_READ | PROT_WRITE,
                         MAP_SHARED, fileno(file), 0);
    if (fclose(file) || mapping == MAP_FAILED) abort();
    nl_copy_census = mapping;
    errno = saved;
}
void nl_copy_census_begin(void) {
    if (!nl_copy_census || nl_copy_active) abort();
    nl_copy_active = true;
}
static void nl_copy_note(unsigned kind, size_t bytes) {
    if (!nl_copy_active) return;
    if (!nl_copy_census || kind >= NL_COPY_KINDS) abort();
    unsigned long long *cell;
    if (kind < 3) {
        size_t bin = bytes > NL_COPY_LIMIT ? NL_COPY_LIMIT + 1 : bytes;
        cell = &nl_copy_census->sizes[kind][bin];
    } else cell = &nl_copy_census->fields[kind - 3];
    __atomic_fetch_add(cell, 1, __ATOMIC_RELAXED);
}
void nl_copy_census_finish(pid_t child, bool reaped) {
    int saved = errno;
    nl_copy_active = false;
    if (!nl_copy_census) abort();
    fprintf(stderr, "{\"event\":\"copy-census-terminal\",\"pid\":%ld,\"child_pid\":%ld,"
            "\"reaped\":%s,\"value_bytes\":%zu,\"exact_size_limit\":%u}\n",
            (long)getpid(), (long)child, reaped ? "true" : "false", sizeof(Value), NL_COPY_LIMIT);
    if (reaped) {
        static const char *names[] = {"packed-characters", "ordinary-characters", "private-requested"};
        for (unsigned kind = 0; kind < 3; ++kind) {
            for (size_t bytes = 0; bytes <= NL_COPY_LIMIT + 1; ++bytes) {
                unsigned long long count = nl_copy_census->sizes[kind][bytes];
                if (!count) continue;
                fprintf(stderr, "{\"event\":\"copy-census-size\",\"kind\":\"%s\","
                        "\"bytes\":%zu,\"tail\":%s,\"count\":%llu}\n", names[kind], bytes,
                        bytes > NL_COPY_LIMIT ? "true" : "false", count);
            }
        }
        fprintf(stderr, "{\"event\":\"copy-census-fields\",\"raw\":%llu,\"string\":%llu,"
                "\"function\":%llu,\"struct\":%llu}\n", nl_copy_census->fields[0],
                nl_copy_census->fields[1], nl_copy_census->fields[2], nl_copy_census->fields[3]);
    }
    fflush(stderr);
    if (munmap(nl_copy_census, sizeof(NLCopyCensus))) abort();
    nl_copy_census = NULL;
    errno = saved;
}
'''

BULK_RAW_NOTE = r'''
        if (copied_values && field_values[i].type != VAL_STRING &&
            field_values[i].type != VAL_FUNCTION &&
            !(field_values[i].type == VAL_STRUCT && field_values[i].as.struct_val)) {
            nl_copy_note(NL_COPY_RAW, sizeof(Value));
        }'''

CONTROL = r'''
#include <assert.h>
#include <signal.h>
#include <sys/wait.h>
static const size_t spans[] = {0, 1, 16, 17, 32, 33, 64, 65, 128, 129, 1024, 16384, 16385, 65536};
static void control(bool killed) {
    int ready[2], block[2];
    assert(pipe(ready) == 0 && pipe(block) == 0);
    nl_copy_census_prepare();
    nl_copy_note(NL_COPY_PACKED, 7); /* I ignore observations outside the selected child. */
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        close(ready[0]); close(block[1]);
        nl_copy_census_begin();
        for (unsigned k = 0; k < 3; ++k)
            for (size_t i = 0; i < sizeof(spans) / sizeof(*spans); ++i) nl_copy_note(k, spans[i]);
        for (unsigned k = NL_COPY_RAW; k < NL_COPY_KINDS; ++k)
            for (unsigned n = 0; n <= k; ++n) nl_copy_note(k, sizeof(Value));
        char byte = 1;
        assert(write(ready[1], &byte, 1) == 1);
        if (killed) { assert(read(block[0], &byte, 1) < 0); _exit(3); }
        _exit(0);
    }
    close(ready[1]); close(block[0]);
    char byte = 0;
    assert(read(ready[0], &byte, 1) == 1 && byte == 1);
    if (killed) assert(kill(child, SIGKILL) == 0);
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(killed ? WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL : WIFEXITED(status) && WEXITSTATUS(status) == 0);
    for (unsigned k = 0; k < 3; ++k) {
        for (size_t i = 0; i <= NL_COPY_LIMIT + 1; ++i) {
            unsigned long long expected = 0;
            for (size_t n = 0; n < sizeof(spans) / sizeof(*spans); ++n)
                if ((spans[n] > NL_COPY_LIMIT ? NL_COPY_LIMIT + 1 : spans[n]) == i) ++expected;
            assert(nl_copy_census->sizes[k][i] == expected);
        }
    }
    for (unsigned k = 0; k < 4; ++k) assert(nl_copy_census->fields[k] == k + 4);
    nl_copy_census_finish(child, true);
    close(ready[0]); close(block[1]);
    assert(!nl_copy_census && !nl_copy_active);
}
int main(void) {
    control(false); control(true);
    puts("I retain exact histogram and field observations after normal and killed children.");
    return 0;
}
'''


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def overlay(originals):
    env = originals['src/env.c']
    env = replace_once(env, '#include <string.h>\n', '#include <string.h>\n' + COUNTERS)
    # I insert observations after the original completed operation, preserving its bytes.
    env = replace_once(env,
        '    memcpy(names, source->struct_name, layout.names - pointers);',
        '    memcpy(names, source->struct_name, layout.names - pointers);\n'
        '    nl_copy_note(NL_COPY_PACKED, layout.names - pointers);')
    anchor = '        copy_struct_name_bytes(next, fields[i], length); next += length;\n    }\n}'
    env = replace_once(env, anchor, anchor[:-1] +
        '    nl_copy_note(NL_COPY_ORDINARY, (size_t)(next - storage) - (size_t)field_count * sizeof(char *));\n}')
    env = replace_once(env, '    *slot = record_storage_acquire(&journal->record_arena, bytes);',
        '    *slot = record_storage_acquire(&journal->record_arena, bytes);\n'
        '    nl_copy_note(NL_COPY_ALLOCATION, bytes);')
    start = env.index('static Value create_struct_owned_impl(Environment *owner, const char *struct_name,')
    end = env.index('\nValue create_struct(', start)
    function = env[start:end]
    replacements = [
        ('            v.as.struct_val->field_values[i] = create_string(src);',
         '            nl_copy_note(NL_COPY_STRING, sizeof(Value));'),
        ('                copy_function_signature(field_values[i].as.function_val.signature));',
         '            nl_copy_note(NL_COPY_FUNCTION, sizeof(Value));'),
        ('                nested->field_names, nested->field_values, nested->field_count, private_storage, nested);',
         '            nl_copy_note(NL_COPY_STRUCT, sizeof(Value));'),
        ('            v.as.struct_val->field_values[i] = field_values[i];',
         '            nl_copy_note(NL_COPY_RAW, sizeof(Value));'),
    ]
    for old, note in replacements:
        function = replace_once(function, old, old + '\n' + note)
    bulk_anchor = '            v.as.struct_val->field_values[i] = field_values[i];\n            nl_copy_note(NL_COPY_RAW, sizeof(Value));\n        }'
    function = replace_once(function, bulk_anchor, bulk_anchor + BULK_RAW_NOTE)
    env = env[:start] + function + env[end:]
    main = originals['src/main.c']
    declarations = ('void nl_copy_census_prepare(void);\nvoid nl_copy_census_begin(void);\n'
                    'void nl_copy_census_finish(pid_t child, bool reaped);\n\n')
    main = replace_once(main, 'static bool check_interpreted_shadows(', declarations + 'static bool check_interpreted_shadows(')
    main = replace_once(main, '    fflush(NULL);\n    pid_t child = fork();',
        '    if (observe) nl_copy_census_prepare();\n    fflush(NULL);\n    pid_t child = fork();')
    main = replace_once(main, '        nl_shadow_observe_phase(observe, "dispatch-start", shadow_seconds);',
        '        if (observe) nl_copy_census_begin();\n        nl_shadow_observe_phase(observe, "dispatch-start", shadow_seconds);')
    anchor = '                             clock_failed, completed, shadow_seconds, clock_ok ? &start : NULL);'
    main = replace_once(main, anchor, anchor + '\n    if (observe) nl_copy_census_finish(child, waited == child);')
    patched = {'src/env.c': FEATURE + env, 'src/main.c': main}
    # I independently remove every observation and recover both original files exactly.
    recovered = patched['src/env.c']
    assert recovered.startswith(FEATURE)
    recovered = replace_once(recovered[len(FEATURE):], COUNTERS, '')
    recovered = replace_once(recovered, BULK_RAW_NOTE, '')
    notes = [
        '    nl_copy_note(NL_COPY_PACKED, layout.names - pointers);',
        '    nl_copy_note(NL_COPY_ORDINARY, (size_t)(next - storage) - (size_t)field_count * sizeof(char *));',
        '    nl_copy_note(NL_COPY_ALLOCATION, bytes);',
    ] + [note for _, note in replacements]
    for note in notes:
        recovered = replace_once(recovered, '\n' + note, '')
    assert recovered == originals['src/env.c']
    recovered = replace_once(main, declarations, '')
    for note in ('    if (observe) nl_copy_census_prepare();\n',
                 '        if (observe) nl_copy_census_begin();\n',
                 '    if (observe) nl_copy_census_finish(child, waited == child);\n'):
        recovered = replace_once(recovered, note, '')
    assert recovered == originals['src/main.c']
    return patched


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    originals = {name: subprocess.check_output(['git', 'show', PRODUCT + ':' + name], cwd=args.root).decode() for name in PATHS}
    for name, text in originals.items():
        assert (args.root / name).read_text() == text
    patched = overlay(originals)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for name, text in patched.items():
        for version, body in [('original', originals[name]), ('instrumented', text)]:
            (args.out / (Path(name).name + '.' + version)).write_text(body)
        report[name] = {'original_sha256': hashlib.sha256(originals[name].encode()).hexdigest(),
                       'instrumented_sha256': hashlib.sha256(text.encode()).hexdigest()}
        if args.apply:
            (args.root / name).write_text(text)
    (args.out / 'control.c').write_text(FEATURE + '#include "nanolang.h"\n' + COUNTERS + CONTROL)
    (args.out / 'overlay.json').write_text(json.dumps({'product': PRODUCT, 'changes': report,
        'allocation_or_copy_policy_changed': False, 'release_accepted': False}, indent=2) + '\n')


if __name__ == '__main__':
    main()
