#!/usr/bin/env python3
"""I observe current Darwin cleanup at its original deadline, without qualifying it."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import ci_darwin_shadow_lifecycle as lifecycle
import ci_shadow_cleanup_phases as phases

REVISION = '180f8a52c37bf2c0f99cdad4938fd8441705e24c'
RUN = 47976547797
ARTIFACT = 16131529512
ZIP_BYTES = 74193743
ZIP_SHA256 = '43ae1738873c0d7d8085f89326aea6fbf29721647cff25cc9aa5bfa008a80f4d'
CREDENTIAL_KEYS = ('GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_RUNTIME_TOKEN',
                   'ACTIONS_ID_TOKEN_REQUEST_TOKEN')
OBSERVERS = {'.github/workflows/cseed-current-shadow-cleanup.yml',
             'scripts/ci_current_shadow_cleanup.py',
             'tests/test_current_shadow_cleanup.py'}
CHANGED = ('src/env.c', 'src/main.c')
EXPECTED_DERIVATIVE = {
    'src/env.c': '0420a33d23251e8ed3bc4338ce7a83cac0062607c151780c4761c4c863858b57',
    'src/main.c': '88b9f2eccb9dee0fb7a4d6e3b82d83a25c147eab5f858ffe80a700cecb0f2689',
}
GC_READER = r'''static void observer_cleanup_gc_stats(void) {
    int saved_errno = errno;
    GCStats stats = gc_get_stats();
    fprintf(stderr, "{\"event\":\"cseed-cleanup-gc\",\"pid\":%ld,\"num_objects\":%zu,\"current_usage\":%zu}\n",
            (long)getpid(), stats.num_objects, stats.current_usage);
    fflush(stderr);
    errno = saved_errno;
}

'''


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def function_source(text, name):
    """I delimit the pinned C functions while respecting comments and literals."""
    start = text.index(name + '(')
    start = text.rfind('\n', 0, start) + 1
    index = text.index('{', start)
    depth, state = 0, 'code'
    while index < len(text):
        char, pair = text[index], text[index:index + 2]
        if state == 'code':
            if pair in ('/*', '//'):
                state = 'comment' if pair == '/*' else 'line'
                index += 2
                continue
            if char in ('"', "'"):
                state = char
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if not depth:
                    return text[start:index + 1]
        elif state == 'comment':
            if pair == '*/':
                state = 'code'
                index += 2
                continue
        elif state == 'line':
            if char == '\n':
                state = 'code'
        elif char == '\\':
            index += 2
            continue
        elif char == state:
            state = 'code'
        index += 1
    raise AssertionError(name)


def audit_clones(original_env, original_journal, env, journal):
    assert journal == original_journal
    assert env.count('#include "eval/value_journal.inc"') == 1
    assert 'observer_census' not in env and 'observer_original_journal_record' not in env
    proof = {}
    for ordinary, observed in (
        ('env_clear_variables', 'env_cleanup_observe_final'),
        ('env_reclaim_static_arrays', 'observer_reclaim_static_arrays'),
        ('env_journal_clear', 'observer_journal_clear'),
    ):
        source = original_journal if ordinary == 'env_journal_clear' else original_env
        current = journal if ordinary == 'env_journal_clear' else env
        expected = function_source(source, ordinary)
        assert function_source(current, ordinary) == expected
        clone = function_source(env, observed)
        clone = '\n'.join(line for line in clone.split('\n')
                          if 'observer_cleanup_phase(' not in line
                          and 'observer_cleanup_gc_stats();' not in line)
        for old, new in (('env_cleanup_observe_final', 'env_clear_variables'),
                         ('observer_reclaim_static_arrays', 'env_reclaim_static_arrays'),
                         ('observer_journal_clear', 'env_journal_clear')):
            clone = clone.replace(old, new)
        if not expected.startswith('static '):
            clone = clone.removeprefix('static ')
        assert clone == expected, ordinary
        proof[ordinary] = hashlib.sha256(expected.encode()).hexdigest()
    assert env.count(GC_READER) == 1
    assert function_source(env, 'observer_journal_clear').count('observer_cleanup_gc_stats();') == 1
    return {'ordinary_and_normalized_clone_source_sha256': proof,
            'journal_include_unchanged': True, 'no_constructor_wrapper_or_census': True,
            'gc_counter_read_once_before_journal_retirement': True,
            'object_code_identity_claimed': False, 'qualification': False}


def instrument(root):
    original_env = (root / 'src/env.c').read_text()
    original_journal = (root / 'src/eval/value_journal.inc').read_text()
    phases.instrument(root)
    path = root / 'src/env.c'
    text = path.read_text()
    wrapper = ('static void observer_census_checkpoint(Environment *env);\n'
               '#define env_journal_record observer_original_journal_record\n'
               '#include "eval/value_journal.inc"\n'
               '#undef env_journal_record\n'
               'void env_journal_record(Environment *env, Value value, bool managed_strings) {\n'
               '    observer_original_journal_record(env, value, managed_strings);\n'
               '    observer_census_checkpoint(env);\n}\n')
    text = replace_once(text, wrapper, '#include "eval/value_journal.inc"\n')
    text = replace_once(text, phases.JOURNAL_CENSUS + '\n' + phases.JOURNAL_CHECKPOINT + '\n', '')
    text = replace_once(text, 'static void observer_journal_clear(',
                        GC_READER + 'static void observer_journal_clear(')
    text = replace_once(text, '    observer_cleanup_phase("cleanup-journal-start", journal->count);',
                        '    observer_cleanup_phase("cleanup-journal-start", journal->count);\n'
                        '    observer_cleanup_gc_stats();')
    text = replace_once(text, '    JournalResourceChunk *chunk = journal->resource_chunks;',
                        '    observer_cleanup_phase("cleanup-journal-handles-done", journal->count);\n'
                        '    JournalResourceChunk *chunk = journal->resource_chunks;')
    text = replace_once(text, '    record_storage_detach(journal->record_arena);',
                        '    observer_cleanup_phase("cleanup-journal-chunks-done", 0);\n'
                        '    record_storage_detach(journal->record_arena);')
    path.write_text(text)
    path = root / 'src/main.c'
    main = replace_once(path.read_text(),
        '        if (observe) {\n'
        '            extern void env_cleanup_observe_enable(Environment *);\n'
        '            env_cleanup_observe_enable(env);\n        }', '')
    path.write_text(main)
    return audit_clones(original_env, original_journal, text,
                        (root / 'src/eval/value_journal.inc').read_text())


def phase_readback(stderr, parent=None, *, calibration=False):
    rows, gc_rows, malformed, events = [], [], [], []
    for number, line in enumerate(stderr.read_text().splitlines(), 1):
        if not line.startswith(('{"event":"cseed-shadow-', '{"event":"cseed-cleanup-gc"')):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            malformed.append({'line': number, 'text': line})
            continue
        events.append(row)
        (gc_rows if row['event'] == 'cseed-cleanup-gc' else rows).append(row)
    assert not malformed, malformed
    statuses = [r for r in rows if r['phase'] == 'supervisor-status'
                and (parent is None or r['pid'] == parent)]
    assert len(statuses) == 1
    status = statuses[0]
    child = [r for r in rows if r['pid'] == status['child_pid']]
    assert child and all(r['clock_ok'] for r in child + [status])
    ns = lambda r: r['monotonic_seconds'] * 10**9 + r['monotonic_nanoseconds']
    times = [ns(r) for r in child]
    assert times == sorted(times)
    names = [r['phase'] for r in child]
    assert names[0] == 'dispatch-start' and names.count('dispatch-start') == 1
    assert not any('census' in name for name in names)
    ordered = ['dispatch-start', 'report-start', 'report-returned', 'cleanup-start',
               'cleanup-index-done', 'cleanup-arrays-done', 'cleanup-bindings-done',
               'cleanup-journal-start', 'cleanup-journal-handles-done',
               'cleanup-journal-chunks-done', 'cleanup-journal-retire-done', 'cleanup-journal-free-done',
               'cleanup-end', 'dispatch-returned', 'completion-written']
    assert all(names.count(name) <= 1 for name in ordered)
    positions = [names.index(name) for name in ordered if name in names]
    assert positions == sorted(positions)
    assert status['reaped'] and status['deadline_seconds'] == 10 and status['parent_start_clock_ok']
    start = status['parent_start_seconds'] * 10**9 + status['parent_start_nanoseconds']
    # My parent starts its timer after fork; the child can emit first.
    assert times[-1] <= ns(status) and start <= ns(status)
    gc_rows = [r for r in gc_rows if r['pid'] == status['child_pid']]
    assert len(gc_rows) <= 1
    assert all(type(r[k]) is int and r[k] >= 0 for r in gc_rows
               for k in ('num_objects', 'current_usage'))
    if 'cleanup-journal-progress' in names:
        assert 'cleanup-journal-start' in names and len(gc_rows) == 1
    if gc_rows:
        assert 'cleanup-journal-start' in names
        own = [r for r in events if r['pid'] == status['child_pid']]
        journal_start = next(r for r in child if r['phase'] == 'cleanup-journal-start')
        gc_position = own.index(gc_rows[0])
        assert own.index(journal_start) < gc_position
        for row in child:
            if row['phase'] in ('cleanup-journal-progress', 'cleanup-journal-handles-done',
                                'cleanup-journal-chunks-done', 'cleanup-journal-retire-done',
                                'cleanup-journal-free-done'):
                assert gc_position < own.index(row)
    if calibration:
        assert all(name in names for name in ordered if not name.startswith('cleanup-journal-'))
        assert status['completed'] and not status['parent_timeout']
        assert status['exit_code'] == 0 and status['signal'] == 0
        if 'cleanup-journal-start' in names:
            assert len(gc_rows) == 1
            assert 'cleanup-journal-handles-done' in names and 'cleanup-journal-chunks-done' in names
            assert 'cleanup-journal-retire-done' in names and 'cleanup-journal-free-done' in names
    return {'child_pid': status['child_pid'], 'supervisor': status, 'phases': child,
            'gc_rows': gc_rows, 'other_phase_rows': len(rows) - len(child) - 1,
            'consecutive_observed_intervals_seconds': [
                {'from': a['phase'], 'to': b['phase'], 'seconds': (ns(b) - ns(a)) / 1e9}
                for a, b in zip(child, child[1:])],
            'parent_start_to_reap_seconds': (ns(status) - start) / 1e9,
            'dispatch_minus_parent_start_seconds': (times[0] - start) / 1e9,
            'reap_is_kill_timestamp': False, 'whole_release': False}


def observe_without_credentials(root, target, exports):
    """I retain parent credentials while excluding them from this child path."""
    saved = {name: os.environ.get(name) for name in CREDENTIAL_KEYS}
    clean_exports = dict(exports)
    try:
        for name in CREDENTIAL_KEYS:
            os.environ.pop(name, None)
            clean_exports.pop(name, None)
        return phases.observe(root, target, clean_exports, census_required=False)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def cache_snapshot(root):
    base = root / 'obj/module_cache'
    return {str(p.relative_to(base)): lifecycle.digest(p)
            for p in sorted(base.rglob('*')) if p.is_file()}


def main():
    assert sys.platform == 'darwin'
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS', '10') == '10'
    for name in ('NANO_SHADOW_ROOT_ONLY', 'NANO_SHADOW_TRACE', 'NANO_SHADOW_PHASE_TRACE',
                 'CFLAGS', 'LDFLAGS', 'MAKEFLAGS', 'MAKEFILES', 'DYLD_INSERT_LIBRARIES'):
        assert not os.environ.get(name), name
    root = Path.cwd().resolve()
    out = root / '.test_output/current-shadow-cleanup'
    out.mkdir(parents=True, exist_ok=False)
    lifecycle.REVISION, lifecycle.ARTIFACT, lifecycle.ZIP_SHA256 = REVISION, ARTIFACT, ZIP_SHA256
    phases.REVISION, phases.OBSERVERS = REVISION, OBSERVERS
    lifecycle.captured(['gh', 'api', f'repos/jordanhubbard/nanolang/actions/artifacts/{ARTIFACT}'],
                       out, 'artifact-metadata', cwd=root, timeout=15)
    meta = json.loads((out / 'artifact-metadata.stdout').read_text())
    assert meta['id'] == ARTIFACT and not meta['expired'] and meta['size_in_bytes'] == ZIP_BYTES
    assert meta['digest'] == 'sha256:' + ZIP_SHA256
    assert meta['workflow_run']['id'] == RUN and meta['workflow_run']['head_sha'] == REVISION
    toolchain = root / '.test_output/retirement/capture-toolchain.json'
    selected = json.loads(toolchain.read_text())
    lifecycle.save(out / 'selected-toolchain-before-restore.json', selected)
    lifecycle.restore(root, out, download_timeout=300)
    assert (out / 'original-artifact.zip').stat().st_size == ZIP_BYTES
    assert json.loads(toolchain.read_text()) == selected
    phases.product_guard(root, out)
    before = lifecycle.identities(root)
    lifecycle.save(out / 'original-identities.json', before)
    phases.restore_cache_aliases(root, out)
    lifecycle.save(out / 'observer-inputs.json', phases.hashes(root, OBSERVERS | {
        'scripts/ci_shadow_cleanup_phases.py', 'scripts/ci_darwin_shadow_lifecycle.py'}))
    saved = out / 'observation-sources'
    saved.mkdir()
    for name in CHANGED:
        shutil.copyfile(root / name, saved / (Path(name).name + '.original'))
    shutil.copyfile(root / 'src/eval/value_journal.inc', saved / 'value_journal.inc.original')
    shutil.copyfile(root / 'bin/nanoc_c', out / 'nanoc_c-reference-not-executed')
    exports = phases.original_test_environment(root, out)
    proof = instrument(root)
    lifecycle.save(out / 'computed-source-proof.json', proof)
    derived = phases.hashes(root, CHANGED)
    assert derived == EXPECTED_DERIVATIVE
    for name in CHANGED:
        shutil.copyfile(root / name, saved / Path(name).name)
    (out / 'observation-only.diff').write_bytes(subprocess.check_output(
        ['git', 'diff', '--', *CHANGED], cwd=root))
    for name in ('obj/env.o', 'obj/main.o'):
        (root / name).unlink(missing_ok=True)
    environment = dict(os.environ)
    for name in CREDENTIAL_KEYS:
        environment.pop(name, None)
    command = ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + environment.get('CC', 'cc'), 'bin/nanoc_c']
    lifecycle.captured(command, out, 'build-observed', cwd=root, env=environment, timeout=120)
    lifecycle.save(out / 'build.json', {'argv': command, 'original_makefile_flags': True,
        'images': phases.hashes(root, ['bin/nanoc_c', 'obj/env.o', 'obj/main.o']),
        'qualification': False})
    for name in ('bin/nanoc_c', 'obj/env.o', 'obj/main.o'):
        shutil.copyfile(root / name, out / Path(name).name)
    expected = dict(before)
    expected.update({str(root / name): digest for name, digest in derived.items()})
    expected[str(root / 'bin/nanoc_c')] = lifecycle.digest(root / 'bin/nanoc_c')
    observed = {name: lifecycle.digest(Path(name)) for name in before}
    assert observed == expected
    lifecycle.save(out / 'observed-before.json', observed)
    try:
        lifecycle.save(out / 'cache-before-calibrations.json', cache_snapshot(root))
        for label, fixture in (('array', 'tests/test_nested_array_shadows.nano'),
                               ('record', 'tests/user_guide/ug_canonical_struct.nano')):
            target = out / label
            target.mkdir()
            argv = [str(root / 'bin/nanoc_c'), fixture, '-o', str(target / 'program')]
            lifecycle.captured(argv, target, 'command', cwd=root, timeout=30,
                               env=dict(environment, **exports, NANO_SHADOW_PHASE_TRACE='1'))
            lifecycle.save(target / 'verified.json', phase_readback(target / 'command.stderr', calibration=True))
        lifecycle.save(out / 'cache-before-emitter.json', cache_snapshot(root))
        target = out / 'emitter'
        target.mkdir()
        result = observe_without_credentials(root, target, exports)
        assert result['terminal'] and result['command_timeout_seconds'] == 300 and result['shadow_seconds'] == 10
        result['matching_child_readback'] = phase_readback(target / 'compiler.stderr', result['pid'])
        result['whole_release'] = False
        lifecycle.save(target / 'readback.json', result)
    finally:
        after = {name: lifecycle.digest(Path(name)) for name in before}
        lifecycle.save(out / 'observed-after.json', after)
        assert observed == after
        assert phases.hashes(root, CHANGED) == derived
        assert set(subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'],
                                          cwd=root, text=True).splitlines()) == set(CHANGED)
        lifecycle.save(out / 'cache-after-emitter.json', cache_snapshot(root))
        if os.environ.get('GITHUB_STEP_SUMMARY'):
            with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as summary:
                summary.write('I retained an original-deadline cleanup diagnostic, not release qualification.\n')


if __name__ == '__main__':
    main()
