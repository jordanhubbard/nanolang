#!/usr/bin/env python3
"""I measure final C-seed cleanup phases; I do not qualify a release."""
import hashlib
import json
import os
import re
import shlex
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile
import ci_darwin_shadow_lifecycle as lifecycle

REVISION = '4b0d1daf6a387ce8bfb1dd855e648ec0cf4f2e29'
ARTIFACT = 15436690757
ZIP_SHA256 = '29523ab0194f9c6e3f9d4775e2949eb0a993a2dc368f3ea900d42908c07550af'
OBSERVERS = {'.github/workflows/cseed-shadow-cleanup.yml',
             'scripts/ci_shadow_cleanup_phases.py', 'scripts/ci_darwin_shadow_lifecycle.py'}
CHANGED = ['src/env.c', 'src/main.c']
EXPECTED_DERIVATIVE = {'src/env.c': 'de8de80f6c34dcb1b7779da9f205e30d37cc6ab030fcd589d5334cc21a058376', 'src/main.c': '794d470730c162e5c08ac87865d1133ec7838d4c659f9e4e20b4d60809d21cd1'}


def hashes(root, names):
    return {name: lifecycle.digest(root / name) for name in names}


def restore_cache_aliases(root, out):
    """I recover only links proved by one exact retained generation mirror."""
    receipt = json.loads((root / 'bin/nanoc_bootstrap.json').read_text())
    bases = {Path(name).relative_to(receipt['root']).parent.parent
             for name in receipt['hosts']}
    assert len(bases) == 6

    def tree(directory):
        assert directory.is_dir() and not directory.is_symlink()
        entries = {}
        for path in sorted(directory.rglob('*')):
            assert not path.is_symlink(), path
            name = str(path.relative_to(directory))
            if path.is_dir():
                entries[name] = {'directory': True}
            else:
                assert path.is_file(), path
                entries[name] = {'bytes': path.stat().st_size,
                                 'sha256': lifecycle.digest(path)}
        assert entries, directory
        return entries

    plans = []
    for relative in sorted(bases):
        assert relative.parent == Path('obj/module_cache'), relative
        assert re.fullmatch(r'v2-[0-9a-f]{64}', relative.name), relative
        base = root / relative
        assert not base.is_symlink(), base
        assert base.resolve().is_relative_to(root.resolve())
        alias = base / 'current'
        mirrored = tree(alias)
        matches = [path for path in sorted(base.glob('.nano-gen-*'))
                   if tree(path) == mirrored]
        assert len(matches) == 1, (str(relative), len(matches))
        plans.append((relative, alias, matches[0], mirrored))

    # I validate all six plans before moving any mirror. I preserve every byte.
    lifecycle.save(out / 'cache-alias-plan.json', [
        {'cache': str(relative), 'relative_target': generation.name,
         'content_entries': mirrored}
        for relative, _, generation, mirrored in plans])
    saved = out / 'cache-alias-mirrors'
    saved.mkdir()
    records = []
    for relative, alias, generation, mirrored in plans:
        backup = saved / relative.name
        alias.rename(backup)
        alias.symlink_to(generation.name, target_is_directory=True)
        assert os.readlink(alias) == generation.name
        assert alias.resolve() == generation.resolve()
        assert tree(backup) == tree(generation) == mirrored
        records.append({'cache': str(relative), 'relative_target': generation.name,
                        'preserved_mirror': str(backup.relative_to(out)),
                        'unique_content_match': True, 'entries': mirrored})
    lifecycle.save(out / 'cache-alias-restoration.json', records)
    return records


def product_guard(root, out):
    original = (root / '.test_output/c-repair-original-gates/source-tree.txt').read_text()
    current = subprocess.check_output(['git', 'ls-tree', '-r', 'HEAD'], cwd=root, text=True)
    def selected(text):
        entries = {}
        for line in text.splitlines():
            metadata, path = line.split('\t', 1)
            if not path.startswith('docs/') and path not in OBSERVERS:
                entries[path] = metadata
        return entries
    assert selected(original) == selected(current)
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], cwd=root, check=True)
    lifecycle.save(out / 'product-tree-guard.json', {
        'baseline': REVISION, 'observer': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'unchanged_product_entries': len(selected(original)),
        'excluded_observer_files': sorted(OBSERVERS), 'qualification': False})


def original_test_environment(root, out):
    """I read the original recipe's exports through its unchanged Makefile."""
    reporter = out / 'original-test-environment.py'
    reporter.write_text('import json, os\nprint(json.dumps({name: os.environ.get(name) '
                        'for name in ("NANO_BUILD_CACHE", "LDFLAGS", "CC")}))\n')
    extension = out / 'original-test-environment.mk'
    target = '__nano_observe_original_test_environment'
    extension.write_text('.PHONY: ' + target + '\n' + target + ':\n\t@python3 ' +
                         shlex.quote(str(reporter)) + '\n')
    environment = dict(os.environ)
    for name in ('GH_TOKEN', 'GITHUB_TOKEN'):
        environment.pop(name, None)
    command = ['make', '--no-print-directory', '-f', 'Makefile.gnu', '-f', str(extension),
               'CC=' + (environment.get('CC') or 'cc'), target]
    lifecycle.captured(command, out, 'original-test-environment', cwd=root,
                       env=environment, timeout=15)
    selected = json.loads((out / 'original-test-environment.stdout').read_text())
    lifecycle.save(out / 'original-test-environment.json', {'argv': command, 'exports': selected})
    assert set(selected) == {'NANO_BUILD_CACHE', 'LDFLAGS', 'CC'}
    assert all(isinstance(value, str) for value in selected.values())
    assert selected['NANO_BUILD_CACHE'] == str(root / 'obj/module_cache'), selected
    assert selected['CC'] == (environment.get('CC') or 'cc'), selected
    print(json.dumps({'original_test_make_exports': selected}), flush=True)
    return selected


def observe(root, out, test_environment, *, cleanup_required=True, build_evidence_trace=False):
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS', '10') == '10'
    environment = dict(os.environ, NANO_SHADOW_PHASE_TRACE='1',
                       TMPDIR=str(out / 'scratch'))
    environment.update(test_environment)
    if build_evidence_trace:
        environment['NANO_TRACE_BUILD'] = '1'
    else:
        environment.pop('NANO_TRACE_BUILD', None)
    for name in ('GH_TOKEN', 'GITHUB_TOKEN', 'NANO_SHADOW_TRACE'):
        environment.pop(name, None)
    (out / 'scratch').mkdir()
    command = [str(root / 'bin/nanoc_c'), 'tests/selfhost_shadow_emitter.nano',
               '-o', str(out / 'emitter-diagnostic')]
    result = {'argv': command, 'qualification': False, 'command_timeout_seconds': 300,
              'shadow_seconds': 10, 'terminal': False, 'phase_trace': True,
              'per_shadow_trace': False, 'module_build_evidence_trace': build_evidence_trace,
              'original_test_make_exports': test_environment,
              'cleanup_required_for_observer': cleanup_required,
              'image_sha256': lifecycle.digest(root / 'bin/nanoc_c')}
    start = time.monotonic()
    with (out / 'compiler.stdout').open('wb') as stdout, (out / 'compiler.stderr').open('wb') as stderr:
        process = subprocess.Popen(command, cwd=root, env=environment,
                                   stdout=stdout, stderr=stderr, start_new_session=True)
        result['pid'] = process.pid
        lifecycle.save(out / 'result.json', result)
        try:
            result['exit_code'] = process.wait(timeout=300)
        except subprocess.TimeoutExpired:
            result['command_timeout'] = True
            raise
        finally:
            # The original compiler retains its own child supervision and deadline.
            # The diagnostic process group is retired even if its leader has exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
            result.update(terminal=True, elapsed_seconds=time.monotonic() - start,
                          leader_exit=process.returncode)
            lifecycle.save(out / 'result.json', result)
    # I print retained diagnostics only after the original command has stopped.
    # This changes neither its pipes nor either of its deadlines.
    stderr_text = (out / 'compiler.stderr').read_text()
    print(json.dumps(result), flush=True)
    print(stderr_text, end='', flush=True)
    records = []
    for line in stderr_text.splitlines():
        if line.startswith('{"event":"cseed-shadow-phase"') or line.startswith('{"event":"cseed-shadow-supervisor"'):
            records.append(json.loads(line))
    lifecycle.save(out / 'phases.json', records)
    required = 'cleanup-start' if cleanup_required else 'dispatch-start'
    assert any(row.get('phase') == required for row in records), result
    return result


def instrument(root):
    env_path = root / 'src/env.c'
    main_path = root / 'src/main.c'
    journal_path = root / 'src/eval/value_journal.inc'
    original_env, original_main = env_path.read_text(), main_path.read_text()
    original_journal = journal_path.read_text()

    def section(text, start, end):
        assert text.count(start) == text.count(end) == 1
        return text[text.index(start):text.index(end, text.index(start))].rstrip()

    def replace(text, old, new):
        assert text.count(old) == 1, old
        return text.replace(old, new)

    reclaim = section(original_env, 'void env_reclaim_static_arrays(',
                      '/* I clear variable owners between evaluations')
    clear = section(original_env, 'void env_clear_variables(', '/* Free environment */')
    journal_start = 'static void env_journal_clear('
    assert original_journal.count(journal_start) == 1
    journal = original_journal[original_journal.index(journal_start):].rstrip()
    assert journal.endswith('}')
    observed_journal = journal.replace(journal_start, 'static void observer_journal_clear(', 1)
    observed_journal = replace(observed_journal,
        '    for (size_t i = 0; i < journal->count; ++i) {',
        '    observer_cleanup_phase("cleanup-journal-start", journal->count);\n'
        '    for (size_t i = 0; i < journal->count; ++i) {\n'
        '        if ((i & 65535) == 0) observer_cleanup_phase("cleanup-journal-progress", i);')
    observed_journal = replace(observed_journal,
        '    free(journal->array_refs); free(journal->slots); free(journal->values); free(journal);',
        '    observer_cleanup_phase("cleanup-journal-retire-done", journal->count);\n'
        '    free(journal->array_refs); free(journal->slots); free(journal->values); free(journal);\n'
        '    observer_cleanup_phase("cleanup-journal-free-done", 0);')
    observed_reclaim = reclaim.replace('void env_reclaim_static_arrays(',
                                      'static void observer_reclaim_static_arrays(', 1)
    observed_reclaim = replace(observed_reclaim,
        '    if (env->shadow_arrays) {\n        ctx.registered_only = true;',
        '    observer_cleanup_phase("cleanup-array-roots-done", env->symbol_count);\n'
        '    if (env->shadow_arrays) {\n'
        '        observer_cleanup_phase("cleanup-array-registry-start", env->shadow_arrays->capacity);\n'
        '        ctx.registered_only = true;')
    observed_reclaim = replace(observed_reclaim,
        '        for (size_t i = 0; i < env->shadow_arrays->capacity; ++i)\n'
        '            env_shadow_array_detach(env, env->shadow_arrays->arrays[i].array);',
        '        observer_cleanup_phase("cleanup-array-retire-done", env->shadow_arrays->capacity);\n'
        '        for (size_t i = 0; i < env->shadow_arrays->capacity; ++i)\n'
        '            env_shadow_array_detach(env, env->shadow_arrays->arrays[i].array);\n'
        '        observer_cleanup_phase("cleanup-array-detach-done", env->shadow_arrays->capacity);')
    observed_clear = clear.replace('void env_clear_variables(', 'void env_cleanup_observe_final(', 1)
    observed_clear = replace(observed_clear,
        '    env_symbol_index_invalidate(env);\n    env_reclaim_static_arrays(env);',
        '    observer_cleanup_phase("cleanup-start", env->symbol_count);\n'
        '    env_symbol_index_invalidate(env);\n'
        '    observer_cleanup_phase("cleanup-index-done", env->symbol_count);\n'
        '    observer_reclaim_static_arrays(env);\n'
        '    observer_cleanup_phase("cleanup-arrays-done", env->symbol_count);')
    observed_clear = replace(observed_clear,
        '    env->symbol_count = 0;\n    env_journal_clear(env);',
        '    observer_cleanup_phase("cleanup-bindings-done", env->symbol_count);\n'
        '    env->symbol_count = 0;\n    observer_journal_clear(env);\n'
        '    observer_cleanup_phase("cleanup-end", 0);')
    hooks = ('static void observer_cleanup_phase(const char *phase, size_t count) {\n'
             '    nl_shadow_observe_phase(true, phase, (int)count);\n}\n\n' +
             observed_journal + '\n\n' + observed_reclaim + '\n\n' + observed_clear + '\n\n')
    # I keep ordinary cleanup definitions and the journal include byte-identical.
    env = replace(original_env, '#include <string.h>',
                  '#include <string.h>\n#include "runtime/shadow_observation.h"')
    env = replace(env, '/* Free environment */', hooks + '/* Free environment */')
    assert env.count(reclaim) == env.count(clear) == 1
    main = replace(original_main, 'if (callback_status == 0) env_clear_variables(env);',
        'if (callback_status == 0) {\n'
        '            extern void env_cleanup_observe_final(Environment *);\n'
        '            if (observe) env_cleanup_observe_final(env);\n'
        '            else env_clear_variables(env);\n        }')
    env_path.write_text(env)
    main_path.write_text(main)
    assert journal_path.read_text() == original_journal
    return {'ordinary_array_cleanup_definition_unchanged': True,
            'ordinary_variable_cleanup_definition_unchanged': True,
            'entire_journal_include_unchanged': True,
            'hooks_only_in_final_cleanup_clones': True,
            'counter_and_ownership_helpers_shared_with_original': True}


def main():
    assert sys.platform == 'darwin'
    root = Path.cwd().resolve()
    out = root / '.test_output/shadow-cleanup'
    out.mkdir(parents=True, exist_ok=False)
    lifecycle.REVISION, lifecycle.ARTIFACT, lifecycle.ZIP_SHA256 = REVISION, ARTIFACT, ZIP_SHA256
    lifecycle.captured(['gh', 'api', f'repos/jordanhubbard/nanolang/actions/artifacts/{ARTIFACT}'],
                       out, 'artifact-metadata', cwd=root, timeout=15)
    metadata = json.loads((out / 'artifact-metadata.stdout').read_text())
    assert metadata['id'] == ARTIFACT and not metadata['expired']
    assert metadata['digest'] == 'sha256:' + ZIP_SHA256
    assert metadata['workflow_run']['id'] == 46533905950
    assert metadata['workflow_run']['head_sha'] == REVISION
    current_toolchain = root / '.test_output/retirement/capture-toolchain.json'
    shutil.copyfile(current_toolchain, out / 'selected-toolchain-before-restore.json')
    lifecycle.restore(root, out, download_timeout=60)
    assert json.loads(current_toolchain.read_text()) == json.loads(
        (out / 'selected-toolchain-before-restore.json').read_text())
    archive = out / 'original-artifact.zip'
    assert archive.stat().st_size == metadata['size_in_bytes'] == 72808168
    members = {}
    with zipfile.ZipFile(archive) as stream:
        assert stream.testzip() is None
        for entry in stream.infolist():
            with stream.open(entry) as source:
                value_hash = hashlib.sha256()
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    value_hash.update(block)
                value = value_hash.hexdigest()
            members[entry.filename] = {'bytes': entry.file_size, 'sha256': value}
    assert len(members) == 1912
    lifecycle.save(out / 'archive-members.json', members)
    product_guard(root, out)
    before = lifecycle.identities(root)
    lifecycle.save(out / 'baseline-identities.json', before)
    restore_cache_aliases(root, out)
    libraries = {str(path): lifecycle.digest(path) for base in (root / 'modules', root / 'obj/module_cache')
                 for path in base.rglob('*') if path.is_file() and path.suffix in ('.so', '.dylib')}
    lifecycle.save(out / 'host-libraries-before.json', libraries)
    original = hashes(root, CHANGED)
    saved = out / 'observation-sources'
    saved.mkdir()
    for name in sorted(OBSERVERS):
        shutil.copyfile(root / name, saved / Path(name).name)
    lifecycle.save(out / 'observer-identities.json', hashes(root, OBSERVERS))
    test_environment = original_test_environment(root, out)
    reference = out / 'original-reference'
    reference.mkdir()
    shutil.copyfile(root / 'bin/nanoc_c', reference / 'nanoc_c-reference')
    observe(root, reference, test_environment, cleanup_required=False)
    reference_after = {name: lifecycle.digest(Path(name)) for name in before}
    lifecycle.save(out / 'reference-identities-after.json', reference_after)
    assert reference_after == before
    proof = instrument(root)
    lifecycle.save(out / 'final-only-instrumentation-proof.json', proof)
    derived = hashes(root, CHANGED)
    assert derived == EXPECTED_DERIVATIVE
    lifecycle.save(out / 'instrumented-identities.json', {'baseline': original, 'observed': derived})
    patch = subprocess.check_output(['git', 'diff', '--', *CHANGED], cwd=root)
    (out / 'observation-only.diff').write_bytes(patch)
    for name in CHANGED:
        target = saved / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    cached_objects = {}
    for name in ('obj/env.o', 'obj/main.o'):
        path = root / name
        cached_objects[name] = path.exists()
        path.unlink(missing_ok=True)
    lifecycle.save(out / 'cached-objects-before-build.json', cached_objects)
    environment = dict(os.environ)
    for name in ('GH_TOKEN', 'GITHUB_TOKEN'):
        environment.pop(name, None)
    command = ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + environment.get('CC', 'cc'), 'bin/nanoc_c']
    lifecycle.captured(command, out, 'build-observed', cwd=root, env=environment, timeout=120)
    lifecycle.save(out / 'build.json', {'argv': command, 'CC': environment.get('CC', 'cc'),
        'production_makefile_flags': True, 'qualification': False,
        'images': hashes(root, ['bin/nanoc_c', 'obj/env.o', 'obj/main.o'])})
    shutil.copyfile(root / 'bin/nanoc_c', out / 'nanoc_c-observed')
    for name in ('obj/env.o', 'obj/main.o'):
        shutil.copyfile(root / name, out / Path(name).name)
    # I accept only the explicitly changed source/image identities after instrumentation.
    expected = dict(before)
    expected.update({str(root / name): value for name, value in derived.items()})
    expected[str(root / 'bin/nanoc_c')] = lifecycle.digest(root / 'bin/nanoc_c')
    observed_before = {name: lifecycle.digest(Path(name)) for name in before}
    assert observed_before == expected
    lifecycle.save(out / 'observed-before.json', observed_before)
    try:
        derived_out = out / 'final-only-observed'
        derived_out.mkdir()
        observe(root, derived_out, test_environment)
    finally:
        if os.environ.get('GITHUB_STEP_SUMMARY'):
            with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as summary:
                summary.write('I ran a cleanup diagnostic, not release qualification. I retain the original compiler outcome and phase records in the artifact.\n')
        after = {name: lifecycle.digest(Path(name)) for name in before}
        lifecycle.save(out / 'observed-after.json', after)
        assert observed_before == after
        assert hashes(root, CHANGED) == derived
        assert set(subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'],
                                          cwd=root, text=True).splitlines()) == set(CHANGED)
        assert (out / 'observation-only.diff').read_bytes() == subprocess.check_output(
            ['git', 'diff', '--', *CHANGED], cwd=root)
        after_libraries = {name: lifecycle.digest(Path(name)) for name in libraries}
        lifecycle.save(out / 'host-libraries-after.json', after_libraries)
        assert libraries == after_libraries


if __name__ == '__main__':
    main()
