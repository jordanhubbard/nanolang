#!/usr/bin/env python3
"""I compare original and candidate record-name copies on admitted hosted workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

BASE = '39856331d627c410644fc834c3d4844eb135cf19'
TARGETS = [
    'test-journal-resource-storage', 'test-env-borrowed-values',
    'test-eval-record-binding-ownership', 'test-eval-value-journal',
    'test-eval-hashmap-ownership', 'test-env-shared-values',
    'test-eval-result-lifetime', 'test-eval-cross-environment-lifetime',
    'test-eval-fresh-record-returns', 'test-eval-record-call-origins',
    'test-eval-fresh-record-arguments', 'test-eval-callable-lifetimes',
    'test-eval-callable-record-escape', 'test-eval-callable-expression-ownership',
    'test-eval-assignment-tracing', 'test-env-string-binding-hint',
    'test-checker-owned-contexts', 'test-eval', 'test-parser-spread-ownership',
    'test-module-rejection-rollback', 'test-eval-carrier-collection-scratch',
    'test-env-record-storage',
]


def packed_observer_paths(tree):
    """I admit only the diagnostic blobs already frozen in parent059f856c35a."""
    blobs = {
        '.github/workflows/current-emitter-cpu.yml': 'a7ce9a74a01413053d738c474a34c3c2942ae794',
        '.github/workflows/current-packed-stage2.yml': 'd64c4801c56e1fe11328cbab1206bfb7e04ea148',
        'scripts/ci_current_emitter_cpu.py': 'b4225e9de560ea689d70b9622f701a78ba6b1e31',
    }
    for name, oid in blobs.items():
        assert tree.get(name) == '100644 blob ' + oid, name
    return set(blobs)


def main():
    global BASE
    parser = argparse.ArgumentParser()
    parser.add_argument('--compiler', choices=['gcc', 'clang'], required=True)
    parser.add_argument('--profile', choices=['normal', 'san'], required=True)
    parser.add_argument('--packed', action='store_true')
    args = parser.parse_args()
    if args.packed:
        BASE = 'a41113f04b02f658f866770323f91ae24994de39'
    fixture = 'test_packed_record_copy' if args.packed else 'test_record_name_copy'
    target_list = TARGETS + (['test-record-name-copy'] if args.packed else [])
    root = Path.cwd()
    out = root / ('.test_output/packed-record-copy' if args.packed else '.test_output/short-record-names')
    out.mkdir(parents=True, exist_ok=True)
    save = lambda name, value: (out / name).write_text(json.dumps(value, indent=2) + '\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    git = lambda d, *argv: subprocess.check_output(['git', '-C', str(d), *argv])
    assert os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS', '10') == '10'
    assert not any(k in os.environ for k in ['NANO_SHADOW_ROOT_ONLY', 'NANO_SHADOW_TRACE'])
    sources = {'baseline': root / '.test_output/short-names-baseline',
               'candidate': root, 'disabled': root / '.test_output/short-names-disabled'}
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    assert git(sources['baseline'], 'rev-parse', 'HEAD').decode().strip() == BASE
    assert git(sources['disabled'], 'rev-parse', 'HEAD').decode().strip() == head
    allowed = {'src/env.c', 'tests/test_record_name_copy.c',
               'scripts/qualify_short_record_names.py', 'Makefile.gnu',
               'docs/ROADMAP.md', '.github/workflows/shadow-completion-diagnostic.yml'}
    if args.packed:
        allowed.update({'tests/test_packed_record_copy.c', '.github/workflows/packed-record-copy.yml'})
    # Both shallow checkouts contain their own tree; I compare object identities
    # across repositories without fetching this repository's large history.
    def tree(source, revision):
        result = {}
        for row in git(source, 'ls-tree', '-rz', revision).split(b'\0'):
            if row:
                metadata, name = row.split(b'\t', 1)
                result[name.decode()] = metadata.decode()
        return result
    old_tree, new_tree = tree(sources['baseline'], BASE), tree(root, head)
    if args.packed:
        allowed.update(packed_observer_paths(new_tree))
    changed = sorted(n for n in old_tree.keys() | new_tree.keys()
                     if old_tree.get(n) != new_tree.get(n))
    assert all(n in allowed or n.startswith(('docs/evidence/short-record-names-1298-20261202/', 'docs/evidence/packed-record-copy-1298-20261203/', 'docs/evidence/current-packed-copy-1298-20261203/'))
               for n in changed), changed
    for source in sources.values():
        git(source, 'diff', '--exit-code', 'HEAD', '--')
    # I append only the new target and fixture; original test bytes stay equal.
    marker = ('# I validate private packed clones while retaining every public name-copy test.' if args.packed
              else '# I check my metadata copy bounds without changing original test recipes.')
    target = (root / 'Makefile.gnu').read_bytes().split(marker.encode(), 1)
    assert len(target) == 2
    baseline_make = sources['baseline'] / 'Makefile.gnu'
    original_make = baseline_make.read_bytes()
    assert target[0] == original_make + b'\n'
    baseline_make.write_bytes(original_make + b'\n' + marker.encode() + target[1])
    shutil.copyfile(root / ('tests/' + fixture + '.c'), sources['baseline'] / ('tests/' + fixture + '.c'))
    disabled = sources['disabled'] / '.short-record-disabled.mk'
    disabled.write_text('override CFLAGS += -D' + ('NANO_DISABLE_PACKED_RECORD_COPY' if args.packed else 'NANO_DISABLE_SHORT_RECORD_NAMES') + '\n')
    names = ['src/nanolang.h', *[n for n in git(root, 'ls-files', '-z', '--', 'tests').decode().split('\0') if n and n != 'tests/' + fixture + '.c']]
    for name in names:
        assert (root / name).read_bytes() == (sources['baseline'] / name).read_bytes(), name
    save('overlay.json', dict(baseline=BASE, candidate=head,
        baseline_make_original_sha256=hashlib.sha256(original_make).hexdigest(),
        baseline_make_overlay_sha256=sha(baseline_make),
        fixture_sha256=sha(root / ('tests/' + fixture + '.c')),changed_paths=changed,
        public_header_unchanged=True,original_tests_unchanged=True,targets=target_list,release_accepted=False))
    # Assembler preparation builds ordinary objects. I preserve them, then
    # rebuild every profile dependency rather than trusting make to notice flags.
    prepared = {}
    for role, source in sources.items():
        objects = source / 'obj'
        if not objects.exists(): continue
        destination = out / ('preparation-objects-' + role)
        assert not destination.exists()
        prepared[role] = {str(p.relative_to(objects)): sha(p) for p in objects.rglob('*') if p.is_file()}
        shutil.move(str(objects), str(destination))
    save('preparation-objects.json', prepared)
    guards = {}
    for role, source in sources.items():
        names = git(source, 'ls-files', '-z').decode().split('\0')
        paths = [source / n for n in names if n and (source / n).is_file()]
        paths += [source / ('tests/' + fixture + '.c')]
        if role == 'disabled': paths += [disabled]
        guards[role] = {str(p): sha(p) for p in dict.fromkeys(paths)}
    save('sources-before.json', guards)
    tool_paths = {name:Path(shutil.which(name)).resolve() for name in [args.compiler,'make','nm']}
    tools_before = {name:dict(path=str(path),sha256=sha(path)) for name,path in tool_paths.items()}
    for name,path in tool_paths.items():
        destination = out/'selected-tools'/name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,destination)
        tools_before[name]['version'] = subprocess.check_output([str(path),'--version'],text=True)
    save('selected-tools-before.json',tools_before)
    commands = []
    images = {}
    outcomes = []
    env = dict(os.environ, CC=args.compiler)
    if args.profile == 'san':
        env.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1',
                   UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    common = ['make', '-f', 'Makefile.gnu', '-j2', 'CC=' + args.compiler]
    if args.profile == 'san':
        common += ['CFLAGS=-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer',
                   'LDFLAGS=-fsanitize=address,undefined -lm -lcrypto']
    def run(role, phase, argv, seconds, require_success=True):
        source = sources[role]
        row = dict(role=role, phase=phase, argv=argv, cwd=str(source), timeout_seconds=seconds,
                   started_monotonic=time.monotonic(), terminal=False, release_accepted=False,
                   diagnostic=not require_success)
        commands.append(row); save('commands.json', commands)
        with (out / (role + '-' + phase + '.stdout')).open('wb') as stdout, (out / (role + '-' + phase + '.stderr')).open('wb') as stderr:
            process = subprocess.Popen(argv, cwd=source, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            row['pid'] = process.pid
            try:
                row['exit_code'] = process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                row['timed_out'] = True
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                row['exit_code'] = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    try: os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    process.wait(timeout=10)
                row['terminal'] = True; row['elapsed_seconds'] = time.monotonic() - row['started_monotonic']
                save('commands.json', commands)
        failed = row['exit_code'] != 0 or row.get('timed_out')
        if failed and phase == 'original-components':
            # I preserve the parent's original failure. A separate direct child
            # run can expose stderr that its unchanged 512-byte capture refused.
            child = source / 'tests/test_eval_match_miss_child'
            retained = {}
            for name in ['test_eval', 'test_eval_match_miss_child']:
                image = source / 'tests' / name
                if not image.is_file(): continue
                destination = out / 'diagnostics' / role / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(image, destination)
                retained[name] = dict(sha256=sha(image), retained=str(destination), path=str(image))
            save(role + '-failure-images.json', retained)
            if child.is_file():
                child_sha = sha(child)
                run(role, 'match-child-diagnostic', [str(child)], 60, require_success=False)
                assert sha(child) == child_sha
        if require_success: assert not failed, row
        return row
    try:
        for role, source in sources.items():
            subprocess.run(['python3', str(root / 'scripts/qualify_original_map_pair.py'), '--admission-only', '--admission-label', role, '--output', str(out)], check=True)
            make = common + (['-f', str(disabled)] if role == 'disabled' else [])
            run(role, 'build-control', make + ['obj/' + fixture], 600)
            binary = source / ('obj/' + fixture)
            image_hash = sha(binary); raw_nm = subprocess.check_output(['nm', str(binary)])
            (out / (role + '-control.nm')).write_bytes(raw_nm)
            assert (b'__asan_init' in raw_nm) == (args.profile == 'san')
            run(role, 'control', [str(binary)], 60)
            assert sha(binary) == image_hash
            destination = out / 'images' / role; destination.mkdir(parents=True)
            for path in [binary, source/'obj/env.o']:
                assert path.is_file()
                shutil.copyfile(path,destination/path.name)
            images[role] = dict(path=str(binary),sha256=image_hash,
                retained=str(destination/binary.name),env_object_sha256=sha(source/'obj/env.o'))
            save('images.json',images)
            text = (out / (role + '-control.stdout')).read_text()
            rows = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
            if args.packed:
                expected_rows = [dict(layout_case=i, canonical=i in (0,1,4),
                    single_copy=int(role == 'candidate' and i in (0,1,4))) for i in range(8)]
                expected_rows += [dict(empty_and_oversized=2), dict(protected_packed_spans=16),
                                  dict(packed_record_copy=int(role == 'candidate'))]
                assert rows == expected_rows
                assert 'I preserve independent packed record metadata and every fallback.' in text
            else:
                assert rows == [dict(alignment_cases=129*16*16),dict(protected_page_cases=129),
                                dict(independent_public_names=129),dict(short_name_copy=int(role=='candidate'))]
                assert 'I complete my record-name copy controls.' in text
            outcomes.append(dict(role=role,rows=rows,control_passed=True))
            save('outcomes.json',outcomes)
            env['NANO_RECORD_STORAGE_POISON_LOG'] = str(out/(role+'-expected-poison.stderr'))
            run(role, 'original-components', make + target_list, 600)
            storage_image = source/'obj/test_env_record_storage'
            shutil.copyfile(storage_image,destination/storage_image.name)
            images[role]['original_storage_control_sha256'] = sha(storage_image)
            save('images.json',images)
            if args.profile == 'san':
                assert 'use-after-poison' in (out/(role+'-expected-poison.stderr')).read_text()

        result = dict(compiler=args.compiler, profile=args.profile, head=head, baseline=BASE,
                                outcomes=outcomes, original_component_targets=target_list,
                                original_shadow_seconds=10, original_factory_seconds=300, release_accepted=False)
    finally:
        after = {role: {name: sha(Path(name)) for name in paths} for role, paths in guards.items()}
        save('sources-after.json', after)
        assert guards == after
        tools_after = {name:sha(path) for name,path in tool_paths.items()}
        save('selected-tools-after.json',tools_after)
        assert tools_after == {name:row['sha256'] for name,row in tools_before.items()}
    save('result.json', result)


if __name__ == '__main__':
    main()
