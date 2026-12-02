#!/usr/bin/env python3
"""I compare original and candidate binding buffers on admitted hosted workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

BASE = '2332535accb3f5149c068d2c90af26dc8ad156ce'
MATCH_FIXTURE = 'tests/test_eval.c'
MATCH_ORIGINAL_SHA = '2393254199c6d022f87e4f93d02dc13439b3fbaaaba81989338d78c0c73f15ea'
MATCH_FIXED_SHA = '512e06766146827bb20083b7ff7cd7d823cb867fe78bdfddcca36a0e82d411b6'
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
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compiler', choices=['gcc', 'clang'], required=True)
    parser.add_argument('--profile', choices=['normal', 'san'], required=True)
    args = parser.parse_args()
    root = Path.cwd()
    out = root / '.test_output/private-record-storage'
    out.mkdir(parents=True, exist_ok=True)
    save = lambda name, value: (out / name).write_text(json.dumps(value, indent=2) + '\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    git = lambda d, *argv: subprocess.check_output(['git', '-C', str(d), *argv])
    assert os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS', '10') == '10'
    assert not any(k in os.environ for k in ['NANO_SHADOW_ROOT_ONLY', 'NANO_SHADOW_TRACE'])
    sources = {'baseline': root / '.test_output/private-storage-baseline',
               'candidate': root, 'disabled': root / '.test_output/private-storage-disabled'}
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    assert git(sources['baseline'], 'rev-parse', 'HEAD').decode().strip() == BASE
    assert git(sources['disabled'], 'rev-parse', 'HEAD').decode().strip() == head
    allowed = {'src/env.c', 'src/eval/value_journal.inc', 'src/eval/record_storage.inc',
               'tests/test_env_record_storage.c', MATCH_FIXTURE, 'scripts/qualify_private_record_storage.py',
               'Makefile.gnu', 'docs/ROADMAP.md', 'docs/RELEASE_5.1_STATUS.md',
               '.github/workflows/shadow-completion-diagnostic.yml'}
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
    changed = sorted(n for n in old_tree.keys() | new_tree.keys()
                     if old_tree.get(n) != new_tree.get(n))
    assert all(n in allowed or n.startswith('docs/evidence/private-record-storage-1298-20261202/')
               for n in changed), changed
    for source in sources.values():
        git(source, 'diff', '--exit-code', 'HEAD', '--')
    # I add only the new fixture/target to the original source; its recipes stay byte-identical.
    target = (root / 'Makefile.gnu').read_text().split('# I qualify private binding buffers', 1)
    assert len(target) == 2
    baseline_make = sources['baseline'] / 'Makefile.gnu'
    original_make = baseline_make.read_bytes()
    overlay = ('# I qualify private binding buffers' + target[1]).replace(' src/eval/record_storage.inc', '')
    baseline_make.write_bytes(original_make + b'\n' + overlay.encode())
    shutil.copyfile(root / 'tests/test_env_record_storage.c', sources['baseline'] / 'tests/test_env_record_storage.c')
    # I apply one exact, reviewed fixture-owner repair to all three roles.
    # Existing fatal/read/truncation/exit assertions remain, with an added
    # post-retirement marker; I do not call this original-test byte identity.
    assert sha(sources['baseline'] / MATCH_FIXTURE) == MATCH_ORIGINAL_SHA
    assert sha(root / MATCH_FIXTURE) == sha(sources['disabled'] / MATCH_FIXTURE) == MATCH_FIXED_SHA
    original_lines = (sources['baseline'] / MATCH_FIXTURE).read_bytes().splitlines(keepends=True)
    fixed_lines = iter((root / MATCH_FIXTURE).read_bytes().splitlines(keepends=True))
    assert all(any(old == new for new in fixed_lines) for old in original_lines)
    shutil.copyfile(root / MATCH_FIXTURE, sources['baseline'] / MATCH_FIXTURE)
    fixture_overlay = dict(path=MATCH_FIXTURE, original_sha256=MATCH_ORIGINAL_SHA,
                           fixed_sha256=MATCH_FIXED_SHA, original_assertions_preserved=True)
    disabled = sources['disabled'] / '.private-record-disabled.mk'
    disabled.write_text('override CFLAGS += -DNANO_DISABLE_PRIVATE_RECORD_STORAGE\n')
    # I retain the public declarations and every other pre-existing test byte.
    for name in ['src/nanolang.h', *[n for n in git(root, 'ls-files', '-z', '--', 'tests').decode().split('\0') if n and n != 'tests/test_env_record_storage.c']]:
        assert (root / name).read_bytes() == (sources['baseline'] / name).read_bytes(), name
    save('overlay.json', dict(baseline=BASE, candidate=head, baseline_make_original_sha256=hashlib.sha256(original_make).hexdigest(),
                             baseline_make_overlay_sha256=sha(baseline_make), fixture_sha256=sha(root / 'tests/test_env_record_storage.c'),
                             changed_paths=changed, public_header_unchanged=True,
                             original_tests_unchanged=False, other_original_tests_unchanged=True,
                             match_fixture_overlay=fixture_overlay, targets=TARGETS, release_accepted=False))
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
        paths += [source / 'tests/test_env_record_storage.c']
        if role == 'disabled': paths += [disabled]
        guards[role] = {str(p): sha(p) for p in dict.fromkeys(paths)}
    save('sources-before.json', guards)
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
            run(role, 'build-control', make + ['obj/test_env_record_storage'], 600)
            binary = source / 'obj/test_env_record_storage'
            image_hash = sha(binary); raw_nm = subprocess.check_output(['nm', str(binary)])
            (out / (role + '-control.nm')).write_bytes(raw_nm)
            assert (b'__asan_init' in raw_nm) == (args.profile == 'san')
            if role == 'candidate' and args.profile == 'san':
                assert b'__asan_poison_memory_region' in raw_nm and b'__asan_unpoison_memory_region' in raw_nm
            env['NANO_RECORD_STORAGE_POISON_LOG'] = str(out / (role + '-expected-poison.stderr'))
            run(role, 'control', [str(binary)], 60)
            assert sha(binary) == image_hash
            destination = out / 'images' / role; destination.mkdir(parents=True)
            shutil.copyfile(binary, destination / binary.name)
            images[role] = dict(path=str(binary), sha256=image_hash, retained=str(destination / binary.name))
            save('images.json', images)
            text = (out / (role + '-control.stdout')).read_text()
            counts = [json.loads(line) for line in text.splitlines() if line.startswith('{"storage_case":')]
            assert len(counts) == 1 and counts[0]['private'] == int(role == 'candidate')
            rows = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
            refusals = [r for r in rows if 'allocation_refusal' in r]
            assert [r['allocation_refusal'] for r in refusals] == (list(range(4)) if role == 'candidate' else [])
            assert all(r['aborted'] and r['injection_observed'] for r in refusals)
            assert sum(r.get('full_page_reentry') is True for r in rows) == int(role == 'candidate')
            assert [r['reverse'] for r in rows if r.get('partial_page_detach')] == ([False, True] if role == 'candidate' else [])
            assert sum(r.get('poisoned_slot_control') is True and r.get('expected_asan_detection') is True
                       for r in rows) == int(role == 'candidate' and args.profile == 'san')
            if role == 'candidate' and args.profile == 'san':
                poison = out / (role + '-expected-poison.stderr')
                assert poison.is_file() and 'use-after-poison' in poison.read_text()
            assert 'I complete my binding storage controls.' in text
            outcomes.append(dict(role=role, counts=counts[0], control_passed=True))
            save('outcomes.json', outcomes)
            run(role, 'original-components', make + TARGETS, 600)
        save('result.json', dict(compiler=args.compiler, profile=args.profile, head=head, baseline=BASE,
                                outcomes=outcomes, original_component_targets=TARGETS,
                                original_shadow_seconds=10, original_factory_seconds=300, release_accepted=False))
    finally:
        after = {role: {name: sha(Path(name)) for name in paths} for role, paths in guards.items()}
        save('sources-after.json', after)
        assert guards == after

if __name__ == '__main__':
    main()
