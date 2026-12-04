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


# I bind the already reviewed publication merge without admitting a prefix.
PUBLICATION_PROJECTION = {'.github/workflows/release-publication.yml': '100644 blob 1d1eeff3767dfd982ff5831ef8c320bf9d569cf3',
 'docs/evidence/publication-handoff-1280-20261202/README.md': '100644 blob '
                                                              '89e9ae0a97acc47c2adc4453deff6f759df5bdf9',
 'docs/evidence/publication-handoff-1280-20261202/approved-claude-followup-invocation.json': '100644 blob '
                                                                                             '74cd5b53876e798c581071b82326a30d9fc10ae8',
 'docs/evidence/publication-handoff-1280-20261202/approved-claude-followup-prompt.txt': '100644 blob '
                                                                                        'cd84e65457cf8793f9ba6a298331b0f81f458cdc',
 'docs/evidence/publication-handoff-1280-20261202/approved-claude-followup-review.json': '100644 blob '
                                                                                         '2cb0e9fee1ce8d842c1d302ece7356234ed0f9ee',
 'docs/evidence/publication-handoff-1280-20261202/approved-claude-invocation.json': '100644 blob '
                                                                                    'e8d6a0fb867a9b9aa341ca93d291d58fe88685a7',
 'docs/evidence/publication-handoff-1280-20261202/approved-claude-prompt.txt': '100644 blob '
                                                                               '1a5442470fb0ad43d9b2cb3ff873cc022f7e3354',
 'docs/evidence/publication-handoff-1280-20261202/approved-claude-review.json': '100644 blob '
                                                                                'c94c8940ee2d87cc939da88badbfd71d1ae9c7e8',
 'docs/evidence/publication-handoff-1280-20261202/approved-review-schema.json': '100644 blob '
                                                                                '7240c3edd10d706a0c34e14bb88e59a67557549c',
 'docs/evidence/publication-handoff-1280-20261202/approved-source-status.json': '100644 blob '
                                                                                '132251ca0e22e2fdbbb57091db051a2f7da829e1',
 'docs/evidence/publication-handoff-1280-20261202/check-run-schema-after-full.log': '100644 blob '
                                                                                    'e7219440de39e7b80c9f5f58b8c216e9775decf2',
 'docs/evidence/publication-handoff-1280-20261202/check-run-schema-before.log': '100644 blob '
                                                                                'b08409049ebd7c2afc3b5111a982de9fcc77f5ef',
 'docs/evidence/publication-handoff-1280-20261202/check-run-schema-original-gates.log': '100644 blob '
                                                                                        'c54bdf113a0be321dcc984f6910b08ba61b919e8',
 'docs/evidence/publication-handoff-1280-20261202/clarification-claude-review.md': '100644 blob '
                                                                                   '4c7349a1f8356f3801b7fae8c94a476708fbd9c9',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-artifacts.json': '100644 blob '
                                                                                    '8d382ac599245fc29281837bf957ded178444cfa',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-darwin-result.json': '100644 blob '
                                                                                        'fbd2479d07643b2288497bbdb571eece4359ea5f',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-darwin-tests.log': '100644 blob '
                                                                                      '75f9e853771ca6d67cf5ea6ddfb8ce3eaad1b9e7',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-darwin.zip': '100644 blob '
                                                                                '94e745c4f7e669d6e8d1b1607c016c025a1240e7',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-jobs.json': '100644 blob '
                                                                               'f43b7e889e55bfb2b23ad4c5a86f0114b9ad83e5',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-linux-result.json': '100644 blob '
                                                                                       '51da9557e52a7a9d28cd9a77e8f2aa1a86a607e9',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-linux-tests.log': '100644 blob '
                                                                                     'b8c66eec2ff616053f8e9a899cf1a4f458ba8d12',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-linux.zip': '100644 blob '
                                                                               'b2720b74904e79f99d1b1bad8d4ce60e75539bd3',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-run.json': '100644 blob '
                                                                              '2f0e298d5854ea05c4e0759e90d0d5c22ceaba28',
 'docs/evidence/publication-handoff-1280-20261202/corrected-hosted-status.json': '100644 blob '
                                                                                 '6989e6e83e71596f7337ac1355cbb352c3a849ab',
 'docs/evidence/publication-handoff-1280-20261202/existing-release-gates-restored.log': '100644 blob '
                                                                                        'a450a9b957bdaa8e8054e10b98b5443528670be9',
 'docs/evidence/publication-handoff-1280-20261202/existing-release-gates.log': '100644 blob '
                                                                               '7f800bde5d3afd5364e878a64b407e84ebbb30fb',
 'docs/evidence/publication-handoff-1280-20261202/final-shell-tests.log': '100644 blob '
                                                                          'e54df7a1974eca29f3a027e3f9fedf07adc7a42a',
 'docs/evidence/publication-handoff-1280-20261202/follow-tags-before.log': '100644 blob '
                                                                           'fe4308a334d1f0999c525be14a4a810946447ba1',
 'docs/evidence/publication-handoff-1280-20261202/full-shell-tests.log': '100644 blob '
                                                                         '3cf81f77fa3c1b976dad302c6bea6a42389e1d1e',
 'docs/evidence/publication-handoff-1280-20261202/hosted-artifacts-final.json': '100644 blob '
                                                                                'e7bf36b61b54329535a65d995bd374f5bb0ded63',
 'docs/evidence/publication-handoff-1280-20261202/hosted-darwin-result.json': '100644 blob '
                                                                              'd80eb6558a8a6ad5aa1dde632bf64077ec05ffae',
 'docs/evidence/publication-handoff-1280-20261202/hosted-darwin-tests.log': '100644 blob '
                                                                            'ff3f931a4cacd0b10df767b5719baf1badad51e1',
 'docs/evidence/publication-handoff-1280-20261202/hosted-darwin.zip': '100644 blob '
                                                                      '354025051aee364f38627bf2c555088a2b43a29a',
 'docs/evidence/publication-handoff-1280-20261202/hosted-jobs-final.json': '100644 blob '
                                                                           '9dbc30444f7479db8c51f133b6b566d4f219de27',
 'docs/evidence/publication-handoff-1280-20261202/hosted-linux-result.json': '100644 blob '
                                                                             '2af6544805849a71ebebe3f7d36de75f40b5e280',
 'docs/evidence/publication-handoff-1280-20261202/hosted-linux-tests.log': '100644 blob '
                                                                           'f278d03cbc9ef26d9de1422cd764c9e0edb253b5',
 'docs/evidence/publication-handoff-1280-20261202/hosted-linux.zip': '100644 blob '
                                                                     'bb06828d89afac55d2f9a77f497748c12dd2a9fe',
 'docs/evidence/publication-handoff-1280-20261202/hosted-run-final.json': '100644 blob '
                                                                          'f0e743be02ab641b05b5b12c1baf0fa3b17bb66e',
 'docs/evidence/publication-handoff-1280-20261202/hosted-status.json': '100644 blob '
                                                                       '24a75f8ad7462c5ccb2568e7993dd9d3f4a39b3b',
 'docs/evidence/publication-handoff-1280-20261202/implementation-status.json': '100644 blob '
                                                                               'ced6970e0e650dbe615a5dcd850f5cc6081f04f6',
 'docs/evidence/publication-handoff-1280-20261202/initial-shell-tests.log': '100644 blob '
                                                                            'd7461b11ac08702d51e5c06a1b953e0877e500cc',
 'docs/evidence/publication-handoff-1280-20261202/integrated-release-gates.log': '100644 blob '
                                                                                 '528c9017e900dfb42cd9261108c528f6ee8d17b6',
 'docs/evidence/publication-handoff-1280-20261202/integration-status.json': '100644 blob '
                                                                            'ab840a5e1b3c87a6ce52a6f18af17ef5ee1cf898',
 'docs/evidence/publication-handoff-1280-20261202/live-check-runs-all.json': '100644 blob '
                                                                             '4663c7253badeecf703950a87d091730824bb37f',
 'docs/evidence/publication-handoff-1280-20261202/live-check-runs-latest.json': '100644 blob '
                                                                                '4663c7253badeecf703950a87d091730824bb37f',
 'docs/evidence/publication-handoff-1280-20261202/live-check-suites.json': '100644 blob '
                                                                           'cb7d1be533f723ad85ed3b3ab07989cade98c4b4',
 'docs/evidence/publication-handoff-1280-20261202/live-main-branch.json': '100644 blob '
                                                                          '106b65b028dc0af6859aff818e07ceea83ea25df',
 'docs/evidence/publication-handoff-1280-20261202/live-main-protection.json': '100644 blob '
                                                                              '42115563091dba322ab93f994f397e2c685362bb',
 'docs/evidence/publication-handoff-1280-20261202/live-main-rules.json': '100644 blob '
                                                                         'f76fa05fa16ea85ca4bc4868276fd705ffd8cde2',
 'docs/evidence/publication-handoff-1280-20261202/live-statuses.json': '100644 blob '
                                                                       '13618faa111316dac87a16d04c2d660c98fd5140',
 'docs/evidence/publication-handoff-1280-20261202/local-tag-before.log': '100644 blob '
                                                                         '7afad9c413b405d355f1c420660a68645af2e67c',
 'docs/evidence/publication-handoff-1280-20261202/proposal-claude-review.md': '100644 blob '
                                                                              'caeb18010a6c11279ccff02e0ce7eee2b58c0723',
 'docs/evidence/publication-handoff-1280-20261202/proposal.md': '100644 blob '
                                                                '303d3f5a9183f4f7199b43318024cfdf8bd597f0',
 'docs/evidence/publication-handoff-1280-20261202/prototype-publication.py.txt': '100644 blob '
                                                                                 '0a6eba1798980778e9a9e4b6551c326644e0155e',
 'docs/evidence/publication-handoff-1280-20261202/prototype-publish-handoff.py.txt': '100644 blob '
                                                                                     '09d0c41cce2f11f01867b1b34b307c7d9c6444bd',
 'docs/evidence/publication-handoff-1280-20261202/prototype-shell.patch': '100644 blob '
                                                                          '8cb4706baf845e7b943b10887b77161e5bbf386e',
 'docs/evidence/publication-handoff-1280-20261202/prototype-status.json': '100644 blob '
                                                                          '689f47b831e1a5948250ce0991e3bf4c24029bbb',
 'docs/evidence/publication-handoff-1280-20261202/receipt-controls-after.log': '100644 blob '
                                                                               'd3f78c7e09b0f6fd9635aa7172daab839f05ea26',
 'docs/evidence/publication-handoff-1280-20261202/source-guards.json': '100644 blob '
                                                                       '4e2ce940ecdb594459211a476004be170d6259c2',
 'docs/evidence/publication-handoff-1280-20261202/stale-receipt-before.log': '100644 blob '
                                                                             '443be8d5bbe69b88578e2f70129aeea36b77ac2d',
 'docs/evidence/publication-handoff-1280-20261202/utf8-before.log': '100644 blob '
                                                                    'c2cafdcab5a1c8752f6f3ca39102ccdd9308d8e9',
 'scripts/release.sh': '100755 blob c041de9728d2992510855588f7bfe01bd69f2dc1',
 'skills/releasing/SKILL.md': '100644 blob 132c783dc097ab1c43f874e27e0837566dd99a78',
 'skills/releasing/lib/publication.py': '100644 blob 61ef228a4cfe7a0b2e7a8f63ecea77ebac6003dc',
 'skills/releasing/publish_handoff.py': '100644 blob 464dde533f6129d0ad8b23f0db90532aa93ec45d',
 'tests/test_release_publication.py': '100644 blob be36641174eae130f4ef8e32db3bdf6c518d6700'}
PUBLICATION_PROJECTION_SHA256 = '893f316add84eb76561d2ddd36dd0ab740f5192dfd07df7c469da1a0823dd978'
PUBLICATION_EVIDENCE_PREFIX = 'docs/evidence/publication-handoff-1280-20261202/'
PUBLICATION_TEST = 'tests/test_release_publication.py'
PUBLICATION_TEST_BLOB = 'be36641174eae130f4ef8e32db3bdf6c518d6700'
PUBLICATION_WORKFLOW_BLOBS = {'100644 blob 86f84add80cb6f449f345a8418ab00f83d543b40','100644 blob e06d99668f436639967e525d0e30a5270cfa023e'}


def publication_paths(old_tree, new_tree, changed, packed):
    if not packed:
        return set()
    active = any(name in PUBLICATION_PROJECTION or
        name.startswith((PUBLICATION_EVIDENCE_PREFIX, 'skills/releasing/')) or
        name == '.github/workflows/release-publication.yml' or name == PUBLICATION_TEST
        for name in changed)
    if not active:
        return set()
    encoded = json.dumps(PUBLICATION_PROJECTION, sort_keys=True, separators=(',', ':')).encode()
    assert hashlib.sha256(encoded).hexdigest() == PUBLICATION_PROJECTION_SHA256
    assert len(PUBLICATION_PROJECTION) == 66
    assert all(new_tree.get(name) == identity for name, identity in PUBLICATION_PROJECTION.items())
    expected_evidence = {name for name in PUBLICATION_PROJECTION if name.startswith(PUBLICATION_EVIDENCE_PREFIX)}
    assert {name for name in new_tree if name.startswith(PUBLICATION_EVIDENCE_PREFIX)} == expected_evidence
    introduced = set(PUBLICATION_PROJECTION) - {'scripts/release.sh', 'skills/releasing/SKILL.md'}
    assert all(name not in old_tree for name in introduced)
    assert new_tree.get('.github/workflows/packed-record-copy.yml') in PUBLICATION_WORKFLOW_BLOBS
    return set(PUBLICATION_PROJECTION)


def publication_test_overlay(root, baseline, old_tree, baseline_tracked):
    import stat
    name = PUBLICATION_TEST
    assert name not in old_tree and name not in baseline_tracked
    source, destination = root / name, baseline / name
    assert stat.S_ISREG(source.lstat().st_mode)
    raw = source.read_bytes()
    blob = lambda body: hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
    assert blob(raw) == PUBLICATION_TEST_BLOB
    try:
        destination.lstat()
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('I preserve a pre-existing baseline fixture, including a symlink.')
    with destination.open('xb') as output:
        output.write(raw)
    assert blob(destination.read_bytes()) == PUBLICATION_TEST_BLOB
    return dict(fixture=name, git_blob=PUBLICATION_TEST_BLOB,
        sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), baseline_old_absent=True,
        baseline_tracked_absent=True, source_regular=True, destination_exclusively_created=True)


def publication_guard_paths(source, role, active):
    return [source / PUBLICATION_TEST] if active and role == 'baseline' else []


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
    publication = publication_paths(old_tree, new_tree, changed, args.packed)
    allowed.update(publication)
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
    publication_overlay = None
    if publication:
        baseline_tracked = set(git(sources['baseline'], 'ls-files', '-z').decode().split('\0'))
        publication_overlay = publication_test_overlay(root, sources['baseline'], old_tree, baseline_tracked)
        publication_bytecode_before = {role: [str(path) for path in (source / 'tests/__pycache__').glob('test_release_publication.*.pyc')] for role, source in sources.items()}
        assert not any(publication_bytecode_before.values())
        save('publication-bytecode-before.json', publication_bytecode_before)
    names = ['src/nanolang.h', *[n for n in git(root, 'ls-files', '-z', '--', 'tests').decode().split('\0') if n and n != 'tests/' + fixture + '.c']]
    for name in names:
        assert (root / name).read_bytes() == (sources['baseline'] / name).read_bytes(), name
    if publication:
        old_equality_count = len(names) - 1
        assert old_equality_count == 2350
        save('publication-overlay.json', dict(active=True, projection_sha256=PUBLICATION_PROJECTION_SHA256,
            copied_fixture=publication_overlay, preexisting_header_and_test_equality_count=old_equality_count,
            original_tests_unchanged_excludes_additive_fixture=True))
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
        paths += publication_guard_paths(source, role, bool(publication))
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
        if publication:
            publication_bytecode_after = {role: [str(path) for path in (source / 'tests/__pycache__').glob('test_release_publication.*.pyc')] for role, source in sources.items()}
            save('publication-bytecode-after.json', publication_bytecode_after)
            assert not any(publication_bytecode_after.values())
    save('result.json', result)


if __name__ == '__main__':
    main()
