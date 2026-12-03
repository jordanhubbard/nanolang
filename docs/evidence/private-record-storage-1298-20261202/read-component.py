"""I verify retained component archives against Git; I execute no native image."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import subprocess
import zipfile

p = argparse.ArgumentParser()
p.add_argument('archive', type=Path)
p.add_argument('metadata', type=Path)
p.add_argument('--repository', type=Path, required=True)
p.add_argument('--run-id', type=int, required=True, help='I require this independently selected workflow run.')
a = p.parse_args()
meta = json.loads(a.metadata.read_text())
raw = a.archive.read_bytes()
sha = lambda b: hashlib.sha256(b).hexdigest()
assert len(raw) == meta['size_in_bytes']
assert 'sha256:' + sha(raw) == meta['digest']
head = meta['workflow_run']['head_sha']
assert meta['workflow_run']['id'] == a.run_id
base = '2332535accb3f5149c068d2c90af26dc8ad156ce'
cohort_contract = '06ca8bfec94b72fe7d5154d43a7d6712c6d98175'
identity = re.fullmatch(r'private-record-storage-(gcc|clang)-(normal|san)-([0-9a-f]{40})', meta['name'])
assert identity and identity[3] == head
compiler, profile = identity[1], identity[2]
def elf_symbols(body):
    """I inspect actual ELF symbol tables without loading or running the image."""
    assert body[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', body, 18)[0] == 62
    offset = struct.unpack_from('<Q', body, 40)[0]
    stride, count = struct.unpack_from('<HH', body, 58)
    assert stride == 64 and count and offset + count * stride <= len(body)
    sections = [struct.unpack_from('<IIQQQQIIQQ', body, offset + i * stride) for i in range(count)]
    result = set()
    for section in sections:
        if section[1] not in {2, 11}: continue
        _, _, _, _, start, size, link, _, _, entry = section
        assert entry == 24 and size % entry == 0 and start + size <= len(body) and link < count
        strings = sections[link]
        assert strings[1] == 3 and strings[4] + strings[5] <= len(body)
        table = body[strings[4]:strings[4] + strings[5]]
        for position in range(start, start + size, entry):
            name = struct.unpack_from('<I', body, position)[0]
            assert name < len(table)
            end = table.index(b'\0', name)
            result.add(table[name:end])
    assert result
    return result
with zipfile.ZipFile(a.archive) as z:
    names = z.namelist()
    assert len(names) == len(set(names))
    assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
    assert z.testzip() is None
    members = {n: dict(bytes=len(z.read(n)), sha256=sha(z.read(n))) for n in names}
    def get(n):
        assert n in names, n
        return z.read(n)
    def j(n): return json.loads(get(n))
    before = j('sources-before.json')
    assert before == j('sources-after.json')
    assert set(before) == {'baseline', 'candidate', 'disabled'}
    overlay = j('overlay.json')
    assert overlay['baseline'] == base and overlay['candidate'] == head
    assert overlay['release_accepted'] is False
    fixture = overlay.get('match_fixture_overlay')
    if fixture:
        assert fixture['path'] == 'tests/test_eval.c' and fixture['original_assertions_preserved'] is True
        assert overlay['original_tests_unchanged'] is False and overlay['other_original_tests_unchanged'] is True
    def revision_for(role, name):
        overlaid = name == 'tests/test_env_record_storage.c' or (fixture and name == fixture['path'])
        return base if role == 'baseline' and not overlaid else head
    roots = {}
    requests = set()
    sources = {}
    for role, paths in before.items():
        anchors = [n for n in paths if n.endswith('/src/env.c')]
        assert len(anchors) == 1
        root = anchors[0][:-len('src/env.c')]
        roots[role] = root
        for path, digest in paths.items():
            assert path.startswith(root)
            name = path[len(root):]
            sources[(role, name)] = digest
            if name != '.private-record-disabled.mk':
                revision = revision_for(role, name)
                requests.add(revision + ':' + name)
    requests.add(head + ':Makefile.gnu')
    requests.add(head + ':scripts/qualify_private_record_storage.py')
    requests.add(cohort_contract + ':scripts/qualify_private_record_storage.py')
    if fixture: requests.add(base + ':' + fixture['path'])
    keys = sorted(requests)
    data = subprocess.check_output(['git', 'cat-file', '--batch'], cwd=a.repository,
                                   input=''.join(k + '\n' for k in keys).encode())
    blobs = {}
    offset = 0
    for key in keys:
        end = data.index(b'\n', offset)
        header = data[offset:end].split()
        assert len(header) == 3 and header[1] == b'blob', (key, header)
        size = int(header[2])
        blobs[key] = data[end + 1:end + 1 + size]
        assert data[end + 1 + size:end + 2 + size] == b'\n'
        offset = end + 2 + size
    assert offset == len(data)
    marker = b'# I qualify private binding buffers'
    candidate_make = blobs[head + ':Makefile.gnu']
    assert candidate_make.count(marker) == 1
    original_make = blobs[base + ':Makefile.gnu']
    assert candidate_make.split(marker)[0] == original_make + b'\n'
    baseline_make = original_make + b'\n' + (marker + candidate_make.split(marker)[1]).replace(b' src/eval/record_storage.inc', b'')
    assert sha(original_make) == overlay['baseline_make_original_sha256']
    assert sha(baseline_make) == overlay['baseline_make_overlay_sha256']
    assert sha(blobs[head + ':tests/test_env_record_storage.c']) == overlay['fixture_sha256']
    if fixture:
        assert sha(blobs[base + ':' + fixture['path']]) == fixture['original_sha256']
        assert sha(blobs[head + ':' + fixture['path']]) == fixture['fixed_sha256']
        change = subprocess.check_output(['git', 'diff', '--numstat', base, head, '--', fixture['path']], cwd=a.repository).decode().strip().split('\t')
        assert len(change) == 3 and change[1] == '0' and change[2] == fixture['path']
    for (role, name), digest in sources.items():
        if name == '.private-record-disabled.mk':
            body = b'override CFLAGS += -DNANO_DISABLE_PRIVATE_RECORD_STORAGE\n'
        elif role == 'baseline' and name == 'Makefile.gnu': body = baseline_make
        else:
            revision = revision_for(role, name)
            body = blobs[revision + ':' + name]
        assert sha(body) == digest, (role, name)
    commands = j('commands.json')
    assert commands
    for row in commands:
        assert row['role'] in roots and row['cwd'] + '/' == roots[row['role']]
        assert row['terminal'] and row['release_accepted'] is False
        assert row['timeout_seconds'] == (60 if row['phase'] in {'control', 'match-child-diagnostic'} else 600)
        assert not row.get('timed_out')
        if row['phase'] in {'build-control', 'original-components'}:
            assert 'CC=' + compiler in row['argv']
            assert any('-fsanitize=address,undefined' in arg for arg in row['argv']) == (profile == 'san')
    images = j('images.json') if 'images.json' in names else {}
    for role, image in images.items():
        assert image['path'] == roots[role] + 'obj/test_env_record_storage'
        body = get('images/' + role + '/test_env_record_storage')
        assert sha(body) == image['sha256']
        symbols = elf_symbols(body)
        assert (b'__asan_init' in symbols) == (profile == 'san')
        if role == 'candidate' and profile == 'san':
            assert {b'__asan_poison_memory_region', b'__asan_unpoison_memory_region'} <= symbols
    diagnostic_images = {}
    for role in roots:
        manifest = role + '-failure-images.json'
        if manifest not in names: continue
        for name, image in j(manifest).items():
            assert name in {'test_eval', 'test_eval_match_miss_child'}
            assert image['path'] == roots[role] + 'tests/' + name
            body = get('diagnostics/' + role + '/' + name)
            assert sha(body) == image['sha256']
            assert (b'__asan_init' in elf_symbols(body)) == (profile == 'san')
            diagnostic_images[role + '/' + name] = image['sha256']
    for row in commands:
        if row['phase'] == 'match-child-diagnostic':
            assert row['diagnostic'] is True
            assert row['argv'] == [roots[row['role']] + 'tests/test_eval_match_miss_child']
            assert row['role'] + '/test_eval_match_miss_child' in diagnostic_images
    failures = [r for r in commands if r['exit_code'] != 0]
    report = dict(head=head, baseline=base, compiler=compiler, profile=profile,
                  artifact_run_id=meta['workflow_run']['id'], expected_run_id=a.run_id,
                  expected_run_verified=True, original_make_prefix_verified=True,
                  cohort_contract_commit=cohort_contract,
                  archive_sha256=sha(raw), archive_bytes=len(raw),
                  members=members, declared_git_source_guards_verified=len(sources),
                  retained_elf64_x64_controls=sorted(images), commands=commands,
                  retained_failure_images=diagnostic_images,
                  failed_commands=failures, result_present='result.json' in names,
                  sources_stable=True, release_accepted=False,
                  limits='I verify retained sources, commands and copied control images, not complete dependency closure, runtime acceptance or release readiness.')
    if 'result.json' in names:
        result = j('result.json')
        assert result['head'] == head and result['baseline'] == base and not failures
        assert result['release_accepted'] is False
        assert result['compiler'] == compiler and result['profile'] == profile
        assert result['original_shadow_seconds'] == 10 and result['original_factory_seconds'] == 300
        expected = [(role, phase) for role in ['baseline', 'candidate', 'disabled']
                    for phase in ['build-control', 'control', 'original-components']]
        assert [(row['role'], row['phase']) for row in commands] == expected
        assert set(images) == {'baseline', 'candidate', 'disabled'}
        tree = ast.parse(blobs[head + ':scripts/qualify_private_record_storage.py'])
        targets = [ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TARGETS' for t in node.targets)]
        assert len(targets) == 1 and len(targets[0]) == 21
        contract_tree = ast.parse(blobs[cohort_contract + ':scripts/qualify_private_record_storage.py'])
        contract_targets = [ast.literal_eval(node.value) for node in contract_tree.body
                            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TARGETS' for t in node.targets)]
        assert targets == contract_targets
        assert result['original_component_targets'] == overlay['targets'] == targets[0]
        observed = []
        for role in ['baseline', 'candidate', 'disabled']:
            row = next(r for r in commands if r['role'] == role and r['phase'] == 'original-components')
            assert row['argv'][-len(targets[0]):] == targets[0]
            text = get(role + '-control.stdout').decode()
            assert 'I complete my binding storage controls.' in text
            rows = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
            counts = [r for r in rows if 'storage_case' in r]
            assert len(counts) == 1 and counts[0]['storage_case'] == '1000-wide-copies'
            assert counts[0]['private'] == int(role == 'candidate')
            assert (counts[0]['malloc_calls'] < 2000 if role == 'candidate' else counts[0]['malloc_calls'] >= 3000)
            refusals = [r for r in rows if 'allocation_refusal' in r]
            assert [r['allocation_refusal'] for r in refusals] == (list(range(4)) if role == 'candidate' else [])
            assert all(r['aborted'] is True and r['injection_observed'] is True for r in refusals)
            assert sum(r.get('full_page_reentry') is True for r in rows) == int(role == 'candidate')
            assert [r['reverse'] for r in rows if r.get('partial_page_detach')] == ([False, True] if role == 'candidate' else [])
            assert sum(r.get('poisoned_slot_control') is True and r.get('expected_asan_detection') is True
                       for r in rows) == int(role == 'candidate' and profile == 'san')
            if role == 'candidate' and profile == 'san':
                assert b'use-after-poison' in get('candidate-expected-poison.stderr')
            assert b'All eval tests passed!' in get(role + '-original-components.stdout')
            observed.append(dict(role=role, counts=counts[0], control_passed=True))
        assert result['outcomes'] == observed
        report['control_outcomes_verified'] = observed
        report['selected_component_comparison_verified'] = True
        report['result'] = result
    print(json.dumps(report, indent=2))
