#!/usr/bin/env python3
"""I check retained default-path failure evidence without running a product."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

PIN = '9c44b34d90fe18c4da7cd0760e48045eacd68e4d36ffe769ec319a789a1d6f5a'
sha = lambda b: hashlib.sha256(b).hexdigest()

def verify(capsule, repo):
    raw = (capsule / 'manifest.json').read_bytes()
    assert sha(raw) == PIN, 'I refuse a changed manifest.'
    m = json.loads(raw)
    chunks = []
    for p in m['archive']['parts']:
        b = (capsule / p['path']).read_bytes()
        assert len(b) == p['bytes'] and sha(b) == p['sha256'], 'I refuse a changed archive part.'
        chunks.append(b)
    raw = b''.join(chunks)
    assert len(raw) == m['archive']['bytes'] and sha(raw) == m['archive']['sha256']
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len(m['files'])
        assert {p.name for p in members} == set(m['files'])
        assert all(p.isfile() for p in members)
        data = {p.name: tar.extractfile(p).read() for p in members}
    for n, p in m['files'].items():
        assert len(data[n]) == p['bytes'] and sha(data[n]) == p['sha256'], n
    read = lambda n: json.loads(data[n])
    before = read('source-before.json')
    admission = read('canonical-source-admission.json')
    assert len(before) == m['observed_sources'] == 3995
    assert len(admission) == m['canonical_unmodified_sources'] == 3993
    assert set(before) - set(admission) == {'Makefile.gnu', 'tests/test_eval_ephemeral_arrays_default.c'}
    listing = subprocess.check_output(['git', 'ls-tree', '-r', '-z', m['product']], cwd=repo)
    git_entries = {}
    for row in listing.split(b'\0'):
        if row:
            header, name = row.split(b'\t', 1)
            git_entries[name.decode()] = header.decode().split()[2]
    for n, p in admission.items():
        assert p['sha256'] == before[n] and p['git_blob'] == git_entries[n], n
    objects = list(dict.fromkeys(p['git_blob'] for p in admission.values()))
    stream = io.BytesIO(subprocess.check_output(['git', 'cat-file', '--batch'],
                        input=('\n'.join(objects)+'\n').encode(), cwd=repo))
    object_hashes = {}
    for oid in objects:
        got, kind, size = stream.readline().decode().split()
        assert got == oid and kind == 'blob'
        blob = stream.read(int(size))
        assert stream.read(1) == b'\n'
        object_hashes[oid] = sha(blob)
    assert stream.read() == b''
    for n, p in admission.items():
        assert object_hashes[p['git_blob']] == p['sha256'], n
    fixture = subprocess.check_output(['git', 'show', m['product'] + ':tests/support/ephemeral_array_cases.inc'], cwd=repo)
    assert sha(fixture) == before['tests/support/ephemeral_array_cases.inc']
    assert data['default-test.c'] == b'/* I exercise my ordinary shadow runner without private custody adapters. */\n#include "support/ephemeral_array_cases.inc"\n'
    assert sha(data['default-test.c']) == before['tests/test_eval_ephemeral_arrays_default.c']
    assert sha(data['Makefile.gnu']) == before['Makefile.gnu']
    addition = b'.PHONY: test-eval-ephemeral-arrays-default\ntest-eval-ephemeral-arrays-default: $(COMMON_OBJECTS) $(RUNTIME_OBJECTS)\n\t$(CC) $(CFLAGS) -UNDEBUG -o $(OBJ_DIR)/test_eval_ephemeral_arrays_default tests/test_eval_ephemeral_arrays_default.c $(COMMON_OBJECTS) $(RUNTIME_OBJECTS) $(LDFLAGS)\n\t$(OBJ_DIR)/test_eval_ephemeral_arrays_default\n\n'
    parent_make = subprocess.check_output(['git', 'show', m['product'] + ':Makefile.gnu'], cwd=repo)
    assert data['Makefile.gnu'].count(addition) == 1
    assert data['Makefile.gnu'].replace(addition, b'', 1) == parent_make
    expected = [(2,1),(2,1),(5,2),(2,1),(65,1),(2,1),(2,1),(2,1),(1,0),(1,1)]
    for mode in ['normal', 'sanitized']:
        r = read(mode + '/result.json')
        assert r['exit'] == 2 and r['deadline_seconds'] == 600 and 0 < r['seconds'] < 600
        assert r['source_guards_match'] and read(mode + '/source-after.json') == before
        stdout, stderr = data[mode+'/stdout'].decode(), data[mode+'/stderr'].decode()
        rows = [json.loads(line) for line in stdout.splitlines() if line.startswith('{"case":')]
        assert [(x['expected_reclaims'],x['actual_reclaims']) for x in rows] == expected
        assert len({x['case'] for x in rows}) == 10
        assert 'I found 9 temporary-array ownership failures.' in stdout
        for marker in ['I preserve caller-supplied and C-caller-returned array storage.',
                       "I preserve a fresh nested array stored in my C caller's argument after a scalar return.",
                       "I preserve fresh array escape through my C caller's typed List<Row> record field."]:
            assert marker in stdout
        image = data[mode+'/default-test']
        assert image[:4] == b'\x7fELF' and image[4:6] == bytes([2,1])
        assert int.from_bytes(image[18:20], 'little') == 183
        assert (b'__asan_init' in image) == (mode == 'sanitized')
        if mode == 'sanitized':
            assert b'__ubsan_handle_' in image
            assert r['ASAN_OPTIONS'] == 'detect_leaks=1'
            assert 'LeakSanitizer: detected memory leaks' in stderr
            assert 'SUMMARY: AddressSanitizer: 3024 byte(s) leaked in 149 allocation(s).' in stderr
            assert 'ERROR: AddressSanitizer: heap-use-after-free' not in stderr
            assert '-fno-sanitize-recover=all' in stdout and '-UNDEBUG' in stdout
        else:
            assert 'Sanitizer' not in stderr
    identity = read('identity.json')
    assert identity['head'] == m['product'] and identity['lease_fence'] == 96
    assert identity['cc_sha256'] == identity['cc_after_sha256']
    s = read('state.json')
    assert s['phase'] == 'retained-red' and s['sanitizer_detected_real_leak']
    assert s['normal_case_records'] == [json.loads(x) for x in data['normal/stdout'].decode().splitlines() if x.startswith('{"case":')]
    assert not s['repair_accepted'] and not m['component_repair_accepted'] and not m['whole_release_accepted']
    return {'accepted_retained_red': True, 'default_repair_accepted': False,
            'observed_sources': len(before), 'canonical_git_sources': len(admission),
            'missing_array_owners': sum(want-got for want,got in expected),
            'leaked_bytes': 3024, 'leaked_allocations': 149}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--capsule', type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    print(json.dumps(verify(a.capsule, a.repo), indent=2))
