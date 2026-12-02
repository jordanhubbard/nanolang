"""I verify retained component archives against Git; I execute no native image."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import struct
import subprocess
import zipfile

p = argparse.ArgumentParser()
p.add_argument('archive', type=Path)
p.add_argument('metadata', type=Path)
p.add_argument('--repository', type=Path, required=True)
a = p.parse_args()
meta = json.loads(a.metadata.read_text())
raw = a.archive.read_bytes()
sha = lambda b: hashlib.sha256(b).hexdigest()
assert len(raw) == meta['size_in_bytes']
assert 'sha256:' + sha(raw) == meta['digest']
head = meta['workflow_run']['head_sha']
base = '2332535accb3f5149c068d2c90af26dc8ad156ce'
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
                revision = base if role == 'baseline' and name != 'tests/test_env_record_storage.c' else head
                requests.add(revision + ':' + name)
    requests.add(head + ':Makefile.gnu')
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
    baseline_make = original_make + b'\n' + (marker + candidate_make.split(marker)[1]).replace(b' src/eval/record_storage.inc', b'')
    assert sha(original_make) == overlay['baseline_make_original_sha256']
    assert sha(baseline_make) == overlay['baseline_make_overlay_sha256']
    assert sha(blobs[head + ':tests/test_env_record_storage.c']) == overlay['fixture_sha256']
    for (role, name), digest in sources.items():
        if name == '.private-record-disabled.mk':
            body = b'override CFLAGS += -DNANO_DISABLE_PRIVATE_RECORD_STORAGE\n'
        elif role == 'baseline' and name == 'Makefile.gnu': body = baseline_make
        else:
            revision = base if role == 'baseline' and name != 'tests/test_env_record_storage.c' else head
            body = blobs[revision + ':' + name]
        assert sha(body) == digest, (role, name)
    commands = j('commands.json')
    assert commands
    for row in commands:
        assert row['role'] in roots and row['cwd'] + '/' == roots[row['role']]
        assert row['terminal'] and row['release_accepted'] is False
        assert row['timeout_seconds'] == (60 if row['phase'] in {'control', 'match-child-diagnostic'} else 600)
        assert not row.get('timed_out')
    images = j('images.json') if 'images.json' in names else {}
    for role, image in images.items():
        assert image['path'] == roots[role] + 'obj/test_env_record_storage'
        body = get('images/' + role + '/test_env_record_storage')
        assert sha(body) == image['sha256']
        assert body[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', body, 18)[0] == 62
    failures = [r for r in commands if r['exit_code'] != 0]
    report = dict(head=head, baseline=base, archive_sha256=sha(raw), archive_bytes=len(raw),
                  members=members, declared_git_source_guards_verified=len(sources),
                  retained_elf64_x64_controls=sorted(images), commands=commands,
                  failed_commands=failures, result_present='result.json' in names,
                  sources_stable=True, release_accepted=False,
                  limits='I verify retained sources, commands and copied control images, not complete dependency closure, runtime acceptance or release readiness.')
    if 'result.json' in names:
        result = j('result.json')
        assert result['head'] == head and result['baseline'] == base and not failures
        assert result['release_accepted'] is False
        report['result'] = result
    print(json.dumps(report, indent=2))
