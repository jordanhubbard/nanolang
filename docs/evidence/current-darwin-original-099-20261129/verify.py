#!/usr/bin/env python3
"""I inspect retained Darwin receipts without executing archived code."""
from pathlib import Path
import hashlib
import io
import json
import re
import tarfile
import zipfile

b = Path(__file__).resolve().parent
sha = lambda raw: hashlib.sha256(raw).hexdigest()
raw = (b / 'manifest.json').read_bytes()
assert sha(raw) == '2e2166fe2fdace0cd1ba899f6f9b20b4bbb2aa2fad173bdeabc40b12c48a1e47'
m = json.loads(raw)
P = '099e8db9af1cd5baddecf3b0e531c4a5c837830f'
assert m['product'] == P and m['run'] == 46235499184
assert m['qualification'] is False and m['whole_release'] is False
for name, row in m['sidecars'].items():
    raw = (b / name).read_bytes()
    assert len(raw) == row['bytes'] and sha(raw) == row['sha256']

archives = {}
for kind, row in m['archives'].items():
    chunks = []
    for part in row['parts']:
        raw = (b / part['name']).read_bytes()
        assert len(raw) == part['bytes'] and sha(raw) == part['sha256']
        chunks.append(raw)
    raw = b''.join(chunks)
    assert len(raw) == row['bytes'] and sha(raw) == row['sha256']
    api = json.loads((b / (kind + '-artifact.json')).read_bytes())
    assert api['size_in_bytes'] == len(raw) and api['digest'] == 'sha256:' + sha(raw)
    assert api['id'] == {'bootstrap': 15301203002, 'cache': 15305725028}[kind]
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert len(z.namelist()) == len(set(z.namelist())) == len(row['members'])
    observed = {}
    for info in z.infolist():
        assert not info.is_dir()
        assert not Path(info.filename).is_absolute() and '..' not in Path(info.filename).parts
        h, size = hashlib.sha256(), 0
        with z.open(info) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
                size += len(block)
        assert size == info.file_size
        observed[info.filename] = {'bytes': size, 'sha256': h.hexdigest(), 'crc32': info.CRC}
    assert observed == row['members']
    job = json.loads((b / (kind + '-job.json')).read_bytes())
    run = json.loads((b / (kind + '-run.json')).read_bytes())
    assert job['id'] == {'bootstrap': 141260492862, 'cache': 141260493076}[kind]
    assert job['run_id'] == run['id'] == m['run']
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    assert run['head_sha'] == P
    archives[kind] = z

prefix = 'nanolang/nanolang/'
gate = prefix + '.test_output/c-repair-original-gates/'
for kind, z in archives.items():
    assert z.read(gate + 'revision.txt').decode().strip() == P
    for family in ['images', 'tools']:
        before = json.loads(z.read(gate + family + '-before.json'))
        assert before == json.loads(z.read(gate + family + '-after.json'))
        if family == 'images':
            for name, digest in before.items():
                assert sha(z.read(prefix + 'bin/' + name)) == digest
        else:
            retained = [z.read(n) for n in z.namelist() if n.startswith(gate + 'selected-tools/')]
            assert len(retained) == len(before) == 7
            assert set(before.values()) == {sha(raw) for raw in retained}
    assert b'Shape constraints: 3890 passed, 0 failed' in z.read(gate + 'string-binding-regression.log')
assert archives['bootstrap'].read(gate + 'source-tree.txt') == archives['cache'].read(gate + 'source-tree.txt')

z = archives['bootstrap']
boot = json.loads(z.read(prefix + 'bin/nanoc_bootstrap.json'))
common = m['common_sources']
raw = (b / common['name']).read_bytes()
assert len(raw) == common['bytes'] and sha(raw) == common['sha256']
shared = zipfile.ZipFile(io.BytesIO(raw))
assert len(shared.namelist()) == len(set(shared.namelist())) == len(common['members']) == 1384
assert set(shared.namelist()) == set(common['members'])
assert common['origin_artifact'] == 15302083638 and not common['substituted_execution_prerequisites']
own = 0
for name, digest in boot['sources'].items():
    if prefix + name in z.namelist():
        raw = z.read(prefix + name)
        own += 1
    else:
        raw = shared.read(name)
        assert sha(raw) == common['members'][name]['sha256']
        assert len(raw) == common['members'][name]['bytes']
    assert sha(raw) == digest
assert own == 1 and len(boot['sources']) == 1385
assert prefix + 'modules/index.json' in z.namelist()
assert len(boot['steps']) == 17 and all(row['exit_code'] == 0 for row in boot['steps'])
assert boot['stage_timeout_seconds'] == 1800 and boot['shadow_timeout_seconds'] == 30
assert boot['raw_stage1_stage2_equal'] and boot['phase'] == 'stage2'
for row in boot['steps']:
    path = prefix + str(Path(row['log']).relative_to(boot['root']))
    assert sha(z.read(path)) == row['log_sha256']
for name, digest in boot['artifacts'].items():
    assert sha(z.read(prefix + 'bin/' + name)) == digest

def macho(raw, kind):
    assert raw[:4] == b'\xcf\xfa\xed\xfe'
    assert int.from_bytes(raw[4:8], 'little') == 0x100000c
    assert int.from_bytes(raw[12:16], 'little') == kind

assert len(boot['hosts']) == 6
for name, digest in boot['hosts'].items():
    raw = z.read(prefix + str(Path(name).relative_to(boot['root'])))
    assert sha(raw) == digest
    macho(raw, 6)
for name in ['nanoc_stage1', 'nanoc_stage2', 'nanoc']:
    macho(z.read(prefix + 'bin/' + name), 2)
one, two = [z.read(prefix + 'bin/nanoc_stage' + n + '.nvm') for n in ['1', '2']]
assert one == two and len(one) == 1064204
assert sha(one) == '25cc56696f49e15cc8f9677d6a2f931eae6d1b7cf0fcae8e7d4d50e7d6e4ba40'
assert z.read(prefix + 'bin/nanoc') == z.read(prefix + 'bin/nanoc_stage2')
assert b'bin/nanoc succeeded with bin/nanoc_c removed' in z.read(gate + 'bootstrap.log')
text = z.read(gate + 'native-suites.log').decode()
assert re.findall(r'^Ran (\d+) tests in ([0-9.]+)s', text, re.M) == [('36', '41.463'), ('12', '250.814')]
assert text.count('\nOK\n') == 2 and 'skipped=' not in text
text = z.read(gate + 'compiler-line-splitting.log').decode()
assert re.findall(r'^Ran (\d+) tests in ([0-9.]+)s', text, re.M) == [('2', '13.675')]
assert text.endswith('\nOK\n')

z = archives['cache']
text = z.read(gate + 'cache-workers.log').decode()
counts = re.findall(r'^Ran (\d+) tests in ([0-9.]+)s', text, re.M)
assert counts == [('42', '59.112'), ('57', '149.600'), ('4', '0.000'),
                  ('132', '5589.189'), ('20', '61.584'), ('16', '3.783'),
                  ('13', '18.156'), ('3', '2.091')]
assert re.findall(r'^OK(?: \(skipped=(\d+)\))?$', text, re.M) == ['', '', '4', '22', '', '', '', '']
assert sum(int(n) for n, _ in counts[:-1]) == 284
text = z.read(gate + 'array-regression.log').decode()
assert re.findall(r'^Ran (\d+) tests in ([0-9.]+)s', text, re.M) == [('6', '120.687')]
assert text.endswith('\nOK\n')
# I expose the observer's empty storage archive rather than claiming it retains
# every per-test temporary product after the original helpers remove them.
nested = [n for n in z.namelist() if n.endswith('.tar.gz')]
assert len(nested) == 1
raw = z.read(nested[0])
index = json.loads(z.read(nested[0] + '.json'))
assert sha(raw) == index['archive_sha256'] and index['entries'] == {}
with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tar:
    assert tar.getmembers() == []
print(json.dumps({'product': P, 'run': m['run'], 'bootstrap_members': 1637,
    'cache_members': 164, 'bootstrap_steps': 17, 'native_methods': 36,
    'emitter_methods': 12, 'cache_discovered': 284, 'cache_executed': 258,
    'cache_original_skips': 26, 'worker_methods': 3, 'array_methods': 6,
    'cache_temporary_storage_entries': 0, 'whole_release': False}, indent=2))
