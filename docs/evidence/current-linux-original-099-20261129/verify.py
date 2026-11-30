#!/usr/bin/env python3
"""I verify my complete retained Linux observations without executing products."""
import gzip
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PRODUCT = '099e8db9af1cd5baddecf3b0e531c4a5c837830f'
SHA = lambda data: hashlib.sha256(data).hexdigest()
raw = (ROOT/'manifest.json').read_bytes()
assert SHA(raw) == 'e4bd0e164ca48dc498babc0b868b8f422489fea4d9ee466c00ef374f85af4914'
manifest = json.loads(raw)
assert manifest['qualification'] is False and manifest['whole_release'] is False
assert manifest['product'] == PRODUCT and manifest['run'] == 46235499184
rows = {row['path']: row for row in manifest['files']}
assert len(rows) == len(manifest['files']) == 3477


def chunks(row):
    for chunk in row['chunks']:
        path = (ROOT/chunk['path']).resolve()
        assert path.is_relative_to(ROOT/'objects')
        packed = path.read_bytes()
        assert len(packed) == chunk['compressed_bytes'] and SHA(packed) == chunk['compressed_sha256']
        data = gzip.decompress(packed)
        assert len(data) == chunk['bytes'] and SHA(data) == chunk['sha256']
        yield data


for row in rows.values():
    digest = hashlib.sha256()
    count = 0
    for chunk in chunks(row):
        digest.update(chunk)
        count += len(chunk)
    assert count == row['bytes'] and digest.hexdigest() == row['sha256']


def read(name):
    return b''.join(chunks(rows[name]))


def record(name):
    return json.loads(read(name))


assert record('api/run.json')['head_sha'] == PRODUCT
prefix = 'nanolang/nanolang/'
for kind, expected_members in [('bootstrap', 3292), ('cache', 179)]:
    assert len([name for name in rows if name.startswith(kind+'/')]) == expected_members
    assert manifest['archives'][kind]['members'] == expected_members
    metadata = record('api/'+kind+'-artifact.json')
    assert metadata['id'] == manifest['archives'][kind]['id']
    assert metadata['size_in_bytes'] == manifest['archives'][kind]['bytes']
    assert metadata['digest'] == 'sha256:'+manifest['archives'][kind]['sha256']
    job = record('api/'+kind+'-job.json')
    assert job['id'] == manifest['jobs'][kind] and job['conclusion'] == 'success'
    gate = kind+'/'+prefix+'.test_output/c-repair-original-gates/'
    assert read(gate+'revision.txt').decode().strip() == PRODUCT
    for family in ['images', 'tools']:
        assert record(gate+family+'-before.json') == record(gate+family+'-after.json')

base = 'bootstrap/'+prefix
bootstrap = record(base+'bin/nanoc_bootstrap.json')
assert len(bootstrap['sources']) == 1385 and len(bootstrap['hosts']) == 6
assert bootstrap['phase'] == 'stage2' and bootstrap['raw_stage1_stage2_equal']
assert bootstrap['stage_timeout_seconds'] == 1800 and bootstrap['shadow_timeout_seconds'] == 30
assert len(bootstrap['steps']) == 17 and all(row['exit_code'] == 0 for row in bootstrap['steps'])
for row in bootstrap['steps']:
    name = str(Path(row['log']).relative_to(bootstrap['root']))
    assert SHA(read(base+name)) == row['log_sha256']
for name, expected in bootstrap['artifacts'].items():
    assert SHA(read(base+'bin/'+name)) == expected
for path, expected in bootstrap['hosts'].items():
    assert SHA(read(base+str(Path(path).relative_to(bootstrap['root'])))) == expected
for name, expected in bootstrap['tools'].items():
    name = 'bin/'+name
    assert SHA(read(base+name)) == expected
one, two = [read(base+'bin/nanoc_stage'+stage+'.nvm') for stage in ['1','2']]
assert one == two and len(one) == 1064180
assert SHA(one) == '5dcd930a4cdc43608a830fa05547d8490f70b18c29aa27cb34e43b6848a78022'
assert read(base+'bin/nanoc') == read(base+'bin/nanoc_stage2')
for stage in ['1','2']:
    image = read(base+'bin/nanoc_stage'+stage)
    assert image[:6] == b'\x7fELF\x02\x01' and int.from_bytes(image[18:20], 'little') == 62
bootstrap_log = read(base+'.test_output/c-repair-original-gates/bootstrap.log').decode()
assert 'bin/nanoc succeeded with bin/nanoc_c removed' in bootstrap_log
native = read(base+'.test_output/c-repair-original-gates/native-suites.log').decode()
assert re.findall(r'^Ran (\d+) tests in ([\d.]+)s', native, re.M) == [('36','39.887'),('12','267.915')]
assert native.count('\nOK\n') == 2 and 'skipped=' not in native
lines = read(base+'.test_output/c-repair-original-gates/compiler-line-splitting.log').decode()
assert 'Ran 2 tests in 14.801s' in lines and '\nOK\n' in lines
cache = read('cache/'+prefix+'.test_output/c-repair-original-gates/cache-workers.log').decode()
assert [int(n) for n in re.findall(r'^Ran (\d+) tests in ', cache, re.M)] == [42,57,4,132,20,16,13,3]
assert [int(n) for n in re.findall(r'OK \(skipped=(\d+)\)', cache)] == [9,24,1]
assert len(re.findall(r'^OK(?: \(skipped=\d+\))?$', cache, re.M)) == 8
print('I verified all3477 retained files, original Linux17/36/12/line and284-discovered cache/3worker results;34 original skips remain explicit. I did not execute qualification or accept the whole release.')
