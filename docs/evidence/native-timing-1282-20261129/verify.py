#!/usr/bin/env python3
"""I verify retained bytes and scoped observations without running product code."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check-current-source', action='store_true')
args = parser.parse_args()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sha = lambda value: hashlib.sha256(value).hexdigest()
manifest_raw = (HERE/'manifest.json').read_bytes()
assert sha(manifest_raw) == 'ec0e3e2a819af6b986c02819a298f9917d8adb8f0a735f4637ec07630f8e1e88'
manifest = json.loads(manifest_raw)
assert manifest['format'] == 'nanolang-component-blocks-v1'
assert manifest['qualification'] is False
assert manifest['whole_corpus_observed'] == {'passed': 219, 'failed': 18}
parts = []
for row in manifest['parts']:
    raw = (HERE/row['name']).read_bytes()
    assert len(raw) == row['size'] and sha(raw) == row['sha256']
    parts.append(raw)
raw = b''.join(parts)
assert len(raw) == manifest['archive_size'] and sha(raw) == manifest['archive_sha256']
blocks = {}
with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
    for item in archive:
        assert item.isfile() and re.fullmatch('[a-f0-9]{64}', item.name)
        assert item.name not in blocks
        block = archive.extractfile(item).read()
        assert 0 < len(block) <= manifest['block_size'] and sha(block) == item.name
        blocks[item.name] = block
assert set(blocks) == {block for row in manifest['files'].values() for block in row['blocks']}
for name, row in manifest['files'].items():
    assert not Path(name).is_absolute() and '..' not in Path(name).parts
    digest = hashlib.sha256()
    size = 0
    for block in row['blocks']:
        digest.update(blocks[block]); size += len(blocks[block])
    assert size == row['size'] and digest.hexdigest() == row['sha256'], name

def content(name):
    return b''.join(blocks[key] for key in manifest['files'][name]['blocks'])

def report(name):
    return json.loads(content(name))

before = report('qualified-before.json')
assert before == report('qualified-after.json')
for name, digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
assert re.search(r'Ran 12 tests in [0-9.]+s\n\nOK\n$', content('qualified.stderr').decode())
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout').decode()
assert report('original-host-build.json')['exit_code'] == report('original-host-controls.json')['exit_code'] == 0
baseline = [n for n in manifest['files'] if n.startswith('baseline/') and n.endswith('/result.json')]
assert len(baseline) == 1
row = report(baseline[0])
assert row['terminal'] and not row['published'] and row['exit_code'] == 1 and row['budget_seconds'] == 120
assert [h for n,h in row['before'].items() if n.endswith('/bin/nvm2c')] == [sha(content('nvm2c-predecessor'))]
assert b'nl_get_time_ms' in content(baseline[0].replace('result.json','publisher.stderr'))
assert sha(content('baseline-staging/program.nvm')) == sha(content('original.nvm'))
production = [n for n in manifest['files'] if n.startswith('production-route/') and n.endswith('/result.json')]
assert len(production) == 1
for name in production:
    row = report(name)
    assert row['terminal'] and row['published'] and row['exit_code'] == 0 and row['budget_seconds'] == 120
    assert row['before'] == row['after']
    assert row['native_image'] == {'format':'ELF64','architecture':'arm64'}
assert report('production-result.json') == {'compile_exit_code':0,'runtime_exit_code':0}
assert report('production-runtime.json')['timeout_seconds'] == 60
mutations = report('mutation-results.json')
assert {r['label'] for r in mutations} == {'selector','units','failure'}
for row in mutations:
    assert row['detected'] and row['exit_code'] < 0
    label = 'mutation-'+row['label']
    assert report(label+'-build.json')['exit_code'] == 0
    assert report(label+'-run.json')['exit_code'] == row['exit_code']
    error = content(label+'-run.stderr')
    assert b'Assertion' in error or b'I stopped at a native invariant' in error
    assert b'ERROR: AddressSanitizer' not in error
operations = report('qualified/operations.json')
vm_build = [r for r in operations if any(a.endswith('/src/nanovm/vm_builtins.c') for a in r['argv'])]
assert len(vm_build) == 1 and vm_build[0]['returncode'] == 0
assert '-Dclock_gettime=nano_controlled_clock' in vm_build[0]['argv']
assert '-fsanitize=address,undefined' in vm_build[0]['argv']
controlled = [r for r in operations if 'controlled-run' in r['label']]
assert len(controlled) == 2 and all(r['returncode'] == 0 for r in controlled)
for name in ['qualified/controlled-O0','qualified/controlled-O2','qualified/original','qualified/ordinary']:
    raw = content(name)
    assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little') == 183
    assert b'__asan_init' in raw and b'__ubsan_handle' in raw
assert report('embedded.json')['exit_code'] == 0 and b'0 reserved names' in content('embedded.stdout')
assert b'AssertionError' in content('controls.stderr') and not content('resumed-controls.stderr')
source = content('qualified-source/src/nanoisa/nvm2c.c').decode()
for name in ['nl_timing_get_microseconds','nl_timing_get_nanoseconds','nl_get_time_ms']:
    assert source.count('{"'+name+'",') == 1
assert 'clock_gettime(CLOCK_REALTIME, &now)' in source and 'clock_gettime(CLOCK_MONOTONIC, &now)' in source
assert 'return us < 0 ? -1 : us / 1000;' in source
print('I verify',len(manifest['files']),'retained files, three exact timing hosts, four focused/eight adjacent methods, original405 host/decode checks and original production120/60.')
print('I compare actual VM/native clock selectors, units and failure results and retain three detected mutations. Full corpus and release acceptance remain open.')
