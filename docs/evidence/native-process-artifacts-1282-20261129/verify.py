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
assert sha(manifest_raw) == '7e7bbea0bb3b3ed098ca8c59f46d4af1887aee9f20cc3348b1a128db3668eb10'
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
assert re.search(r'Ran 12 tests in [0-9.]+s\n\nOK\n$',content('qualified.stderr').decode())
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout').decode()
assert report('original-host-build.json')['exit_code'] == report('original-host-controls.json')['exit_code'] == 0
names = {'test_launcher_capture','test_mac_exec_once','test_mac_exec_once_vm'}
assert {r['name'] for r in report('baseline-result.json')} == names
assert all(r['exit_code'] == 1 and r['phase'] == 'publisher' for r in report('baseline-result.json'))
receipts = [n for n in manifest['files'] if n.startswith('baseline-qualified/') and n.endswith('/result.json')]
assert len(receipts) == 3
for name in receipts:
    row = report(name)
    assert row['terminal'] and not row['published'] and row['exit_code'] == 1 and row['budget_seconds'] == 120
    assert [h for n,h in row['before'].items() if n.endswith('/bin/nvm2c')] == [sha(content('nvm2c-predecessor'))]
    assert b'nl_os_process_run' in content(name.replace('result.json','publisher.stderr'))
assert all(r['exit_code'] == 1 for r in report('candidate-translation.json'))
for name in names:
    assert b'nl_os_system' in content(name+'-translate.stderr')
old = report('lifetime-baseline.json')
assert [(r['phase'],r['exit_code']) for r in old] == [('produce',0),('run',1),('produce',0),('run',0)]
assert b'(== first "first")' in content('lifetime-c-run.stderr')
assert report('provider-leak-build.json')['exit_code'] == 0
assert report('provider-leak-run.json')['exit_code'] != 0
assert b'LeakSanitizer: detected memory leaks' in content('provider-leak-run.stderr')
assert {r['name'] for r in report('production-result.json')} == names
assert all(r['compile_exit_code'] == r['runtime_exit_code'] == 0 for r in report('production-result.json'))
receipts = [n for n in manifest['files'] if n.startswith('production-route/') and n.endswith('/result.json')]
assert len(receipts) == 3
for name in receipts:
    row = report(name)
    assert row['terminal'] and row['published'] and row['exit_code'] == 0 and row['budget_seconds'] == 120
    assert row['before'] == row['after'] and row['native_image'] == {'format':'ELF64','architecture':'arm64'}
for name in names:
    assert report(name+'-production-runtime.json')['timeout_seconds'] == 60
    assert content('qualified/'+name+'/source.nano') == content('qualified-source/tests/unit/'+name+'.nano')
for name, row in report('actual-hosts.json').items():
    raw = content(row['retained'])
    assert len(raw) == row['bytes'] and sha(raw) == row['sha256']
    assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little') == 183
for name in ['nl_os_process_run','nl_os_process_spawn_with_pipes']:
    assert (name+'__nano_array_release_v1').encode() in content('actual-provider-exports.stdout')
    assert (name+'__nano_array_abi').encode() in content('actual-provider-exports.stdout')
assert all(row['exit_code'] == 0 for row in report('system-once-result.json'))
assert content('system-vm.counter') == content('system-native.counter') == b'x'
assert report('embedded.json')['exit_code'] == report('shadow-policy.json')['exit_code'] == 0
assert b'0 reserved names' in content('embedded.stdout')
source = content('qualified-source/src/nanoisa/nvm2c.c').decode()
assert source.count('"nhost_process",') == 8
assert '{"nl_os_system", "nhost_shell", 1, TAG_STRING, TAG_INT}' in source
assert 'bool opaque = collection || json_artifact_adapter(host);' in source
assert 'bool owned_snapshot = owned_array_artifact_adapter(host);' in source
provider = content('qualified-source/modules/std/process.c').decode()
assert 'header->ref_count != 1' in provider and 'result->length != 3' in provider
assert 'header->finalizer != process_snapshot_marker' in provider
assert '__nano_array_release_v1' not in content('predecessor-source/modules/std/process.c').decode()
assert 'return (str_concat "" data)' in content('qualified-source/modules/std/process.nano').decode()
assert b"Module file 'examples/lib/process_manager.nano' not found" in content('baseline.stderr')
assert sha(content('qualified-source/examples/lib/process_manager.nano')) == 'dd282685f426154cfffe62bc0e43fd9bfb2405f541d1c72f17d48585473a3ffe'
print('I verify',len(manifest['files']),'retained files, eight process artifact contracts, one exact system alias, five focused/seven original adjacent methods and original405 host/decode checks.')
print('All three unchanged original sources pass production120/60. Array/fd ownership, refusals, provider cleanup and caught leak/alias evidence remain scoped; complete corpus and release acceptance stay open.')
