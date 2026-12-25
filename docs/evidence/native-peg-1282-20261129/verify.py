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
assert sha(manifest_raw) == '8ee4f34dbf799440cfa380edfe6c7a2bd2fad1d75ea36c1ddc975118ce2b41b6'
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
for name,digest in before.items():
    assert sha(content('qualified-source/'+name)) == digest
    if args.check_current_source and not name.startswith('bin/'):
        assert sha((ROOT/name).read_bytes()) == digest
assert re.search(r'Ran 16 tests in [0-9.]+s\n\nOK\n$',content('qualified.stderr').decode())
assert '405 original host and new decode checks passing, 0 failing.' in content('original-host-controls.stdout').decode()
assert report('original-host-build.json')['exit_code'] == report('original-host-controls.json')['exit_code'] == 0
receipts = [n for n in manifest['files'] if n.startswith('baseline/') and n.endswith('/result.json')]
assert len(receipts) == 1
row = report(receipts[0])
assert row['terminal'] and not row['published'] and row['exit_code'] == 1 and row['budget_seconds'] == 120
assert [h for n,h in row['before'].items() if n.endswith('/bin/nvm2c')] == [sha(content('nvm2c-predecessor'))]
assert b'nl_peg_compile' in content(receipts[0].replace('result.json','publisher.stderr'))
assert sha(content('baseline-staging/program.nvm')) == sha(content('original.nvm'))
assert content('qualified/original/source.nano') == content('qualified-source/tests/test_std_peg.nano')
receipts = [n for n in manifest['files'] if n.startswith('production-route/') and n.endswith('/result.json')]
assert len(receipts) == 1
row = report(receipts[0])
assert row['terminal'] and row['published'] and row['exit_code'] == 0 and row['budget_seconds'] == 120
assert row['before'] == row['after'] and row['native_image'] == {'format':'ELF64','architecture':'arm64'}
assert report('production-runtime.json')['timeout_seconds'] == 60
assert report('production-result.json') == {'compile_exit_code':0,'runtime_exit_code':0}
mutations = report('argument-mutations.json')
assert {r['name'] for r in mutations} == {'input','context'}
for row in mutations:
    assert row['detected'] and row['exit_code'] < 0
    assert report(row['name']+'-mutation-build.json')['exit_code'] == 0
    assert report(row['name']+'-mutation-run.json')['exit_code'] == row['exit_code']
    assert b'I stopped at a native invariant' in content(row['name']+'-mutation-run.stderr')
assert report('provider-leak-build.json')['exit_code'] == 0
assert report('provider-leak-run.json')['exit_code'] != 0
assert b'LeakSanitizer: detected memory leaks' in content('provider-leak-run.stderr')
for name,row in report('actual-hosts.json').items():
    raw = content(row['retained'])
    assert len(raw) == row['bytes'] and sha(raw) == row['sha256']
    assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little') == 183
assert b'nl_peg_captures__nano_array_release_v1' in content('actual-provider-exports.stdout')
assert b'nl_peg_captures__nano_array_abi' in content('actual-provider-exports.stdout')
assert report('embedded.json')['exit_code'] == report('shadow-policy.json')['exit_code'] == 0
assert b'0 reserved names' in content('embedded.stdout')
assert b'expected' in content('focused/test_capture_provider_cleanup_and_c_compatibility-provider-build-O0.stderr')
source = content('qualified-source/src/nanoisa/nvm2c.c').decode()
assert source.count('"nhost_peg",') == 4
assert 'parameters = host->argc ? typed_parameters : "void";' in source
assert 'types = host->argc ? typed_types : "void";' in source
assert 'typed_arguments);' in source
provider = content('qualified-source/modules/std/peg/peg.c').decode()
assert 'header->ref_count != 1' in provider and 'header->finalizer != peg_snapshot_marker' in provider
assert '__nano_array_release_v1' not in content('predecessor-source/modules/std/peg/peg.c').decode()
print('I verify',len(manifest['files']),'retained files, four exact PEG adapters, five new/eleven original adjacent methods, original405 host/decode checks and original PEG production120/60.')
print('Both live capture arguments, explicit cleanup, captured strings after parser release/collection, refusals and three detected mutations are scoped observations; complete corpus/release acceptance remain open.')
