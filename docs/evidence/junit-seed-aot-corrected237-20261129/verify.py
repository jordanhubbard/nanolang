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
assert sha(manifest_raw) == '56c4fe89241f85d33ed499181c1e7f93c6bfcb2d89f3062d25b141a6a0728f05'
manifest = json.loads(manifest_raw)
assert manifest['format'] == 'nanolang-component-blocks-v1'
assert manifest['qualification'] is False
assert manifest['whole_corpus_observed'] == {'passed': 237, 'failed': 0}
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

import gzip
import xml.etree.ElementTree as ET
contract_raw=(HERE/'source-census-manifest.json').read_bytes()
assert sha(contract_raw)=='b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9'
contract=json.loads(contract_raw)
def census(name,label):
    row,=[r for r in contract['files'] if r['path']==name]
    packed=(HERE/label).read_bytes();assert sha(packed)==row['compressed_sha256']
    raw=gzip.decompress(packed);assert len(raw)==row['bytes'] and sha(raw)==row['sha256']
    return json.loads(raw)
inventory=census('preparation/inventory.json','source-census-inventory.json.gz')
identities=census('preparation/junit-original-source-identity.json','source-census-original-identities.json.gz')
cases=inventory['junit_selection'];assert len(cases)==237
sources={r['source']:r['sha256'] for r in cases};assert len(sources)==237
assert sources=={r['source']:r['sha256'] for r in identities['files']}
keys={('nanolang.'+r['category']+'.'+Path(r['source']).stem,Path(r['source']).stem)for r in cases};assert len(keys)==237
qualified=report('qualified-source.json')
for name,digest in qualified.items():
    assert sha(content('qualified-source/'+name))==digest
    if args.check_current_source and not name.startswith(('bin/','.test_output/')):
        assert sha((ROOT/name).read_bytes())==digest
for name,digest in sources.items():assert qualified[name]==digest
for row in inventory['runtime_sidecars']:assert qualified[row['contract']]==row['sha256']
assert content('revision.txt').decode().strip()=='2f2a66868da377a17638c2056f556b2ad5f29b95'
component=report('component-reference.json');assert sha((ROOT/component['path']).read_bytes())==component['sha256']
def original_source(name):
    matches=[source for source in sources if name.endswith('/'+source)]
    assert len(matches)==1
    return matches[0]
products=report('products.json');assert len(products)==470
for label,passed,failed in [('first-sparse',233,4),('complete-inputs',237,0)]:
    overall=report(label+'/result.json')
    assert overall['guards_match'] and overall['before']==overall['after']
    assert overall['all_original_sources_passed']==(failed==0)
    assert {k:v for k,v in overall['report'].items()if k!='cases'}=={'total':237,'passed':passed,'failure':failed,'error':0,'skipped':0}
    observed=overall['report']['cases'];assert len(observed)==237
    assert {(r['class'],r['name'])for r in observed}==keys
    xml=ET.fromstring(content(label+'/results.xml'));nodes=list(xml.iter('testcase'));assert len(nodes)==237
    assert {(n.attrib['classname'],n.attrib['name'])for n in nodes}==keys
    assert sum(n.find('failure')is not None for n in nodes)==failed
    assert all(n.find('error')is None and n.find('skipped')is None for n in nodes)
    receipts=overall['compiler_receipts'];assert len(receipts)==237
    assert {original_source(r['source'])for r in receipts}==set(sources)
    for row in receipts:
        relative=original_source(row['source'])
        assert row['terminal'] and row['budget_seconds']==120 and row['before'][row['source']]==sources[relative]
        assert row==report(label+'/'+row['receipt'])|{'receipt':row['receipt']}
        if not row['published']:
            assert label=='first-sparse' and row['exit_code']==1
            stderr=content(label+'/'+str(Path(row['receipt']).parent/'producer.stderr'))
            assert b'Module file'in stderr and b'not found'in stderr
            continue
        assert row['exit_code']==0 and row['before']==row['after']
        assert [r['phase']for r in row['commands']]==['producer','verify','publisher']
        assert all(r['exit_code']==0 for r in row['commands'])
        archive_name=label+'/'+str(Path(row['receipt']).parent/'products.tar.gz')
        packed=content(archive_name);assert sha(packed)==row['archive_sha256']
        archive_manifest=report(archive_name+'.json');assert archive_manifest['archive_sha256']==sha(packed)
        actual={};seen=set()
        with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz')as archive:
            for entry in archive:
                assert entry.name not in seen;seen.add(entry.name)
                assert not Path(entry.name).is_absolute() and '..'not in Path(entry.name).parts
                record=archive_manifest['entries'][entry.name]
                if entry.isdir():assert record['kind']=='directory';continue
                assert entry.isfile()and record['kind']=='file'
                data=archive.extractfile(entry).read();assert sha(data)==record['sha256']and len(data)==record['size']
                actual[entry.name]=data
        assert seen==set(archive_manifest['entries'])
        assert sha(actual['source.nano'])==sources[relative]
        assert sha(actual['program.nvm'])==row['module_sha256']
        native=actual['program'];assert sha(native)==row['program_sha256']
        assert native[:6]==b'\x7fELF\x02\x01' and int.from_bytes(native[18:20],'little')==183
        assert row['native_image']=={'format':'ELF64','architecture':'arm64'}
        c,=[n for n in actual if n.endswith('/program.c')]
        for digest,path in re.findall(r'NANOLANG_HOST_V1:([a-f0-9]{64}):" "([^"\n]+)"',actual[c].decode()):
            host=report('actual-hosts.json')[path];assert host['sha256']==digest
for row in report('actual-hosts.json').values():
    raw=content(row['retained']);assert sha(raw)==row['sha256']and len(raw)==row['bytes']
materialized=report('repaired237-examples-materialized.json');assert len(materialized['files'])==368
for row in materialized['files']:
    raw=content('qualified-source/'+row['path']);assert sha(raw)==row['sha256']
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['blob']
print('I verify237/237 original-source native publications and executions,zero failures/errors/skips,470 retained first/final native products,unchanged guards and the exact sparse-input repair. This is Linux ARM64 route acceptance,not whole-release acceptance.')
