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
assert sha(manifest_raw) == '0162727e14fbda21a1f88ac3dd69f08b3f3bdb0259bc3b0efa8c0ceeb400c562'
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
census_raw=content('census/source-census-manifest.json')
assert sha(census_raw)=='b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9'
census_manifest=json.loads(census_raw)
def census(name,label):
    row,=[r for r in census_manifest['files'] if r['path']==name]
    packed=content('census/'+label);assert sha(packed)==row['compressed_sha256']
    raw=gzip.decompress(packed);assert len(raw)==row['bytes'] and sha(raw)==row['sha256']
    return json.loads(raw)
inventory=census('preparation/inventory.json','source-census-inventory.json.gz')
identities=census('preparation/junit-original-source-identity.json','source-census-original-identities.json.gz')
cases=inventory['junit_selection'];sources={r['source']:r['sha256']for r in cases}
assert len(cases)==len(sources)==237
assert sources=={r['source']:r['sha256']for r in identities['files']}
keys={('nanolang.'+r['category']+'.'+Path(r['source']).stem,Path(r['source']).stem)for r in cases}
overall=report('corpus/result.json');admission=report('corpus/admission.json');collection=report('collection.json')
product='4e0d06879c4d22534fbc672868a42b3fca9b266e'
assert collection['product']==overall['declared_product_revision']==product
assert admission['observer_revision']==collection['observer']=='8c210a8c1c8c598ee8262de4b6cd864cad2f92c8'
assert overall['guards_match'] and overall['before']==overall['after']
assert overall['all_original_sources_passed'] and overall['retention_complete']
assert overall['exit_code']==0 and overall['whole_release'] is False
assert overall['retention']=={'native_programs':237,'artifact_paths':8}
assert {k:v for k,v in overall['report'].items()if k!='cases'}=={'total':237,'passed':237,'failure':0,'error':0,'skipped':0}
assert {(r['class'],r['name'])for r in overall['report']['cases']}==keys
xml=list(ET.fromstring(content('corpus/results.xml')).iter('testcase'))
assert len(xml)==237 and {(n.attrib['classname'],n.attrib['name'])for n in xml}==keys
assert all(n.find('failure')is None and n.find('error')is None and n.find('skipped')is None for n in xml)
selected=report('corpus/selected-inputs.json');assert set(selected)==set(overall['before'])
for path,row in selected.items():
    assert sha(content('corpus/'+row['retained']))==row['sha256']==overall['before'][path]
for source,digest in sources.items():
    row,=[r for p,r in selected.items()if p.endswith('/'+source)]
    assert row['sha256']==digest
for row in inventory['runtime_sidecars']:
    bound,=[r for p,r in selected.items()if p.endswith('/'+row['contract'])];assert bound['sha256']==row['sha256']
def arm64(raw):
    assert raw[:6]==b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20],'little')==183
hosts=report('corpus/selected-hosts.json');assert len(hosts['artifacts'])==8 and len(hosts['programs'])==237
for row in hosts['artifacts'].values():
    raw=content('corpus/'+row['retained']);assert sha(raw)==row['sha256']and len(raw)==row['bytes'];arm64(raw)
receipts=overall['compiler_receipts'];assert len(receipts)==237
seen=set()
for row in receipts:
    source,=[s for s in sources if row['source'].endswith('/'+s)];assert source not in seen;seen.add(source)
    assert row['terminal']and row['published']and row['exit_code']==0 and row['budget_seconds']==120
    assert row['before']==row['after']and row['before'][row['source']]==sources[source]
    assert [r['phase']for r in row['commands']]==['producer','verify','publisher']
    assert all(r['exit_code']==0 for r in row['commands'])
    assert row==report('corpus/'+row['receipt'])|{'receipt':row['receipt']}
    name='corpus/'+str(Path(row['receipt']).parent/'products.tar.gz')
    packed=content(name);assert sha(packed)==row['archive_sha256']
    index=report(name+'.json');assert index['archive_sha256']==sha(packed)
    actual={};entries=set()
    with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz')as archive:
        for item in archive:
            assert item.name not in entries;entries.add(item.name)
            assert not Path(item.name).is_absolute()and '..'not in Path(item.name).parts
            declared=index['entries'][item.name]
            if item.isdir():assert declared['kind']=='directory';continue
            assert item.isfile()and declared['kind']=='file'
            raw=archive.extractfile(item).read();assert len(raw)==declared['size']and sha(raw)==declared['sha256'];actual[item.name]=raw
    assert entries==set(index['entries'])
    arm64(actual['program']);assert sha(actual['program'])==row['program_sha256']
    assert sha(actual['program.nvm'])==row['module_sha256']and sha(actual['source.nano'])==sources[source]
    retained,=[p for p in hosts['programs']if p['source']==row['source']]
    assert retained['program_sha256']==row['program_sha256']
    assert set(retained['artifact_hashes'])<={r['sha256']for r in hosts['artifacts'].values()}
    if source=='tests/test_stdlib_arrays.nano':
        assert retained['artifact_hashes']==[]
        generated,=[v for k,v in actual.items()if k.endswith('/program.c')]
        assert b'nano_host_import_'not in generated and b'nhost_walk_'not in generated
prep=report('real-preparation-final/result.json')
assert prep['prepared']and prep['before']==prep['after']and prep['build_exit_code']==0
assert sha(content('real-preparation-final/provider.so'))==prep['provider']['sha256']
archive=content('real-preparation-final/python-environments.tar.gz')
assert len(archive)==prep['environments_archive']['bytes']and sha(archive)==prep['environments_archive']['sha256']
assert len(prep['sessions'])==2 and all(r['prepared']for r in prep['sessions'])
png=content('real-preparation-final/actual-plot.png');assert png.startswith(b'\x89PNG\r\n\x1a\n')
assert sha(png)==prep['sessions'][-1]['png']['sha256']
assert 'Ran 24 tests in 19.325s\n\nOK' in content('controls/corrected-hosted-control.stderr').decode()
assert 'Ran 10 tests' in content('controls/sort-original-contracts.stderr').decode()
assert content('controls/sort-original-contracts.stderr').decode().rstrip().endswith('OK')
assert report('sort-deployment-baseline/refusal.json')['prefix_published']is False
for platform in ['linux','darwin']:
    log=content('controls/'+platform+'-job.log')
    assert b'No such file or directory:'in log and b'bin/nanoisa'in log
assert b'actual supported native image'in content('controls/darwin-job.log')
for name,row in manifest['files'].items():
    if args.check_current_source and name.startswith('source/'):
        assert sha((ROOT/name.removeprefix('source/')).read_bytes())==row['sha256']
assert sha((ROOT/'docs/evidence/current-arm-original-099-20261129/manifest.json').read_bytes())==collection['original099_manifest']
print('I verify237 original-source native passes,237 retained ARM64 products,eight exact host images,guarded inputs,real Python preparation and the preserved hosted control failures. Whole-release acceptance remains open.')
