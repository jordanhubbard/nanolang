#!/usr/bin/env python3
"""I verify my complete failed corpus observation without executing products."""
import collections
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
sha = lambda b: hashlib.sha256(b).hexdigest()
raw = (ROOT/'manifest.json').read_bytes()
assert sha(raw) == 'd62e9a255eb8273a2e397b542d6aa2f8ae73b7b3dd77725a46e8a5d3fef7a6e2'
m = json.loads(raw)
assert m['qualification'] is False and m['whole_release'] is False
assert m['source_product'] == '099e8db9af1cd5baddecf3b0e531c4a5c837830f'
assert m['observer'] == 'd93d02ca8de8d6df847732fa506e1a7ffd00c55e'
assert (m['run'],m['job'],m['artifact']) == (46238431928,141269575439,15300679845)
parts = []
for row in m['chunks']:
    path = (ROOT/row['path']).resolve()
    assert path.parent == ROOT
    data = path.read_bytes()
    assert len(data) == row['bytes'] and sha(data) == row['sha256']
    parts.append(data)
data = b''.join(parts)
assert len(data) == m['zip_bytes'] == 28073359 and sha(data) == m['zip_sha256']
for row in m['files']:
    assert sha((ROOT/row['path']).read_bytes()) == row['sha256']
selection = json.loads((ROOT/'selection.json').read_text())
assert selection['original_census_sha256'] == 'b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9'
cases = selection['cases']
assert len(cases) == len({r['source'] for r in cases}) == 237
sources = {r['source']:r['sha256'] for r in cases}
metadata = json.loads((ROOT/'artifact.json').read_text())
assert metadata['id'] == m['artifact'] and metadata['digest'] == 'sha256:'+m['zip_sha256']
job = json.loads((ROOT/'job.json').read_text())
assert job['id'] == m['job'] and job['conclusion'] == 'failure'
with zipfile.ZipFile(io.BytesIO(data)) as z:
    assert len(z.namelist()) == len(set(z.namelist())) == len(m['members']) == 2178
    assert set(z.namelist()) == {r['path'] for r in m['members']}
    for row in m['members']:
        member = z.read(row['path'])
        assert len(member) == row['bytes'] and sha(member) == row['sha256']
    q = json.loads(z.read('junit-seed-aot/result.json'))
    assert q['qualification'] is False and q['whole_release'] is False
    assert q['exit_code'] == 1 and q['guards_match'] and q['before'] == q['after']
    assert q['all_original_sources_passed'] is False
    report = q['report']
    assert [report[k] for k in ['total','passed','failure','error','skipped']] == [237,219,18,0,0]
    expected = {('nanolang.'+r['category']+'.'+Path(r['source']).stem,Path(r['source']).stem) for r in cases}
    assert len(report['cases']) == 237
    assert {(r['class'],r['name'])for r in report['cases']} == expected
    receipts = q['compiler_receipts']
    assert len(receipts) == len({r['source']for r in receipts}) == 237
    phases = collections.Counter()
    observed_sources = set()
    for r in receipts:
        source = 'tests/'+r['source'].split('/tests/',1)[1]
        assert source in sources and q['before'][r['source']] == sources[source]
        observed_sources.add(source)
        assert r['terminal'] and r['budget_seconds'] == 120
        if r['published']:
            assert r['exit_code'] == 0 and r['before'] == r['after']
            assert [c['phase']for c in r['commands']] == ['producer','verify','publisher']
            assert all(c['exit_code'] == 0 for c in r['commands'])
            packed = z.read('junit-seed-aot/'+str(Path(r['receipt']).parent/'products.tar.gz'))
            assert sha(packed) == r['archive_sha256']
            with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz') as t:
                assert sha(t.extractfile('source.nano').read()) == sources[source]
                image = t.extractfile('program').read()
                assert sha(image) == r['program_sha256']
                assert image[:6] == b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little') == 62
                assert t.getmember('program').mode & 0o111
                assert sha(t.extractfile('program.nvm').read()) == r['module_sha256']
        else:
            assert r['exit_code'] != 0
            failed = [c for c in r['commands'] if c.get('exit_code') != 0]
            assert len(failed) == 1
            phases[failed[0]['phase']] += 1
            stage = Path(r['staging']).name
            assert sha(z.read(stage+'/source.nano')) == sources[source]
    assert observed_sources == set(sources)
    assert phases == {'producer':1,'publisher':17}
    admission = json.loads(z.read('junit-seed-aot/admission.json'))
    assert admission['compile_timeout_seconds'] == 120 and admission['run_timeout_seconds'] == 60
print('I verified all2178 archive members and237 terminal cases:219 pass,18 fail, zero skips. I did not execute qualification or accept the release.')
