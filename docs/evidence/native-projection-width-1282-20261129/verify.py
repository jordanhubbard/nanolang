#!/usr/bin/env python3
"""I verify my retained projection-width component without executing products."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
sha = lambda b: hashlib.sha256(b).hexdigest()
raw = (ROOT/'manifest.json').read_bytes()
assert sha(raw) == 'a0d8b9467db29e02370c205fdb864689c2356619465d9e26f4dc268facc3ce92'
m = json.loads(raw)
assert m['qualification'] is False and m['whole_release'] is False
parts = []
for row in m['chunks']:
    path = (ROOT/row['path']).resolve()
    assert path.parent == ROOT
    data = path.read_bytes()
    assert len(data) == row['bytes'] and sha(data) == row['sha256']
    parts.append(data)
data = b''.join(parts)
assert len(data) == m['archive_bytes'] and sha(data) == m['archive_sha256']
with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as t:
    names = t.getnames()
    assert len(names) == len(set(names)) == len(m['files']) == 542
    assert set(names) == {r['path']for r in m['files']}
    assert all(member.isfile() for member in t.getmembers())
    for row in m['files']:
        content = t.extractfile(row['path']).read()
        assert len(content) == row['bytes'] and sha(content) == row['sha256']
    read = lambda name: t.extractfile(name).read()
    record = lambda name: json.loads(read(name))
    component = record('component.json')
    assert component['qualification'] is False and component['whole_release'] is False
    assert component['full_release'] is False and not component['original_corpus']['rerun']
    assert component['focused'] == {'methods':5,'passed':5,'seconds':2.963}
    assert component['adjacent']['field_transport_corrected'] == {'methods':4,'passed':4,'seconds':5.933}
    assert component['puck_module_builder_unchanged']
    assert sha(read('source.nano')) == component['original_case_sha256']
    assert b'AGG_PACK' not in read('program.nasm')
    source = read('candidate-source/src/nanoisa/nvm2c.c')
    addition = b'''            /* I also reserve projected storage when constructors occur only
             * in source shadows. Runtime aggregate bounds remain checked. */
            if (ins.opcode == OP_AGG_GET) {
                size_t width = (size_t)ins.operands[0].u16 + 1;
                if (width > b.record_width) b.record_width = width;
            }
'''
    assert source.count(addition) == 1
    assert source.replace(addition,b'',1) == read('nvm2c-original.c')
    baseline = record('baseline-control.json')
    assert baseline['candidate_source_sha256'] == sha(source)
    assert [r['exit_code']for r in baseline['records']] == [0,0,1,1]
    assert all(r['prior_output_preserved']for r in baseline['records'][2:])
    assert b'AGG_GET field is out of range' in read('baseline-original.stderr')
    assert b'AGG_GET field is out of range' in read('baseline-high-field.stderr')
    before, after = [record('toolchain-'+state+'.json')for state in ['before','after']]
    assert before['compiler_sha256'] == after['compiler_sha256'] and before['argv'] == after['argv']
    assert before['exit_code'] != 0 and 'Wgcc-install-dir-libstdcxx' in before['stderr']
    assert after['exit_code'] == 0 and not after['stderr']
    assert 'libstdc++-14-dev 14.2.0-4ubuntu2~24.04.1 install ok installed' in read('installed-package.txt').decode()
    san = record('sanitized-translator.json')
    assert san['detect_leaks'] and [r['exit_code']for r in san['records']] == [0,0,1]
    assert record('actual-route-runtime.json')['exit_code'] == 0
    for name, count in [('focused-complete.stderr',5),('adjacent-field-corrected.stderr',4)]:
        log = read(name).decode()
        assert 'Ran '+str(count)+' tests in ' in log and '\nOK\n' in log
    duplicate = record('duplicate-observer-run/identical-product-and-original-workflow.json')
    assert duplicate['duplicate_run'] == 46238431843 and duplicate['retained_original_run'] == 46235499184
    assert duplicate['diff_exit_code'] == 0
    assert record('duplicate-observer-run/final-run.json')['conclusion'] == 'cancelled'
print('I verified all542 retained files and the tested projection-width component. I did not execute qualification or accept the remaining corpus or release.')
