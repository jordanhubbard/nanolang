#!/usr/bin/env python3
"""I inspect retained observations without executing a native product."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path
import subprocess
import tarfile

PIN = '35123f4863c3aa6effd76d886f7c9b7885b4491710fd55cbc26e6c3d54be1156'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def verify(capsule, repo, current=False):
    raw = (capsule/'manifest.json').read_bytes()
    assert sha(raw) == PIN, 'I refuse a changed manifest.'
    m = json.loads(raw)
    chunks = []
    for part in m['archive']['parts']:
        raw = (capsule/part['path']).read_bytes()
        assert len(raw) == part['bytes'] and sha(raw) == part['sha256'], 'I refuse a changed archive part.'
        chunks.append(raw)
    packed = b''.join(chunks)
    assert len(packed) == m['archive']['bytes'] and sha(packed) == m['archive']['sha256']
    chunks.clear()
    data, found = {}, set()
    with tarfile.open(fileobj=io.BytesIO(packed), mode='r|gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in m['files'] and member.name not in found
            found.add(member.name)
            expected = m['files'][member.name]
            assert member.size == expected['bytes']
            stream = tar.extractfile(member)
            if member.name.startswith('images/'):
                digest, size, head, tail = hashlib.sha256(), 0, b'', b''
                asan = ubsan = False
                while chunk := stream.read(1024*1024):
                    digest.update(chunk); size += len(chunk)
                    if not head: head = chunk[:64]
                    joined = tail+chunk
                    asan |= b'__asan_init' in joined
                    ubsan |= b'__ubsan_handle_' in joined
                    tail = joined[-64:]
                assert size == expected['bytes'] and digest.hexdigest() == expected['sha256']
                assert head[:6] == b'\x7fELF\x02\x01' and int.from_bytes(head[18:20], 'little') == 183
                assert asan == ubsan == m['images'][member.name]['sanitized']
            else:
                raw = stream.read(); assert sha(raw) == expected['sha256']
                data[member.name] = raw
    assert found == set(m['files']) and len(m['images']) == 9
    read = lambda name: json.loads(data['observations/'+name])
    text = lambda name: data['observations/'+name].decode()
    cases=['identifier','nested','call','repeat','error']
    leaks={'identifier':(197,2),'nested':(647,7),'call':(423,4),'repeat':(25216,256),'error':(197,2)}
    for case,(size,count) in leaks.items():
        stem='baseline/'+case
        assert read(stem+'/result.json')['exit'] == 1
        assert f'{size} byte(s) leaked in {count} allocation(s)' in text(stem+'/stderr')
        assert json.loads(text(stem+'/stdout')) == {'case':'spread-'+case,'iterations':128 if case=='repeat' else 1,'rejected':case=='error'}
    for stage in ['baseline','fixed-spread','refusal-fixed-spread','original-regressions','prior-parser']:
        assert read(stage+'/source-before.json') == read(stage+'/source-after.json')
    assert read('original-regressions-refusal-fixed/source-before.json') == read('original-regressions-refusal-fixed/terminal-source-after.json')
    assert read('original-regressions-refusal-fixed/normal-parser/result.json')['exit'] == 2
    assert "undefined reference to `__asan" in text('original-regressions-refusal-fixed/normal-parser/stderr')
    assert 'Running parser unit tests...' not in text('original-regressions-refusal-fixed/normal-parser/stdout')
    assert read('isolated-original-final/normal-evaluator/result.json')['exit'] == 2
    assert 'FAILED: ffi_loader_open("eval_abi", "obj/test_interpreter_ffi_native.so")' in text('isolated-original-final/normal-evaluator/stdout')
    for profile in ['normal','san']:
        for case in cases:
            stem='refusal-fixed-spread/'+profile+'-'+case
            assert read(stem+'/result.json')['exit'] == 0
            stderr=text(stem+'/stderr')
            assert 'Sanitizer' not in stderr and 'runtime error:' not in stderr
            if case=='error':assert "Expected '}' after struct literal fields" in stderr
            else:assert not stderr
            assert json.loads(text(stem+'/stdout')) == {'case':'spread-'+case,'iterations':128 if case=='repeat' else 1,'rejected':case=='error'}
        stage='isolated-original-admitted'
        before=read(stage+'/'+profile+'-source-before.json')
        assert before == read(stage+'/'+profile+'-source-after.json')
        assert before == json.loads(data['controllers/'+profile+'-snapshot-source.json'])
        stem=stage+'/'+profile+'-parser'
        result=read(stem+'/result.json');assert result['exit'] == 0
        assert 'test-parser' == result['argv'][-1]
        assert any(arg.startswith('BIN_DIR=') for arg in result['argv'])
        assert any(arg.startswith('SENTINEL_STAGE1=') for arg in result['argv'])
        assert '✓ Stage 1 complete (C reference binaries)' in text(stem+'/stdout')
        assert '✓ All parser tests passed!' in text(stem+'/stdout')
        stem=stage+'/'+profile+'-focused';assert read(stem+'/result.json')['exit'] == 0
        rows=[json.loads(x) for x in text(stem+'/stdout').splitlines() if x.startswith('{"case":')]
        assert len(rows)==21 and all(r['actual_reclaims']==r['expected_reclaims'] for r in rows)
        assert 'I retire all 512 displayed STRING results' in text(stem+'/stdout')
        for kind,selected in [
            ('review',['container','pending','completed','foreign-child','cross-environment','post-scope-return','post-scope-argument']),
            ('entry',['repl-return','repl-argument','program-argument','reentrant-repl-same','reentrant-repl-cross','reentrant-program-same','reentrant-program-cross'])]:
            for case in selected:
                stem=stage+'/'+profile+'-'+kind+'-'+case
                assert read(stem+'/result.json')['exit']==0 and not text(stem+'/stderr')
        counts={'scalar':1,'string':1,'record':1,'nested-record':1,'first-element':0,'map-normal':5,'map-escape':4,'filter-normal':5,'filter-escape':3,'reduce-normal':4,'reduce-escape':3}
        for case,count in counts.items():
            stem=stage+'/'+profile+'-partial-'+case;assert read(stem+'/result.json')['exit']==0
            row=json.loads(text(stem+'/stdout'));assert row['expected_reclaims']==row['actual_reclaims']==count
            assert 'Sanitizer' not in text(stem+'/stderr')
        ffi=json.loads(data['controllers/'+profile+'-ffi-admission.json'])
        assert ffi['sha256']==m['files']['images/ffi-fixture-'+profile]['sha256']
        assert ffi['asan']==ffi['ubsan']==(profile=='san')
        assert '/'+profile+'-isolated-source/obj/test_interpreter_ffi_native.so' in ffi['fixture_path']
    for stage,stem in [('prior-parser','parser'),('original-regressions','san-parser')]:
        assert read(stage+'/'+stem+'/result.json')['exit']==2
        assert '560 byte(s) leaked in 6 allocation(s)' in text(stage+'/'+stem+'/stderr')
    assert read('isolated-original-admitted/normal-effects/result.json')['exit']==0
    assert read('isolated-original-admitted/normal-evaluator/result.json')['exit']==0
    for label,size,count in [('effects',2826,83),('evaluator',5548,147)]:
        stem='isolated-original-admitted/san-'+label;assert read(stem+'/result.json')['exit']==2
        assert f'{size} byte(s) leaked in {count} allocation(s)' in text(stem+'/stderr')
    for name in ['claude-review.json','claude-refusal-review.json']:
        r=json.loads(data['controllers/'+name]);assert not r['is_error'] and r['session_id']=='21ff0004-af55-44ea-8c62-9395abfbd0ab'
    def git_sources(sources,base,overlay=False):
        names=[n for n in sources if n.startswith('src/') and not (overlay and n=='src/parser.c')]
        blobs=io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],cwd=repo,input=''.join(base+':'+n+'\n' for n in names).encode()))
        for name in names:
            _,kind,size=blobs.readline().decode().split();assert kind=='blob'
            raw=blobs.read(int(size));assert blobs.read(1)==b'\n' and sha(raw)==sources[name],name
        assert not blobs.read()
    git_sources(read('baseline/source-before.json'),m['base'])
    git_sources(read('prior-parser/source-before.json'),m['prior'])
    latest=read('refusal-fixed-spread/source-before.json');git_sources(latest,m['base'],True)
    assert sha(data['controllers/parser-before.c'])==read('baseline/source-before.json')['src/parser.c']
    assert sha(data['controllers/parser-spread-fixed.c'])==read('original-regressions/source-before.json')['src/parser.c']
    for profile in ['normal','san']:
        before=read('isolated-original-admitted/'+profile+'-source-before.json');git_sources(before,m['base'],True)
        assert before['src/parser.c']==latest['src/parser.c']
        for name in ['tests/test_parser.c','tests/test_eval.c','tests/test_eval_effect_metadata_ownership.c']:
            raw=subprocess.check_output(['git','cat-file','blob',m['base']+':'+name],cwd=repo);assert sha(raw)==before[name]
    for name,raw in data.items():
        if name.startswith('source/'):
            path=name.removeprefix('source/');assert sha(raw)==latest[path]
            if current:assert sha((repo/path).read_bytes())==latest[path],path
    assert not m['whole_issue_accepted'] and not m['whole_release_accepted']
    return {'retained_capture_verified':True,'images':9,'spread_controls_per_profile':5,
            'full_original_parser_normal_and_SAN_passed':True,'prior_parser_leak_bytes':560,
            'current_evaluator_SAN_leak_bytes':5548,'current_effects_SAN_leak_bytes':2826,
            'full_evaluator_SAN_passed':False,'whole_issue_accepted':False,'whole_release_accepted':False}



if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--capsule',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--check-current',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.capsule,a.repo,a.check_current),indent=2))
