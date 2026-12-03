"""I read complete qualification ZIPs without executing retained programs."""
import ast, hashlib, json, subprocess, sys, zipfile
from pathlib import Path
HEAD = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'
BASE = 'c01f192b35ae33a84182469234cd248a7cbfcc11'
root = Path('/home/jkh/.worktrees/nanolang/private-value-copy-1298-20261203')
base = Path(__file__).parent/'private-run-47171691604'
api = json.loads(subprocess.check_output(['gh','api','repos/jordanhubbard/nanolang/actions/runs/47171691604/artifacts']))
roles = ['baseline','candidate','disabled']
expected_names = {'obj/test_private_value_copy','obj/test_env_record_storage','tests/test_eval'}
all_rows = []
for a in api['artifacts']:
    if not a['name'].startswith('private-value-copy-'): continue
    path = base/(str(a['id'])+'.zip')
    if not path.exists() or path.stat().st_size != a['size_in_bytes']: continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert 'sha256:'+digest == a['digest']
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        def read(n): return json.loads(z.read(n))
        result = read('result.json'); san = result['profile']=='san'
        assert result['head']==HEAD and result['baseline']==BASE and result['release_accepted'] is False
        assert result['original_shadow_seconds']==10 and result['original_factory_seconds']==300
        boundary = read('driver-boundary.json')
        assert boundary['original_assert_count']==boundary['applied_assert_count']==23
        assert boundary['template_sha256']=='12c976ce78711c31e1a0f7f766f7cd90b6fa9247a930b0b5d4a3952973bba272'
        assert hashlib.sha256(z.read('applied-paired-driver.py')).hexdigest()==boundary['applied_sha256']
        before = read('sources-before.json'); assert before==read('sources-after.json') and set(before)==set(roles)
        tools = read('selected-tools-before.json'); assert read('selected-tools-after.json')=={n:v['sha256'] for n,v in tools.items()}
        for n,v in tools.items(): assert hashlib.sha256(z.read('selected-tools/'+n)).hexdigest()==v['sha256']
        commands = read('commands.json'); assert len(commands)==9
        assert [(x['role'],x['phase']) for x in commands]==[(r,p) for r in roles for p in ['build-control','control','original-components']]
        for c in commands:
            assert c['terminal'] and c['exit_code']==0 and not c.get('timed_out')
            assert c['timeout_seconds']==(60 if c['phase']=='control' else 600)
            if c['phase']=='original-components': assert c['argv'][-24:]==result['original_component_targets']
            if san and c['phase']!='control': assert '-fsanitize=address,undefined' in ' '.join(c['argv']) and '-fno-sanitize-recover=all' in ' '.join(c['argv'])
        images = read('images.json'); count=0
        for role,outcome in zip(roles,result['outcomes']):
            enabled=int(role=='candidate')
            expected=[dict(raw_flag_cases=16,value_copy_calls=16*enabled),dict(managed_alias_export_cases=1,value_copy_calls=enabled),dict(public_zero_large_carrier_cases=5,value_copy_calls=0),dict(nested_fallback_cases=2,outer_copy_calls=enabled,inner_copy_calls=enabled),dict(protected_value_spans=16,value_copy_calls=16*enabled),dict(heap_exact_spans=16,value_copy_calls=16*enabled),dict(private_value_copy=enabled)]
            assert outcome==dict(role=role,rows=expected,control_passed=True)
            main = read(role+'-original-images.json'); assert set(main)==expected_names
            for n,v in main.items():
                retained=v['retained'].split('/.test_output/private-value-copy/',1)[1]
                raw=z.read(retained); assert raw[:6]==b'\x7fELF\x02\x01'
                assert len(raw)==v['bytes'] and hashlib.sha256(raw).hexdigest()==v['sha256']
                symbols=z.read(retained+'.nm'); assert (b'__asan_init' in symbols)==san and v['asan_symbol']==san
                if san: assert b'__ubsan_' in symbols
                if n=='tests/test_eval':
                    capture=read('eval-images/'+role+'/capture.json'); assert v['captured_before_execution'] is True and capture['captured_before_execution'] is True and capture['sha256']==v['sha256']
                count+=1
            for name,key in [('test_private_value_copy','sha256'),('env.o','env_object_sha256'),('test_env_record_storage','original_storage_control_sha256')]:
                raw=z.read('images/'+role+'/'+name); assert hashlib.sha256(raw).hexdigest()==images[role][key] and raw[:4]==b'\x7fELF'
            if san: assert b'use-after-poison' in z.read(role+'-expected-poison.stderr')
        all_rows.append(dict(id=a['id'],name=a['name'],sha256=digest,bytes=path.stat().st_size,members=len(z.namelist()),commands=len(commands),source_hash_comparisons=sum(map(len,before.values())),declared_image_checks=count,env_objects=3,all_roles_passed=True,release_accepted=False))
assert all_rows
(base/'independent-readback.json').write_text(json.dumps(all_rows,indent=2)+'\n')
print(json.dumps(all_rows))
