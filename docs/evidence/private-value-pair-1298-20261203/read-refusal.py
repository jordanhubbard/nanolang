"""I preserve my measured refusal without claiming a paired speedup."""
import hashlib,json,zipfile
from pathlib import Path
base=Path(__file__).parent/'pair-run-47176721453'
receipt=json.loads((base/'receipt.json').read_text());archive=Path(receipt['raw_zip'])
assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    def read(name):return json.loads(z.read(name))
    state=read('result.json');assert state['terminal'] and not state['comparison_complete'] and state['samples']==[]
    assert state['product']=='08e38a2a83a6981ababd0f587c5d19676a07e0c6' and state['observer']=='360f83ecb33d946668f9d1916e7b2a0b5aa2c4b3'
    assert all(state[n] for n in ['sources_match','tools_match','images_match']) and state['guard_errors']==[]
    assert not any(state[n] for n in ['measured_benefit_accepted','adopted','release_accepted'])
    before=read('sources-before.json');assert before==read('sources-after.json') and before['enabled']==before['disabled']
    tools=read('tools-before.json');assert tools==read('tools-after.json')
    for name,row in tools.items():assert hashlib.sha256(z.read('selected-tools/'+name)).hexdigest()==row['sha256']
    images=read('images-before.json');assert images==read('images-after.json') and len(images)==4
    for path,digest in images.items():
        role='disabled' if '/private-pair-disabled/' in path else 'enabled'
        name='images/'+role+'/'+Path(path).name;raw=z.read(name)
        assert raw[:8]==bytes.fromhex('cffaedfe0c000001') and hashlib.sha256(raw).hexdigest()==digest
        assert b'__asan_init' not in z.read(name+'.nm')
    commands=state['commands'];assert len(commands)==5
    assert [c['label'] for c in commands]==['enabled-build','enabled-mode','disabled-build','disabled-mode','factory-0-enabled']
    assert [c['timeout_seconds'] for c in commands]==[600,60,600,60,300]
    assert [c['exit_code'] for c in commands]==[0,0,0,0,1]
    assert all(c['terminal'] and not c.get('timed_out') for c in commands)
    for role in ['enabled','disabled']:
        enabled=int(role=='enabled');rows=[json.loads(line) for line in z.read(role+'-mode.stdout').decode().splitlines() if line.startswith('{')]
        expected=[dict(raw_flag_cases=16,value_copy_calls=16*enabled),dict(managed_alias_export_cases=1,value_copy_calls=enabled),dict(public_zero_large_carrier_cases=5,value_copy_calls=0),dict(nested_fallback_cases=2,outer_copy_calls=enabled,inner_copy_calls=enabled),dict(protected_value_spans=16,value_copy_calls=16*enabled),dict(heap_exact_spans=16,value_copy_calls=16*enabled),dict(private_value_copy=enabled)]
        assert rows==expected
        env=read(role+'-environment.json');assert env['NANO_BUILD_CACHE']==commands[0 if role=='enabled' else 2]['cwd']+'/obj/module_cache'
        lines=z.read(role+'-build.stdout').decode().splitlines()
        selected=[line for line in lines if ' -c src/env.c ' in line or ' tests/test_private_value_copy.c ' in line]
        assert len(selected)==2
        assert all(('-DNANO_DISABLE_PRIVATE_VALUE_COPY' in line)==(role=='disabled') for line in selected)
    stderr=z.read('factory-0-enabled.stderr');assert stderr.endswith(b'I stopped shadow execution after 10 seconds.\nShadow tests failed\n')
    assert z.read('factory-0-enabled.stdout')==b''
    assert state['failure']['label']=='factory-0-enabled'
    summary=dict(**receipt,source_hash_comparisons=sum(map(len,before.values())),guarded_native_images=4,tool_hash_checks=len(tools),commands=5,successful_build_and_mode_commands=4,attempted_factory_commands=1,successful_factory_samples=0,stopped_at_first_refusal=True,command_elapsed_seconds=commands[-1]['elapsed_seconds'],command_timed_out=False,shadow_deadline_seconds=10,source_tool_image_guards_match=True,actual_enabled_disabled_modes_verified=True,reason='I stop supervised shadow execution after10 seconds; I do not have a paired timing result.')
(base/'independent-readback.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
