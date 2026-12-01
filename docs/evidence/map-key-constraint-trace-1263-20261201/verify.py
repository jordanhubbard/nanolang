"""I verify the retained trace and tested boundaries without running products."""
from pathlib import Path
import ast,gzip,hashlib,json,re
p=Path(__file__).resolve().parent
raw=lambda n:gzip.decompress((p/n).read_bytes()) if n.endswith('.gz') else (p/n).read_bytes()
read=lambda n:json.loads(raw(n))
sha=lambda b:hashlib.sha256(b).hexdigest()
result=read('result.json');assert result['expected_original_refusal'] and result['prior_output_preserved'] and not result['metadata_overflow'] and not result['qualification']
assert result['module_sha256']=='a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8'
guard=read('guard.json');assert guard['equal'] and guard['count']==930
assert read('inputs-before.json.gz')==read('inputs-after.json.gz')
constants={}
for node in ast.parse(raw('prepare-observer.py').decode()).body:
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):constants[node.targets[0].id]=node.value.value
observed=raw('nvm2c.c.gz').decode();recovered=observed.replace(constants['prototype'],'',1).replace(constants['new_call'],constants['old_call'],1)
proof=read('source-proof.json');assert sha(observed.encode())==proof['src/nanoisa/nvm2c.c']['observed_sha256'] and sha(recovered.encode())==proof['src/nanoisa/nvm2c.c']['original_sha256']
observed=raw('nvm2c_shape.c.gz').decode();recovered=observed.replace(constants['marker']+'\n'+constants['helper'],constants['marker'],1).replace(constants['new'],constants['old'],1)
assert sha(observed.encode())==proof['src/nanoisa/nvm2c_shape.c']['observed_sha256'] and sha(recovered.encode())==proof['src/nanoisa/nvm2c_shape.c']['original_sha256']
trace=raw('observe.stderr').decode();assert 'pair_source=791584 pair_target=732546 exact=1 alias=0 optional_payload=0 final=0 uses=31 overflow=0' in trace
assert 'function=663 name=tc_global_prefix_begin offset=93 opcode=122 kind=1 operand=732546 operand_root=732546 checked=732546 checked_root=732546 map_key=732552 map_key_root=732546' in trace
assert len(re.findall(r'^I trace key-use ',trace,re.M))==1
runtime=read('runtime-result.json');assert len(runtime['commands'])==128 and len(runtime['cases'])==20 and runtime['images_unchanged'] and not runtime['qualification']
mismatch=[];success=refused=0
for case in runtime['cases']:
    name=case['case'];same=(case['vm_exit']==0)==(case['native_exit']==0);assert same==case['same_acceptance']
    if case['vm_exit']==case['native_exit']==0:success+=1
    elif same:refused+=1
    else:mismatch.append(name);assert case['vm_exit']==0 and case['native_exit']==-6 and case['missing'] and case['operation'] in ('GET','HAS','DELETE')
    if 'module_sha256' not in case:continue
    module=raw('runtime-controls/'+name+'.nvm.gz');assert sha(module)==case['module_sha256']
    a=raw('runtime-controls/'+name+'-baseline.c.gz');b=raw('runtime-controls/'+name+'-candidate.c.gz');assert a==b and sha(a)==case['c_sha256']
    err=raw('runtime-controls/'+name+'-native.stderr.gz');assert b'ERROR: AddressSanitizer' not in err and b'runtime error:' not in err
assert (success,refused,len(mismatch))==(12,2,6)
static=read('static-field-final-result.json');assert len(static['commands'])==20 and len(static['cases'])==2
for case in static['cases']:
    name=case['case'];assert case['vm_positive_passed'] and case['invalid_harness_states_are_not_vm_inputs']
    a=raw('static-field-controls-final/'+name+'-baseline.c.gz');b=raw('static-field-controls-final/'+name+'-candidate.c.gz');assert a==b and sha(a)==case['c_sha256']
    assert [r['exit_code'] for r in case['guarded_static_field_states']]==[0,0,-6,-6]
    for state in ('absent','wrong'):
        err=raw('static-field-controls-final/'+name+'-'+state+'.stderr.gz');assert b'nl_usekey' in err and b'AddressSanitizer' not in err and b'runtime error:' not in err
assert read('static-field-result.json')['commands'][-1]['exit_code']==1
assert read('static-field-corrected-result.json')['commands'][-1]['exit_code']==1
unknown=read('unknown-result.json');assert len(unknown['cases'])==3 and len(unknown['commands'])==9 and not unknown['paths_executed']
for case in unknown['cases']:
    name=case['case'];assert case['baseline_exit']==case['candidate_exit']==0
    assert raw('unknown-controls/'+name+'-baseline.c.gz')==raw('unknown-controls/'+name+'-candidate.c.gz')
vm=read('vm-build-result.json');assert vm['retained_inputs']==162 and vm['new_entry_objects']==3 and vm['input_guard_equal'] and not vm['cold_build']
for row in runtime['commands']+static['commands']:assert not row.get('timeout',False)
assert not read('storage.json')['full_worker_admitted']
print(json.dumps({'verified':True,'traced_hm_key':True,'paired_cases':20,'both_pass':success,'both_refuse':refused,'existing_mismatches':len(mismatch),'static_field_guard_states':8,'unknown_translation_probes':3,'qualification':False}))
