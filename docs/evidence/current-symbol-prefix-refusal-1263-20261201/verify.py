"""I verify a retained diagnostic and unintegrated proposal without executing products."""
from pathlib import Path
import gzip,hashlib,json,re
p=Path(__file__).resolve().parent
raw=lambda n:gzip.decompress((p/n).read_bytes()) if n.endswith('.gz') else (p/n).read_bytes()
read=lambda n:json.loads(raw(n))
sha=lambda b:hashlib.sha256(b).hexdigest()
module=raw('c-producer.nvm.gz');assert len(module)==814560 and sha(module)=='a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8'
baseline=read('translation-result.json');candidate=read('candidate-result.json');assert baseline['exit_code']==1 and baseline['prior_output_preserved'] and not baseline['timed_out']
assert b'string to optional at nodes 791584/732546' in raw('translation.stderr')
assert candidate['exit_code']==0 and not candidate['candidate_integrated'] and not candidate['runtime_guard_safety_established']
assert baseline['qualification'] is candidate['qualification'] is False
assert baseline['source_inputs']==882 and baseline['retained_link_inputs']==43 and baseline['guard_equal']
assert len(read('sources.json.gz'))==882 and len(read('link-inputs-before.json.gz'))==43
source=raw('candidate/nvm2c.c.gz');original=raw('original-nvm2c.c.gz')
assert sha(source)==candidate['candidate_source_sha256'] and sha(original)==candidate['original_source_sha256']
replacement=b'{ /* I isolate this checked key use from later producer widening. */'
assert source.count(replacement)==1
assert source.replace(replacement,b'if (key.kind == NVM2C_VK_VALUE || key.kind == NVM2C_VK_UNK) {',1)==original
output=raw('candidate-output.c.gz');assert len(output)==candidate['output_bytes']==11418605 and sha(output)==candidate['output_sha256']
proof=read('focused-source-proof.json');focused=raw('focused-emitted-prefix.c.gz')
assert sha(output)==proof['generated_c_sha256'] and proof['function_bodies_verbatim']
prefix=output[:proof['runtime_prefix_bytes']];assert sha(prefix)==proof['runtime_prefix_sha256'] and focused.startswith(prefix)
for row in proof['functions']:
    offset=sum(len(s) for s in output.splitlines(keepends=True)[:row['start_line']-1]);body=output[offset:offset+row['bytes']]
    assert sha(body)==row['sha256'] and body in focused
control=read('emitted-key-focused-result.json');assert [r['exit_code'] for r in control['commands']]==[0,0,0,-6,-6]
assert not control['full_module_compilation'] and not control['vm_comparison']
for row in control['commands']:assert not row['timeout']
assert '-fsanitize=address,undefined' in control['commands'][0]['argv']
for name in ('absent','wrong-tag'):
    err=raw('focused-'+name+'.stderr');assert b'nvalue_require_string' in err and b'AddressSanitizer' not in err and b'runtime error:' not in err
assert raw('graph-control-san.stderr')==b''
for line in ('checked=0 bad_kind=0 nested=0 ok=0','checked=1 bad_kind=0 nested=0 ok=1','checked=1 bad_kind=1 nested=0 ok=0','checked=1 bad_kind=0 nested=1 ok=0'):assert line.encode() in raw('graph-control-san.stdout')
scalar=read('scalar-controls-result.json');assert len(scalar['cases'])==8 and len(scalar['commands'])==26
for case in scalar['cases']:
    name=case['case'];assert sha(raw('scalar-controls/'+name+'.nvm.gz'))==case['module_sha256']
    a=raw('scalar-controls/'+name+'-baseline.c.gz');b=raw('scalar-controls/'+name+'-candidate.c.gz')
    assert a==b
    if case.get('both_translate'):assert sha(a)==case['c_sha256']
    else:assert case['both_refuse'] and case['both_prior_outputs_preserved'] and a==b'I retain my prior output.\n'
for name in ('native-diagnostic-result.json','emitted-key-guard-result.json'):
    result=read(name);assert result['qualification'] is False
    assert result['commands'][0]['timeout'] and result['commands'][0]['exit_code']==-9 and result['commands'][0]['limit']==60
original_result=read('original-qualification-result.json.gz');assert len(original_result['commands'])==5 and original_result['commands'][-1]['exit']==1
assert read('original-selection.json')['full_19000_archive_reverified'] is False
images=read('private-images.json');assert images['nvm2c']['sha256']==baseline['image_sha256'] and images['candidate/nvm2c']['sha256']==candidate['candidate_binary_sha256']
assert all(r['elf_machine']==183 for r in images.values())
assert images['emitted-key-focused']['asan_marker'] and images['graph-control-san']['asan_marker']
print(json.dumps({'verified':True,'original_refusal':True,'private_translation_pass':True,'focused_san_cases':4,'scalar_cases':8,'qualification':False,'candidate_integrated':False}))
