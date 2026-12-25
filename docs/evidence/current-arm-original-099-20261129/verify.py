#!/usr/bin/env python3
"""I verify complete retained ARM qualification bytes without executing products."""
from pathlib import Path
import hashlib,json,zipfile,re,io
b=Path(__file__).resolve().parent
sha=lambda data:hashlib.sha256(data).hexdigest()
raw=(b/'manifest.json').read_bytes()
assert sha(raw)=='4791e7f7dd6e2726f7de2ac1ed5c746e7d2f3343ba947e4e4b797fafed7836ba'
manifest=json.loads(raw)
assert manifest['qualification'] is False and manifest['whole_release'] is False
assert manifest['product']=='099e8db9af1cd5baddecf3b0e531c4a5c837830f'
assert manifest['run']==46235762134 and manifest['job']==141261319231 and manifest['artifact']==15302083638
parts=[]
for row in manifest['parts']:
    data=(b/row['name']).read_bytes()
    assert len(data)==row['bytes'] and sha(data)==row['sha256']
    parts.append(data)
archive=b''.join(parts)
assert len(archive)==manifest['archive']['size'] and sha(archive)==manifest['archive']['sha256']
for name,row in manifest['sidecars'].items():
    data=(b/name).read_bytes()
    assert len(data)==row['bytes'] and sha(data)==row['sha256']
artifact=json.loads((b/'artifact.json').read_text())
assert artifact['id']==15302083638 and artifact['digest']=='sha256:'+sha(archive)
assert artifact['size_in_bytes']==len(archive)
z=zipfile.ZipFile(io.BytesIO(archive))
assert len(z.namelist())==len(set(z.namelist()))==38430
records={}
for info in z.infolist():
    assert not info.is_dir()
    assert not Path(info.filename).is_absolute() and '..' not in Path(info.filename).parts
    h=hashlib.sha256();size=0
    with z.open(info) as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            size+=len(block);h.update(block)
    assert size==info.file_size
    records[info.filename]={'bytes':size,'sha256':h.hexdigest(),'crc32':info.CRC}
assert records==manifest['members']
def read(name):return z.read(name)
def record(name):return json.loads(read(name))
P='099e8db9af1cd5baddecf3b0e531c4a5c837830f'
job=json.loads((b/'job.json').read_text());run=json.loads((b/'run.json').read_text())
assert job['conclusion']=='success' and run['conclusion']=='success'
admission=record('evidence/hosted-admission.json')
assert admission['architecture']=='aarch64' and admission['product_revision']==P
assert admission['observer_revision']==run['head_sha']
assert not admission['local_worker_lease'] and not admission['whole_release']
for name,digest in admission['observer_sources'].items():assert records[name]['sha256']==digest
retained=record('evidence/guarded-inputs.json')
for row in retained:assert records[row['retained']]['sha256']==row['sha256']
guarded={row['original']:row['retained']for row in retained}
boot=record('evidence/native/original/bootstrap-receipt.json')
assert len(boot['steps'])==17 and all(r['exit_code']==0 for r in boot['steps'])
assert boot['stage_timeout_seconds']==1800 and boot['shadow_timeout_seconds']==30
assert boot['raw_stage1_stage2_equal'] and boot['phase']=='stage2'
for name,digest in boot['sources'].items():assert records[guarded['product/'+name]]['sha256']==digest
for name,digest in boot['artifacts'].items():assert records['product/bin/'+name]['sha256']==digest
for name,digest in boot['hosts'].items():
    assert records[guarded[name]]['sha256']==digest
    image=read(guarded[name])
    assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==183
for row in boot['steps']:
    name='product/'+str(Path(row['log']).relative_to(boot['root']))
    assert records[name]['sha256']==row['log_sha256']
raw=[read('product/bin/nanoc_stage'+n+'.nvm')for n in ['1','2']]
assert raw[0]==raw[1]
for name in ['nanoc_stage1','nanoc_stage2','nanoc']:
    image=read('product/bin/'+name)
    assert image[:6]==b'\x7fELF\x02\x01' and int.from_bytes(image[18:20],'little')==183
assert read('product/bin/nanoc')==read('product/bin/nanoc_stage2')
for name in ['shape-flow-controls','original-shapes','bootstrap','native-suites','line-regression']:
    result=record('evidence/native/original/'+name+'/result.json')
    assert result['source_head']==P and result['exit']==0 and not result['command_timeout']
    assert result['guards_match'] and result['before']==result['after']
text=read('evidence/native/original/native-suites/stderr').decode()
counts=re.findall(r'^Ran (\d+) tests in ([0-9.]+)s',text,re.M)
assert [n for n,_ in counts]==['36','12'] and text.count('\nOK\n')==2 and 'skipped=' not in text
consumer_log=read('evidence/consumer-controller.stderr').decode()
assert re.findall(r'^Ran (\d+) tests in ([0-9.]+)s',consumer_log,re.M)==[('20','2383.675')]
assert consumer_log.endswith('\nOK\n') and 'skipped=' not in consumer_log
policy_log=read('evidence/observer-controls.stderr').decode()
assert 'Ran 5 tests in 0.211s' in policy_log and policy_log.endswith('\nOK\n')
q=record('evidence/consumers/retained-callables-result.json')
assert q['source_head']==P and q['observer_revision']==run['head_sha'] and q['hosted_arm_architecture']=='aarch64'
assert q['terminal'] and q['functional_gate_passed'] and q['all_guards_match'] and q['qualified_guards_match']
assert q['prerequisite_current_stage2'] and not q['prerequisite_reconstructed'] and not q['whole_release']
assert q['discovered_methods']==q['tests_run']==20
assert len(q['temporary_roots'])==50 and len(set(q['temporary_roots']))==42
assert q['errors']==q['failures']==q['skips']==0
for family in ['source','tools','images']:assert q[family+'_before']==q[family+'_after']
for name,digest in q['source_before'].items():assert records[guarded['consumers/'+name]]['sha256']==digest
for family in ['tools','images']:
    for name,digest in q[family+'_before'].items():assert records[guarded[name]]['sha256']==digest
gate=record('evidence/native/original/line-regression/result.json')
assert q['qualified_sources_after']=={str(Path(boot['root'])/n):h for n,h in gate['after']['sources'].items()}
assert q['qualified_tools_after']==gate['after']['tools_and_witness']
assert q['prerequisite_receipt_sha256']==sha(read('product/bin/nanoc_bootstrap.json'))
assert q['prerequisite_native_sha256']==sha(read('evidence/native/original/line-regression/result.json'))
assert b'bin/nanoc succeeded with bin/nanoc_c removed' in read('evidence/native/original/bootstrap/stdout')
stage2_commands=sum(bool(row['argv']) and row['argv'][0].endswith('/product/bin/nanoc_stage2') for row in q['commands'])
assert stage2_commands > 0
for row in q['commands']:
    assert 'exception' not in row and 'exit' in row
    for name in ['stdout','stderr']:
        stream=row[name]
        path=str(Path(stream['path']).relative_to('/home/runner/work/nanolang/nanolang'))
        assert records[path]['sha256']==stream['sha256']
report={'product':P,'observer':run['head_sha'],'members':len(records),'bytes':sum(row['bytes']for row in records.values()),
        'raw_stage_module_bytes':len(raw[0]),'raw_stage_module_sha256':sha(raw[0]),'hosts':len(boot['hosts']),
        'bootstrap_steps':len(boot['steps']),'native_counts_seconds':[list(row) for row in counts],'consumer_methods':q['tests_run'],
        'actual_stage2_command_count':stage2_commands,'consumer_commands':len(q['commands']),'consumer_seconds':q['seconds'],'skips':0,'whole_release':False}
assert report==json.loads((b/'audit-result.json').read_text())
print('I verify all38430 original ARM files,17 bootstrap steps,36 native/12 emitter/20 consumer methods and11806 commands with original guards and zero skips.')
print('I qualify source099 only; later corpus repairs, Darwin cache, sanitizer, final-candidate and release gates remain required.')
