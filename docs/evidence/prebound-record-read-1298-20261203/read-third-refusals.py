"""I verify complete third-attempt refusal packets without accepting the candidate."""
import argparse,hashlib,json,subprocess,zipfile,shlex
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--packets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
HEAD='3627caf3ac3bd78c6037182f2c32b1b3b5be7444';BASE='92311175f86b78a3c20f1a53af992f15e09556fb';RUN=47226755624
sha=lambda b:hashlib.sha256(b).hexdigest();load=lambda n:json.loads((a.packets/n).read_text())
run=load('run-terminal.json');jobs=load('jobs-terminal.json')['jobs'];metadata=load('artifacts-terminal.json')['artifacts']
assert run['id']==RUN and run['head_sha']==HEAD and run['run_attempt']==1 and run['status']=='completed' and run['conclusion']=='failure'
assert len(jobs)==6 and all(j['head_sha']==HEAD and j['run_id']==RUN and j['run_attempt']==1 and j['status']=='completed' and j['conclusion']=='failure' for j in jobs)
profiles={('ubuntu-latest','gcc','san'):144682961706,('ubuntu-latest','gcc','normal'):144682961135,('ubuntu-latest','clang','san'):144682961648,('ubuntu-latest','clang','normal'):144682962050,('xcode-27','cc','normal'):144682961610,('xcode-27','llvm','san'):144682961684}
trees={}
for rev in [BASE,HEAD]:
 rows=subprocess.check_output(['git','ls-tree','-rz',rev]).split(b'\0');trees[rev]={row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].decode().split()[2] for row in rows if row}
blob_reader=subprocess.Popen(['git','cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE);blobs={}
def blob(oid):
 if oid not in blobs:
  blob_reader.stdin.write((oid+'\n').encode());blob_reader.stdin.flush();header=blob_reader.stdout.readline().decode().split();assert header[:2]==[oid,'blob'];size=int(header[2]);body=blob_reader.stdout.read(size);assert len(body)==size and blob_reader.stdout.read(1)==b'\n';blobs[oid]=(size,sha(body))
 return blobs[oid]
reports=[];comparisons=0
try:
 for (os_name,compiler,profile),jid in profiles.items():
  job=next(j for j in jobs if j['id']==jid);meta=next(m for m in metadata if m['name']==f'prebound-record-read-{os_name}-{compiler}-{profile}-{HEAD}')
  assert meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD and not meta['expired']
  archive=a.packets/(str(meta['id'])+'.zip');raw=archive.read_bytes();assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None;names=z.namelist();assert len(names)==len(set(names));assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
   stored=load(str(meta['id'])+'-members.json');assert set(stored)==set(names)
   for n in names:body=z.read(n);assert stored[n]=={'bytes':len(body),'sha256':sha(body)}
   declared=json.loads(z.read('artifacts.json'));assert set(declared)==set(names)-{'artifacts.json'}
   for n,row in declared.items():body=z.read(n);assert row=={'size':len(body),'sha256':sha(body)}
   boundary=json.loads(z.read('source-boundary.json'));assert boundary['baseline']==BASE and boundary['candidate']==HEAD
   changed=sorted(n for n in trees[BASE].keys()|trees[HEAD].keys() if trees[BASE].get(n)!=trees[HEAD].get(n));assert boundary['changed']==changed
   sources=json.loads(z.read('sources-before.json'));assert set(sources)=={'baseline','candidate','disabled'}
   for role,values in sources.items():
    rev=BASE if role=='baseline' else HEAD
    for name,row in values.items():
     overlay=name in ['tests/test_prebound_record_read.c','tests/test_prebound_record_product.c']
     oid=trees[HEAD if overlay else rev][name]
     if 'git_blob' in row:assert row['git_blob']==oid
     size,digest=blob(oid);assert row['size']==size and row['sha256']==digest;(comparisons:=comparisons+1)
   result=json.loads(z.read('result.json'));assert result['terminal'] and not result['passed'] and not result['qualification'] and not result['release_accepted']
   report=dict(job=jid,artifact=meta['id'],os=os_name,compiler=compiler,profile=profile,bytes=len(raw),sha256=sha(raw),members=len(names),refusal_verified=True,candidate_runtime_executed=False,accepted_candidate=False,accepted_release=False)
   if os_name=='ubuntu-latest':
    assert result['phase']=='preflight-refusal' and "objects <= files.keys() <= allowed" in result['traceback'] and 'build_bootstrap/schema.stamp' in result['error']
    assert 'commands.json' not in names
    inventory=json.loads(z.read('cold-filesystem-before.json'));assert set(inventory)=={'candidate'}
    expected_files={'cJSON.o','cJSON.d','utf8.o','utf8.d','runtime/module_build_dir.o','runtime/module_build_dir.d','runtime/ffi_loader.o','runtime/ffi_loader.d','test_module_generation_probe','build_bootstrap/schema.stamp'}
    assert inventory['candidate']==dict({name:'file' for name in expected_files},runtime='directory',eval='directory',build_bootstrap='directory')
    report['phase']='schema-marker-allowlist'
   else:
    assert result['product']==HEAD and result['baseline']==BASE and result['profile']==profile and result['error']=="AssertionError('candidate-fixture-build')"
    assert all(result[n] for n in ['sources_match','tools_match','images_match']) and result['guard_errors']==[]
    assert json.loads(z.read('sources-after.json'))==sources
    tools=json.loads(z.read('tools-before.json'));assert tools==json.loads(z.read('tools-after.json'))
    for n,row in tools.items():b=z.read('selected-tools/'+n);assert row['size']==len(b) and row['sha256']==sha(b)
    images=json.loads(z.read('images-before.json'));assert images==json.loads(z.read('images-after.json'))
    for row in images.values():b=z.read(row['retained']);assert sha(b)==row['sha256'] and b[:8]==bytes.fromhex('cffaedfe0c000001')
    commands=json.loads(z.read('commands.json'));assert all(c['terminal'] and not c['timed_out'] for c in commands)
    assert commands[-1]['label']=='candidate-fixture-build' and commands[-1]['exit_code']==2 and commands[-1]['timeout_seconds']==600
    assert all(c['exit_code']==0 for c in commands[:-1] if c['label']!='positive-leak-run')
    assert not any(c['label'].startswith(('candidate-','disabled-','original-')) for c in commands[:-1])
    diagnostic=z.read('candidate-fixture-build.stderr');assert b"unused parameter 'expr'" in diagnostic and b'-Werror' in diagnostic and b'eval_prebound_record_receiver' in diagnostic
    assert z.read('baseline-production-linked-semantic.stderr')==b''
    assert z.read('baseline-production-linked-semantic.stdout').decode().splitlines()[-1]=='I preserve checked record reads and ordinary copies through production eval.o.'
    assert next(c for c in commands if c['label']=='baseline-production-linked-semantic')['exit_code']==0
    flags={}
    for line in z.read('baseline-fixture-build.stdout').decode().splitlines():
     if not line.startswith(result['compiler']+' '):continue
     tokens=shlex.split(line)
     if '-c' in tokens and tokens[tokens.index('-c')+1]=='src/eval.c':flags['production']=tokens[1:tokens.index('-c')]
     if any(name in tokens for name in ['tests/test_prebound_record_read.c','tests/test_prebound_record_product.c']) and '-c' not in tokens:flags[Path(tokens[tokens.index('-o')+1]).name]=tokens[1:tokens.index('-o')]
    assert len(flags)==6
    normalize=lambda values:[v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_INTERPRETER','-DNANO_PREBOUND_DIAGNOSTIC']]
    assert normalize(flags['production'])[-2:]==['-ffp-contract=off','-fno-fast-math']
    assert all(normalize(v)==normalize(flags['production']) for n,v in flags.items() if n!='production')
    report['actual_compile_flags']=flags
    for flavor,total in [('semantic',27),('counts',27),('trace',45),('trace_counts',45)]:
     rows=[json.loads(line) for line in z.read('baseline-fixture-'+flavor+'.stdout').decode().splitlines() if line.startswith('{')];cases=[row for row in rows if 'case' in row];assert len(cases)==total
     assert z.read('baseline-fixture-'+flavor+'.stderr')==b"Error: Cannot access field on non-struct value\nError: Undefined variable or function 'not_declared'\nError: Cannot access field on non-struct value\n"
    if profile=='san':
     leak=z.read('positive-leak-run.stderr');assert result['positive_leak_detected'] and b'LeakSanitizer: detected memory leaks' in leak and b'Direct leak of 1337 byte(s)' in leak
     assert next(c for c in commands if c['label']=='positive-leak-run')['exit_code'] in [1,23,-6]
    report.update(phase='candidate-tracing-off-build',candidate_build_attempted=True,baseline_production_linked_fixture_passed=True,baseline_fixture_flags_match_production=True,baseline_direct_cases=144,source_tool_image_guards_match=True,positive_leak_detected=profile=='san')
   reports.append(report)
finally:
 blob_reader.stdin.close();assert blob_reader.wait(timeout=10)==0
summary=dict(run=RUN,head=HEAD,baseline=BASE,packets=reports,complete_bytes=sum(r['bytes'] for r in reports),source_comparisons=comparisons,unique_git_blobs=len(blobs),all_six_refusals_verified=True,candidate_runtime_executed=False,accepted_candidate=False,accepted_release=False,native_product_execution=False)
a.out.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
