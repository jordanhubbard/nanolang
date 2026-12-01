from pathlib import Path,PurePosixPath
import zipfile,json,hashlib,struct,sys
q=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest();save=lambda name,a:(q/name).write_text(json.dumps(a,indent=2)+'\n')
a=json.loads((q/'artifacts.json').read_text())['artifacts'];assert len(a)==1;a=a[0]
assert a['id']==15447508806 and a['workflow_run']['head_sha']=='fcb770be9168f8be64791aebdfa4290b3947e513'
assert a['size_in_bytes']==(q/'observer.zip').stat().st_size==82666975
assert a['digest']=='sha256:'+sha((q/'observer.zip').read_bytes())=='sha256:a6d90cd9100a54b22bebb8ddb849f1f39d43d364b96313582fbfd27d77451d87'
job=json.loads((q/'job.json').read_text());assert job['id']==142359839855 and job['conclusion']=='failure' and job['head_sha']==a['workflow_run']['head_sha']
with zipfile.ZipFile(q/'observer.zip') as z:
 infos=z.infolist();assert len({i.filename for i in infos})==len(infos)
 members={}
 for i in infos:
  p=PurePosixPath(i.filename);assert not p.is_absolute() and '..' not in p.parts
  data=z.read(i);members[i.filename]={'bytes':len(data),'sha256':sha(data)}
 def data(name):return z.read(name)
 def load(name):return json.loads(data(name))
 before=load('baseline-identities.json');assert before==load('reference-identities-after.json')
 observed=load('observed-before.json');assert observed==load('observed-after.json')
 assert load('host-libraries-before.json')==load('host-libraries-after.json')
 sources=load('instrumented-identities.json');expected={'src/env.c':'36e3421e15d0719a3b5b6ff2b853bf892f010268f919f6223a6cfc6a951e0113','src/main.c':'794d470730c162e5c08ac87865d1133ec7838d4c659f9e4e20b4d60809d21cd1'};assert sources['observed']==expected
 root='/Users/runner/work/nanolang/nanolang/'
 expected_map=dict(before)
 for name,h in expected.items():
  assert sha(data('observation-sources/'+name))==h
  expected_map[root+name]=h
 expected_map[root+'bin/nanoc_c']=sha(data('nanoc_c-observed'));assert observed==expected_map
 assert sha(data('original-reference/nanoc_c-reference'))==before[root+'bin/nanoc_c']
 build=load('build.json')
 for name,member in [('bin/nanoc_c','nanoc_c-observed'),('obj/env.o','env.o'),('obj/main.o','main.o')]:
  b=data(member);assert sha(b)==build['images'][name]
  assert b[:4]==b'\xcf\xfa\xed\xfe' and struct.unpack_from('<I',b,4)[0]==0x100000c
 b=data('original-reference/nanoc_c-reference');assert b[:4]==b'\xcf\xfa\xed\xfe' and struct.unpack_from('<I',b,4)[0]==0x100000c
 assert sha(data('original-artifact.zip'))=='29523ab0194f9c6e3f9d4775e2949eb0a993a2dc368f3ea900d42908c07550af'
 guard=load('product-tree-guard.json');assert guard['baseline']=='4b0d1daf6a387ce8bfb1dd855e648ec0cf4f2e29' and guard['observer']==job['head_sha']
 results={};phases={}
 for label in ['original-reference','final-only-observed']:
  result=load(label+'/result.json');rows=load(label+'/phases.json')
  assert result['exit_code']==1 and result['terminal'] and result['shadow_seconds']==10 and result['command_timeout_seconds']==300 and not result['module_build_evidence_trace'] and not result['per_shadow_trace']
  status=next(r for r in rows if r['phase']=='supervisor-status');assert status['reaped'] and status['parent_timeout'] and not status['completed'] and not status['clock_failure'] and status['deadline_seconds']==10
  assert all(r.get('clock_ok') for r in rows)
  b=data('original-reference/nanoc_c-reference' if label=='original-reference' else 'nanoc_c-observed');assert result['image_sha256']==sha(b)
  start=status['parent_start_seconds']+status['parent_start_nanoseconds']/1e9
  timings=[dict(r,parent_elapsed_seconds=r['monotonic_seconds']+r['monotonic_nanoseconds']/1e9-start) for r in rows]
  results[label]=result;phases[label]=timings
  (q/label).mkdir(exist_ok=True)
  for name in ['result.json','phases.json','compiler.stderr']:(q/label/name).write_bytes(data(label+'/'+name))
 assert results['original-reference']['original_test_make_exports']==results['final-only-observed']['original_test_make_exports']
 final=phases['final-only-observed'];assert any(r['phase']=='cleanup-array-registry-start' and r['value']==262144 for r in final)
 assert not any(r['phase']=='cleanup-journal-start' for r in final)
 assert load('final-only-observed/journal-census.json')==[]
 assert not results['final-only-observed']['journal_census_complete']
 assert not any(r['phase']=='cleanup-end' for r in final)
 for name in ['build.json','baseline-identities.json','reference-identities-after.json','observed-before.json','observed-after.json','host-libraries-before.json','host-libraries-after.json','original-test-environment.json','final-only-instrumentation-proof.json','product-tree-guard.json','instrumented-identities.json']:(q/name).write_bytes(data(name))
 save('all-members.json',members);save('phase-readback.json',phases)
 save('verified-readback.json',{'qualification':False,'run':46564469056,'job':job['id'],'observer':job['head_sha'],'artifact':a['id'],'bytes':a['size_in_bytes'],'sha256':a['digest'][7:],'members':len(members),'all_outer_members_SHA_CRC_verified':True,'original_artifact_exact_digest_verified':True,'actual_ARM64_images_objects_verified':4,'all_strict_before_after_guards_match':True,'guard_paths':len(before),'changed_sources_exact_pins_verified':True,'reference_exit':1,'observed_exit':1,'complete_release_gate':False,'phases':phases})
 print(json.dumps({'members':len(members),'results':results,'final_phases':final},indent=2))
