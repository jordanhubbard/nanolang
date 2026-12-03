"""I verify six complete refused controls without accepting qualification."""
import argparse,ast,hashlib,json,struct,subprocess,types,zipfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
for n in ['root','repo','out']:parser.add_argument('--'+n,type=Path,required=True)
a=parser.parse_args();head='33204f3a94a0f621cfb6b08cf876f96fd38be05d';baseline='c01f192b35ae33a84182469234cd248a7cbfcc11'
sha=lambda b:hashlib.sha256(b).hexdigest();load=lambda n:json.loads((a.root/n).read_text());git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
run=load('run.json');jobs=load('jobs.json')['jobs'];metadata=[r for r in load('artifacts.json')['artifacts'] if r['name'].startswith('array-name-filter-')]
assert run['id']==47198434626 and run['head_sha']==head and run['status']=='completed' and run['conclusion']=='failure'
assert len(jobs)==len(metadata)==6
packets=[];source_keys=set()
for meta in metadata:
 assert not meta['expired'] and meta['workflow_run']['id']==run['id'] and meta['workflow_run']['head_sha']==head
 path=a.root/('clang-san.zip' if meta['id']==15769204701 else str(meta['id'])+'.zip');raw=path.read_bytes()
 assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']
 with zipfile.ZipFile(path) as z:
  assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
  assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
  files={n:z.read(n) for n in z.namelist()}
 data=lambda n:json.loads(files[n]);manifest=data('artifacts.json');assert set(manifest)==set(files)-{'artifacts.json'}
 for n,row in manifest.items():assert row==dict(size=len(files[n]),sha256=sha(files[n]))
 result=data('result.json');assert result['product']==head and result['baseline']==baseline and result['terminal'] and not result['passed']
 assert not any(result[n] for n in ['qualification','release_accepted','measured_benefit_accepted','adopted','complete_spawned_tool_or_sdk_closure'])
 assert not data('controller-terminal.json')['passed'] and data('controller-terminal.json')['terminal']
 assert result['guard_errors']==[]
 for kind in ['sources','tools','images']:
  assert result[kind+'_match'] and data(kind+'-before.json')==data(kind+'-after.json')
 sources=data('sources-before.json');assert set(sources)=={'baseline','candidate','disabled'}
 for role,rows in sources.items():
  revision=baseline if role=='baseline' else head
  for name in rows:source_keys.add((head if name=='tests/test_builtin_array_operation_filter.c' else revision,name))
 for name,row in data('tools-before.json').items():assert sha(files['selected-tools/'+name])==row['sha256'] and len(files['selected-tools/'+name])==row['size']
 image_rows=data('images-before.json')
 for original,row in image_rows.items():assert sha(files[row['retained']])==row['sha256']
 profile=meta['name'].removeprefix('array-name-filter-').removesuffix('-'+head)
 os_name,compiler,mode=profile.rsplit('-',2);job,=[j for j in jobs if j['name']=='My array names ('+os_name+', '+compiler+', '+mode+')']
 assert job['head_sha']==head and job['run_id']==run['id'] and job['status']=='completed' and job['conclusion']=='failure'
 direct={}
 for role in ['baseline','candidate','disabled']:
  name=role+'-fixture.stdout'
  if name not in files:continue
  lines=files[name].decode().splitlines();assert len(lines)==2 and lines[1]=='I preserve all six array spellings and canonical pointer boundaries.'
  row=json.loads(lines[0]);assert row==dict(cases=1593387,boundary_cases=12651,registry_names=158,rejected_initials=252,filtered=int(role=='candidate'))
  direct[role]=row
  command,=[r for r in data('commands.json') if r['label']==role+'-fixture'];assert command['timeout_seconds']==60 and command['terminal'] and command['exit_code']==0 and not command['timed_out']
 if mode=='san':
  assert result['positive_leak_detected']
  assert b'LeakSanitizer: detected memory leaks' in files['positive-leak-run.stderr'] and b'Direct leak of 1337 byte(s)' in files['positive-leak-run.stderr']
 if profile=='ubuntu-latest-clang-san':
  assert set(direct)=={'baseline'} and result['error']=='AssertionError()' and '__asan_init' in result['traceback']
  assert 'production-object-controls.json' not in files
 else:
  assert set(direct)=={'baseline','candidate','disabled'} and result['error']=="AssertionError('original-resolution-and-evaluator')"
  assert any(message in files['original-resolution-and-evaluator.stderr'] for message in [b"No rule to make target 'nanoc_c'.  Stop.", b"No rule to make target `nanoc_c'.  Stop."])
  control=data('production-object-controls.json');assert control['baseline_equals_disabled'] and control['candidate_differs'] and control['production_object_sanitizer_symbols_checked']
  assert files['baseline-classifier.bytes']==files['disabled-classifier.bytes']!=files['candidate-classifier.bytes']
  for role in direct:assert sha(files[role+'-classifier.bytes'])==control['function_sha256'][role]
 assert not any(n.startswith('original-alias-priority-') for n in files)
 packets.append(dict(meta=meta,profile=profile,path=str(path),files=files,result=result,direct=direct,job=job['id']))
# I replay every declared source hash against the exact Git blob, caching only bytes shared across packets.
keys=sorted(source_keys);raw=subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=''.join(r+':'+n+'\n' for r,n in keys).encode())
position=0;cache={}
for key in keys:
 end=raw.index(b'\n',position);header=raw[position:end].split();assert len(header)==3 and header[1]==b'blob';size=int(header[2]);body=raw[end+1:end+1+size];position=end+size+2
 assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest()==header[0].decode()
 cache[key]=dict(size=size,sha256=sha(body),git_blob=header[0].decode())
assert position==len(raw)
reports=[];comparisons=0
for packet in packets:
 files=packet['files'];sources=json.loads(files['sources-before.json'])
 for role,rows in sources.items():
  revision=baseline if role=='baseline' else head
  for name,row in rows.items():
   expected=cache[(head if name=='tests/test_builtin_array_operation_filter.c' else revision,name)]
   assert row==({k:v for k,v in expected.items() if k!='git_blob'} if name=='tests/test_builtin_array_operation_filter.c' else expected)
   comparisons+=1
 reports.append(dict(profile=packet['profile'],artifact=packet['meta']['id'],job=packet['job'],zip_bytes=packet['meta']['size_in_bytes'],zip_sha256=packet['meta']['digest'].removeprefix('sha256:'),members=len(files),raw_zip=packet['path'],direct_fixtures=packet['direct'],guards_match=True,error=packet['result']['error'],full_qualification_accepted=False))
report=dict(run=run['id'],head=head,packets=reports,complete_zip_bytes=sum(r['zip_bytes'] for r in reports),git_source_comparisons=comparisons,distinct_git_blobs_read=len(cache),successful_direct_fixture_invocations=sum(len(r['direct_fixtures']) for r in reports),all_six_refusals_retained=True,original_resolution_and_alias_routes_accepted=False,paired_speedup_accepted=False,adopted=False,release_accepted=False,native_product_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='packets'}))
