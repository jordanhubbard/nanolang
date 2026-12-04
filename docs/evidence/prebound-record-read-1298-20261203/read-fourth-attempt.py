"""I verify the mixed fourth attempt and its fixture leak without qualifying it."""
import argparse,ast,hashlib,json,re,struct,subprocess,types,zipfile
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['packets','repo','out']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();assert not a.out.exists();HEAD='37511bf203d5fafde4c3c85f7defccea054c0d4e';BASE='92311175f86b78a3c20f1a53af992f15e09556fb';RUN=47228724400
sha=lambda b:hashlib.sha256(b).hexdigest();load=lambda n:json.loads((a.packets/n).read_text());git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
run=load('run.json');jobs=load('jobs.json')['jobs'];arts=load('artifacts.json')['artifacts'];assert run['id']==RUN and run['head_sha']==HEAD and run['run_attempt']==1 and run['status']=='completed' and run['conclusion']=='failure'
assert len(jobs)==6 and all(j['head_sha']==HEAD and j['run_id']==RUN and j['run_attempt']==1 and j['status']=='completed' for j in jobs)
profiles={('ubuntu-latest','gcc','normal'):144689800293,('ubuntu-latest','gcc','san'):144689800923,('ubuntu-latest','clang','normal'):144689800756,('ubuntu-latest','clang','san'):144689800679,('xcode-27','cc','normal'):144689800702,('xcode-27','llvm','san'):144689800669}
fixtures={'tests/test_prebound_record_read.c','tests/test_prebound_record_product.c'};flavors={'semantic':27,'counts':27,'trace':45,'trace_counts':45};reused={'plain-number','null-owner','symbol-vector-growth','new-shadow-binding','receiver-flags','owned-string-field','copied-callable-field','record-field','nested-projection'}
golden_raw=Path(__file__).with_name('baseline-direct-golden.json').read_bytes();assert sha(golden_raw)=='8b3a8bd5ebb9c7c3c3121563df205585aea7e5c55c22010840e57908a15d497b';golden=json.loads(golden_raw)['baseline_direct_fixtures']
def normalized(raw):
 lines=[]
 for line in raw.decode().splitlines():
  if line.startswith('{"lookup_case":'):continue
  if line.startswith('[TRACE] '):
   assert re.match(r'^\[TRACE\] \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} VAR_READ ',line)
   line=re.sub(r'^\[TRACE\] \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} VAR_READ ','[TRACE] CLOCK VAR_READ ',line)
  lines.append(line)
 return '\n'.join(lines)
trees={}
for rev in [BASE,HEAD]:trees[rev]={row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].decode().split() for row in git('ls-tree','-rz',rev).split(b'\0') if row}
expected_keys={rev:{name for name,row in tree.items() if row[1]=='blob' and not name.startswith('docs/evidence/')}|fixtures for rev,tree in trees.items()}
native_tree=ast.parse(git('show',HEAD+':scripts/ci_selfhosted_compound_audit.py'));native=next(n for n in native_tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_image');scope={'struct':struct};exec(compile(ast.Module(body=[native],type_ignores=[]),'pinned-native-replay','exec'),scope)
symbol_tree=ast.parse(git('show',HEAD+':scripts/ci_prebound_record_read.py'));symbol=next(n for n in symbol_tree.body if isinstance(n,ast.FunctionDef) and n.name=='function_bytes');symbol_scope={'struct':struct,'guard':types.SimpleNamespace(native_image=scope['native_image'])};exec(compile(ast.Module(body=[symbol],type_ignores=[]),'pinned-symbol-replay','exec'),symbol_scope)
blob_process=subprocess.Popen(['git','cat-file','--batch'],cwd=a.repo,stdin=subprocess.PIPE,stdout=subprocess.PIPE);cache={}
def blob(oid):
 if oid not in cache:
  blob_process.stdin.write((oid+'\n').encode());blob_process.stdin.flush();header=blob_process.stdout.readline().split();assert header[:2]==[oid.encode(),b'blob'];size=int(header[2]);body=blob_process.stdout.read(size);assert len(body)==size and blob_process.stdout.read(1)==b'\n';cache[oid]=(size,sha(body))
 return cache[oid]
comparisons=0;reports=[]
try:
 for (os_name,compiler,mode),jid in profiles.items():
  san=mode=='san';job=next(j for j in jobs if j['id']==jid);assert job['conclusion']==('failure' if san else 'success')
  meta,=[m for m in arts if m['name']==f'prebound-record-read-{os_name}-{compiler}-{mode}-{HEAD}'];assert not meta['expired'] and meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD
  archive=a.packets/(str(meta['id'])+'.zip');raw=archive.read_bytes();assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']
  with zipfile.ZipFile(archive) as z:
   assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()));assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in z.namelist())
   files={n:z.read(n) for n in z.namelist()}
  data=lambda n:json.loads(files[n]);manifest=data('artifacts.json');assert set(manifest)==set(files)-{'artifacts.json'}
  for n,row in manifest.items():assert row==dict(size=len(files[n]),sha256=sha(files[n]))
  result=data('result.json');assert result['product']==HEAD and result['baseline']==BASE and result['terminal'] and result['passed']==(not san) and result['profile']==mode
  assert all(result[n] is False for n in ['qualification','release_accepted','measured_benefit_accepted','adopted','complete_spawned_tool_or_sdk_closure']) and result['guard_errors']==[]
  assert data('controller-terminal.json')['terminal'] and data('controller-terminal.json')['passed']==(not san)
  for kind in ['sources','tools','images']:assert result[kind+'_match'] and data(kind+'-before.json')==data(kind+'-after.json')
  sources=data('sources-before.json');assert set(sources)=={'baseline','candidate','disabled'}
  for role,rows in sources.items():
   rev=BASE if role=='baseline' else HEAD;assert set(rows)==expected_keys[rev]
   for name,row in rows.items():
    oid=trees[HEAD if name in fixtures else rev][name][2];size,digest=blob(oid);assert row['size']==size and row['sha256']==digest
    if 'git_blob' in row:assert row['git_blob']==oid
    comparisons+=1
  for n,row in data('tools-before.json').items():assert row['size']==len(files['selected-tools/'+n]) and row['sha256']==sha(files['selected-tools/'+n])
  for row in data('images-before.json').values():assert sha(files[row['retained']])==row['sha256'];scope['native_image'](files[row['retained']],os_name=='xcode-27')
  controls=data('production-object-controls.json');assert controls['candidate_differs_from_disabled'] and controls['production_object_sanitizer_symbols_checked'] and files['candidate-evaluator.bytes']!=files['disabled-evaluator.bytes']
  parsed={}
  for role in ['baseline','candidate','disabled']:
   assert symbol_scope['function_bytes'](files['images/'+role+'/eval.o'],os_name=='xcode-27')==files[role+'-evaluator.bytes'];assert controls['function_sha256'][role]==sha(files[role+'-evaluator.bytes']);parsed[role]={}
   for flavor,total in flavors.items():
    stdout=files[role+'-fixture-'+flavor+'.stdout'];stderr=files[role+'-fixture-'+flavor+'.stderr'];rows=[json.loads(line) for line in stdout.decode().splitlines() if line.startswith('{')];cases=[r for r in rows if 'case'in r];counts=[r for r in rows if 'lookup_case'in r]
    assert len(cases)==total and cases==golden[flavor]['cases'] and normalized(stdout)==golden[flavor]['normalized_stdout'] and sha(stderr)==golden[flavor]['stderr_sha256']
    expected=[dict(r,reuse_enabled=int(role=='candidate'),lookups=1 if role=='candidate' and r['lookup_case'] in reused else r['lookups']) for r in golden[flavor]['counts']];assert counts==expected and len(rows)==len(cases)+len(counts)
    assert sum(line.startswith('[TRACE]')for line in stdout.decode().splitlines())==(41 if flavor.startswith('trace') else 0)
    parsed[role][flavor]=dict(cases=cases,counts=counts,normalized_stdout=normalized(stdout),stderr_sha256=sha(stderr))
   assert files[role+'-production-linked-semantic.stderr']==b'' and files[role+'-production-linked-semantic.stdout'].decode().splitlines()[-1]=='I preserve checked record reads and ordinary copies through production eval.o.'
  assert data('fixture-results.json')==parsed and result['fixture_case_counts']=={role:flavors for role in parsed}
  commands=data('commands.json');assert len(commands)==(40 if san else 40) and len({c['label']for c in commands})==len(commands);assert all(c['terminal'] and not c['timed_out'] for c in commands)
  original,=[c for c in commands if c['label']=='original-resolution-and-evaluator'];assert original['timeout_seconds']==600 and original['exit_code']==(2 if san else 0)
  assert all(c['exit_code']==0 for c in commands if c['label'] not in ['original-resolution-and-evaluator','positive-leak-run'])
  if san:
   assert result['error']=="AssertionError('original-resolution-and-evaluator')" and result['positive_leak_detected']
   leak=files['original-resolution-and-evaluator.stderr'];assert b'Direct leak of 128 byte(s)'in leak and b'128 byte(s) leaked in 1 allocation(s)'in leak and all(name in leak for name in [b'index_realloc',b'env_queue_array',b'env_release_array',b'check_record_carriers',b'test-env-symbol-index'])
   assert b'Direct leak of 1337 byte(s)'in files['positive-leak-run.stderr'] and b'LeakSanitizer: detected memory leaks'in files['positive-leak-run.stderr']
   assert not any(c['label'].startswith('original-alias-priority-') for c in commands)
  else:
   output=files['original-resolution-and-evaluator.stdout'].decode();names=re.findall(r'^\s+TEST\((\w+)\);',git('show',HEAD+':tests/test_eval.c').decode(),re.M);assert len(names)==134 and all('  Testing '+name+'...'in output for name in names) and 'All eval tests passed!'in output
   capture=data('eval-capture/capture.json');assert capture['captured_before_execution'] and capture['sha256']==sha(files['eval-capture/test_eval'])==sha(files['images/candidate/actual-test-eval'])
   for route in ['source-native','bytecode']:
    command,=[c for c in commands if c['label']=='original-alias-priority-'+route];assert command['exit_code']==0 and command['timeout_seconds']==600 and re.search(r'Ran 11 tests in [^\n]+\n\nOK\s*$',files['original-alias-priority-'+route+'.stderr'].decode())
  reports.append(dict(profile=[os_name,compiler,mode],job=jid,artifact=meta['id'],bytes=len(raw),sha256=sha(raw),members=len(files),forensic_checks_passed=True,direct_fixture_invocations=12,direct_cases=432,production_linked_fixture_invocations=3,normal_original_aggregate_passed=not san,original_alias_routes_passed=not san,strict_original_fixture_leak_bytes=128 if san else 0,original_eval_methods_verified=134 if not san else None,candidate_qualified=False,adopted=False))
finally:blob_process.stdin.close();assert blob_process.wait(timeout=10)==0
report=dict(run=RUN,head=HEAD,baseline=BASE,packets=reports,complete_bytes=sum(r['bytes']for r in reports),source_comparisons=comparisons,unique_git_blobs=len(cache),direct_cases=2592,direct_fixture_invocations=72,production_linked_fixture_invocations=18,all_six_packets_forensically_read=True,strict_profiles_failed=3,normal_profiles_passed=3,full_component_qualified=False,adopted=False,release_accepted=False,native_parser_check_kind='pinned-Git data replay; not an independent parser',complete_sdk_or_spawned_tool_closure=False,native_product_execution=False)
with a.out.open('x')as output:output.write(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items()if k!='packets'}))
