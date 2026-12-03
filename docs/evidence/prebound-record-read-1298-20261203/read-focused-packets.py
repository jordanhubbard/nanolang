"""I verify my exact corrected receiver matrix without accepting adoption."""
import argparse,ast,hashlib,json,re,shlex,struct,subprocess,types,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for name in ['root','repo','out']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();HEAD='92f358106a9c7e7a05b50e6c7890f1ae21db4411';BASE='92311175f86b78a3c20f1a53af992f15e09556fb';RUN=47224934234
sha=lambda b:hashlib.sha256(b).hexdigest();load=lambda n:json.loads((a.root/n).read_text());git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
run=load('run.json');jobs=load('jobs.json')['jobs'];metadata=[m for m in load('artifacts.json')['artifacts'] if m['name'].startswith('prebound-record-read-')]
assert run['id']==RUN and run['head_sha']==HEAD and run['run_attempt']==1 and run['status'] in ['in_progress','completed'] and run['conclusion'] in [None,'success']
assert len(jobs)==6 and 1<=len(metadata)<=6
FIXTURES={'tests/test_prebound_record_read.c','tests/test_prebound_record_product.c'}
EXPECTED_STDERR=b"Error: Cannot access field on non-struct value\nError: Undefined variable or function 'not_declared'\nError: Cannot access field on non-struct value\n"
REUSED={'plain-number','null-owner','symbol-vector-growth','new-shadow-binding','receiver-flags','owned-string-field','copied-callable-field','record-field','nested-projection'}
FLAVORS={'semantic':27,'counts':27,'trace':45,'trace_counts':45}
TARGETS=['test-journal-resource-storage','test-env-borrowed-values','test-eval-record-binding-ownership','test-eval-value-journal','test-eval-hashmap-ownership','test-env-shared-values','test-eval-result-lifetime','test-eval-cross-environment-lifetime','test-eval-fresh-record-returns','test-eval-record-call-origins','test-eval-fresh-record-arguments','test-eval-callable-lifetimes','test-eval-callable-record-escape','test-eval-callable-expression-ownership','test-eval-assignment-tracing','test-env-string-binding-hint','test-checker-owned-contexts','test-eval','test-parser-spread-ownership','test-module-rejection-rollback','test-eval-carrier-collection-scratch','test-env-record-storage','test-record-name-copy','test-packed-record-copy','test-env-symbol-index','test-eval-builtin-resolution','bin/nanoc_c','nano_virt','nano_vm']
def normalized(raw):
 lines=[]
 for line in raw.decode().splitlines():
  if line.startswith('{"lookup_case":'):continue
  if line.startswith('[TRACE] '):
   assert re.match(r'^\[TRACE\] \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} VAR_READ ',line),line
   line=re.sub(r'^\[TRACE\] \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} VAR_READ ','[TRACE] CLOCK VAR_READ ',line)
  lines.append(line)
 return '\n'.join(lines)
packets=[];source_keys=set();seen=set()
for meta in metadata:
 assert meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD and not meta['expired']
 profile=meta['name'].removeprefix('prebound-record-read-').removesuffix('-'+HEAD);os_name,compiler,mode=profile.rsplit('-',2)
 assert (os_name,compiler,mode) in {('ubuntu-latest',c,m) for c in ['gcc','clang'] for m in ['normal','san']}|{('xcode-27','cc','normal'),('xcode-27','llvm','san')}
 assert profile not in seen;seen.add(profile)
 job,=[j for j in jobs if j['name']==f'My record receivers ({os_name}, {compiler}, {mode})']
 assert job['head_sha']==HEAD and job['run_id']==RUN and job['run_attempt']==1 and job['status']=='completed' and job['conclusion']=='success'
 path=a.root/(str(meta['id'])+'.zip');raw=path.read_bytes();assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None;assert len(z.namelist())==len(set(z.namelist()));assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist());files={n:z.read(n) for n in z.namelist()}
 data=lambda n:json.loads(files[n]);manifest=data('artifacts.json');assert set(manifest)==set(files)-{'artifacts.json'}
 for name,row in manifest.items():assert row==dict(size=len(files[name]),sha256=sha(files[name]))
 result=data('result.json');assert result['product']==HEAD and result['baseline']==BASE and result['terminal'] and result['passed'] and result['profile']==mode
 assert not any(result[n] for n in ['qualification','release_accepted','measured_benefit_accepted','adopted','complete_spawned_tool_or_sdk_closure'])
 terminal=data('controller-terminal.json');assert terminal['passed'] and terminal['terminal'] and result['guard_errors']==[] and 'error' not in result
 for kind in ['sources','tools','images']:assert result[kind+'_match'] and data(kind+'-before.json')==data(kind+'-after.json')
 sources=data('sources-before.json');assert set(sources)=={'baseline','candidate','disabled'}
 for role,rows in sources.items():
  revision=BASE if role=='baseline' else HEAD
  assert FIXTURES<=rows.keys()
  for name in rows:source_keys.add((HEAD if name in FIXTURES else revision,name))
 overlays=data('fixture-overlays.json');assert overlays['baseline_originals_absent'] and overlays['exclusive_creation'] and set(overlays['fixtures'])==FIXTURES
 for name,row in overlays['fixtures'].items():assert sources['baseline'][name]==row
 for name,row in data('tools-before.json').items():assert row['size']==len(files['selected-tools/'+name]) and row['sha256']==sha(files['selected-tools/'+name])
 for row in data('images-before.json').values():assert sha(files[row['retained']])==row['sha256']
 cold=data('cold-build-admission.json');assert cold['no_product_objects_reused']
 if os_name=='ubuntu-latest':
  provision=cold['retained_provisioning'];assert set(provision)=={'candidate'};rows=provision['candidate']['objects']
  required={'cJSON.o','utf8.o','runtime/module_build_dir.o','runtime/ffi_loader.o','test_module_generation_probe'};allowed=required|{n[:-2]+'.d' for n in required if n.endswith('.o')}|{'test_module_generation_probe.d'}
  assert required<=rows.keys()<=allowed
  assert {n.removeprefix('provisioned-obj/') for n in files if n.startswith('provisioned-obj/')}==set(rows)
  for name,row in rows.items():body=files['provisioned-obj/'+name];assert row==dict(size=len(body),sha256=sha(body))
  assert provision['candidate']['provider']=={k:v for k,v in data('tools-before.json')['capture-provider'].items() if k!='path'}
 else:assert cold['retained_provisioning']=={}
 commands=data('commands.json');assert len({c['label'] for c in commands})==len(commands)
 assert all(c['terminal'] and not c['timed_out'] for c in commands)
 assert all(c['exit_code']==0 for c in commands if c['label']!='positive-leak-run')
 def command(label,seconds):
  row,=[c for c in commands if c['label']==label];assert row['timeout_seconds']==seconds and row['terminal'] and not row['timed_out'];return row
 if mode=='san':
  assert result['positive_leak_detected'];assert command('positive-leak-run',60)['exit_code'] in [1,23,-6]
  assert b'LeakSanitizer: detected memory leaks' in files['positive-leak-run.stderr'] and b'Direct leak of 1337 byte(s)' in files['positive-leak-run.stderr']
 parsed={};controls=data('production-object-controls.json');assert controls['candidate_differs_from_disabled'] and controls['production_object_sanitizer_symbols_checked'] and controls['unrelocated_function_bytes_only'] and controls['baseline_byte_equality_required'] is False
 assert files['candidate-evaluator.bytes']!=files['disabled-evaluator.bytes']
 for role in ['baseline','candidate','disabled']:
  command(role+'-fixture-build',600);parsed[role]={}
  for flavor,total in FLAVORS.items():
   command(role+'-fixture-'+flavor,60);stdout=files[role+'-fixture-'+flavor+'.stdout'];stderr=files[role+'-fixture-'+flavor+'.stderr'];assert stderr==EXPECTED_STDERR
   lines=stdout.decode().splitlines();assert lines[-1]=='I preserve my prebound receiver values, flags, traces and wrapper state.'
   rows=[json.loads(line) for line in lines if line.startswith('{')];cases=[r for r in rows if 'case' in r];counts=[r for r in rows if 'lookup_case' in r];assert len(cases)==total
   if 'counts' in flavor:
    assert len(counts)==total and [r['lookup_case'] for r in counts]==[r['case'] for r in cases]
    for row in counts:
     assert row['reuse_enabled']==int(role=='candidate')
     if row['lookup_case'] in REUSED:assert row['lookups']==(1 if role=='candidate' else 2) and row['reads']==1
   else:assert counts==[]
   symbols=files[role+'-symbols-'+flavor+'.stdout'];assert (b'__asan_init' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san')
   if flavor=='semantic':assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols
   parsed[role][flavor]=dict(cases=cases,counts=counts,normalized_stdout=normalized(stdout),stderr_sha256=sha(stderr))
  assert parsed[role]['semantic']['normalized_stdout']==parsed[role]['counts']['normalized_stdout']
  assert parsed[role]['trace']['normalized_stdout']==parsed[role]['trace_counts']['normalized_stdout']
  command(role+'-production-linked-semantic',60);assert files[role+'-production-linked-semantic.stdout'].decode().splitlines()[-1]=='I preserve checked record reads and ordinary copies through production eval.o.'
  assert files[role+'-production-linked-semantic.stderr']==b''
  assert sha(files[role+'-evaluator.bytes'])==controls['function_sha256'][role]
  symbols=files[role+'-production-symbols.stdout'];assert (b'__asan_' in symbols)==(mode=='san') and (b'__ubsan_' in symbols)==(mode=='san')
  flags={}
  for line in files[role+'-fixture-build.stdout'].decode().splitlines():
   if not line.startswith(result['compiler']+' '):continue
   tokens=shlex.split(line)
   if '-c' in tokens and tokens[tokens.index('-c')+1]=='src/eval.c':assert 'production' not in flags;flags['production']=tokens[1:tokens.index('-c')]
   if any(name in tokens for name in FIXTURES) and '-c' not in tokens:
    name=Path(tokens[tokens.index('-o')+1]).name;assert name not in flags;flags[name]=tokens[1:tokens.index('-o')]
  assert len(flags)==6 and flags==controls['compile_flags'][role]
  normal=lambda values:[v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_INTERPRETER','-DNANO_PREBOUND_DIAGNOSTIC']]
  assert all(normal(v)==normal(flags['production']) for v in flags.values())
  assert ('-DNANO_DISABLE_PREBOUND_RECORD_READ' in flags['production'])==(role=='disabled')
  assert ('-O1' in flags['production'])==(mode=='san') and ('-O3' in flags['production'])==(mode=='normal')
  assert ('-fsanitize=address,undefined' in flags['production'])==(mode=='san')
 for flavor in FLAVORS:
  assert len({parsed[role][flavor]['normalized_stdout'] for role in parsed})==1
  if 'counts' in flavor:
   baseline_counts=parsed['baseline'][flavor]['counts'];disabled_counts=parsed['disabled'][flavor]['counts'];assert baseline_counts==disabled_counts
   for baseline,candidate in zip(baseline_counts,parsed['candidate'][flavor]['counts']):
    expected=dict(baseline,reuse_enabled=1)
    if candidate['lookup_case'] in REUSED:expected['lookups']=1
    assert candidate==expected
 assert data('fixture-results.json')==parsed and result['fixture_case_counts']=={role:FLAVORS for role in parsed}
 original=command('original-resolution-and-evaluator',600);assert original['argv'][-len(TARGETS):]==TARGETS
 output=files['original-resolution-and-evaluator.stdout'].decode();assert 'All eval tests passed!' in output
 names=re.findall(r'^\s+TEST\((\w+)\);',git('show',HEAD+':tests/test_eval.c').decode(),re.M);assert len(names)==134 and all('  Testing '+name+'...' in output for name in names)
 capture=data('eval-capture/capture.json');validated=data('validated-eval-capture.json');assert capture==validated['capture'] and capture['schema']==1 and capture['captured_before_execution'] and capture['shell_argv'][-1]=='./tests/test_eval'
 assert validated['shell_sha256']==sha(git('show',HEAD+':scripts/capture_private_value_shell.py'))=='54db2e475fb74970cc16d10e55a0a94e14c6d72d26410745f9f9ae36b67ef5f7'
 assert capture['sha256']==sha(files['eval-capture/test_eval'])==sha(files['images/candidate/actual-test-eval']) and capture['bytes']==len(files['eval-capture/test_eval']) and capture['source']==original['cwd']+'/tests/test_eval'
 for route in ['source-native','bytecode']:
  c=command('original-alias-priority-'+route,600);assert c['argv'][-5:]==['-m','unittest','tests.test_array_builtin_aliases','tests.test_array_declaration_priority','-v']
  assert re.search(r'Ran 11 tests in [^\n]+\n\nOK\s*$',files['original-alias-priority-'+route+'.stderr'].decode())
 packets.append(dict(meta=meta,profile=profile,files=files,job=job['id'],source_rows=sources))
# I compare declared source bytes with exact Git objects, never executing retained images.
keys=sorted(source_keys);raw=git('cat-file','--batch') if not keys else subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=''.join(rev+':'+name+'\n' for rev,name in keys).encode())
position=0;cache={}
for key in keys:
 end=raw.index(b'\n',position);header=raw[position:end].split();assert len(header)==3 and header[1]==b'blob';size=int(header[2]);body=raw[end+1:end+1+size];position=end+size+2
 assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest()==header[0].decode();cache[key]=dict(size=size,sha256=sha(body),git_blob=header[0].decode())
assert position==len(raw)
guard_tree=ast.parse(git('show',HEAD+':scripts/ci_selfhosted_compound_audit.py').decode());native=next(n for n in guard_tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_image');scope={'struct':struct};exec(compile(ast.Module(body=[native],type_ignores=[]),'native-data-reader','exec'),scope)
tree=ast.parse(git('show',HEAD+':scripts/ci_prebound_record_read.py').decode());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='function_bytes');namespace={'guard':types.SimpleNamespace(native_image=scope['native_image']),'struct':struct};exec(compile(ast.Module(body=[function],type_ignores=[]),'symbol-data-reader','exec'),namespace)
comparisons=0;reports=[]
for packet in packets:
 files=packet['files'];darwin=packet['profile'].startswith('xcode-27-')
 for row in json.loads(files['images-before.json']).values():scope['native_image'](files[row['retained']],darwin)
 for role in ['baseline','candidate','disabled']:assert namespace['function_bytes'](files['images/'+role+'/eval.o'],darwin)==files[role+'-evaluator.bytes']
 for role,rows in packet['source_rows'].items():
  for name,row in rows.items():
   expected=cache[(HEAD if name in FIXTURES or role!='baseline' else BASE,name)]
   assert row==({k:v for k,v in expected.items() if k!='git_blob'} if name in FIXTURES else expected);comparisons+=1
 reports.append(dict(profile=packet['profile'],artifact=packet['meta']['id'],job=packet['job'],zip_bytes=packet['meta']['size_in_bytes'],zip_sha256=packet['meta']['digest'].removeprefix('sha256:'),members=len(files),direct_case_counts_per_role=FLAVORS,production_linked_cases=3,original_eval_methods=134,original_alias_methods_per_route=11,focused_component_accepted=True,original_full_platform_accepted=False))
report=dict(run=RUN,head=HEAD,baseline=BASE,packets=reports,complete_zip_bytes=sum(r['zip_bytes'] for r in reports),git_source_comparisons=comparisons,full_six_profile_component_accepted=len(reports)==6,successful_direct_fixture_invocations=len(reports)*12,production_linked_fixture_invocations=len(reports)*3,paired_speedup_accepted=False,adopted=False,release_accepted=False,native_product_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='packets'}))
