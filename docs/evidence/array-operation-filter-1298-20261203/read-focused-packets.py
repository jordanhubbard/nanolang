"""I verify complete focused controls without accepting release."""
import argparse,ast,hashlib,json,re,shlex,struct,subprocess,types,zipfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
for n in ['root','repo','out']:parser.add_argument('--'+n,type=Path,required=True)
a=parser.parse_args();head='42237bb7d07f61c79949d6271f1eaaf72418d000';baseline='c01f192b35ae33a84182469234cd248a7cbfcc11'
sha=lambda b:hashlib.sha256(b).hexdigest();load=lambda n:json.loads((a.root/n).read_text());git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
run=load('run.json');jobs=load('jobs.json')['jobs'];metadata=[r for r in load('artifacts.json')['artifacts'] if r['name'].startswith('array-name-filter-')]
assert run['id']==47200896572 and run['head_sha']==head and run['status'] in ['in_progress','completed'] and run['conclusion'] in [None,'success']
assert len(jobs)==6 and 1<=len(metadata)<=6
packets=[];source_keys=set()
for meta in metadata:
 assert not meta['expired'] and meta['workflow_run']['id']==run['id'] and meta['workflow_run']['head_sha']==head
 path=a.root/(str(meta['id'])+'.zip');raw=path.read_bytes()
 assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']
 with zipfile.ZipFile(path) as z:
  assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
  assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
  files={n:z.read(n) for n in z.namelist()}
 data=lambda n:json.loads(files[n]);manifest=data('artifacts.json');assert set(manifest)==set(files)-{'artifacts.json'}
 for n,row in manifest.items():assert row==dict(size=len(files[n]),sha256=sha(files[n]))
 result=data('result.json');assert result['product']==head and result['baseline']==baseline and result['terminal'] and result['passed']
 assert not any(result[n] for n in ['qualification','release_accepted','measured_benefit_accepted','adopted','complete_spawned_tool_or_sdk_closure'])
 assert data('controller-terminal.json')['passed'] and data('controller-terminal.json')['terminal']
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
 assert job['head_sha']==head and job['run_id']==run['id'] and job['status']=='completed' and job['conclusion']=='success'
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
 assert set(direct)=={'baseline','candidate','disabled'} and result['fixture_results']==direct and 'error' not in result
 control=data('production-object-controls.json');assert control['baseline_equals_disabled'] and control['candidate_differs'] and control['production_object_sanitizer_symbols_checked']
 assert files['baseline-classifier.bytes']==files['disabled-classifier.bytes']!=files['candidate-classifier.bytes']
 for role in direct:
  assert sha(files[role+'-classifier.bytes'])==control['function_sha256'][role]
  image_symbols=files[role+'-symbols.stdout'];object_symbols=files[role+'-production-symbols.stdout']
  assert (b'__asan_init' in image_symbols)==(mode=='san') and (b'__ubsan_' in image_symbols)==(mode=='san')
  assert (b'__asan_' in object_symbols)==(mode=='san')
  if mode=='san':assert b'__ubsan_' in object_symbols
  flags={}
  for line in files[role+'-fixture-build.stdout'].decode().splitlines():
   if not line.startswith(result['compiler']+' '):continue
   tokens=shlex.split(line)
   if '-c' not in tokens:continue
   operand=tokens[tokens.index('-c')+1]
   if operand in ['src/builtins_registry.c','tests/test_builtin_array_operation_filter.c']:
    assert operand not in flags;flags[operand]=tokens[1:tokens.index('-c')]
  assert flags==control['compile_flags'][role]['actual']
  normalized={n:[v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_ARRAY_FILTER_COUNTER_OBJECT']] for n,values in flags.items()}
  assert normalized==control['compile_flags'][role]['normalized'] and normalized['src/builtins_registry.c']==normalized['tests/test_builtin_array_operation_filter.c']
  assert ('-DNANO_DISABLE_ARRAY_OPERATION_FILTER' in flags['src/builtins_registry.c'])==(role=='disabled')
 command,=[r for r in data('commands.json') if r['label']=='original-resolution-and-evaluator']
 assert command['terminal'] and not command['timed_out'] and command['exit_code']==0 and command['timeout_seconds']==600
 assert command['argv'][-5:]==['test-eval-builtin-resolution','test-eval','bin/nanoc_c','nano_virt','nano_vm']
 output=files['original-resolution-and-evaluator.stdout'].decode();assert 'All eval tests passed!' in output
 old_eval=git('show',head+':tests/test_eval.c').decode();names=re.findall(r'^\s+TEST\((\w+)\);',old_eval,re.M)
 assert len(names)==134 and all('  Testing '+name+'...' in output for name in names)
 capture=data('eval-capture/capture.json');validated=data('validated-eval-capture.json')
 assert capture==validated['capture'] and capture['schema']==1 and capture['captured_before_execution'] and capture['shell_argv'][-1]=='./tests/test_eval'
 assert validated['shell_sha256']==sha(git('show',head+':scripts/capture_private_value_shell.py'))=='54db2e475fb74970cc16d10e55a0a94e14c6d72d26410745f9f9ae36b67ef5f7'
 assert capture['sha256']==sha(files['eval-capture/test_eval'])==sha(files['images/candidate/actual-test-eval'])
 assert capture['bytes']==len(files['eval-capture/test_eval'])
 assert capture['source']==command['cwd']+'/tests/test_eval'
 for route in ['source-native','bytecode']:
  commands=[r for r in data('commands.json') if r['label']=='original-alias-priority-'+route];assert len(commands)==1
  c=commands[0];assert c['terminal'] and c['exit_code']==0 and not c['timed_out'] and c['timeout_seconds']==600
  assert c['argv'][-5:]==['-m','unittest','tests.test_array_builtin_aliases','tests.test_array_declaration_priority','-v']
  assert re.search(r'Ran 11 tests in [^\n]+\n\nOK\s*$',files['original-alias-priority-'+route+'.stderr'].decode())
 packets.append(dict(meta=meta,profile=profile,path=str(path),files=files,result=result,direct=direct,job=job['id']))
# I replay every declared source hash against the exact Git blob, caching only bytes shared across packets.
keys=sorted(source_keys);raw=subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=''.join(r+':'+n+'\n' for r,n in keys).encode())
position=0;cache={}
for key in keys:
 end=raw.index(b'\n',position);header=raw[position:end].split();assert len(header)==3 and header[1]==b'blob';size=int(header[2]);body=raw[end+1:end+1+size];position=end+size+2
 assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest()==header[0].decode()
 cache[key]=dict(size=size,sha256=sha(body),git_blob=header[0].decode())
assert position==len(raw)
guard_tree=ast.parse(git('show',head+':scripts/ci_selfhosted_compound_audit.py').decode())
native=next(n for n in guard_tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_image')
scope={'struct':struct};exec(compile(ast.Module(body=[native],type_ignores=[]),'native-data-reader','exec'),scope)
tree=ast.parse(git('show',head+':scripts/ci_array_operation_filter.py').decode());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='function_bytes')
namespace={'guard':types.SimpleNamespace(native_image=scope['native_image']),'struct':struct};exec(compile(ast.Module(body=[function],type_ignores=[]),'symbol-data-reader','exec'),namespace)
reports=[];comparisons=0
for packet in packets:
 files=packet['files'];sources=json.loads(files['sources-before.json'])
 darwin=packet['profile'].startswith('xcode-27-')
 for row in json.loads(files['images-before.json']).values():scope['native_image'](files[row['retained']],darwin)
 for role in ['baseline','candidate','disabled']:
  assert namespace['function_bytes'](files['images/'+role+'/builtins_registry.o'],darwin)==files[role+'-classifier.bytes']
 for role,rows in sources.items():
  revision=baseline if role=='baseline' else head
  for name,row in rows.items():
   expected=cache[(head if name=='tests/test_builtin_array_operation_filter.c' else revision,name)]
   assert row==({k:v for k,v in expected.items() if k!='git_blob'} if name=='tests/test_builtin_array_operation_filter.c' else expected)
   comparisons+=1
 reports.append(dict(profile=packet['profile'],artifact=packet['meta']['id'],job=packet['job'],zip_bytes=packet['meta']['size_in_bytes'],zip_sha256=packet['meta']['digest'].removeprefix('sha256:'),members=len(files),raw_zip=packet['path'],direct_fixtures=packet['direct'],guards_match=True,focused_component_accepted=True,original_eval_methods=134,original_alias_methods_per_route=11,original_full_platform_accepted=False))
report=dict(run=run['id'],head=head,packets=reports,complete_zip_bytes=sum(r['zip_bytes'] for r in reports),git_source_comparisons=comparisons,distinct_git_blobs_read=len(cache),successful_direct_fixture_invocations=sum(len(r['direct_fixtures']) for r in reports),full_six_profile_component_accepted=len(reports)==6,original_resolution_and_alias_routes_accepted=True,paired_speedup_accepted=False,adopted=False,release_accepted=False,native_product_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='packets'}))
