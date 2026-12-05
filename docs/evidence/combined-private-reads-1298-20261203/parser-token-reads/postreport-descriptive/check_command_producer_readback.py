import ast,hashlib,importlib.util,json,os,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[4];checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail independent producer readback: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def get(name):return json.loads((B/name).read_bytes())
check('evidence inode guard',os.statvfs(B).f_favail>1000)
delta=get('command-producer-delta.json');current=(B/'native_controller.py').read_bytes();archive=(B/delta['archive']).read_bytes();git=subprocess.run(['git','show',delta['base_commit']+':'+str((B/'native_controller.py').relative_to(R))],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout
check('archive equals exact Git base',archive==git and sha(archive)==delta['before_sha256']);check('current producer and policy hashes',sha(current)==delta['after_sha256'] and sha((B/'helper_capture_policy.py').read_bytes())==delta['policy_sha256']);inverse=current.decode()
for i,row in enumerate(reversed(delta['replacements'])):
 check('unique reverse replacement '+str(i),inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('full byte inverse',inverse.encode()==archive)
old={n.name:n for n in ast.parse(archive).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};new={n.name:n for n in ast.parse(current).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};changed={'owned_command','_build_helpers_for','build_helpers','build_held_writer','prepare','prepared_unchanged'}
check('six changed existing entry points',{k for k in old if ast.dump(old[k],include_attributes=False)!=ast.dump(new[k],include_attributes=False)}==changed)
for key in old.keys()-changed:check('other definition unchanged '+key,ast.dump(old[key],include_attributes=False)==ast.dump(new[key],include_attributes=False))
original=(B/'raw-helper-capture-model.py.txt').read_bytes();derivative=(B/'command-producer-capture-model.py.txt').read_bytes()
check('capture model only clock parameter delta',original.replace(b'pid=101):',b'pid=101,clock_start=100):').replace(b'clock=[100]',b'clock=[clock_start]')==derivative)
ledgers=('command_values','command_storage','command_attempts','resource_values','resource_storage','resource_attempts')
for name in ('_build_helpers_for','build_helpers','build_held_writer'):
 args=new[name].args;required={n.arg for n,d in zip(args.kwonlyargs,args.kw_defaults) if d is None};check('required six private ledgers '+name,set(ledgers)<=required)
for name in ('build_helpers','build_held_writer','prepare'):
 calls=[n for n in ast.walk(new[name]) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('_build_helpers_for','build_helpers','build_held_writer')]
 check('builder calls exist '+name,bool(calls))
 for i,call in enumerate(calls):check('six ledgers passed '+name+str(i),set(ledgers)<={k.arg for k in call.keywords})
prepare=new['prepare'];first_try=next(i for i,n in enumerate(prepare.body) if isinstance(n,ast.Try));initialized={n.targets[0].id for n in prepare.body[:first_try] if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Dict) and not n.value.keys};check('all six maps before prepare try',set(ledgers)<=initialized)
readback=new['prepared_unchanged'];returned=[n for n in ast.walk(readback) if isinstance(n,ast.Return)];check('public block on returned projection',len(returned)==1 and 'helper_commands' in {k.arg for k in returned[0].value.keywords})
check('prepared readback does not resolve aliases again',not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='resolve' for n in ast.walk(readback)))
check('producer resource uses exactly one strict resolve expression',current.decode().count("resource=Path(decoded).resolve(strict=True)")==1)
check('policy included in runtime inventory',"RUNTIME_FILES=('helper_capture_policy.py'" in current.decode())
replay=get('command-producer-replay.json');check('four labels',[r['label'] for r in replay['runs']]==['315','312','315-opt','312-opt']);check('source snapshot unchanged',replay['sources_unchanged'] is True and replay['source_before_sha256']==replay['source_after_sha256'])
for name,digest in replay['source_after_sha256'].items():check('replay source pin '+name,sha((B/name).read_bytes())==digest)
keys=tuple(group+':'+command for group,commands in [('helpers',('compiler-version','compiler-resources','query_identity-dependencies','query_identity-build','owned_fixture-dependencies','owned_fixture-build')),('held-helper',('compiler-version','compiler-resources','owned_held_writer-dependencies','owned_held_writer-build'))] for command in commands)
refkeys={'path','published','error','temporary_path','temporary_removed','nlink','bytes','sha256','device','inode'};allhash=[]
for row in replay['runs']:
 raw=(B/row['stdout']).read_bytes();value=json.loads(raw);check('run hash '+row['label'],sha(raw)==row['stdout_sha256']);check('successful model checks '+row['label'],row['exit_code']==0 and row['count']==value['count']==len(value['checks']) and all(x['passed'] is True for x in value['checks']));check('empty stderr '+row['label'],(B/row['stderr']).read_bytes()==b'');check('isolated invocation '+row['label'],all(x in row['argv'] for x in ('-I','-S','-B')) and ('-O' in row['argv'])==row['label'].endswith('-opt'))
 check('actual AST and all qualification limits '+row['label'],value['actual_producer_ASTs_with_modeled_IO'] is True and all(value[k] is False for k in ('full_controller_import_executed','actual_owner_or_Popen_constructed','actual_descriptors_created','temporary_FD_models_created','strict_reader_successor_integrated','ten_command_reader_integrated','native_execution','release_accepted')))
 block=value['public_helper_commands'];check('exact public block '+row['label'],set(block)=={'environment_sha256','commands','resources'} and set(block['commands'])==set(keys) and set(block['resources'])=={'helpers','held-helper'});identities=set()
 for group,refs in (('commands',block['commands']),('resources',block['resources'])):
  for key,ref in refs.items():
   check('exact reference '+row['label']+key,set(ref)==refkeys and ref['published'] is True and ref['temporary_removed'] is True and ref['error'] is None and type(ref['nlink']) is int and ref['nlink']==1 and 0<ref['bytes']<=(16*1024**2 if group=='commands' else 65536))
   expected='/repo/preparation/'+(key.replace(':','/')+'/command.json' if group=='commands' else key+'/compiler-resource-resolution.json');check('reference path '+row['label']+key,ref['path']==expected);identities.add((ref['device'],ref['inode']))
 check('twelve separate publication identities '+row['label'],len(identities)==12);allhash.append(sha(raw))
check('four outputs identical across optimization/Python',len(set(allhash))==1);check('replay aggregate',replay['total_checks']==sum(r['count'] for r in replay['runs']))
check('Puck source unchanged',sha((R/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
# I resolve the conformance advisory's unit question with the actual trusted function.
spec=importlib.util.spec_from_file_location('producer_readback_words',B/'helper_dependencies.py');words=importlib.util.module_from_spec(spec);spec.loader.exec_module(words)
for label,text in (('ascii','/'+'a'*4095),('two-byte','/'+'é'*2047+'x'),('three-byte','/'+'ࠀ'*1365)):
 check('actual raw-path UTF8 maximum '+label,len(text.encode('utf-8'))==4096 and words.raw_path(text)==text)
 failed=False
 try:words.raw_path(text+'x')
 except words.DependencyRefusal:failed=True
 check('actual raw-path UTF8 one-over '+label,len((text+'x').encode('utf-8'))==4097 and failed)
for kind in ('current-postreport-command-producer-1298','current-postreport-command-producer-conformance-1298'):
 invocation=get(kind+'-invocation.json');review=get(kind+'-review.json');result=review['structured_output']
 check('actual restricted approval '+kind,invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False and result['verdict']=='approve' and not any(row['severity']=='blocking' for row in result['findings']))
 check('review source custody '+kind,invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256'])
 for path,digest in invocation['source_after_sha256'].items():check('review current pin '+kind+'/'+path,sha((R/path).read_bytes())==digest)
 check('review prompt pin '+kind,sha((B/(kind+'-prompt.txt')).read_bytes())==invocation['prompt_sha256'])
print(json.dumps(dict(kind='helper_command_producer_independent_data_readback',count=len(checks),checks=checks,source_sha256=sha(current),actual_FD_qualification=False,strict_reader_successor_integrated=False,ten_command_reader_integrated=False,native_execution=False,release_accepted=False),sort_keys=True))
