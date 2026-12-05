"""I test strict reported receipt references using retained data, never native code."""
import ast,builtins,contextlib,copy,dataclasses,hashlib,importlib.util,json,os,re,sys,types
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail command schema control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','helper_build_argv','helper_capture_policy','reader_inputs'):m=load(name)
model=json.loads((B/'reader-inputs-model.json').read_bytes());root=Path(model['root'])
for name,row in model['files'].items():
 raw=(root/name).read_bytes();check('retained fixture hash '+name,len(raw)==row['bytes'] and sha(raw)==row['sha256'])
PREP=json.loads((root/'documents/prepared.json').read_bytes());DOC={name:json.loads((root/'fixed-preparation/inputs'/(name+'.json')).read_bytes()) for name in m.DOCS}
POLICY=(B/'reader-admission-restore-policy.json').read_bytes();INTENT=(root/'fixed-preparation/restore-intent.json').read_bytes();RESOURCE=(root/'fixed-preparation/admission.json').read_bytes();INDEX={p:(v['bytes'],v['sha256']) for p,v in model['files'].items()}
delta=json.loads((B/'command-schema-delta.json').read_bytes());old_raw=(B/delta['archive']).read_bytes();current=(B/'reader_inputs.py').read_bytes()
check('exact reader epochs',sha(current)==delta['after_sha256'] and sha(old_raw)==delta['before_sha256'])
inverse=current.decode()
for i,row in enumerate(reversed(delta['replacements'])):check('unique inverse '+str(i),inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('whole-file inverse',inverse.encode()==old_raw)
old_defs={n.name:n for n in ast.parse(old_raw).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};defs={n.name:n for n in ast.parse(current).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
for name,node in old_defs.items():
 if name not in ('Result','_verify'):check('unchanged reader AST '+name,ast.dump(node,include_attributes=False)==ast.dump(defs[name],include_attributes=False))
# I transform only reported data in memory. No producer publication or filesystem identity is claimed.
for i,(helper,row) in enumerate(PREP['helpers'].items()):
 argv=row['argv'];row['compiler_resource_root']=argv[argv.index('-resource-dir')+1];refs={};folder='held-helper' if helper=='owned_held_writer' else 'helpers'
 for j,(stage,suffix) in enumerate((('preprocess','before'),('compile','after'))):
  path='fixed-preparation/'+folder+'/'+helper+'.'+suffix+'.resolution.json';raw=body({'synthetic_reference_only':helper+':'+stage})
  refs[stage]=dict(path=m.SOURCE_ROOT+'/.test_output/postreport-descriptive-native/'+path,published=True,error=None,temporary_path=m.PREPARATION+'/'+folder+'/.owned-capture-synthetic_'+str(i)+'_'+str(j),temporary_removed=True,nlink=1,bytes=len(raw),sha256=sha(raw),device=999,inode=100+i*2+j)
  INDEX[path]=(len(raw),sha(raw))
 row['dependency_resolution']=refs
# I synthesize reference bodies only in memory, never actual command execution.
PREP['helper_commands']=dict(environment_sha256='a'*64,commands={},resources={})
REFS=[]
for i,key in enumerate(m.capture_policy.COMMAND_KEYS):
 group,name=key.split(':');path='fixed-preparation/'+group+'/'+name+'/command.json';REFS.append(('commands',key,path,m.capture_policy.MAX_COMMAND_RECEIPT))
for group,_ in m.capture_policy.GROUPS:
 path='fixed-preparation/'+group+'/compiler-resource-resolution.json';REFS.append(('resources',group,path,m.capture_policy.MAX_RESOURCE_RECEIPT))
for i,(kind,key,path,limit) in enumerate(REFS):
 raw=body({'synthetic_unverified_body':key});absolute=m.OUTPUT+'/'+path
 PREP['helper_commands'][kind][key]=dict(path=absolute,published=True,error=None,temporary_path=absolute.rpartition('/')[0]+'/.owned-capture-command_schema_'+str(i),temporary_removed=True,nlink=1,bytes=len(raw),sha256=sha(raw),device=999,inode=1000+i)
 INDEX[path]=(len(raw),sha(raw))
old_test=(B/'check_reader_inputs.py').read_bytes();keep={'Case','bad','pass_case','source_data_and_caps','mutations','stat_mode','replace_record_root','authored_controls'}
ns=dict(BASE=B,PREP=PREP,DOC=DOC,INDEX=INDEX,INTENT=INTENT,RESOURCE=RESOURCE,POLICY=POLICY,m=m,copy=copy,json=json,hashlib=hashlib,ast=ast,sys=sys,types=types,patch=patch,check=check,sha=sha,body=body)
def refuse(name,action,kind=None):
 caught=None
 try:action()
 except Exception as error:caught=error
 check(name+' refuses',caught is not None and (kind is None or isinstance(caught,kind)))
 if kind is m.InputsRefusal:check(name+' fixed private refusal',caught.args==('I refuse my prepared input correspondence.',) and caught.__cause__ is None and caught.__context__ is None)
 return caught
ns['refuse']=refuse
selected=[n for n in ast.parse(old_test).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in keep];check('historical pure definitions selected unchanged',len(selected)==len(keep));exec(compile(ast.Module(body=selected,type_ignores=[]),'<unchanged-trusted-pure-input-controls>','exec'),ns)
Case=ns['Case'];bad=ns['bad'];pass_case=ns['pass_case'];c=Case();args=c.arguments()
with contextlib.ExitStack() as stack:
 spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid schema IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'))]
 result=m.verify(*args)
check('pure kernel named IO zero',all(spy.call_count==0 for spy in spies))
command_paths=tuple(sorted(path for kind,key,path,limit in REFS if kind=='commands'));resource_paths=tuple(sorted(path for kind,key,path,limit in REFS if kind=='resources'))
check('ten command document descriptors',result.helper_command_documents==10 and result.helper_command_paths==command_paths)
check('two resource document descriptors',result.compiler_resource_resolution_documents==2 and result.compiler_resource_resolution_paths==resource_paths)
check('old counts and closed namespace unchanged',(result.dependency_resolution_documents,len(result.closed_input_paths),result.roles,result.retained_files,result.helper_dependencies,result.observer_files)==(6,120,117,114,5,84))
check('twelve new refs and open frontier',len(result.references)==153 and len(result.remaining_preparation_paths)==29 and set(command_paths+resource_paths)<=set(result.remaining_preparation_paths) and not set(command_paths+resource_paths)&set(result.closed_input_paths))
check('exact new reference roles',{r.role for r in result.references if r.path in command_paths+resource_paths}=={'helper_command:'+key for key in m.capture_policy.COMMAND_KEYS}|{'compiler_resource_resolution:'+group for group,_ in m.capture_policy.GROUPS})
check('existing pending obligations unchanged',result.semantic_obligations==m.PENDING and 'raw_helper_commands_dependency_rules_images_and_captures' in m.PENDING)
for key,value in dataclasses.asdict(result).items():
 if type(value) is bool:check('authority flag unchanged '+key,value is (key=='reported_copy_relations_match'))
refuse('frozen counts',lambda:setattr(result,'helper_command_documents',0),dataclasses.FrozenInstanceError)
# Old/new schemas cannot substitute for each other; all old assertions remain in their original files.
old=types.ModuleType('command_schema_previous_reader');sys.modules[old.__name__]=old;exec(compile(old_raw,'<trusted-pinned-reader-inputs>','exec'),old.__dict__)
refuse('previous schema refuses successor block',lambda:old.verify(*args),old.InputsRefusal)
legacy=Case();legacy.p.pop('helper_commands');check('previous schema still accepts pinned preceding shape',old.verify(*legacy.arguments()).reported_copy_relations_match)
refuse('successor refuses missing block',lambda:m.verify(*legacy.arguments()),m.InputsRefusal)
for name in ('source_data_and_caps','mutations','authored_controls'):ns[name]()
for key in ('environment_sha256','commands','resources'):
 bad('required public key '+key,lambda c,key=key:c.p['helper_commands'].pop(key))
bad('extra public key',lambda c:c.p['helper_commands'].update(extra=None))
for value in ('A'*64,'a'*63,None,False,[],0,'secret-path'):
 bad('environment digest exact '+repr(value),lambda c,value=value:c.p['helper_commands'].__setitem__('environment_sha256',value))
c=Case();c.p['helper_commands']['environment_sha256']='b'*64;pass_case('subset digest not derived from full environment digest',c)
for kind in ('commands','resources'):
 bad('extra reference key '+kind,lambda c,kind=kind:c.p['helper_commands'][kind].update(extra=copy.deepcopy(next(iter(c.p['helper_commands'][kind].values())))))
 for invalid in ([],None,0,True):bad('reference map type '+kind+'/'+repr(invalid),lambda c,kind=kind,invalid=invalid:c.p['helper_commands'].__setitem__(kind,invalid))
for kind,key,path,limit in REFS:
 label=kind+':'+key
 pass_case('paired full reference pass '+label)
 def refchange(mode):
  def change(c):
   refs=c.p['helper_commands'][kind];row=refs[key]
   if mode=='missing':refs.pop(key)
   elif mode=='missing-index':c.index.pop(path)
   elif mode=='hash':c.index[path]=(row['bytes'],'f'*64)
   elif mode=='size':c.index[path]=(row['bytes']+1,row['sha256'])
   elif mode=='path':row['path']+='/extra'
   elif mode=='foreign-parent':row['temporary_path']='/other/.owned-capture-safe'
  return change
 for mode in ('missing','missing-index','hash','size','path','foreign-parent'):bad('full reference '+label+'/'+mode,refchange(mode))
 ref=PREP['helper_commands'][kind][key];absolute=ref['path']
 for field in ref:
  row=dict(ref);row.pop(field);refuse('reference missing field '+label+'/'+field,lambda row=row:m._capture_reference(row,absolute,limit))
 for field,value in [('extra',None),('published',1),('published',False),('temporary_removed',1),('temporary_removed',False),('error','private-error'),('nlink',True),('nlink',0),('nlink',2),('bytes',True),('bytes',0),('bytes',limit+1),('sha256','A'*64),('device',True),('device',-1),('device',1<<127),('inode',True),('inode',0),('inode',1<<127)]:
  row=dict(ref);row[field]=value;refuse('reference strict field '+label+'/'+field+'/'+repr(value),lambda row=row:m._capture_reference(row,absolute,limit))
 for suffix in ('','x'*201,'x.y','x/y','../x','é','x\n'):
  row=dict(ref,temporary_path=absolute.rpartition('/')[0]+'/.owned-capture-'+suffix);refuse('reference temporary suffix '+label+'/'+repr(suffix),lambda row=row:m._capture_reference(row,absolute,limit))
 for size in (1,limit):
  row=dict(ref,bytes=size,device=(1<<127)-1,inode=(1<<127)-1,temporary_path=absolute.rpartition('/')[0]+'/.owned-capture-'+'a'*200)
  check('direct exact reference limit '+label+'/'+str(size),m._capture_reference(row,absolute,limit)==((1<<127)-1,(1<<127)-1))
 # Coherent maximum references pass the complete actual schema; one over refuses with matching inventory.
 for size,accepted in ((limit,True),(limit+1,False)):
  c=Case();c.p['helper_commands'][kind][key]['bytes']=size;c.index[path]=(size,ref['sha256'])
  if accepted:pass_case('full exact reference limit '+label,c)
  else:refuse('full one over reference limit '+label,lambda c=c:m.verify(*c.arguments()),m.InputsRefusal)
 for target in ('resolution','restored','retained','image'):
  c=Case();row=c.p['helper_commands'][kind][key]
  other=c.p['helpers']['query_identity']['dependency_resolution']['preprocess'] if target=='resolution' else next(iter(c.p['restored']['files'].values())) if target=='restored' else next(iter(c.p['retained_inputs']['files'].values())) if target=='retained' else c.p['helpers']['owned_held_writer']['image']
  row.update(device=other['device'],inode=other['inode']);refuse('cross identity '+label+'/'+target,lambda c=c:m.verify(*c.arguments()),m.InputsRefusal)
for i,(kind,key,path,limit) in enumerate(REFS):
 for other_kind,other_key,_,_ in REFS[i+1:]:
  c=Case();row=c.p['helper_commands'][kind][key];other=c.p['helper_commands'][other_kind][other_key];row.update(device=other['device'],inode=other['inode']);refuse('publication pair alias '+key+'/'+other_key,lambda c=c:m.verify(*c.arguments()),m.InputsRefusal)
c=Case();a=c.p['helper_commands']['commands'][m.capture_policy.COMMAND_KEYS[0]];other=c.p['helper_commands']['resources']['held-helper'];a.update(device=other['device']+1,inode=other['inode']);pass_case('same inode on a different device remains allowed',c)
# Every helper metadata size obeys the actual shared policy, with coherent inventory.
for name in m.HELPERS:
 for size,accepted in ((m.capture_policy.MAX_HELPER_IMAGE,True),(m.capture_policy.MAX_HELPER_IMAGE+1,False)):
  c=Case();row=c.p['helpers'][name];row['image']['size']=size;path=row['path'].split('/postreport-descriptive-native/')[1];c.index[path]=(size,row['image']['sha256'])
  if accepted:pass_case('image exact shared bound '+name,c)
  else:refuse('image one over shared bound '+name,lambda c=c:m.verify(*c.arguments()),m.InputsRefusal)
for cap in ('MAX_COMMAND_RECEIPT','MAX_RESOURCE_RECEIPT','MAX_HELPER_IMAGE'):
 for invalid in (True,0):
  with patch.object(m.capture_policy,cap,invalid):refuse('typed capture policy '+cap+'/'+repr(invalid),lambda:m.verify(*Case().arguments()),m.InputsRefusal)
# Reference-only acceptance does not validate these deliberately non-receipt bodies.
check('unverified bodies remain frontier data',all(INDEX[path]==(PREP['helper_commands'][kind][key]['bytes'],PREP['helper_commands'][kind][key]['sha256']) for kind,key,path,limit in REFS) and not result.full_preparation_semantics_checked)
# The unchanged parser enforces its own string/byte/depth/value/token rules.
check('existing JSON parser exact AST',ast.dump(old_defs['_json'],include_attributes=False)==ast.dump(defs['_json'],include_attributes=False))
for raw in (b'{"a":1,"a":2}',b'{"a":1.0}',b'{"a":NaN}',b'{"a":"\\ud800"}',b'{"a":"\xff"}'):
 refuse('strict JSON retained '+repr(raw),lambda raw=raw:m._json(raw,1024))
reserve=12*65536+4096+512;bound=63463936+reserve;check('approved prepared reserve arithmetic',reserve==791040 and bound==64254976 and bound<m.MAX_PREPARED)
padding=b' '*(bound-2)+b'{}';check('actual parser reserved byte envelope',m._json(padding,m.MAX_PREPARED)=={})
# I separately exercise actual full cap and one-over before decoding. These are envelope controls, not full schema maxima.
padding=b' '*(m.MAX_PREPARED-2)+b'{}';check('actual parser full byte cap',m._json(padding,m.MAX_PREPARED)=={});refuse('actual parser byte one-over',lambda:m._json(padding+b' ',m.MAX_PREPARED))
for error in (KeyboardInterrupt('private'),SystemExit(23)):
 with patch.object(m,'_json',side_effect=error):
  caught=None
  try:m.verify(*Case().arguments())
  except BaseException as raised:caught=raised
  check('interrupt identity '+type(error).__name__,caught is error)
with patch.object(m,'_json',side_effect=RuntimeError('private-source-path')):refuse('ordinary fixed private error',lambda:m.verify(*Case().arguments()),m.InputsRefusal)
tree=ast.parse(current);imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}|{a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names};check('new exact trusted import surface',imports=={'dataclasses','hashlib','json','math','re','stat','reader_roots','reader_admission','helper_build_argv','helper_capture_policy'})
check('no IO exec or CLI in reader',not any(isinstance(n,ast.Name) and n.id in ('exec','eval','__name__','argparse','open') or isinstance(n,ast.Attribute) and n.attr in ('argv','read_bytes','open','resolve') for n in ast.walk(tree)))
check('Puck unchanged',sha((B.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='helper_command_reference_schema_source_data_controls',count=len(checks),checks=checks,result=dataclasses.asdict(result),source_sha256=sha(current),fixture_manifest_sha256=sha((B/'reader-inputs-model.json').read_bytes()),fixture_files_verified=len(model['files']),fixture_transformed_only_in_memory=True,reference_bytes_synthetic=True,receipt_body_semantics_checked=False,single_capture_kernel_or_ten_command_caller_integrated=False,temporary_FD_models_created=False,source_host_authenticated=False,full_controller_import_executed=False,native_execution=False,release_accepted=False),sort_keys=True))
