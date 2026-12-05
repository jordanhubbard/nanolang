"""I test strict reported receipt references using retained data, never native code."""
import ast,builtins,contextlib,copy,dataclasses,hashlib,importlib.util,json,os,re,sys,types
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail receipt schema control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','reader_inputs'):m=load(name)
model=json.loads((B/'reader-inputs-model.json').read_bytes());root=Path(model['root'])
for name,row in model['files'].items():
 raw=(root/name).read_bytes();check('retained fixture hash '+name,len(raw)==row['bytes'] and sha(raw)==row['sha256'])
PREP=json.loads((root/'documents/prepared.json').read_bytes());DOC={name:json.loads((root/'fixed-preparation/inputs'/(name+'.json')).read_bytes()) for name in m.DOCS}
POLICY=(B/'reader-admission-restore-policy.json').read_bytes();INTENT=(root/'fixed-preparation/restore-intent.json').read_bytes();RESOURCE=(root/'fixed-preparation/admission.json').read_bytes();INDEX={p:(v['bytes'],v['sha256']) for p,v in model['files'].items()}
delta=json.loads((B/'receipt-schema-delta.json').read_bytes());old_raw=(B/delta['archive']).read_bytes();current=(B/'reader_inputs.py').read_bytes()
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
# I reuse historical pure control function ASTs unchanged with this schema's successor data.
old_test=(B/'check_reader_inputs.py').read_bytes();keep={'Case','bad','pass_case','source_data_and_caps','mutations','stat_mode','replace_record_root','authored_controls','exceptions_and_static'}
ns=dict(BASE=B,PREP=PREP,DOC=DOC,INDEX=INDEX,INTENT=INTENT,RESOURCE=RESOURCE,POLICY=POLICY,m=m,copy=copy,json=json,hashlib=hashlib,ast=ast,sys=sys,types=types,patch=patch,check=check,sha=sha,body=body)
def refuse(name,action,kind=None):
 caught=None
 try:action()
 except Exception as e:caught=e
 check(name+' refuses',caught is not None and (kind is None or isinstance(caught,kind)))
 if kind is m.InputsRefusal:check(name+' fixed private refusal',caught.args==('I refuse my prepared input correspondence.',) and caught.__cause__ is None and caught.__context__ is None)
 return caught
ns['refuse']=refuse
selected=[n for n in ast.parse(old_test).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in keep];check('all historical pure definitions selected',len(selected)==len(keep))
exec(compile(ast.Module(body=selected,type_ignores=[]),'<unchanged-trusted-historical-pure-input-controls>','exec'),ns)
Case=ns['Case'];bad=ns['bad'];pass_case=ns['pass_case']
c=Case();args=c.arguments()
with contextlib.ExitStack() as stack:
 spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid schema-kernel IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'))]
 result=m.verify(*args)
check('pure kernel named IO calls zero',all(s.call_count==0 for s in spies))
paths=tuple(sorted(p for p in INDEX if p.endswith('.resolution.json')))
check('six descriptive documents and exact sorted paths',result.dependency_resolution_documents==6 and result.dependency_resolution_paths==paths)
check('input closure unchanged',len(result.closed_input_paths)==120 and not any(p.endswith('.resolution.json') for p in result.closed_input_paths))
check('receipt frontier remains open',set(paths)<=set(result.remaining_preparation_paths) and len(result.remaining_preparation_paths)==17)
refs=[r for r in result.references if r.role.startswith('dependency_resolution:')]
check('six exact reference roles',len(refs)==6 and {r.role for r in refs}=={'dependency_resolution:'+name+':'+stage for name in m.HELPERS for stage in ('preprocess','compile')})
check('source role counts unchanged',result.roles==117 and result.retained_files==114 and result.helper_dependencies==5 and result.observer_files==84 and len(result.references)==141)
for key,value in dataclasses.asdict(result).items():
 if type(value) is bool:check('unchanged authority flag '+key,value is (key=='reported_copy_relations_match'))
check('pending unchanged including raw helper obligation',result.semantic_obligations==m.PENDING and len(m.PENDING)==8 and 'raw_helper_commands_dependency_rules_images_and_captures' in m.PENDING)
refuse('frozen descriptive result',lambda:setattr(result,'dependency_resolution_documents',0),dataclasses.FrozenInstanceError)
# A reference-only kernel deliberately accepts non-receipt body bytes with matching inventory refs.
check('body semantics explicitly unverified',all(INDEX[r.path]==(r.bytes,r.sha256) for r in refs) and not result.full_preparation_semantics_checked)
# Old strict reader refuses successor fields; no compatibility skip is added.
old=types.ModuleType('receipt_schema_old_reader');sys.modules[old.__name__]=old;exec(compile(old_raw,'<trusted-old-prepared-reader>','exec'),old.__dict__)
refuse('historical schema rejects new fields',lambda:old.verify(*args),old.InputsRefusal)
# Existing pure refusal guards and their authored counterchecks run unchanged against the successor schema.
for name in ('source_data_and_caps','mutations','authored_controls','exceptions_and_static'):ns[name]()
# Every role/folder receives an independent paired positive and binding-negative family.
for helper in m.HELPERS:
 for stage in ('preprocess','compile'):
  label=helper+':'+stage;c=Case();row=c.p['helpers'][helper];ref=row['dependency_resolution'][stage]
  pass_case('schema role paired pass '+label,c)
  def change(mode):
   def mutation(c):
    row=c.p['helpers'][helper];ref=row['dependency_resolution'][stage];path=ref['path'].split('/postreport-descriptive-native/')[1]
    if mode=='missing':row['dependency_resolution'].pop(stage)
    elif mode=='unknown':row['dependency_resolution']['other']=dict(ref)
    elif mode=='path':ref['path']=ref['path'].replace('/'+helper+'.','/wrong-helper.')
    elif mode=='stage':ref['path']=ref['path'].replace('.before.','.after.') if stage=='preprocess' else ref['path'].replace('.after.','.before.')
    elif mode=='missing-index':c.index.pop(path)
    elif mode=='index-hash':c.index[path]=(ref['bytes'],'f'*64)
    elif mode=='index-size':c.index[path]=(ref['bytes']+1,ref['sha256'])
    elif mode=='helper-field':row.pop('compiler_resource_root')
   return mutation
  for mode in ('missing','unknown','path','stage','missing-index','index-hash','index-size','helper-field'):bad('binding '+label+'/'+mode,change(mode))
# Direct actual reference-parser controls isolate schema bounds without repeating unrelated fixture scanning.
absolute=PREP['helpers']['query_identity']['dependency_resolution']['preprocess']['path'];ref=copy.deepcopy(PREP['helpers']['query_identity']['dependency_resolution']['preprocess'])
for key in ref:
 altered=dict(ref);altered.pop(key);refuse('reference missing '+key,lambda altered=altered:m._resolution_reference(altered,absolute))
for key,value in [('extra',None),('published',1),('published',False),('error','failed'),('temporary_removed',1),('temporary_removed',False),('nlink',True),('nlink',0),('nlink',2),('bytes',True),('bytes',0),('bytes',m.MAX_RESOLUTION_RECEIPT+1),('sha256','A'*64),('device',True),('device',-1),('device',1<<127),('inode',True),('inode',0),('inode',1<<127)]:
 altered=dict(ref);altered[key]=value;refuse('reference field '+key+'/'+repr(value),lambda altered=altered:m._resolution_reference(altered,absolute))
for suffix in ('','x'*201,'x.y','x/y','../x','é','x\n'):
 altered=dict(ref);altered['temporary_path']=absolute.rpartition('/')[0]+'/.owned-capture-'+suffix;refuse('temporary suffix '+repr(suffix),lambda altered=altered:m._resolution_reference(altered,absolute))
for path in ('/other/.owned-capture-x',absolute.rpartition('/')[0]+'-lookalike/.owned-capture-x'):
 altered=dict(ref);altered['temporary_path']=path;refuse('temporary parent '+path,lambda altered=altered:m._resolution_reference(altered,absolute))
for size in (1,m.MAX_RESOLUTION_RECEIPT):
 altered=dict(ref,bytes=size,device=(1<<127)-1,inode=(1<<127)-1,temporary_path=absolute.rpartition('/')[0]+'/.owned-capture-'+'a'*200)
 check('exact reference bounds '+str(size),m._resolution_reference(altered,absolute)==((1<<127)-1,(1<<127)-1))
for cap in (True,0):
 with patch.object(m,'MAX_RESOLUTION_RECEIPT',cap):refuse('typed receipt cap '+str(cap),lambda:m.verify(*Case().arguments()),m.InputsRefusal)
# Identity aliases are rejected regardless of helper iteration order or inode reuse on another device.
for other in ('receipt','restored','retained','helper-image'):
 def alias(c):
  target=c.p['helpers']['query_identity']['dependency_resolution']['preprocess']
  row=c.p['helpers']['owned_held_writer']['dependency_resolution']['compile'] if other=='receipt' else next(iter(c.p['restored']['files'].values())) if other=='restored' else next(iter(c.p['retained_inputs']['files'].values())) if other=='retained' else c.p['helpers']['owned_held_writer']['image']
  target.update(device=row['device'],inode=row['inode'])
 bad('source-host identity alias '+other,alias)
c=Case();a=c.p['helpers']['query_identity']['dependency_resolution']['preprocess'];b=c.p['helpers']['owned_fixture']['dependency_resolution']['compile'];a.update(device=b['device']+1,inode=b['inode']);pass_case('same inode on different device allowed',c)
# Per-helper resource roots remain distinct when consistently reported with argv.
c=Case();r=c.p['helpers']['owned_held_writer'];r['compiler_resource_root']+='/different';r['argv'][r['argv'].index('-resource-dir')+1]=r['compiler_resource_root'];pass_case('different separately queried resource root allowed',c)
for mode in ('outside','prefix','parent','noncanonical','missing-sdk','duplicate-sdk','wrong-sdk','missing-resource','duplicate-resource','wrong-resource'):
 def mutate(c):
  row=c.p['helpers']['query_identity'];argv=row['argv'];resource=row['compiler_resource_root'];parent=resource.rsplit('/',1)[0]
  if mode in ('outside','prefix','parent','noncanonical'):
   row['compiler_resource_root']={'outside':'/other/21','prefix':parent+'-lookalike/21','parent':parent,'noncanonical':resource+'/../21'}[mode]
   argv[argv.index('-resource-dir')+1]=row['compiler_resource_root']
  else:
   flag='-isysroot' if mode.endswith('sdk') else '-resource-dir';i=argv.index(flag)
   if mode.startswith('missing'):del argv[i:i+2]
   elif mode.startswith('duplicate'):argv.extend([flag,argv[i+1]])
   else:argv[i+1]='/wrong/root'
 bad('root argv '+mode,mutate)
# I exercise maximum admitted added-field values through the complete helper schema.
c=Case()
for row in c.p['helpers'].values():
 prefix=row['compiler_resource_root'].rsplit('/',1)[0]+'/'
 row['compiler_resource_root']=prefix+'a'*(4096-len(prefix));row['argv'][row['argv'].index('-resource-dir')+1]=row['compiler_resource_root']
 for ref in row['dependency_resolution'].values():
  ref.update(temporary_path=ref['path'].rpartition('/')[0]+'/.owned-capture-'+'x'*200,device=(1<<127)-1,inode=ref['inode']+(1<<126),bytes=m.MAX_RESOLUTION_RECEIPT)
  c.index[ref['path'].split('/postreport-descriptive-native/')[1]]=(ref['bytes'],ref['sha256'])
pass_case('maximum added fields through complete prepared helper schema',c)
check('added-field reserve covers actual serialized successor',len(c.arguments()[0])<63463936)
# I measure the approved reference/root byte reserve through the actual unchanged-cap prepared parser.
# Padding is whitespace in a bounded JSON document: it tests the byte envelope, not the full helper schema.
reserve=6*65536+3*16384+4096;bound=63017472+reserve
check('prepared envelope arithmetic',reserve==446464 and bound==63463936 and bound<m.MAX_PREPARED)
padded=b' '*(bound-2)+b'{}';check('actual prepared parser admits reserved byte envelope',m._json(padded,m.MAX_PREPARED)=={})
check('parser/False/PENDING ASTs unchanged',ast.dump(old_defs['_json'],include_attributes=False)==ast.dump(defs['_json'],include_attributes=False))
print(json.dumps(dict(kind='prepared_receipt_reference_schema_data_controls',count=len(checks),checks=checks,result=dataclasses.asdict(result),source_sha256=sha(current),fixture_manifest_sha256=sha((B/'reader-inputs-model.json').read_bytes()),fixture_files_verified=len(model['files']),fixture_transformed_only_in_memory=True,reference_bytes_synthetic=True,receipt_body_semantics_checked=False,temporary_FD_models_created=False,source_host_authenticated=False,full_controller_import_executed=False,full_reader_caller_integrated=False,composition_optimized_modes_accepted=False,native_execution=False,release_accepted=False),sort_keys=True))
