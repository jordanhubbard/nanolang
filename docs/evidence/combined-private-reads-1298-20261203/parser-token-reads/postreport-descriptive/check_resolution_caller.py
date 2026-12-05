"""I compose actual pure gates over retained bytes and synthetic helper observations."""
import ast,builtins,contextlib,copy,dataclasses,hashlib,importlib.util,json,os,shlex,sys,types
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I fail resolution caller control: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def load(name):
 spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','reader_inputs','reader_provider','helper_dependencies','reader_dependency_resolution','reader_helper_resolutions','reader_preparation'):m=load(name)
h=m.helper_resolutions;cache={}
def refuse(label,fn,kind):
 caught=None
 try:fn()
 except Exception as e:caught=e
 check(label+' refusal',type(caught) is kind)
 check(label+' privacy',caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False and caught.args==(('I refuse my helper resolution caller correspondence.',) if kind is h.HelperResolutionRefusal else ('I refuse my preparation reader composition.',)))
 return caught
model=json.loads((B/'reader-preparation-model.json').read_bytes());provenance=json.loads((B/'reader-preparation-provenance.json').read_bytes())
def dataset(meta,label):
 data={};root=Path(meta['root'])
 for path,row in meta['files'].items():
  raw=(root/path).read_bytes();check('retained bytes '+label+'/'+path,len(raw)==row['bytes'] and sha(raw)==row['sha256']);data[path]=cache.setdefault(row['sha256'],raw)
 prepared=json.loads(data['documents/prepared.json']);pairs=[]
 for helper,row in prepared['helpers'].items():
  resource=row['argv'][row['argv'].index('-resource-dir')+1];row['compiler_resource_root']=resource;row['dependency_resolution']={};folder='held-helper' if helper=='owned_held_writer' else 'helpers'
  for stage,suffix in [('preprocess','before'),('compile','after')]:
   keys=sorted(row['dependencies'],reverse=stage=='compile');raw=('owned-helper: '+' '.join(shlex.quote(key) for key in keys)+'\n').encode();value=dict(kind='helper_dependency_resolution',version=1,stage=stage,helper=helper,raw_bytes=len(raw),raw_sha256=sha(raw),source=row['source']['path'],allowed_roots=[prepared['tools']['record']['sdk_resolved'],resource],tokens=[dict(raw=key,resolved=key) for key in keys]);receipt=body(value);base='fixed-preparation/'+folder+'/'+helper+'.'+suffix
   data[base+'.d']=raw;data[base+'.resolution.json']=receipt;row[stage+'_dep_sha256']=sha(raw)
   row['dependency_resolution'][stage]=dict(path=m.inputs.OUTPUT+'/'+base+'.resolution.json',published=True,error=None,temporary_path=m.inputs.PREPARATION+'/'+folder+'/.owned-capture-synthetic_'+str(len(pairs)),temporary_removed=True,nlink=1,bytes=len(receipt),sha256=sha(receipt),device=1<<100,inode=len(pairs)+1);pairs.append((helper+':'+stage,raw,receipt))
 data['documents/prepared.json']=body(prepared);index=tuple((p,len(raw),sha(raw)) for p,raw in sorted(data.items()))
 documents=tuple((n,data['fixed-preparation/inputs/'+n+'.json']) for n in m.inputs.DOCS)
 source=(('tree',data['fixed-preparation/inputs/provider-source-tree.txt']),('commit',(B/'reader-original-product.commit.txt').read_bytes()),('catalog',(B/'reader-source-catalog.json').read_bytes()),('bootstrap-policy',(B/'reader-source-provider-sources.json').read_bytes()),('generated-index',data['fixed-preparation/inputs/generated-index.json']),('restoration-policy',(B/'reader-admission-restore-policy.json').read_bytes()))
 provider=tuple((name,data['entry-inputs/'+filename]) for name,filename in [('zip','provider.zip'),('metadata','provider-metadata.json'),('job','provider-job.json')]);admission=(('restore-intent',data['fixed-preparation/restore-intent.json']),('original-resources',data['fixed-preparation/admission.json']),*((n,data['resources/'+n+'/admission.json']) for n in m.admission.LABELS))
 return (data['documents/prepared.json'],documents,index,source,provider,admission,tuple(pairs))
def helper_args(args):return tuple(args[:3])+(dict(args[3])['restoration-policy'],dict(args[5])['restore-intent'],dict(args[5])['original-resources'],args[6])
args=dataset(model,'315');args312=dataset(provenance['variant_312'],'312');results=[]
for label,a in [('3.15.2',args),('3.12.3',args312)]:
 with contextlib.ExitStack() as stack:
  spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid pure composition IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'))]
  result=m.verify(*a)
 check('actual pure composition named IO zero '+label,all(s.call_count==0 for s in spies));results.append(result)
 check('original source/tree preserved '+label,(result.original_source_records,result.original_tree_rows,result.original_tree_oid)==(5465,678632,m.source.git_tree.ORIGINAL_TREE))
 check('failed original provider preserved '+label,(result.original_provider_run,result.original_provider_job,result.original_provider_artifact,result.original_provider_conclusion)==(47308684183,144958147517,15830416017,'failure'))
 check('producer variant binding '+label,result.producer_python_version==label)
 check('original restore/resources preserved '+label,(result.original_restored_files,result.original_restored_bytes,result.resource_documents,result.resource_refreshes)==(13,52644168,9,7))
 check('new required component order '+label,tuple(n for n,_ in result.components)==('inputs','helper_resolutions','restoration','resources','provider','source'))
 helper=dict(result.components)['helper_resolutions']
 check('six body documents and unchanged authority '+label,result.helper_resolution_documents==helper.documents==6 and result.partial_composition and len(result.untransported_source_paths)==1394)
 check('same prepared/index digest '+label,helper.prepared_sha256==sha(a[0]) and helper.inventory_sha256==result.inventory_sha256)
 check('six child bodies fixed stage order '+label,tuple((r.helper,r.stage) for r in helper.resolutions)==h.PAIRS)
 check('six validated paths stay descriptive '+label,len(helper.validated_resolution_paths)==6 and not helper.publication_caller_outcome_checked and not helper.source_host_authenticated)
 check('single inventory references '+label,all((r.path,r.bytes,r.sha256) in a[2] for r in result.references) and result.unreferenced_paths==() and not result.full_artifact_reference_closure_checked)
 for obj,true in ((result,'partial_composition'),(helper,'reported_relations_match'),*((r,'reported_token_path_relations_match') for r in helper.resolutions)):
  for field in dataclasses.fields(obj):
   if field.type is bool:check('authority '+label+'/'+type(obj).__name__+'/'+field.name,getattr(obj,field.name) is (field.name==true))
# I mutate independent input bytes and inventory or prepared counterparts as needed.
def sync(a,prepared=None,pairs=None,index=None):
 values=list(a);table={p:(size,digest) for p,size,digest in (index or a[2])}
 if prepared is not None:values[0]=body(prepared);table['documents/prepared.json']=(len(values[0]),sha(values[0]))
 if pairs is not None:values[6]=tuple(pairs)
 values[2]=tuple((p,*row) for p,row in sorted(table.items()));return tuple(values)
for number,(label,raw,receipt) in enumerate(args[6]):
 for mode in ('raw','receipt','swapped-stage','wrong-source','wrong-roots','wrong-canonical','extra-field','index-only'):
  pairs=list(args[6]);prepared=json.loads(args[0]);helper,stage=label.split(':');row=prepared['helpers'][helper];folder='held-helper' if helper=='owned_held_writer' else 'helpers';base='fixed-preparation/'+folder+'/'+helper+('.before' if stage=='preprocess' else '.after');index=dict((p,(s,d)) for p,s,d in args[2])
  if mode=='raw':pairs[number]=(label,raw+b' ',receipt)
  elif mode=='receipt':pairs[number]=(label,raw,receipt+b' ')
  elif mode=='swapped-stage':pairs[number]=(label,raw,args[6][number^1][2])
  elif mode=='index-only':index[base+'.resolution.json']=(len(receipt),'f'*64)
  else:
   v=json.loads(receipt)
   if mode=='wrong-source':v['source']='/foreign/source.c'
   if mode=='wrong-roots':v['allowed_roots'][0]='/foreign/SDK'
   if mode=='wrong-canonical':v['tokens'][0]['resolved']='/foreign/header.h'
   if mode=='extra-field':v['native_execution']=True
   changed=body(v);pairs[number]=(label,raw,changed);index[base+'.resolution.json']=(len(changed),sha(changed));row['dependency_resolution'][stage].update(bytes=len(changed),sha256=sha(changed))
  bad=sync(args,prepared,pairs,tuple((p,*r) for p,r in index.items()));refuse('body binding '+label+'/'+mode,lambda bad=bad:h.verify(*helper_args(bad)),h.HelperResolutionRefusal)
for changed in (list(args[6]),args[6][:-1],tuple(reversed(args[6])),args[6]+args[6][:1],(('unknown',args[6][0][1],args[6][0][2]),)+args[6][1:],((args[6][0][0],bytearray(args[6][0][1]),args[6][0][2]),)+args[6][1:]):
 a=list(args);a[6]=changed;refuse('required exact helper group',lambda a=a:h.verify(*helper_args(a)),h.HelperResolutionRefusal)
caught=None
try:m.verify(*args[:6])
except TypeError as e:caught=e
check('old composition signature refuses',caught is not None)
check('required public seventh argument',len(next(n for n in ast.parse((B/'reader_preparation.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='verify').args.args)==7)
for raw,receipt in ((b'',args[6][0][2]),(args[6][0][1],b''),(b'x'*(8*1024**2+1),args[6][0][2]),(args[6][0][1],b'x'*(32*1024**2+1)),(args[6][0][1],bytearray(args[6][0][2]))):
 a=list(args);pairs=list(args[6]);pairs[0]=(pairs[0][0],raw,receipt);a[6]=tuple(pairs)
 with patch.object(h.inputs,'verify',side_effect=RuntimeError('I must refuse before strict inputs.')) as spy:
  refuse('helper packet byte/type admission',lambda a=a:h.verify(*helper_args(a)),h.HelperResolutionRefusal);check('helper cap refusal before any child',spy.call_count==0)
# Ordered private wiring controls reuse actual results explicitly, never as public attestation inputs.
GATES=(('inputs',m.inputs,'verify'),('helper_resolutions',h,'verify'),('restoration',m.admission,'verify_restore'),('resources',m.admission,'verify_resources'),('provider',m.provider,'verify'),('source',m.source,'verify_original'))
@contextlib.contextmanager
def wiring(overrides=None):
 children=dict(results[0].components);calls=[];overrides=overrides or {}
 with contextlib.ExitStack() as stack:
  for name,module,method in GATES:
   def call(*passed,name=name):
    calls.append((name,passed));value=overrides.get(name,children[name])
    if isinstance(value,BaseException):raise value
    return value
   stack.enter_context(patch.object(module,method,side_effect=call))
  yield calls
with wiring() as calls:
 check('private wiring exact positive',m.verify(*args)==results[0]);check('ordered six gates',[n for n,a in calls]==[n for n,_,_ in GATES]);check('same helper caller objects',all(x is y for x,y in zip(calls[1][1],helper_args(args))))
for position,(name,module,method) in enumerate(GATES):
 child=dict(results[0].components)[name]
 for wrong in (None,object()):
  with wiring({name:wrong}) as calls:refuse('exact typed component '+name,lambda:m.verify(*args),m.CompositionRefusal);check('type refusal stops next gate '+name,len(calls)==position+1)
 for field in dataclasses.fields(child):
  if field.type is bool:
   with wiring({name:dataclasses.replace(child,**{field.name:not getattr(child,field.name)})}):refuse('component boolean '+name+'/'+field.name,lambda:m.verify(*args),m.CompositionRefusal)
 for error in (RuntimeError('private credentials'),KeyboardInterrupt('private'),SystemExit(17)):
  with wiring({name:error}) as calls:
   if type(error) is RuntimeError:refuse('component ordinary private error '+name,lambda:m.verify(*args),m.CompositionRefusal)
   else:
    caught=None
    try:m.verify(*args)
    except BaseException as e:caught=e
    check('component interrupt identity '+name+'/'+type(error).__name__,caught is error)
   check('error ordering '+name,len(calls)==position+1)
for field,value in [('prepared_sha256','f'*64),('inventory_sha256','f'*64),('documents',5),('validated_resolution_paths',())]:
 with wiring({'helper_resolutions':dataclasses.replace(dict(results[0].components)['helper_resolutions'],**{field:value})}):refuse('shared helper binding '+field,lambda:m.verify(*args),m.CompositionRefusal)
for method in ('inputs','body'):
 module,attr=(h.inputs,'verify') if method=='inputs' else (h.resolution,'verify')
 for sentinel in (RuntimeError('private path'),KeyboardInterrupt('private'),SystemExit(19)):
  with patch.object(module,attr,side_effect=sentinel):
   if type(sentinel) is RuntimeError:refuse('helper private '+method,lambda:h.verify(*helper_args(args)),h.HelperResolutionRefusal)
   else:
    caught=None
    try:h.verify(*helper_args(args))
    except BaseException as e:caught=e
    check('helper interrupt identity '+method+'/'+type(sentinel).__name__,caught is sentinel)
# Exact source scope and import/IO surfaces remain reviewable.
delta=json.loads((B/'resolution-caller-delta.json').read_bytes());before=(B/delta['archive']).read_bytes();current=(B/'reader_preparation.py').read_bytes();inverse=current.decode()
check('composition source epochs',sha(before)==delta['before_sha256'] and sha(current)==delta['after_sha256'] and sha((B/'reader_helper_resolutions.py').read_bytes())==delta['new_module_sha256'])
for row in reversed(delta['replacements']):check('unique composition inverse',inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('whole composition inverse',inverse.encode()==before)
for filename in ('reader_preparation.py','reader_helper_resolutions.py'):
 tree=ast.parse((B/filename).read_bytes());check('no IO or source execution '+filename,not any(isinstance(n,ast.Name) and n.id in ('open','exec','eval','__name__') or isinstance(n,ast.Attribute) and n.attr in ('open','read_bytes','argv') for n in ast.walk(tree)))
check('Puck unchanged',sha((B.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
print(json.dumps(dict(kind='helper_resolution_caller_and_composition_data_controls',count=len(checks),checks=checks,results=[dataclasses.asdict(r) for r in results],actual_pure_compositions=2,all_retained_datasets_hash_checked=True,synthetic_helper_observations_only_in_memory=True,private_wiring_uses_mocked_actual_child_results=True,temporary_FD_models_created=False,composition_FD_modes_accepted=False,source_host_authenticated=False,full_controller_import_executed=False,native_execution=False,release_accepted=False),sort_keys=True))
