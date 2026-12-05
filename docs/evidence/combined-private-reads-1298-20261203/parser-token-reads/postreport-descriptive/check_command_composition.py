"""I exercise the actual current pure composition over two in-memory successors."""
import ast,builtins,contextlib,copy,dataclasses,hashlib,importlib.util,json,os,sys,types
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail current command composition control: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def load(name):
    spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','helper_build_argv','helper_capture_policy','reader_inputs','reader_provider','helper_dependencies','reader_dependency_resolution','reader_helper_resolutions','helper_command_deadline','reader_helper_capture','macho_image','reader_helper_commands','reader_preparation','helper_caller_model'):loaded=load(name)
m=sys.modules['reader_preparation'];models=loaded
FIXTURE_PINS={'reader-preparation-model.json':'7f57ca0cd80519fba1785e9e4f58e36a9ed91d0c947634041a58bc02c8594530','reader-preparation-provenance.json':'14afb1f65678c6a8d0c419149247895ee103c8f2cab1a86da746c3c7c04044f6'}
for name,digest in FIXTURE_PINS.items():check('original fixture epoch '+name,sha((B/name).read_bytes())==digest)
meta=json.loads((B/'reader-preparation-model.json').read_bytes());variant=json.loads((B/'reader-preparation-provenance.json').read_bytes())['variant_312'];check('two original142-member variants',len(meta['files'])==len(variant['files'])==142)
ns={'__file__':str(B/'command-producer-capture-model.py.txt')};exec(compile(Path(ns['__file__']).read_bytes(),'<trusted-serializer-method-data-model>','exec'),ns)
packets=[models.Packet(meta,m.helper_commands,ns['model'],check),models.Packet(variant,m.helper_commands,ns['model'],check,held_different=True)]
def arguments(packet):
    a=packet.arguments();data=packet.data
    source=(('tree',data['fixed-preparation/inputs/provider-source-tree.txt']),('commit',(B/'reader-original-product.commit.txt').read_bytes()),('catalog',(B/'reader-source-catalog.json').read_bytes()),('bootstrap-policy',(B/'reader-source-provider-sources.json').read_bytes()),('generated-index',data['fixed-preparation/inputs/generated-index.json']),('restoration-policy',a[3]))
    provider=tuple((name,data['entry-inputs/'+path]) for name,path in (('zip','provider.zip'),('metadata','provider-metadata.json'),('job','provider-job.json')))
    admission=(('restore-intent',a[4]),('original-resources',a[5]),*((name,data['resources/'+name+'/admission.json']) for name in m.admission.LABELS))
    return a[0],a[1],a[2],source,provider,admission,a[6],a[7],a[8],a[9]
args=[arguments(packet) for packet in packets];results=[]
for label,a in zip(('3.15.2','3.12.3'),args):
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid pure composition IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'),(Path,'resolve'))]
        result=m.verify(*a)
    check('actual seven-gate composition IO zero '+label,all(spy.call_count==0 for spy in spies));results.append(result)
    check('seven dependency-ordered components '+label,tuple(name for name,_ in result.components)==('inputs','helper_resolutions','helper_commands','restoration','resources','provider','source'))
    check('original source/tree counts '+label,(result.original_source_records,result.original_tree_rows,result.original_tree_oid)==(5465,678632,m.source.git_tree.ORIGINAL_TREE))
    check('original failed provider preserved '+label,(result.original_provider_run,result.original_provider_job,result.original_provider_artifact,result.original_provider_conclusion)==(47308684183,144958147517,15830416017,'failure'))
    check('original restoration/resources preserved '+label,(result.original_restored_files,result.original_restored_bytes,result.resource_documents,result.resource_refreshes)==(13,52644168,9,7))
    check('producer fingerprint variant preserved '+label,result.producer_python_version==label)
    check('new descriptive helper counts '+label,(result.helper_resolution_documents,result.helper_command_documents,result.helper_stream_documents,result.helper_resource_documents,result.helper_image_documents)==(6,10,20,2,3))
    check('inventory closes reported references only '+label,result.inventory_paths==190 and len(result.referenced_paths)==190 and result.unreferenced_paths==() and all((ref.path,ref.bytes,ref.sha256) in a[2] for ref in result.references) and not result.full_artifact_reference_closure_checked)
    check('reference records versus unique paths '+label,len(result.references)==(231 if label=='3.15.2' else 232) and len({ref.path for ref in result.references})==190)
    check('original source not transported '+label,len(result.untransported_source_paths)==1394 and not result.source_content_transport_checked)
    for field in dataclasses.fields(result):
        if field.type is bool:check('parent authority '+label+'/'+field.name,getattr(result,field.name) is (field.name=='partial_composition'))
    caller=dict(result.components)['helper_commands'];check('same child prepared/inventory '+label,caller.prepared_sha256==sha(a[0]) and caller.inventory_sha256==result.inventory_sha256)
    check('helper pending stays unauthenticated '+label,caller.semantic_obligations and not caller.publication_caller_outcome_checked and not caller.native_execution)
def refuse(label,fn):
    caught=None
    try:fn()
    except Exception as error:caught=error
    check(label+' refuses',type(caught) is m.CompositionRefusal)
    check(label+' private',caught.args==('I refuse my preparation reader composition.',) and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
    return caught
# I bind the full source inverse and preserve the original active-context failure.
delta=json.loads((B/'command-composition-delta.json').read_bytes());original=(B/delta['archive']).read_bytes();current=(B/'reader_preparation.py').read_bytes();check('before/after source epochs',sha(original)==delta['before_sha256'] and sha(current)==delta['after_sha256']);inverse=current.decode()
for row in reversed(delta['replacements']):check('unique composition source inverse',inverse.count(row['after'])==1);inverse=inverse.replace(row['after'],row['before'])
check('complete composition byte inverse',inverse.encode()==original)
old_defs={n.name:n for n in ast.parse(original).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};new_defs={n.name:n for n in ast.parse(current).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
for name,node in old_defs.items():
    if name not in ('Result','_verify','verify'):check('old composition definition unchanged '+name,ast.dump(node,include_attributes=False)==ast.dump(new_defs[name],include_attributes=False))
old=types.ModuleType('trusted_previous_preparation_composition');sys.modules[old.__name__]=old;exec(compile(original,'<hash-bound-trusted-old-composition>','exec'),old.__dict__)
outer=RuntimeError('synthetic-private-outer');old_error=None
try:raise outer
except RuntimeError:
    try:old.verify(b'',(),(),(),(),(),())
    except old.CompositionRefusal as error:old_error=error
    check('retained old source leaks active outer context',old_error is not None and old_error.__context__ is outer)
    refuse('corrected current active outer privacy',lambda:m.verify(b'',(),(),(),(),(),(),(),(),()))
check('source-bound original countermodel matches',json.loads((B/'command-composition-privacy-countermodel.json').read_bytes())['source_sha256']==sha(original))
# Actual complete byte groups are forwarded, never public cached Results.
a=args[0];base=results[0];children=dict(base.components)
GATES=(('inputs',m.inputs,'verify'),('helper_resolutions',m.helper_resolutions,'verify'),('helper_commands',m.helper_commands,'verify'),('restoration',m.admission,'verify_restore'),('resources',m.admission,'verify_resources'),('provider',m.provider,'verify'),('source',m.source,'verify_original'))
@contextlib.contextmanager
def wiring(overrides=None):
    overrides=overrides or {};calls=[]
    with contextlib.ExitStack() as stack:
        for name,module,method in GATES:
            def call(*passed,name=name):
                calls.append((name,passed));value=overrides.get(name,children[name])
                if isinstance(value,BaseException):raise value
                return value
            stack.enter_context(patch.object(module,method,side_effect=call))
        yield calls
with wiring() as calls:
    check('private wiring exact paired pass',m.verify(*a)==base);check('seven actual call positions',[name for name,_ in calls]==[name for name,_,_ in GATES])
    expected=tuple(a[:3])+(dict(a[3])['restoration-policy'],dict(a[5])['restore-intent'],dict(a[5])['original-resources'],*a[6:])
    check('helper caller identical argument objects',len(calls[2][1])==10 and all(left is right for left,right in zip(calls[2][1],expected)))
for position,(name,module,method) in enumerate(GATES):
    child=children[name]
    for wrong in (None,object()):
        with wiring({name:wrong}) as calls:refuse('exact component type '+name,lambda:m.verify(*a));check('wrong type halts at gate '+name,len(calls)==position+1)
    for field in dataclasses.fields(child):
        if field.type is bool:
            for wrong in (not getattr(child,field.name),int(getattr(child,field.name))):
                with wiring({name:dataclasses.replace(child,**{field.name:wrong})}) as calls:refuse('exact component flag '+name+'/'+field.name+'/'+repr(wrong),lambda:m.verify(*a));check('flag halts at gate '+name,len(calls)==position+1)
    for error in (RuntimeError('private component credentials'),KeyboardInterrupt('private'),SystemExit(31)):
        with wiring({name:error}) as calls:
            if isinstance(error,Exception):refuse('ordinary child exception '+name,lambda:m.verify(*a))
            else:
                caught=None
                try:m.verify(*a)
                except BaseException as raised:caught=raised
                check('interrupt exact identity '+name+'/'+type(error).__name__,caught is error)
            check('exception halts every later gate '+name,len(calls)==position+1)
c=children['helper_commands']
for field,wrong in (('prepared_sha256','f'*64),('inventory_sha256','f'*64),('commands',9),('streams',19),('resource_documents',True),('image_documents',2),('components',()),('references',()),('validated_paths',()),('validated_paths',tuple(reversed(c.validated_paths)))):
    with wiring({'helper_commands':dataclasses.replace(c,**{field:wrong})}) as calls:refuse('helper shared result '+field+'/'+type(wrong).__name__,lambda:m.verify(*a));check('shared helper refusal before restoration',len(calls)==3)
for position,pair in enumerate(c.components):
    name,nested=pair
    for field,wrong in (('prepared_sha256','f'*64),('semantic_obligations',()),('references',())):
        parts=list(c.components);parts[position]=(name,dataclasses.replace(nested,**{field:wrong}))
        with wiring({'helper_commands':dataclasses.replace(c,components=tuple(parts))}):refuse('nested component equality '+name+'/'+field,lambda:m.verify(*a))
    for field in dataclasses.fields(nested):
        if field.type is bool:
            parts=list(c.components);parts[position]=(name,dataclasses.replace(nested,**{field.name:not getattr(nested,field.name)}))
            with wiring({'helper_commands':dataclasses.replace(c,components=tuple(parts))}):refuse('nested exact component flag '+name+'/'+field.name,lambda:m.verify(*a))
for mode in ('wrong-role','wrong-path','wrong-size','bool-size','wrong-hash','duplicate','subclass','extra'):
    refs=list(c.references);ref=refs[0]
    if mode=='wrong-role':refs[0]=dataclasses.replace(ref,role='other')
    elif mode=='wrong-path':refs[0]=dataclasses.replace(ref,path=refs[1].path)
    elif mode=='wrong-size':refs[0]=dataclasses.replace(ref,bytes=ref.bytes+1)
    elif mode=='bool-size':refs[0]=dataclasses.replace(ref,bytes=True)
    elif mode=='wrong-hash':refs[0]=dataclasses.replace(ref,sha256='f'*64)
    elif mode=='duplicate':refs[-1]=refs[0]
    elif mode=='subclass':refs[0]=types.SimpleNamespace(**dataclasses.asdict(ref))
    else:refs.append(ref)
    with wiring({'helper_commands':dataclasses.replace(c,references=tuple(refs))}):refuse('helper reference graph '+mode,lambda:m.verify(*a))
# Raw mismatches reach the actual helper gate while expensive later gates are blocked.
for slot in (7,8,9):
    changed=list(a);pairs=list(changed[slot]);pair=list(pairs[0]);pair[1]+=b' ';pairs[0]=tuple(pair);changed[slot]=tuple(pairs)
    with patch.object(m.admission,'verify_resources',side_effect=RuntimeError('later resources must not run')) as later:
        refuse('actual changed raw helper group '+str(slot),lambda changed=changed:m.verify(*changed));check('raw helper failure stops later resource gate '+str(slot),later.call_count==0)
# A coherent helper receipt change updates parent references and index, but remains a semantic refusal.
p=packets[0].clone();key=m.inputs.capture_policy.COMMAND_KEYS[0];v=json.loads(p.data[p.base(key)+'/command.json']);v['declared_spawn_policy']['observe_exit']=True;p.seal_command(key,value=v);changed=arguments(p)
with patch.object(m.helper_commands,'verify',wraps=m.helper_commands.verify) as actual,patch.object(m.admission,'verify_resources',side_effect=RuntimeError('late gate')) as later:
    refuse('coherent receipt fails actual helper semantics',lambda:m.verify(*changed));check('coherent receipt reached helper gate',actual.call_count==1 and later.call_count==0)
for count in (6,7,8,9):
    caught=None
    try:m.verify(*a[:count])
    except TypeError as error:caught=error
    check('obsolete composition arity refuses '+str(count),caught is not None)
for obj in (base,children['helper_commands']):
    caught=None
    try:setattr(obj,dataclasses.fields(obj)[0].name,None)
    except dataclasses.FrozenInstanceError as error:caught=error
    check('frozen composition/result '+type(obj).__name__,caught is not None and not hasattr(obj,'__dict__'))
check('PENDING source untouched',next(n.value for n in ast.parse(original).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PENDING').elts and ast.dump(next(n for n in ast.parse(original).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PENDING'),include_attributes=False)==ast.dump(next(n for n in ast.parse(current).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PENDING'),include_attributes=False))
check('exact10required public composition parameters',len(new_defs['verify'].args.args)==10 and not new_defs['verify'].args.defaults and not new_defs['verify'].args.kwonlyargs)
check('no source execution IO or CLI in composition',not any(isinstance(n,ast.Name) and n.id in ('open','exec','eval','__name__','argparse') or isinstance(n,ast.Attribute) and n.attr in ('open','read_bytes','resolve','Popen') for n in ast.walk(ast.parse(current))))
check('Puck unchanged',sha((B.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')

print(json.dumps(dict(kind='current_helper_preparation_composition_source_data_controls',count=len(checks),checks=checks,results=[dataclasses.asdict(result) for result in results],source_sha256=sha((B/'reader_preparation.py').read_bytes()),fixture_manifest_sha256=FIXTURE_PINS,both_original_producer_variants=True,actual_pure_composition_gates_called=True,fixture_transformed_only_in_memory=True,actual_serializer_ASTs_with_fake_IO=True,synthetic_MachO_metadata_bytes_only=True,artifact_code_executed=False,actual_FD_qualification=False,full_controller_import_executed=False,native_execution=False,release_accepted=False),sort_keys=True,default=lambda value:value.hex() if type(value) is bytes else None))
