"""I exercise the actual ten-command pure caller with synthetic successor bytes."""
import ast,builtins,contextlib,copy,dataclasses,hashlib,importlib.util,json,os,struct,sys,types
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail helper caller control: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def load(name):
    spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','helper_build_argv','helper_capture_policy','reader_inputs','helper_dependencies','reader_dependency_resolution','reader_helper_resolutions','helper_command_deadline','reader_helper_capture','macho_image','reader_helper_commands','helper_caller_model'):loaded=load(name)
m=sys.modules['reader_helper_commands'];model_module=loaded
capture_ns={'__file__':str(B/'command-producer-capture-model.py.txt')};exec(compile(Path(capture_ns['__file__']).read_bytes(),'<trusted-serializer-method-data-model>','exec'),capture_ns)
fixture_pins={'reader-preparation-model.json':'7f57ca0cd80519fba1785e9e4f58e36a9ed91d0c947634041a58bc02c8594530','reader-preparation-provenance.json':'14afb1f65678c6a8d0c419149247895ee103c8f2cab1a86da746c3c7c04044f6','helper_capture_policy.py':'b7d7f6094f8a56c00b61b2d772fe5e45c050a47ab1b70fdc99859bed3669a6a0','raw-helper-capture-schema.json':'5bcae3bb78a4586141086c78d66a0ce1d020963b773c382b590aba9fc3437d88'}
for name,digest in fixture_pins.items():check('fixed original model/policy/schema epoch '+name,sha((B/name).read_bytes())==digest)
meta=json.loads((B/'reader-preparation-model.json').read_bytes());provenance=json.loads((B/'reader-preparation-provenance.json').read_bytes());variant=provenance['variant_312']
check('original producer variant member counts',len(meta['files'])==len(variant['files'])==142)
packet=model_module.Packet(meta,m,capture_ns['model'],check);packet312=model_module.Packet(variant,m,capture_ns['model'],check,held_different=True)
a=packet.arguments();a312=packet312.arguments()
def refuse(label,fn):
    caught=None
    try:fn()
    except Exception as error:caught=error
    check(label+' refuses',type(caught) is m.HelperCommandRefusal)
    check(label+' private',caught.args==('I refuse my helper command correspondence.',) and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
    return caught
results=[]
for label,args in (('315',a),('312',a312)):
    with contextlib.ExitStack() as stack:
        spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid pure helper caller IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'),(Path,'resolve'))]
        result=m.verify(*args)
    check('pure named IO zero '+label,all(spy.call_count==0 for spy in spies));results.append(result)
    check('full caller counts '+label,(result.commands,result.streams,result.resource_documents,result.image_documents)==(10,20,2,3))
    check('45 direct reference records/paths '+label,len(result.references)==len(result.validated_paths)==len(set(result.validated_paths))==45 and all((ref.path,ref.bytes,ref.sha256) in args[2] for ref in result.references))
    check('same prepared and inventory '+label,result.prepared_sha256==sha(args[0]) and result.inventory_sha256==m.resolutions._inventory(args[2]))
    check('fixed component/capture order '+label,tuple(name for name,_ in result.components)==('inputs','helper_resolutions') and tuple(row.label for row in result.captures)==tuple(key.split(':')[1].replace('_','-') for key in m.policy.COMMAND_KEYS))
    check('PID reuse accepted '+label,{row.pid for row in result.captures}=={101})
    check('empty stderr hashes preserved '+label,all(row.stderr_bytes==0 and row.stderr_sha256==sha(b'') for row in result.captures))
    check('arbitrary binary command output retained '+label,any(row.stdout_sha256==sha(b'arbitrary-build-output\0\xff') for row in result.captures))
    for obj,true in ((result,'reported_relations_match'),*((row,'reported_capture_relations_match') for row in result.captures),*((row,'reported_copy_relations_match' if name=='inputs' else 'reported_relations_match') for name,row in result.components)):
        for field in dataclasses.fields(obj):
            if field.type is bool:check('authority '+label+'/'+type(obj).__name__+'/'+field.name,getattr(obj,field.name) is (field.name==true))
    for row in result.images:
        metadata=json.loads(row.metadata_raw);check('trusted image metadata only '+label+'/'+row.helper,metadata['sha256']==row.sha256 and metadata['full_executable_verification'] is False and metadata['descriptive_raw_report_valid'] is False)
    check('pending remains nonempty '+label,result.semantic_obligations==m.PENDING and bool(result.semantic_obligations))
check('held canonical resource can differ',results[1].resource_resolutions[0].canonical_resource!=results[1].resource_resolutions[1].canonical_resource)
# I mutate complete packets coherently so bindings cannot hide semantic refusals.
for key in m.policy.COMMAND_KEYS:
    for mode in ('argv','observer','spawn-policy','wait','owner-identity','stream-row','unknown-field'):
        p=packet.clone();base=p.base(key);value=json.loads(p.data[base+'/command.json'])
        if mode=='argv':value['argv'].append('-unreviewed')
        elif mode=='observer':value['observer_after']=dict(value['observer_after'],foreign={})
        elif mode=='spawn-policy':value['declared_spawn_policy']['observe_exit']=True
        elif mode=='wait':value['wait_completion']['completion_ns']+=1
        elif mode=='owner-identity':value['owner_manifest'].update(device=p.p['helper_commands']['commands'][key]['device'],inode=p.p['helper_commands']['commands'][key]['inode'])
        elif mode=='stream-row':value['stdout']['sha256']='f'*64
        else:value['native_execution']=True
        p.seal_command(key,value=value)
        if key.endswith(':compiler-resources'):p.seal_resource(key.split(':')[0])
        refuse('coherent command '+key+'/'+mode,lambda p=p:m.verify(*p.arguments()))
# The common receipt schema rejects each missing field and strict type at its first role.
key=m.policy.COMMAND_KEYS[0];base=packet.base(key);original=json.loads(packet.data[base+'/command.json'])
for field in m.COMMAND_FIELDS:
    p=packet.clone();value=copy.deepcopy(original);value.pop(field);p.seal_command(key,value=value);refuse('command missing '+field,lambda p=p:m.verify(*p.arguments()))
for field,value in (('version',True),('caller_returned',1),('environment_sha256','f'*64),('cwd','/wrong'),('kind','other')):
    p=packet.clone();v=copy.deepcopy(original);v[field]=value;p.seal_command(key,value=v);refuse('command type/value '+field,lambda p=p:m.verify(*p.arguments()))
for field in original['declared_spawn_policy']:
    p=packet.clone();v=copy.deepcopy(original);v['declared_spawn_policy'][field]=int(v['declared_spawn_policy'][field]);p.seal_command(key,value=v);refuse('spawn policy exact bool '+field,lambda p=p:m.verify(*p.arguments()))
for mode in ('version-bytes','sequential','owner-row','index-only','raw-stream'):
    p=packet.clone()
    if mode=='version-bytes':p.set_capture(key,stdout=b'wrong compiler version\n')
    elif mode=='sequential':p.set_capture(m.policy.COMMAND_KEYS[1],clock_start=0);p.seal_resource('helpers')
    elif mode=='owner-row':
        value=json.loads(p.data[base+'/manifest.json']);value['processes'][0]['returncode']=1;p.seal_command(key,manifest=value)
    elif mode=='index-only':p.data[base+'/command.json']+=b' '
    else:p.data[base+'/capture/compiler-version.stdout']=b'changed'
    refuse('owner/byte/ordering '+mode,lambda p=p:m.verify(*p.arguments()))
# Resource alias spelling stays distinct from its canonical report. Both groups receive semantic negatives.
for group,_ in m.policy.GROUPS:
    path='fixed-preparation/'+group+'/compiler-resource-resolution.json'
    for mode in ('key','command-hash','raw-hash','raw-bytes','decoded','parent','canonical','extra','bool-version'):
        p=packet.clone();value=json.loads(p.data[path])
        if mode=='key':value['command_key']='helpers:compiler-version'
        elif mode=='command-hash':value['command_receipt_sha256']='f'*64
        elif mode=='raw-hash':value['raw_sha256']='f'*64
        elif mode=='raw-bytes':value['raw_bytes']+=1
        elif mode=='decoded':value['raw_decoded']+='/changed'
        elif mode=='parent':value['compiler_resource_parent']='/foreign/lib/clang'
        elif mode=='canonical':value['canonical_resource']+='/different'
        elif mode=='extra':value['alias_authenticated']=True
        else:value['version']=True
        p.seal_resource(group,value=value);refuse('resource semantic '+group+'/'+mode,lambda p=p:m.verify(*p.arguments()))
    for alias in ('/'+'é'*2047+'x','/'+'ࠀ'*1365):
        p=packet.clone();p.set_capture(group+':compiler-resources',stdout=(alias+'\n').encode());p.seal_resource(group)
        result=m.verify(*p.arguments());check('resource UTF8 exact4096 bytes '+group+'/'+str(ord(alias[1])),next(row for row in result.resource_resolutions if row.group==group).raw_decoded==alias and len(alias.encode())==4096)
        p.set_capture(group+':compiler-resources',stdout=(alias+'x\n').encode());p.seal_resource(group);refuse('resource UTF8 one over '+group+'/'+str(ord(alias[1])),lambda p=p:m.verify(*p.arguments()))
    for raw in (b'\xff\n',b'/path\nextra\n',b'/path',b'\n'):
        p=packet.clone();p.set_capture(group+':compiler-resources',stdout=raw)
        # I preserve the old receipt for invalid UTF8. The new command/owner/stream bindings are coherent.
        if raw!=b'\xff\n':p.seal_resource(group)
        else:
            value=json.loads(p.data[path]);value['command_receipt_sha256']=sha(p.data[p.base(group+':compiler-resources')+'/command.json']);value['raw_bytes']=len(raw);value['raw_sha256']=sha(raw);p.seal_resource(group,value=value)
        refuse('resource raw grammar '+group+'/'+repr(raw),lambda p=p:m.verify(*p.arguments()))
# Same ordinary group requires both helpers to use its canonical root (dependency receipt roots remain coherent).
p=packet312.clone();p.p['helpers']['owned_fixture']['compiler_resource_root']=p.p['helpers']['owned_held_writer']['compiler_resource_root'];row=p.p['helpers']['owned_fixture'];row['argv'][row['argv'].index('-resource-dir')+1]=row['compiler_resource_root']
# A direct inconsistent resource receipt alone refuses before image checks; complete root-shift coverage stays in the source model.
value=json.loads(p.data['fixed-preparation/helpers/compiler-resource-resolution.json']);value['canonical_resource']=p.p['helpers']['owned_held_writer']['compiler_resource_root'];p.seal_resource('helpers',value=value);refuse('shared ordinary group cannot contradict roots',lambda p=p:m.verify(*p.arguments()))
for helper in m.inputs.HELPERS:
    folder='held-helper' if helper=='owned_held_writer' else 'helpers';path='fixed-preparation/'+folder+'/'+helper
    for mode in ('hash','architecture','truncated'):
        p=packet.clone();raw=p.data[path]
        if mode=='hash':p.data[path]=raw[:-1]+b'x'
        else:
            raw=(raw[:4]+struct.pack('<I',0x01000007)+raw[8:]) if mode=='architecture' else raw[:31];p.data[path]=raw;p.p['helpers'][helper]['image'].update(size=len(raw),sha256=sha(raw))
        refuse('image data '+helper+'/'+mode,lambda p=p:m.verify(*p.arguments()))
# Real bytes reach the actual metadata parser at the shared limit; this is not executable verification.
p=packet.clone();helper=m.inputs.HELPERS[0];path='fixed-preparation/helpers/'+helper;raw=p.data[path];p.data[path]=raw+b'\0'*(m.policy.MAX_HELPER_IMAGE-len(raw));p.p['helpers'][helper]['image'].update(size=len(p.data[path]),sha256=sha(p.data[path]));check('actual image metadata parser at64MiB',m.verify(*p.arguments()).images[0].bytes==m.policy.MAX_HELPER_IMAGE)
# Smaller JSON envelope limits and predecoder one-over controls stay distinct from complete schema maxima.
for cap,parse in ((m.policy.MAX_COMMAND_RECEIPT,lambda raw:m.inputs._json(raw,m.policy.MAX_COMMAND_RECEIPT)),(m.policy.MAX_RESOURCE_RECEIPT,m._resource_json)):
    raw=b' '*(cap-2)+b'{}';check('actual JSON receipt envelope '+str(cap),parse(raw)=={})
    with patch.object(m.resolutions.resolution,'_json',side_effect=RuntimeError('decoder must not run')) as spy:
        if cap==m.policy.MAX_RESOURCE_RECEIPT:
            caught=None
            try:parse(raw+b' ')
            except Exception as error:caught=error
            check('resource one over before decoder',caught is not None and spy.call_count==0)
# Exact immutable groups and byte caps refuse before the first child.
for slot,changed in ((7,list(a[7])),(7,a[7][:-1]),(7,tuple(reversed(a[7]))),(8,list(a[8])),(8,a[8][:-1]),(9,list(a[9])),(9,tuple(reversed(a[9])))):
    args=list(a);args[slot]=changed
    with patch.object(m.inputs,'verify',side_effect=RuntimeError('first gate must not run')) as spy:
        refuse('immutable packet group '+str(slot)+'/'+str(len(changed)),lambda args=args:m.verify(*args));check('group refusal precedes children',spy.call_count==0)
for slot,index,position,raw in ((7,0,1,b''),(7,0,1,b'x'*(m.policy.MAX_COMMAND_RECEIPT+1)),(7,0,2,b'x'*(m.policy.MAX_MANIFEST+1)),(7,0,3,b'x'*(m.policy.MAX_STREAM+1)),(7,0,4,bytearray(b'')),(8,0,1,b'x'*(m.policy.MAX_RESOURCE_RECEIPT+1)),(9,0,1,b'x'*(m.policy.MAX_HELPER_IMAGE+1))):
    args=list(a);pairs=list(args[slot]);pair=list(pairs[index]);pair[position]=raw;pairs[index]=tuple(pair);args[slot]=tuple(pairs)
    with patch.object(m.inputs,'verify',side_effect=RuntimeError('first gate must not run')) as spy:
        refuse('packet cap/type admission '+str((slot,position,len(raw))),lambda args=args:m.verify(*args));check('cap refusal precedes children',spy.call_count==0)
# Private wiring controls reuse actual earlier results only inside mocks, never as public arguments.
i,h=dict(results[0].components).values();base_capture=results[0].captures[0]
@contextlib.contextmanager
def wiring(overrides=None):
    overrides=overrides or {};calls=[]
    with contextlib.ExitStack() as stack:
        for name,module,method,baseline in (('inputs',m.inputs,'verify',i),('resolutions',m.resolutions,'verify',h),('capture',m.capture,'verify',base_capture)):
            if name=='capture' and name not in overrides:continue
            def call(*passed,name=name,baseline=baseline):
                calls.append((name,passed));value=overrides.get(name,baseline)
                if isinstance(value,BaseException):raise value
                return value
            stack.enter_context(patch.object(module,method,side_effect=call))
        yield calls
with wiring() as calls:
    check('actual result retained under private wiring',m.verify(*a)==results[0]);check('same child shared objects',all(x is y for x,y in zip(calls[0][1],a[:6])) and all(x is y for x,y in zip(calls[1][1],a[:7])))
for name,child in (('inputs',i),('resolutions',h),('capture',base_capture)):
    for value in (None,object()):
        with wiring({name:value}) as calls:refuse('child exact type '+name,lambda:m.verify(*a));check('child type stops later gates '+name,len(calls)==({'inputs':1,'resolutions':2,'capture':3}[name]))
    for field in dataclasses.fields(child):
        if field.type is bool:
            for value in (not getattr(child,field.name),int(getattr(child,field.name))):
                with wiring({name:dataclasses.replace(child,**{field.name:value})}):refuse('child exact bool '+name+'/'+field.name+'/'+repr(value),lambda:m.verify(*a))
    for error in (RuntimeError('private child payload'),KeyboardInterrupt('private'),SystemExit(19)):
        with wiring({name:error}) as calls:
            if isinstance(error,Exception):refuse('private ordinary child '+name,lambda:m.verify(*a))
            else:
                caught=None
                try:m.verify(*a)
                except BaseException as raised:caught=raised
                check('child interrupt identity '+name+'/'+type(error).__name__,caught is error)
            check('child error stops later gates '+name,len(calls)==({'inputs':1,'resolutions':2,'capture':3}[name]))
for name,child,field,value in (('inputs',i,'prepared_sha256','f'*64),('inputs',i,'helper_command_documents',True),('resolutions',h,'inventory_sha256','f'*64),('resolutions',h,'documents',5),('capture',base_capture,'manifest_sha256','f'*64),('capture',base_capture,'stdout_bytes',True),('capture',base_capture,'wait_deadline_ns',0)):
    with wiring({name:dataclasses.replace(child,**{field:value})}):refuse('shared child data '+name+'/'+field,lambda:m.verify(*a))
for module,method in ((m.capture,'verify'),(m.resolutions.resolution,'_json'),(m.macho,'image_metadata')):
    for error in (RuntimeError('private reader value'),KeyboardInterrupt('private'),SystemExit(23)):
        with patch.object(module,method,side_effect=error):
            if isinstance(error,Exception):refuse('late ordinary child '+method,lambda:m.verify(*a))
            else:
                caught=None
                try:m.verify(*a)
                except BaseException as raised:caught=raised
                check('late interrupt identity '+method+'/'+type(error).__name__,caught is error)
try:raise RuntimeError('private outer credentials')
except RuntimeError:
    refuse('active outer exception stays private',lambda:m.verify(*a[:-1],()))
for obj in (results[0],results[0].resource_resolutions[0],results[0].images[0]):
    caught=None
    try:setattr(obj,dataclasses.fields(obj)[0].name,'changed')
    except dataclasses.FrozenInstanceError as error:caught=error
    check('frozen result record '+type(obj).__name__,caught is not None and not hasattr(obj,'__dict__'))
for count in (7,8,9):
    caught=None
    try:m.verify(*a[:count])
    except TypeError as error:caught=error
    check('old arity refuses '+str(count),caught is not None)
source=(B/'reader_helper_commands.py').read_bytes();tree=ast.parse(source);verify=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify');check('exact ten required public arguments',len(verify.args.args)==10 and not verify.args.defaults and not verify.args.kwonlyargs)
check('no IO CLI sourceexec or path resolution inside caller',not any(isinstance(n,ast.Name) and n.id in ('exec','eval','open','__name__','argparse') or isinstance(n,ast.Attribute) and n.attr in ('open','read_bytes','resolve','Popen','system') for n in ast.walk(tree)))
check('Puck unchanged',sha((B.parents[4]/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')

# I isolate the ordinary-group root check after every preceding actual child accepts.
p=model_module.Packet(meta,m,capture_ns['model'],check,fixture_different=True);args=p.arguments();check('inconsistent ordinary roots pass per-helper reference schema',m.inputs.verify(*args[:6]).reported_copy_relations_match);check('inconsistent ordinary roots pass six-body per-helper caller',m.resolutions.verify(*args[:7]).reported_relations_match)
with patch.object(m.capture,'verify',wraps=m.capture.verify) as spy:
    refuse('same ordinary group canonical binding after all ten captures',lambda:m.verify(*args));check('ordinary group failure reaches its semantic gate',spy.call_count==10)
for field in m.RESOURCE_FIELDS:
    p=packet.clone();path='fixed-preparation/helpers/compiler-resource-resolution.json';value=json.loads(p.data[path]);value.pop(field);p.seal_resource('helpers',value=value);refuse('resource missing schema field '+field,lambda p=p:m.verify(*p.arguments()))
# I target parser errors after the prefix gates with private mocks of prior actual results.
for error in (RuntimeError('private resource parser'),KeyboardInterrupt('private'),SystemExit(29)):
    with wiring(),patch.object(m.resolutions.resolution,'_json',side_effect=error):
        if isinstance(error,Exception):refuse('resource parser private after capture gates',lambda:m.verify(*a))
        else:
            caught=None
            try:m.verify(*a)
            except BaseException as raised:caught=raised
            check('resource parser interrupt after capture gates '+type(error).__name__,caught is error)

print(json.dumps(dict(kind='helper_full_caller_source_data_controls',count=len(checks),checks=checks,results=[dataclasses.asdict(result) for result in results],source_sha256=sha((B/'reader_helper_commands.py').read_bytes()),both_retained_producer_variants=True,fixture_manifest_sha256={name:digest for name,digest in fixture_pins.items() if name.startswith('reader-preparation-')},fixture_members_each=142,fixture_transformed_only_in_memory=True,actual_pure_children_called=True,actual_serializer_ASTs_with_fake_IO=True,command_receipts_source_modeled=True,synthetic_MachO_bytes_only=True,artifact_code_executed=False,preparation_composition_integrated=False,actual_owner_or_Popen_constructed=False,temporary_FD_models_created=False,native_execution=False,release_accepted=False),sort_keys=True,default=lambda value:value.hex() if type(value) is bytes else None))
