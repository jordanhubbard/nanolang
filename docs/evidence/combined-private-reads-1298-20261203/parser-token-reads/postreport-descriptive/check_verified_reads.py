"""I model retained reads over fakes; I import no target module or real ZIP."""
import ast
import collections
import copy
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import sys
import types
B=Path(__file__).resolve().parent;R=B.parents[4];CHECKS=[];CASES=[]
REAL_EXEC=exec;REAL_COMPILE=compile

def check(name,value):
    if not value:raise RuntimeError('I fail my verified-read source model: '+name)
    CHECKS.append(name)
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(v):return(json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
def raw(file,old=False):return(B/(('verified-read-before.'+file+'.txt')if old else file)).read_bytes()
def literal(file,name,old=False):
    node=next(n.value for n in ast.parse(raw(file,old)).body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets))
    return frozenset(ast.literal_eval(node.args[0]))if isinstance(node,ast.Call)and isinstance(node.func,ast.Name)and node.func.id=='frozenset'else ast.literal_eval(node)
def function(source,name):return next(n for n in ast.walk(ast.parse(source))if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name==name)
def definitions(source,names,ns,transform=None,optimize=0):
    body=[copy.deepcopy(n)for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in names]
    check('exact extracted definition set '+','.join(sorted(names)),{n.name for n in body}==set(names))
    tree=ast.Module(body=body,type_ignores=[])
    if transform is not None:tree=transform(tree)
    REAL_EXEC(REAL_COMPILE(ast.fix_missing_locations(tree),'<selected-verified-read-source-model>','exec',optimize=optimize),ns)
def remove_guard(message):
    def transform(tree):
        removed=[]
        class Drop(ast.NodeTransformer):
            def visit_Expr(self,node):
                if isinstance(node.value,ast.Call)and any(isinstance(c,ast.Constant)and c.value==message for c in node.value.args):removed.append(node);return None
                return self.generic_visit(node)
        tree=Drop().visit(tree);check('countermodel removes exactly one guard '+message,len(removed)==1);return tree
    return transform

def accepts(name,action,predicate=lambda v:True):
    value=action();check(name,predicate(value));CASES.append(dict(name=name,outcome='accepted'));return value

def refuses(name,action,kind,token=None):
    try:action()
    except BaseException as error:
        check(name+' refusal type',type(error)is kind)
        if token is not None:check(name+' cause',token in str(error))
        CASES.append(dict(name=name,outcome='refused',type=type(error).__name__,token=token));return error
    raise RuntimeError('I missed refusal '+name)

class ModelFailure(RuntimeError):pass
class Stop(ModelFailure):pass

def unmodeled(*args,**kwargs):raise ModelFailure('I refuse an unmodeled source path.')
class Env:
    def __init__(self,transform=None):
        self.compiles=[];self.execs=[];self.actions=[];self.disk_reads=[];self.callback=None;self.runtime_calls=0;env=self
        class ModelPath(PurePosixPath):
            def resolve(self,strict=False):return type(self)(os.path.normpath(str(self)))
            def read_bytes(self):env.disk_reads.append(str(self));return env.live[self.name]
            def mkdir(self,**kwargs):env.actions.append(('fake-mkdir',str(self)))
            def is_file(self):return True
            def is_symlink(self):return False
        self.Path=ModelPath;root=ModelPath('/model-bundle')
        def runtime():self.runtime_calls+=1
        ns=dict(__name__='verified_bootstrap_source_model',ast=ast,types=types,json=json,hashlib=hashlib,re=re,Path=ModelPath,
            MAX_MODULES=literal('observer_bootstrap.py','MAX_MODULES'),MAX_ERRORS=256,MAX_ERROR_EDGES=1024,ENTRY='native_controller.py',FATAL_EXIT=70,runtime=runtime,
            STDLIB_IMPORTS=literal('observer_bootstrap.py','STDLIB_IMPORTS'),EXEC_NODES=literal('observer_bootstrap.py','EXEC_NODES'),os=types.SimpleNamespace(_exit=lambda code:(_ for _ in()).throw(ModelFailure('unexpected modeled fatal'))))
        definitions(raw('observer_bootstrap.py'),{'BootstrapRefusal','FatalBoundaryFailure','VerifiedData','VerifiedLoader','VerifiedBundle','require','sha','unique','local_name','reader_binding','scan_python','ast_pin','fatal_match','hard_exit','_ownership_boundary','call_owned_stage'},ns,transform)
        ns.update(MAX_MANIFEST=1024**2,MAX_FILE=16*1024**2,MAX_TOTAL=128*1024**2,MAX_FILES=512,PROOF_INPUTS=frozenset(),ORIGINAL_SPEC=object())
        for key in('canonical','directory_identity','identity','snapshot','absolute_snapshot','manifest_document'):ns[key]=unmodeled
        self.ns=ns;self.bundle=ns['VerifiedBundle']('/model-bundle','/manifest','f'*64);b=self.bundle;b.root=root;b._entered=True;ns['_ACTIVE']=b
        ns['importlib']=types.SimpleNamespace(util=types.SimpleNamespace(spec_from_file_location=b._hook))
        policy=json.loads((B/'verified-read-candidate-policy.json').read_bytes());self.bodies={n:(B/n).read_bytes()for n in policy['files']};self.live=dict(self.bodies)
        b._raw=dict(self.bodies);b._python={n for n,r in policy['files'].items()if r['role']=='code'}
        b._metadata={n:self.mark(len(body),i+100)for i,(n,body)in enumerate(sorted(self.bodies.items()))}
        manifest=dict(schema=1,entry='native_controller.py',python_files=sorted(b._python),files={n:dict(bytes=len(body),sha256=sha(body))for n,body in self.bodies.items()})
        b._manifest_raw=encode(manifest);b.expected_sha256=sha(b._manifest_raw)
        def disk():
            b.require_active()
            if self.live!=self.bodies:raise ns['BootstrapRefusal']('I refuse changed modeled disk at endpoint.')
        b.verify_disk=disk
        def compile_model(source,filename,mode,**kwargs):
            check('loader compile uses exact retained body',source is b._raw[PurePosixPath(filename).name]and mode=='exec'and kwargs==dict(dont_inherit=True,optimize=0))
            token=(source,filename);self.compiles.append(filename);return token
        def exec_model(token,namespace):
            check('loader exec consumes modeled compile token',type(token)is tuple and len(token)==2);self.execs.append(token[1])
            if self.callback is not None:self.callback(namespace)
        ns.update(compile=compile_model,exec=exec_model)
    def mark(self,size,inode=101):return(1,inode,0o100600,1,1000,1000,size,111,222)
    def metadata(self,path,body):
        mark=self.bundle._metadata.get(path.name,self.mark(len(body)))
        return dict(device=mark[0],inode=mark[1],mode=mark[2],links=mark[3],size=len(body),mtime_ns=mark[7],ctime_ns=mark[8],path=str(path),sha256=sha(body))
    def load(self,file='sample_report.py',callback=None):
        m=types.ModuleType('model_'+file.replace('.','_')+'_'+str(len(self.bundle._modules)));m.__file__=str(self.bundle.root/file)
        previous=self.callback;self.callback=callback
        try:self.ns['VerifiedLoader'](self.bundle,file,m.__name__).exec_module(m)
        finally:self.callback=previous
        return m
    def source_namespace(self,module):
        return dict(__name__=module.__name__,BASE=self.bundle.root,Path=self.Path,json=json,hashlib=hashlib,re=re,_bundle_data=module._bundle_data)
    def native(self,transform=None):
        m=self.load('native_controller.py');ns=m.__dict__;ns.update(self.source_namespace(m));ns['MAX_FILE']=1024**3
        definitions((B/'native_admission.py').read_bytes(),{'AdmissionRefusal','require'},ns)
        def snapshot(path,limit,*,executable=False):
            self.disk_reads.append(str(path));path=self.Path(path);body=self.live.get(path.name,b'external-bytes')
            if not 0<len(body)<=limit:raise self.ns['BootstrapRefusal']('I refuse fake physical size.')
            return body,self.metadata(path,body)
        ns['files']=types.SimpleNamespace(snapshot=snapshot)
        definitions(raw('native_controller.py'),{'sha','verified_bytes','snapshot','snapshots'},ns,transform);return m


def reader_models():
    env=Env();b=env.bundle;m=env.load();reader=m._bundle_data
    accepts('registered reader returns retained bytes',lambda:reader.verified_bytes('design.md'),lambda v:v is b._raw['design.md'])
    check('reader active checks terminate',env.runtime_calls<20)
    for name in('../design.md','/design.md','undeclared.md','a/b','',1):
        refuses('reader local-name '+repr(name),lambda:reader.verified_bytes(name),env.ns['BootstrapRefusal'])
    previous=len(b._modules);foreign=types.ModuleType('preexisting');foreign._bundle_data=object()
    refuses('preexisting attribute before record append',lambda:env.ns['VerifiedLoader'](b,'sample_status.py','preexisting').exec_module(foreign),env.ns['BootstrapRefusal'],'preexisting')
    check('preexisting refusal leaves census unchanged',len(b._modules)==previous)
    def nested(namespace):
        if len(b._modules)==2:
            env.load('sample_status.py');check('nested reader structural active check',b.require_active()is None)
    accepts('nested model loader completes',lambda:env.load('sample_report.py',nested),lambda m:b._modules[-1]['executed']is True and not b._executing)
    env=Env();b=env.bundle
    def swap(namespace):
        env.load('sample_status.py');namespace['_bundle_data']=object()
    refuses('nested import swaps parent reader',lambda:env.load('sample_report.py',swap),env.ns['BootstrapRefusal'],'missing or replaced')
    check('failed import is incomplete and executing set cleared',b._modules[0]['executed']is False and not b._executing)
    for mutation in('missing','foreign','record','bundle'):
        env=Env();b=env.bundle;m=env.load();reader=m._bundle_data
        if mutation=='missing':del m._bundle_data
        elif mutation=='foreign':m._bundle_data=object()
        elif mutation=='record':reader._record={}
        else:reader._bundle=object()
        refuses('structural reader '+mutation,b.require_active,env.ns['BootstrapRefusal'],'missing or replaced')
    env=Env();m=env.load();method=m._bundle_data.verified_bytes;env.bundle._closed=True
    refuses('captured reader after context close',lambda:method('design.md'),env.ns['BootstrapRefusal'],'inactive')
    for disabled in(False,True):
        env=Env(remove_guard('an unregistered bundle-data reader')if disabled else None);m=env.load();reader=m._bundle_data;env.bundle._modules.clear()
        if disabled:accepts('disabled registration guard admits stale reader',lambda:reader.verified_bytes('design.md'),lambda v:v==env.bodies['design.md'])
        else:refuses('unregistered stale reader',lambda:reader.verified_bytes('design.md'),env.ns['BootstrapRefusal'],'unregistered')
    env=Env();m=env.load();env.bundle._raw['design.md']=bytearray(b'bad')
    refuses('reader refuses non-byte retained state',lambda:m._bundle_data.verified_bytes('design.md'),env.ns['BootstrapRefusal'],'non-byte')

BINDING_FORMS={
 'name-store':'_bundle_data=None','name-del':'del _bundle_data','attribute-store':'obj._bundle_data=None','attribute-del':'del obj._bundle_data',
 'global':'global _bundle_data','nonlocal':'nonlocal _bundle_data','function':'def _bundle_data(): pass','async-function':'async def _bundle_data(): pass','class':'class _bundle_data: pass',
 'argument':'def f(_bundle_data): pass','vararg':'def f(*_bundle_data): pass','kwarg':'def f(**_bundle_data): pass',
 'import-alias':'import json as _bundle_data','from-import-alias':'from json import dumps as _bundle_data','except':'try:\n pass\nexcept Exception as _bundle_data:\n pass',
 'match-as':'match value:\n case _bundle_data: pass','match-star':'match value:\n case [*_bundle_data]: pass','match-rest':'match value:\n case {**_bundle_data}: pass',
 'type-var':'type Alias[_bundle_data]=int','param-spec':'type Alias[**_bundle_data]=int','type-var-tuple':'type Alias[*_bundle_data]=int','type-alias':'type _bundle_data=int'}
def scanner_models():
    env=Env();scan=env.ns['scan_python']
    for name,body in BINDING_FORMS.items():refuses('reserved binding '+name,lambda:scan('synthetic.py',body.encode()),env.ns['BootstrapRefusal'],'reserved bundle-data')
    for name,body in{'name-read':"_bundle_data.verified_bytes('design.md')",'attribute-read':'obj._bundle_data','readonly-global':"globals().get('_bundle_data')"}.items():
        accepts('allowed reader syntax '+name,lambda:scan('synthetic.py',body.encode()),lambda v:v==[])


def contract_module(env,file,old=False):
    m=env.load(file);ns=m.__dict__;ns.update(env.source_namespace(m))
    # Source-defined refusal/unique/hash functions, never an imported target.
    status=dict(__name__='source_status',hashlib=hashlib)
    definitions(raw('sample_status.py'),{'StatusRefusal','require','unique','sha'},status)
    if file=='sample_report.py':
        identity=dict(__name__='source_identity');definitions((B/'phase_window.py').read_bytes(),{'Refusal','require'},identity);ns.update(require=identity['require']);kind=identity['Refusal'];names={'_contract'}
    elif file=='verify-exit-origin-binding.py':kind=RuntimeError;names={'require','sha','file','document','unique','same','verify'}
    else:
        ns.update(require=status['require'],sha=status['sha'],unique=status['unique'],status=types.SimpleNamespace(**status));kind=status['StatusRefusal'];names={'verify_binding'};ns['BINDING_SHA']=literal(file,'BINDING_SHA',old)
    if old:ns['BASE']=env.Path('/model-bundle')
    else:names.add('verified_bytes')
    definitions(raw(file,old),names,ns)
    return m,kind,ns['_contract'if file=='sample_report.py'else'verify'if file=='verify-exit-origin-binding.py'else'verify_binding']

CONTRACTS=('sample_report.py','sample_status.py','death_sampler.py','forced_sampler.py','held_writer.py','verify-exit-origin-binding.py')
def contract_models():
    for file in CONTRACTS:
        env=Env();m,kind,call=contract_module(env,file);nominal=accepts('retained contract '+file,call)
        check('contract used no disk '+file,env.disk_reads==[])
        reader=m._bundle_data
        for state in('missing','invalid'):
            if state=='missing':del m._bundle_data
            else:m._bundle_data=object()
            refuses('standalone own refusal '+file+' '+state,call,kind)
            m._bundle_data=reader
        if file!='sample_report.py':refuses('foreign contract base '+file,lambda:call(base=env.Path('/foreign')),kind,'foreign')
        env.live['design.md']=b'changed-after-admission'
        accepts('retained generation '+file,call,lambda value:value==nominal)
        refuses('physical endpoint still detects mutation '+file,env.bundle.verify_disk,env.ns['BootstrapRefusal'],'disk')
        env=Env();m,kind,call=contract_module(env,file);primary=ModelFailure('latched primary');env.bundle._fatal=True;env.bundle._fatal_record['error']=primary
        error=refuses('leaf preserves fatal latch '+file,call,env.ns['FatalBoundaryFailure'])
        check('leaf fatal primary identity '+file,error.primary is primary)
        env=Env();m,kind,call=contract_module(env,file)
        interrupted=KeyboardInterrupt('modeled reader interruption')
        env.ns['runtime']=lambda:(_ for _ in()).throw(interrupted)
        error=refuses('leaf preserves KeyboardInterrupt '+file,call,KeyboardInterrupt)
        check('leaf interrupt identity '+file,error is interrupted)
        env=Env();m,kind,call=contract_module(env,file)
        m._bundle_data=types.SimpleNamespace(verified_bytes=lambda name:bytearray(b'wrong-type'))
        refuses('leaf own refusal for non-byte reader result '+file,call,kind)
    # Original sample contract can consume a different internally-consistent
    # binding/design pair from a pathname. The current contract cannot.
    env=Env();m,kind,call=contract_module(env,'sample_report.py',True)
    design=b'foreign design';amend=b'foreign amendment';binding=json.loads(env.live['sample-identity-design-binding.json']);binding.update(bound_design_sha256=sha(design),bound_amendment_sha256=sha(amend))
    env.live.update({'design.md':design,'sample-identity-amendment.md':amend,'sample-identity-design-binding.json':encode(binding)})
    accepts('old pathname contract countermodel',call,lambda v:v is None);check('old pathname contract consumed changed bytes',bool(env.disk_reads))


def snapshot_models():
    env=Env();m=env.native();p=env.Path('/model-bundle/query_identity.c');body=env.bodies[p.name]
    accepts('snapshot retained object and physical metadata',lambda:m.snapshot(p,1024*1024),lambda pair:pair[0]is env.bundle._raw[p.name]and pair[1]['sha256']==sha(body))
    for label in('helper-before','helper-after','retain-dependency','retain-observer','generic-map'):
        env=Env();m=env.native();p=env.Path('/model-bundle/query_identity.c');env.live[p.name]=b'equal-size-other'.ljust(len(env.bodies[p.name]),b'x')[:len(env.bodies[p.name])]
        refuses('changed bundle snapshot '+label,lambda:m.snapshot(p,1024*1024),m.AdmissionRefusal,'snapshot bytes')
    env=Env();m=env.native();accepts('external dependency snapshot unchanged',lambda:m.snapshot(env.Path('/external/dependency.h'),1024),lambda pair:pair[0]==b'external-bytes')
    for disabled in(False,True):
        env=Env();m=env.native(remove_guard('an aliased verified bundle snapshot')if disabled else None);path=env.Path('/model-bundle/sub/../query_identity.c')
        if disabled:accepts('disabled alias guard admits alias',lambda:m.snapshot(path,1024*1024),lambda v:v[0]==env.bodies[path.name])
        else:refuses('bundle dotdot alias refuses',lambda:m.snapshot(path,1024*1024),m.AdmissionRefusal,'aliased')



    env=Env();m=env.native();path=env.Path('/model-bundle/query_identity.c')
    a=m.snapshot(str(path),1024*1024);z=m.snapshot(path,1024*1024)
    accepts('snapshot original str and Path metadata equal',lambda:(a,z),lambda pair:pair[0]==pair[1]and pair[0][0]is pair[1][0])
    # These are injected resolver failures in both modes, not native symlink
    # fixtures or claims about the actual host's exception mapping.
    for label,error in(('missing',FileNotFoundError('modeled missing')),('loop-runtime',RuntimeError('modeled loop')),('loop-os',OSError('modeled loop'))):
        env=Env();m=env.native();path=env.Path('/model-bundle/query_identity.c')
        def resolve(self,strict=False):raise error
        env.Path.resolve=resolve
        result=refuses('resolver failure '+label,lambda:m.snapshot(path,1024*1024),type(error))
        check('resolver exact failure before physical read '+label,result is error and env.disk_reads==[])


def run_model(env,transform=None):
    ns=dict(__name__='source_run',Path=env.Path,types=types,json=json,hashlib=hashlib,re=re,os=types.SimpleNamespace(environ={}),MAX_FILES=512,MAX_TOTAL=128*1024**2,MAX_INPUT=16*1024**2,MAX_DOCUMENT=64*1024**2)
    ns.update(LABELS=literal('observer_run.py','LABELS'),GIT_KEYS=literal('observer_run.py','GIT_KEYS'),_environment=unmodeled,stat=types.SimpleNamespace())
    definitions(raw('observer_run.py'),{'RunRefusal','require','_sha','_nonfinite','FixedRun'},ns,transform)
    run=ns['FixedRun'].__new__(ns['FixedRun']);run._bundle=env.bundle
    paths=[env.bundle.root/n for n in('native_controller.py','design.md')]
    core=types.ModuleType('model_core');core.product=types.SimpleNamespace(phase=types.SimpleNamespace(unique_object=lambda pairs:dict(pairs)))
    core.MAX_FILE=1024**3;core.observer_paths=lambda:list(paths);core.snapshots=lambda paths:{str(p):env.metadata(p,env.bodies[p.name])for p in paths}
    run._core=core;run._manifest=env.bundle._manifest_raw;run._layout_unchanged=lambda:None;run._normalize=lambda value:copy.deepcopy(value)
    observer=core.snapshots(paths);run._observer_initial=copy.deepcopy(observer);run._context=dict(observer=observer,helpers={})
    core.prepared_unchanged=lambda ctx:dict(observer=copy.deepcopy(ctx['observer']),helpers={})
    return ns,run,paths

def observer_models():
    env=Env();ns,run,paths=run_model(env);accepts('observer exact bytes metadata and map',lambda:run._observer_check(run._context['observer']))
    accepts('prepared map retains original behaviour',run._prepared_check)
    for field in('device','inode','size','links','mode','mtime_ns','ctime_ns','path','sha256'):
        env=Env();ns,run,paths=run_model(env);row=run._context['observer'][str(paths[0])]
        row[field]=(row[field]+1)if type(row[field])is int else('0'*64 if field=='sha256'else'/foreign/name')
        refuses('observer field '+field,lambda:run._observer_check(run._context['observer']),ns['RunRefusal'])
    for label in('missing','extra','bool','int-subclass','text-subclass','row-extra','empty-body','manifest-size','manifest-sha'):
        env=Env();ns,run,paths=run_model(env);value=run._context['observer'];row=value[str(paths[0])]
        if label=='missing':value.pop(str(paths[0]))
        elif label=='extra':value['/model-bundle/extra']=dict(row)
        elif label=='bool':row['device']=True
        elif label=='int-subclass':row['device']=type('I',(int,),{})(row['device'])
        elif label=='text-subclass':row['path']=type('S',(str,),{})(row['path'])
        elif label=='row-extra':row['extra']=None
        elif label=='empty-body':env.bundle._raw[paths[0].name]=b''
        else:
            manifest=json.loads(run._manifest);manifest['files'][paths[0].name]['bytes'if label=='manifest-size'else'sha256']=1 if label=='manifest-size'else'0'*64
            run._manifest=env.bundle._manifest_raw=encode(manifest)
        refuses('observer shape '+label,lambda:run._observer_check(value),ns['RunRefusal'])
    env=Env();ns,run,paths=run_model(env);name=paths[0].name;env.bundle._raw[name]=b'';env.bundle._metadata[name]=env.mark(0)
    run._context['observer'][str(paths[0])]=env.metadata(paths[0],b'')
    doc=json.loads(run._manifest);doc['files'][name]=dict(bytes=0,sha256=sha(b''));run._manifest=env.bundle._manifest_raw=encode(doc)
    refuses('consistent empty observer manifest row refuses',lambda:run._observer_check(run._context['observer']),ns['RunRefusal'],'observer source bytes')
    # Original
    # metadata self-equality accepts an unbound map with the old implementation.
    env=Env();ns,run,paths=run_model(env);run._context['observer'][str(paths[0])]['sha256']='0'*64
    refuses('current prepared refuses unbound map',run._prepared_check,ns['RunRefusal'])
    oldfn=function(raw('observer_run.py',True),'_prepared_check');oldns={};REAL_EXEC(REAL_COMPILE(ast.Module(body=[oldfn],type_ignores=[]),'<old-prepared-check-model>','exec',optimize=0),oldns)
    oldns['require']=ns['require'];run._prepared=copy.deepcopy(run._core.prepared_unchanged(run._context))
    accepts('old prepared accepts unbound map countermodel',lambda:oldns['_prepared_check'](run))
    env=Env();ns,run,paths=run_model(env,remove_guard('different verified observer source bytes'))
    run._context['observer'][str(paths[0])]['sha256']='0'*64
    accepts('disabled byte-manifest guard accepts unbound hash',lambda:run._observer_check(run._context['observer']))


def provider_model(old=False,optimize=0):
    body=b'tiny admitted synthetic bytes';tree=b'independent synthetic tree';calls=[];policy=('3.12.3','model-fingerprint')
    class Refusal(ValueError):pass
    def require(value,message):
        if not value:raise Refusal(message)
    class Archive(io.BytesIO):
        def read_bytes(self):return self.getvalue()
    generated=b'generated-index';receipt={'sources':{'modules/index.json':sha(generated)}}
    def read(snapshot,*args):
        observed=snapshot.read_bytes();calls.append(('provider',observed));require(sha(observed)==sha(body),'frozen provider digest refusal')
        return {'image':b'x'},{'host':b'y'},receipt,tree
    class Packed:
        def __init__(self,snapshot):calls.append(('zip',snapshot.getvalue()))
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def namelist(self):return['prefix/bin/nanoc_bootstrap.json']
        def read(self,name):return generated
    disk={'body':body}
    class Disk:
        def __init__(self,archive):self.path=archive
        def open(self,mode):calls.append(('open',str(self.path)));return io.BytesIO(disk['body'])
    ns=dict(__name__='source_provider_read',require=require,ProviderRefusal=Refusal,hashlib=hashlib,_ArchiveBytes=Archive,zipfile=types.SimpleNamespace(ZipFile=Packed,BadZipFile=type('BadZipFile',(ValueError,),{})),Path=Disk,
        ROOT=PurePosixPath('/source'),PRODUCT='product',RUN=1,JOB=2,ARTIFACT=3,ZIP_BYTES=len(body),ZIP_SHA=sha(body),CONTROLLER_SHA='a'*64,GUARD_SHA='b'*64,_disk=disk,io=io)
    definitions(raw('provider_binding.py',old),{'_ArchiveBytes'},ns)
    definitions(raw('provider_binding.py',old),{'ProviderRefusal','require'},ns)
    require=ns['require'];Refusal=ns['ProviderRefusal']
    fn=copy.deepcopy(function(raw('provider_binding.py',old),'read'));REAL_EXEC(REAL_COMPILE(ast.Module(body=[fn],type_ignores=[]),'<provider-read-source-model>','exec',optimize=optimize),ns)
    self=types.SimpleNamespace(_admitted_policy=lambda:policy,_read=read,_function_ast_sha256='f'*64,_function_source_sha256='e'*64)
    return ns,self,body,tree,calls

def provider_models():
    ns,self,body,tree,calls=provider_model();result=accepts('provider retained synthetic payload',lambda:ns['read'](self,body,{}, {},{},expected_source_tree=tree),lambda v:v['generated_index']==b'generated-index'and v['custody']['native_execution_not_checked']is True)
    check('provider never opens path',not any(k=='open'for k,v in calls));check('provider BytesIO leaves admitted bytes unchanged',body==b'tiny admitted synthetic bytes'and calls[0][1]==body)
    old,oldself,oldbody,oldtree,oldcalls=provider_model(True)
    oldresult=old['read'](oldself,PurePosixPath('/model-provider.zip'),{},{},{},expected_source_tree=oldtree)
    check('old/current nominal provider data and custody exact',result==oldresult)
    accepts('old archive reopen countermodel',lambda:oldcalls,lambda calls:any(k=='open'for k,v in calls))
    old,oldself,oldbody,oldtree,oldcalls=provider_model(True);old['_disk']['body']=b'x'*len(oldbody)
    refuses('old archive consumes changed pathname generation',lambda:old['read'](oldself,PurePosixPath('/model-provider.zip'),{},{},{},expected_source_tree=oldtree),old['ProviderRefusal'],'frozen provider digest')
    check('old changed archive opened before refusal',oldcalls[0][0]=='open'and oldcalls[1][1]!=oldbody)
    ns,self,body,tree,calls=provider_model();ns['_disk']['body']=b'x'*len(body)
    accepts('current archive consumes admitted generation despite changed path',lambda:ns['read'](self,body,{},{},{},expected_source_tree=tree),lambda v:v==result)
    check('changed pathname is never reopened by current read',not any(k=='open'for k,v in calls))
    for label in('unsupported-policy','empty-tree','path','bytes-subclass','bytearray','memoryview','length','sha'):
        ns,self,body,tree,calls=provider_model();value=body
        if label=='unsupported-policy':
            self._admitted_policy=lambda:(_ for _ in()).throw(ns['ProviderRefusal']('unsupported policy'));value=PurePosixPath('/wrong');tree=b''
        elif label=='empty-tree':tree=b'';value=PurePosixPath('/wrong')
        elif label=='path':value=PurePosixPath('/provider.zip')
        elif label=='bytes-subclass':value=type('Bytes',(bytes,),{})(body)
        elif label=='bytearray':value=bytearray(body)
        elif label=='memoryview':value=memoryview(body)
        elif label=='length':value=body+b'x'
        elif label=='sha':value=b'x'*len(body)
        reasons={'unsupported-policy':'unsupported policy','empty-tree':'independent Git source tree','length':'byte count','sha':'byte digest'}
        refuses('provider order '+label,lambda:ns['read'](self,value,{},{},{},expected_source_tree=tree),ns['ProviderRefusal'],reasons.get(label,'admitted immutable provider bytes'))
        check('provider refusal before all parsing '+label,calls==[])
    ns,self,body,tree,calls=provider_model(optimize=1);self._admitted_policy=lambda:(_ for _ in()).throw(ModelFailure('policy must not run'))
    refuses('provider optimized debug refusal first',lambda:ns['read'](self,PurePosixPath('/wrong'),{},{},{},expected_source_tree=b''),ns['ProviderRefusal'],'optimized')
    check('optimized provider never parsed',calls==[])


def residual_models():
    env=Env();ns,run,paths=run_model(env);run._guard=lambda:None;provider=types.SimpleNamespace(GUARD_SHA='b'*64,CONTROLLER_SHA='c'*64)
    source=types.SimpleNamespace(sources={path:dict(sha256=letter*64)for path,letter in(('scripts/ci_select_capture_clang.py','a'),('scripts/ci_selfhosted_compound_audit.py','b'),('scripts/ci_current_emitter_cpu.py','c'))})
    run._context['source']=source;run._core.admission=types.SimpleNamespace(provider=provider);value=accepts('explicit admitted execution residuals',run.execution_residuals)
    entryns=dict(__name__='source_entry',re=re,require=lambda v:(_ for _ in()).throw(ModelFailure('entry residual refusal'))if not v else None)
    fn=copy.deepcopy(function(raw('observer_entry.py'),'_execution_residuals'));REAL_EXEC(REAL_COMPILE(ast.Module(body=[fn],type_ignores=[]),'<entry-residual-source-model>','exec',optimize=0),entryns)
    entry=types.SimpleNamespace(run=run,core=run._core);accepts('entry exact execution residual record',lambda:entryns['_execution_residuals'](entry,value))
    for label in('missing','extra','reordered','outside-flag','scan-flag','closure-flag','digest','form','top-extra','int-true'):
        changed=copy.deepcopy(value)
        if label=='missing':changed['sources'].pop()
        elif label=='extra':changed['sources'].append(copy.deepcopy(changed['sources'][0]))
        elif label=='reordered':changed['sources'].reverse()
        elif label=='outside-flag':changed['sources'][0]['outside_verified_bundle']=False
        elif label=='scan-flag':changed['sources'][0]['bootstrap_ast_scan_checked']=True
        elif label=='closure-flag':changed['sources'][0]['executable_closure_qualified']=True
        elif label=='digest':changed['sources'][0]['admitted_sha256']='0'*64
        elif label=='form':changed['sources'][0]['form']='executed_bytes'
        elif label=='top-extra':changed['extra']=None
        else:changed['admitted_digests_only']=1
        refuses('entry residual '+label,lambda:entryns['_execution_residuals'](entry,changed),ModelFailure)
    changed=copy.deepcopy(value);changed['sources'][1]['admitted_sha256']='0'*64
    forged=types.SimpleNamespace(run=types.SimpleNamespace(execution_residuals=lambda:changed),core=run._core)
    refuses('entry refuses forged matching provider digests',lambda:entryns['_execution_residuals'](forged,changed),ModelFailure)



def forwarding_models():
    env=Env();pns,provider,body,tree,provider_calls=provider_model()
    ens=dict(__name__='source_entry_flow',Path=env.Path,types=types,json=json,hashlib=hashlib,copy=copy,re=re,MAX_API=1024*1024,
        require=lambda v:(_ for _ in()).throw(ModelFailure('entry input refusal'))if not v else None)
    ens.update(STAGES=literal('observer_entry.py','STAGES'),MAX_DOCUMENT=64*1024**2,math=types.SimpleNamespace(isfinite=unmodeled),os=types.SimpleNamespace(),stat=types.SimpleNamespace())
    for key in('_directory','_environment','_identity','_interrupt_types'):ens[key]=unmodeled
    definitions(raw('observer_entry.py'),{'_Entry','_json','_sha','_exact_json','_canonical_json'},ens)
    entry=ens['_Entry'].__new__(ens['_Entry']);entry.bundle=env.bundle;entry.bootstrap=types.SimpleNamespace(canonical=env.Path,unique=env.ns['unique'])
    provider_info=types.SimpleNamespace(ZIP_BYTES=len(body),ZIP_SHA=sha(body),GUARD_SHA='b'*64,CONTROLLER_SHA='a'*64)
    entry.core=types.SimpleNamespace(admission=types.SimpleNamespace(provider=provider_info));entry.output=env.Path('/repo/output')
    entry.options=dict(provider_archive='/inputs/provider.zip',provider_metadata='/inputs/metadata.json',provider_job='/inputs/job.json')
    snapshots={str(env.Path(path)):(payload,env.mark(len(payload),800+i),(1,2,3,4,5))for i,(path,payload)in enumerate((('/inputs/provider.zip',body),('/inputs/metadata.json',b'{}'),('/inputs/job.json',b'{}')))}
    entry._snapshot=lambda path,limit:snapshots[str(path)]
    accepts('entry admits bytes without changing generation',entry.admit_inputs,lambda v:entry.archive is body)
    accepts('entry input identity recheck',entry._input_check)
    admitted=entry.archive;entry.archive=bytes(bytearray(admitted));check('equal body is detached for identity control',entry.archive==admitted and entry.archive is not admitted)
    refuses('entry equal detached bytes refuse',entry._input_check,ModelFailure);entry.archive=admitted
    core=env.native();core.RUNTIME_FILES=literal('native_controller.py','RUNTIME_FILES');core.copy=copy
    events=[];root=env.Path('/repo');source=types.SimpleNamespace(root=root,tree=tree,sources={})
    source.unchanged=lambda:events.append('source-unchanged')
    def binding_read(archive,metadata,job,sources,*,expected_source_tree):
        check('admitted bytes reach provider read by identity',archive is admitted)
        events.append('provider-read')
        return pns['read'](provider,archive,metadata,job,sources,expected_source_tree=expected_source_tree)
    source.binding=types.SimpleNamespace(read=binding_read,guard=types.SimpleNamespace(admission=lambda *args:events.append('fake-resource-admission')))
    admissionns={};readfn=copy.deepcopy(function((B/'native_admission.py').read_bytes(),'read_provider'))
    REAL_EXEC(REAL_COMPILE(ast.Module(body=[readfn],type_ignores=[]),'<source-read-provider-model>','exec',optimize=0),admissionns)
    def read_provider(archive,metadata,job):
        check('admitted bytes reach source provider by identity',archive is admitted)
        result=admissionns['read_provider'](source,archive,metadata,job)
        check('source/provider nominal payload returned',result['generated_index']==b'generated-index')
        raise Stop('modeled after-provider stop before native toolchain')
    source.read_provider=read_provider
    core.admission=types.SimpleNamespace(ROOT=root,provider=provider_info,SourceAdmission=lambda *args:source)
    core.product=types.SimpleNamespace(phase=types.SimpleNamespace(unique_object=lambda pairs:dict(pairs)),reports=types.SimpleNamespace(_contract=lambda:None),exit_binding=types.SimpleNamespace(verify=lambda:None),status=types.SimpleNamespace(verify_binding=lambda:None))
    core.os=types.SimpleNamespace(environ={},path=types.SimpleNamespace(lexists=lambda path:False));core.local_path=lambda root,relative:root/relative
    core.safe_command_failure_custody=lambda *args:dict(projection_failed=False)
    for key in('Toolchain','RestoredFiles','provider_entries','retain_inputs','build_helpers','build_held_writer','helper_commands_public','publication'):core.__dict__[key]=unmodeled
    definitions(raw('native_controller.py'),{'observer_paths','prepare'},core.__dict__)
    ns,run,unused=run_model(env);run._core=core;run._guard=lambda:None;run._consumed=False;run._root=root;run._output=root/'output';run._environment={};stages=[]
    def stage(name,action):
        stages.append(name)
        if name in('manifest','prepare'):return action()
        if name=='layout':return None
        if name=='git-module':return types.SimpleNamespace()
        if name in('git-context','git-evidence'):return types.SimpleNamespace()if name=='git-context'else{}
        raise Stop('after modeled prepare')
    run._stage=stage
    error=refuses('entry-run-prepare-source-provider byte composition',lambda:run.execute(archive=entry.archive,metadata=entry.metadata,job=entry.job),Stop,'after-provider')
    check('original source/provider endpoint sequence',events==['fake-resource-admission','source-unchanged','provider-read','source-unchanged'])
    check('composition retains original preparation refusal custody',error.native_preparation_custody['active_stage']=='provider-admission'and error.native_preparation_custody['last_completed_stage']=='resource-admission')
    check('original run stage prefix unchanged',stages==['manifest','layout','git-module','git-context','git-evidence','prepare'])
    for invalid in(PurePosixPath('/provider.zip'),bytearray(body),memoryview(body)):
        ns,run,unused=run_model(env);run._core=core;run._guard=lambda:None;run._consumed=False;seen=[];run._stage=lambda name,action:seen.append(name)
        refuses('run bytes before stages '+type(invalid).__name__,lambda:run.execute(archive=invalid,metadata={},job={}),ns['RunRefusal'],'provider bytes')
        check('invalid bytes consume attempt without stage '+type(invalid).__name__,run._consumed is True and seen==[])
    for bad in(False,True):
        ns,run,unused=run_model(env);run._core=core;run._guard=lambda:None;run._consumed=False;run._root=root;run._output=root/'output';run._environment={};seen=[]
        def prepare(**kwargs):
            check('run prepare receives exact admitted object',kwargs['archive']is admitted)
            observer=core.snapshots(core.observer_paths())
            if bad:next(iter(observer.values()))['sha256']='0'*64
            return dict(source=source,toolchain=types.SimpleNamespace(environment={}),observer=observer,native_controls_qualified=False,product_attempted=False,native_execution_approved=False)
        previous=core.prepare;core.prepare=prepare
        def stage(name,action):
            seen.append(name)
            if name in('manifest','prepare'):return action()
            if name=='layout':return None
            if name=='git-module':return types.SimpleNamespace()
            if name in('git-context','git-evidence'):return types.SimpleNamespace()if name=='git-context'else{}
            raise Stop('after-return prepare boundary')
        run._stage=stage
        if bad:refuses('run rejects prepare observer map before next stage',lambda:run.execute(archive=admitted,metadata={},job={}),ns['RunRefusal'],'observer source bytes')
        else:refuses('run accepts matched prepare map then stops before controls',lambda:run.execute(archive=admitted,metadata={},job={}),Stop,'after-return')
        check('bad prepare cannot reach prepared stage'if bad else'valid prepare reaches prepared stage',('prepared'in seen)is(not bad))
        core.prepare=previous

def static_successor():
    builder=(B/'build_observer_inventory.py').read_bytes();pins=json.loads((B/'verified-read-static-pins.json').read_bytes());policy=json.loads((B/'verified-read-candidate-policy.json').read_bytes())
    check('unchanged developer scanner hash',sha(builder)==pins['developer_scanner_sha256'])
    ns=dict(ast=ast,hashlib=hashlib,json=json,Path=Path,re=re);tree=ast.parse(builder)
    REAL_EXEC(REAL_COMPILE(ast.Module(body=[n for n in tree.body if isinstance(n,ast.Assign)or isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name!='main'],type_ignores=[]),'<unchanged-pure-developer-scanner>','exec',optimize=0),ns)
    extra=['hashlib.sha256(archive).hexdigest','hashlib.sha256(verified_bytes(filename)).hexdigest']
    check('exact two reviewed pure hash expressions',pins['exact_new_pure_hash_expressions']==extra and policy['primitive_exclusions']==pins['primitive_exclusions']==sorted([*ns['PRIMITIVE_EXCLUSIONS'],*extra]))
    ns['PRIMITIVE_EXCLUSIONS']=pins['primitive_exclusions'];ns['CLASSIFICATION_SHA']=pins['classification_sha256'];ns['EXCLUSION_SITES_SHA']=pins['exclusion_sha256']
    bodies={n:(B/n).read_bytes()for n in policy['files']};check('all96source expectations',len(bodies)==96 and pins['files']=={n:sha(b)for n,b in bodies.items()})
    manifest,report=ns['build'](policy,bodies);check('source-pinned static output',sha(manifest)==pins['expected_manifest_sha256']and report==pins['expected_inventory'])
    check('current96/31/358/560static counts',(report['files'],report['code_roles'],report['classified_call_sites'],report['excluded_call_sites'])==(96,31,358,560))
    return dict(manifest=json.loads(manifest),policy=policy,report=report)


def source_checks():
    audit=json.loads((B/'verified-read-namespace-audit.json').read_bytes())
    check('AST-only namespace audit binds this harness and checker',audit['passed']is True and len(audit['rows'])==21 and all(not r['missing']and not r['unexpected_debug_or_assert']for r in audit['rows'])and audit['harness_sha256']==sha((B/'check_verified_reads.py').read_bytes())and audit['driver_sha256']==sha((B/'check_verified_read_namespaces.py').read_bytes()))
    delta=json.loads((B/'verified-read-source-delta.json').read_bytes());pins=json.loads((B/'verified-read-static-pins.json').read_bytes())
    check('delta binds static expectations',delta['static_pins_sha256']==sha((B/'verified-read-static-pins.json').read_bytes()))
    for file,row in delta['files'].items():
        for phase,old in(('before',True),('after',False)):
            body=raw(file,old);check('exact full source '+file+' '+phase,body.decode()==row[phase]and sha(body)==row[phase+'_sha256'])
        def calls(body):
            rows=[]
            def visit(node,path):
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):path=path+(node.name,)
                if isinstance(node,ast.Call):rows.append(dict(line=node.lineno,column=node.col_offset,owner='.'.join(path),expression=ast.unparse(node.func),ast_sha256=ns_ast_sha(node)))
                for child in ast.iter_child_nodes(node):visit(child,path)
            visit(ast.parse(body),());return sorted(rows,key=lambda r:(r['line'],r['column'],r['ast_sha256']))
        def ns_ast_sha(node):
            def value(x):
                if isinstance(x,ast.AST):return[type(x).__name__,[[k,value(v)]for k,v in ast.iter_fields(x)if v is not None]]
                if isinstance(x,list):return list(map(value,x))
                if type(x)is bytes:return['bytes_hex',x.hex()]
                if type(x)is float:return['float_hex',x.hex()]
                if type(x)is complex:return['complex_hex',x.real.hex(),x.imag.hex()]
                if x is Ellipsis:return['ellipsis']
                return x
            return sha(json.dumps(value(node),ensure_ascii=True,separators=(',',':')).encode())
        census=pins['call_censuses'][file];order=lambda r:(r['line'],r['column'],r['ast_sha256'])
        check('complete old calls '+file,sorted([r['before']for r in census['unchanged_or_moved']]+census['removed_or_changed'],key=order)==calls(raw(file,True)))
        check('complete new calls '+file,sorted([r['after']for r in census['unchanged_or_moved']]+census['new_or_changed'],key=order)==calls(raw(file)))
    table=literal('observer_bootstrap.py','EXEC_NODES');old=literal('observer_bootstrap.py','EXEC_NODES',True)
    check('exact six unchanged execution digests',len(table)==len(old)==6 and sorted(table.values())==sorted(old.values()))
    env=Env();actual={}
    for file in('native_controller.py','provider_binding.py'):
        for n in ast.walk(ast.parse(raw(file))):
            if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id in('exec','compile','eval','__import__'):actual[(file,n.lineno,n.func.id)]=env.ns['ast_pin'](n)
    check('actual execution positions and digests',actual==table)
    for n in('hard_exit','fatal_match','call_owned_stage','_ownership_boundary'):
        check('unchanged owner/fatal source '+n,ast.dump(function(raw('observer_bootstrap.py'),n),include_attributes=False)==ast.dump(function(raw('observer_bootstrap.py',True),n),include_attributes=False))
    check('provider source policy literals unchanged',all(literal('provider_binding.py',name)==literal('provider_binding.py',name,True)for name in('PRODUCT','ZIP_BYTES','ZIP_SHA','CONTROLLER_SHA','GUARD_SHA','PRODUCERS')))
    check('provider read contains no Path or open',not any(isinstance(n,ast.Call)and(isinstance(n.func,ast.Name)and n.func.id=='Path'or isinstance(n.func,ast.Attribute)and n.func.attr=='open')for n in ast.walk(function(raw('provider_binding.py'),'read'))))
    helper=function(raw('observer_bootstrap.py'),'_data_bindings');check('reader structure has no recursive bundle calls',not any(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr in('verified_bytes','require_active','_data_bindings')for n in ast.walk(helper)))




def closure_and_routing_models():
    env=Env();native=env.native();native.RUNTIME_FILES=literal('native_controller.py','RUNTIME_FILES');native.product=types.SimpleNamespace(phase=types.SimpleNamespace(unique_object=lambda pairs:dict(pairs)))
    definitions(raw('native_controller.py'),{'observer_paths'},native.__dict__)
    paths=native.observer_paths();names={p.name for p in paths};needed=set()
    for file in CONTRACTS:
        body=raw(file)
        for n in ast.walk(ast.parse(body)):
            if isinstance(n,ast.Constant)and type(n.value)is str and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}',n.value)and n.value.endswith(('.json','.md','.txt')):needed.add(n.value)
    for name in('sample-identity-design-binding.json','exit-origin-design-binding.json','exit-origin-design-binding.proposed.json','sample-status-contract-binding.json','alarm-control-contract-binding.json','forced-sampler-contract-binding.json','held-writer-contract-binding.json'):
        doc=json.loads(env.bodies[name]);needed.add(name);needed.update(doc.get('files',{}))
        for key in('approved_review','approved_invocation','tick_review','tick_invocation','expected_approval_review','bound_design','amendment','parent_design','parent_binding','parent_identity_amendment','proposed_design','projection'):
            if key in doc:needed.add(doc[key])
    accepts('static binding-name closure is declared',lambda:needed,lambda needed:needed<=names<=set(env.bodies))
    env=Env();m,kind,call=contract_module(env,'sample_status.py');env.bundle._raw.pop('sample-status-contract.md')
    refuses('contract undeclared binding input has no fallback',call,kind)
    # The source CLI ultimately calls verify(). The selected __main__ dispatch
    # is modeled with argparse output and print captured, never as a module run.
    env=Env();m,kind,call=contract_module(env,'verify-exit-origin-binding.py');del m._bundle_data
    main=next(n for n in ast.parse(raw('verify-exit-origin-binding.py')).body if isinstance(n,ast.If)and any(isinstance(x,ast.Constant)and x.value=='__main__'for x in ast.walk(n.test)))
    check('standalone main calls its same verifier',any(isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='verify'for n in ast.walk(main)))
    # Test the source main with a fake argument parser rather than a CLI import.
    class Parser:
        def add_argument(self,*args,**kwargs):pass
        def parse_args(self):return types.SimpleNamespace(proposal_only=False)
    m.__dict__.update(argparse=types.SimpleNamespace(ArgumentParser=lambda **kwargs:Parser()),print=lambda *args,**kwargs:None)
    code=REAL_COMPILE(ast.Module(body=copy.deepcopy(main.body),type_ignores=[]),'<selected-CLI-dispatch-source-model>','exec',optimize=0)
    refuses('standalone verify-exit main uses own refusal',lambda:REAL_EXEC(code,m.__dict__),RuntimeError)
    calls=[]
    for fn in ast.parse(raw('native_controller.py')).body:
        if isinstance(fn,ast.FunctionDef):
            calls.extend((fn.name,n)for n in ast.walk(fn)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='prepared_unchanged')
    check('all ten original prepared-check call positions',len(calls)==10)
    for index,(parent,call)in enumerate(calls):
        for fatal in(False,True):
            env=Env();m,kind,read=contract_module(env,'sample_report.py')
            if fatal:
                env.bundle._fatal=True;env.bundle._fatal_record['error']=ModelFailure('first latched failure')
            else:del m._bundle_data
            pump=types.SimpleNamespace(_owner_closed=True,_pending_signal=None,final_manifest={},children={})
            owner=types.SimpleNamespace(UnclosedOwnership=type('UnclosedOwnership',(BaseException,),{}),ControllerInterrupted=type('ControllerInterrupted',(BaseException,),{}))
            ns=dict(owner=owner,copy=copy,context={},prepared_unchanged=lambda context:read(),ControlUnresolved=unmodeled)
            definitions(raw('native_controller.py'),{'_control_error_text','_retain_control_error','_sampler_control_error','_raise_control_error'},ns)
            code=REAL_COMPILE(ast.Expression(body=copy.deepcopy(call)),'<exact-prepared-call-position>','eval',optimize=0)
            try:eval(code,ns)
            except BaseException as error:primary=error
            else:raise RuntimeError('I missed modeled reader refusal at prepared check.')
            expected=env.ns['FatalBoundaryFailure']if fatal else kind
            check('reader call exact refusal '+str(index)+' '+str(fatal),type(primary)is expected)
            retained=ns['_retain_control_error'](ModelFailure('earlier ordinary failure')if fatal else None,primary)
            check('reader refusal is not relabelled '+str(index)+' '+str(fatal),retained is primary and pump._owner_closed is True)
            result=refuses('prepared reader routing '+parent+' '+str(index)+' '+str(fatal),lambda:ns['_raise_control_error'](pump,retained,{},owner.UnclosedOwnership),expected)
            check('reader raise exact identity and closure '+str(index)+' '+str(fatal),result is primary and pump._owner_closed is True)


def preservation_checks():
    delta=json.loads((B/'verified-read-source-delta.json').read_bytes())
    dump=lambda n:ast.dump(n,include_attributes=False)
    def named(body,name):return next(n for n in body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name==name)
    def require_message(node,message):return isinstance(node,ast.Expr)and isinstance(node.value,ast.Call)and any(isinstance(a,ast.Constant)and a.value==message for a in node.value.args)
    def call_expr(node,expression):return isinstance(node,ast.Expr)and isinstance(node.value,ast.Call)and ast.unparse(node.value.func)==expression
    def bundle_path(node):
        class Inverse(ast.NodeTransformer):
            def visit_Call(self,n):
                self.generic_visit(n)
                if isinstance(n.func,ast.Name)and n.func.id=='verified_bytes':
                    check('read inverse exact one positional operand',len(n.args)==1 and not n.keywords)
                    return ast.Call(func=ast.Attribute(value=ast.BinOp(left=ast.Name(id='BASE',ctx=ast.Load()),op=ast.Div(),right=n.args[0]),attr='read_bytes',ctx=ast.Load()),args=[],keywords=[])
                return n
        return Inverse().visit(node)
    for file in delta['files']:
        old=ast.parse(raw(file,True));new=ast.parse(raw(file));oldns={n.name:n for n in old.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for n in new.body:
            if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in oldns and isinstance(n,ast.FunctionDef):check('public top-level signature retained '+file+' '+n.name,dump(n.args)==dump(oldns[n.name].args))
        if file=='observer_bootstrap.py':
            new.body=[n for n in new.body if not isinstance(n,(ast.FunctionDef,ast.ClassDef))or n.name not in('reader_binding','VerifiedData')]
            table=next(n for n in new.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='EXEC_NODES'for t in n.targets));table.value=copy.deepcopy(next(n.value for n in old.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='EXEC_NODES'for t in n.targets)))
            fn=named(new.body,'scan_python');fn.body=[n for n in fn.body if not(isinstance(n,ast.For)and any(isinstance(c,ast.Call)and isinstance(c.func,ast.Name)and c.func.id=='reader_binding'for c in ast.walk(n)))]
            loader=named(new.body,'VerifiedLoader');fn=named(loader.body,'exec_module');body=[]
            for n in fn.body:
                if require_message(n,'a preexisting bundle-data reader'):continue
                if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='reader'for t in n.targets):continue
                if isinstance(n,ast.Assign)and any(isinstance(t,ast.Subscript)and isinstance(t.slice,ast.Constant)and t.slice.value in('reader','_bundle_data')for t in n.targets):continue
                if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=='dict':n.value.keywords=[k for k in n.value.keywords if k.arg!='reader']
                if isinstance(n,ast.Try):n.body=[x for x in n.body if not call_expr(x,'bundle._data_bindings')]
                body.append(n)
            fn.body=body
            cls=named(new.body,'VerifiedBundle');cls.body[0]=copy.deepcopy(named(old.body,'VerifiedBundle').body[0]);cls.body=[n for n in cls.body if not isinstance(n,ast.FunctionDef)or n.name!='_data_bindings']
            fn=named(cls.body,'require_active');fn.body=[n for n in fn.body if not call_expr(n,'self._data_bindings')]
        elif file=='native_controller.py':
            new.body=[n for n in new.body if not isinstance(n,ast.FunctionDef)or n.name not in('verified_bytes','snapshot')]
            class Snapshots(ast.NodeTransformer):
                def visit_Call(self,n):
                    self.generic_visit(n)
                    if isinstance(n.func,ast.Name)and n.func.id=='snapshot':n.func=ast.Attribute(value=ast.Name(id='files',ctx=ast.Load()),attr='snapshot',ctx=ast.Load())
                    return n
            new=Snapshots().visit(new);fn=named(new.body,'observer_paths');bundle_path(fn)
        elif file in CONTRACTS:
            new.body=[n for n in new.body if not isinstance(n,ast.FunctionDef)or n.name!='verified_bytes']
            if file=='sample_report.py':bundle_path(named(new.body,'_contract'))
            elif file=='verify-exit-origin-binding.py':
                fn=named(new.body,'file');oldfn=named(old.body,'file');check('binding file keeps canonical-name guard',dump(fn.body[0])==dump(oldfn.body[0]))
                check('binding file only replaces physical leaf',len(fn.body)==3 and isinstance(fn.body[-1],ast.Return)and ast.unparse(fn.body[-1].value)=='verified_bytes(name)')
                fn.body=copy.deepcopy(oldfn.body)
            else:
                fn=named(new.body,'verify_binding');oldfn=named(old.body,'verify_binding');leaf=next(n for n in fn.body if isinstance(n,ast.FunctionDef));oldleaf=next(n for n in oldfn.body if isinstance(n,ast.FunctionDef))
                check('contract only replaces exact leaf '+file,len(leaf.body)==2 and isinstance(leaf.body[0],ast.Expr)and isinstance(leaf.body[-1],ast.Return)and ast.unparse(leaf.body[-1].value)=='verified_bytes(name)')
                leaf.body=copy.deepcopy(oldleaf.body)
        elif file=='provider_binding.py':
            cls=named(new.body,'ProviderBinding');fn=named(cls.body,'read');fn.body=[n for n in fn.body if not any(require_message(n,m)for m in('I require admitted immutable provider bytes.','I refuse a different admitted provider byte count.','I refuse a different admitted provider byte digest.'))]
            attempt=next(n for n in fn.body if isinstance(n,ast.Try));oldtry=next(n for n in named(named(old.body,'ProviderBinding').body,'read').body if isinstance(n,ast.Try))
            check('provider only replaces archive source statement',isinstance(attempt.body[0],ast.Assign)and ast.unparse(attempt.body[0])=='body = archive')
            attempt.body[0]=copy.deepcopy(oldtry.body[0])
        elif file=='observer_entry.py':
            cls=named(new.body,'_Entry');oldcls=named(old.body,'_Entry');cls.body=[n for n in cls.body if not isinstance(n,ast.FunctionDef)or n.name!='_execution_residuals']
            fn=named(cls.body,'admit_inputs');oldfn=named(oldcls.body,'admit_inputs')
            index=next(i for i,n in enumerate(fn.body)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Attribute)and t.attr=='archive'for t in n.targets));check('entry archive is admitted local object',ast.unparse(fn.body[index].value)=='archive')
            fn.body[index]=copy.deepcopy(next(n for n in oldfn.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Attribute)and t.attr=='archive'for t in n.targets)))
            fn=named(cls.body,'_input_check');check('entry pins archive identity first',isinstance(fn.body[0],ast.Expr)and ast.unparse(fn.body[0].value.args[0])=="self.archive is self.inputs['provider.zip'][2][0]");fn.body.pop(0)
            fn=named(cls.body,'finish');fn.body=[n for n in fn.body if not call_expr(n,'self._execution_residuals')]
        elif file=='observer_run.py':
            cls=named(new.body,'FixedRun');cls.body=[n for n in cls.body if not isinstance(n,ast.FunctionDef)or n.name not in('_observer_check','execution_residuals')]
            fn=named(cls.body,'_preflight');fn.body=[n for n in fn.body if not call_expr(n,'self._observer_check')and not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='observer'or isinstance(t,ast.Attribute)and t.attr=='_observer_initial'for t in n.targets))]
            fn=named(cls.body,'_prepared_check');fn.body=[n for n in fn.body if not call_expr(n,'self._observer_check')and not require_message(n,'changed initial observer bundle map')]
            fn=named(cls.body,'execute');fn.body=[n for n in fn.body if not require_message(n,'different admitted fixed-run provider bytes')]
            prepare=named(fn.body,'prepare');prepare.body=[n for n in prepare.body if not call_expr(n,'self._observer_check')and not require_message(n,'different prepared observer admission')]
            finish=named(fn.body,'finish');removed=[]
            for n in ast.walk(finish):
                if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='dict':
                    keys=[k for k in n.keywords if k.arg=='repo_tree_execution'];removed.extend(keys);n.keywords=[k for k in n.keywords if k.arg!='repo_tree_execution']
            check('only one additive execution-residual envelope field',len(removed)==1)
        check('complete original AST inverse '+file,dump(old)==dump(new))


def main():
    sections={}
    for name,fn in(('source',source_checks),('closure_routing',closure_and_routing_models),('preservation',preservation_checks),('readers',reader_models),('scanner',scanner_models),('contracts',contract_models),('snapshots',snapshot_models),('observer_maps',observer_models),('provider',provider_models),('forwarding',forwarding_models),('residuals',residual_models)):
        start=len(CHECKS);cases=len(CASES);fn();sections[name]=dict(checks=len(CHECKS)-start,cases=len(CASES)-cases)
    start=len(CHECKS);successor=static_successor();sections['static']=dict(checks=len(CHECKS)-start,cases=0)
    expected=dict(source=0,closure_routing=23,preservation=0,readers=18,scanner=25,contracts=54,snapshots=13,observer_maps=24,provider=13,forwarding=9,residuals=13,static=0)
    check('exact declared case counts by section',{name:row['cases']for name,row in sections.items()}==expected)
    check('exact declared case total',len(CASES)==192)
    print(json.dumps(dict(kind='retained_byte_source_models',runtime=dict(version='.'.join(map(str,sys.version_info[:3])),optimized=sys.flags.optimize,isolated=sys.flags.isolated),checks=CHECKS,count=len(CHECKS),cases=CASES,sections=sections,successor=successor,
        selected_source_optimize=0,actual_provider_optimized_acceptance=False,actual_target_modules_imported=False,actual_loader_module_imported=False,actual_zip_parsed=False,actual_fs_custody_qualified=False,dynamic_namespace_mutation_qualified=False,tooling_interpreter_stdlib_trusted_unsealed=True,tooling_children_spawned_by_model=0,actual_signal_mutation=False,actual_native_executed=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))
if __name__=='__main__':main()
