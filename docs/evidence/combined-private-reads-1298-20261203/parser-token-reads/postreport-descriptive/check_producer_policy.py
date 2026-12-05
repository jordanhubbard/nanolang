"""I model provider policy from source; no frozen provider or native code runs."""
import ast
import collections
import copy
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import sys
import types
import zipfile

B=Path(__file__).resolve().parent;R=B.parents[4];CHECKS=[];CAUSES=[]
REAL_COMPILE=compile;REAL_EXEC=exec

def check(name,value):
    if not value:raise RuntimeError('I fail my provider policy model: '+name)
    CHECKS.append(name)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
def literal(raw,name):
    for n in ast.parse(raw).body:
        if not isinstance(n,ast.Assign):continue
        for target in n.targets:
            if isinstance(target,ast.Name) and target.id==name:
                value=n.value
                return ast.literal_eval(value.args[0])if isinstance(value,ast.Call)and isinstance(value.func,ast.Name)and value.func.id=='frozenset'else ast.literal_eval(value)
            if isinstance(target,ast.Tuple) and all(isinstance(t,ast.Name)for t in target.elts):
                values=ast.literal_eval(n.value)
                if type(values)is not tuple or len(values)!=len(target.elts):raise ValueError('I refuse malformed tuple metadata.')
                for t,value in zip(target.elts,values):
                    if t.id==name:return value
    raise ValueError('I refuse missing literal metadata.')

def selected(raw,names,namespace,optimization=0):
    tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in names]
    check('exact selected definition set '+','.join(sorted(names)),{n.name for n in nodes}==set(names))
    REAL_EXEC(REAL_COMPILE(ast.Module(body=nodes,type_ignores=[]),'<provider-policy-source-model>','exec',optimize=optimization),namespace)
    return namespace

CURRENT=(B/'provider_binding.py').read_bytes();OLD=(B/'producer-policy-before.provider_binding.py.txt').read_bytes()
CONTROLLER=(R/'scripts/ci_current_emitter_cpu.py').read_bytes();GUARD=(R/'scripts/ci_selfhosted_compound_audit.py').read_bytes();READER=(B/'reader_provider.py').read_bytes()
PRODUCERS=literal(READER,'PRODUCERS');VERSION='.'.join(map(str,sys.version_info[:3]));OTHER=next(v for v in PRODUCERS if v!=VERSION)
GENERATED=b'{"model_only":true}\n';TREE=b'modeled Git tree';PACKET=b'modeled archive bytes'
NAMES={'ProviderRefusal','require','_ArchiveBytes','ProviderBinding'}

class Environment:
    def __init__(self,raw=CURRENT,optimization=0):
        self.events=[];self.sys=types.SimpleNamespace(version=VERSION+' modeled build suffix');self.on_exec=None;self.on_read=None;self.bad_ast=False;self.snapshot=None
        env=self
        class Ast:
            def __getattr__(self,name):return getattr(ast,name)
            def dump(self,node,**kwargs):return('model wrong fingerprint'if env.bad_ast else ast.dump(node,**kwargs))
        class Stream:
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def read(self,size):
                check('bounded archive read remains original',size==73993604);env.events.append('archive-read');return PACKET
        class PathData:
            def __init__(self,value):env.events.append('Path');self.value=value
            def open(self,mode):check('archive remains binary read',mode=='rb');env.events.append('open');return Stream()
        class ZipData:
            def __init__(self,snapshot):check('index and frozen read share immutable snapshot',snapshot is env.snapshot);env.events.append('ZIP')
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def namelist(self):return['model/bin/nanoc_bootstrap.json']
            def read(self,name):check('same generated index member',name=='model/modules/index.json');return GENERATED
        def provider_read(snapshot,metadata,job,root,sources):
            check('model provider sees same bounded bytes',snapshot.getvalue()==PACKET);env.snapshot=snapshot;env.events.append('frozen-read-model')
            if env.on_read:env.on_read()
            return dict(nanoc_c=b'modeled unexecuted image'),dict(host=b'modeled object'),dict(sources={'modules/index.json':sha(GENERATED)}),TREE
        def fake_compile(source,filename,mode,*,optimize):
            check('frozen compilation only a model seam',mode=='exec'and optimize==0 and filename in('frozen-ci_selfhosted_compound_audit.py','frozen-provider-bytes.py'))
            env.events.append('compile:'+filename);return(filename,source)
        def fake_exec(code,namespace):
            filename,source=code;env.events.append('exec:'+filename)
            if filename=='frozen-provider-bytes.py':namespace['provider_bytes']=provider_read
            if env.on_exec:env.on_exec(filename)
        self.ns=dict(ast=Ast(),hashlib=hashlib,io=io,json=json,Path=PathData,types=types,sys=self.sys,zipfile=types.SimpleNamespace(ZipFile=ZipData,BadZipFile=zipfile.BadZipFile),compile=fake_compile,exec=fake_exec)
        for name in('PRODUCT','RUN','JOB','ARTIFACT','ZIP_BYTES','ZIP_SHA','CONTROLLER_SHA','GUARD_SHA'):self.ns[name]=literal(raw,name)
        self.ns['ROOT']=PurePosixPath('/Users/runner/work/nanolang/nanolang')
        names=set(NAMES)
        if raw==CURRENT:self.ns['PRODUCERS']=literal(raw,'PRODUCERS');names.add('producer_policy')
        selected(raw,names,self.ns,optimization);self.cls=self.ns['ProviderBinding'];self.error=self.ns['ProviderRefusal']
    def construct(self):return self.cls(CONTROLLER,GUARD)
    def read(self,binding,tree=TREE):return binding.read('model-not-a-real-path',{}, {},{},expected_source_tree=tree)

def refuse(label,env,fn,message):
    try:fn()
    except env.error as error:
        check('exact refusal '+label,str(error)==message);CAUSES.append(dict(name=label,message=str(error)))
    else:raise RuntimeError('I accepted '+label)

def source_checks():
    delta=json.loads((B/'producer-policy-source-delta.json').read_bytes())
    for name,row in delta['files'].items():
        for phase,file in(('before','producer-policy-before.'+name+'.txt'),('after',name)):
            raw=(B/file).read_bytes();check('exact source delta '+name+' '+phase,raw.decode()==row[phase]and sha(raw)==row[phase+'_sha256'])
    check('producer/reader exact policy equality',literal(CURRENT,'PRODUCERS')==PRODUCERS)
    for name,expected in(('RUN',47308684183),('JOB',144958147517),('ARTIFACT',15830416017)):
        check('exact tuple metadata '+name,literal(OLD,name)==literal(CURRENT,name)==literal(READER,name)==expected)
    measured={}
    for suffix in('312','315'):
        row=json.loads((B/('producer-policy-fingerprint-'+suffix+'.json')).read_bytes());measured[row['python']]=row['function_ast_sha256']
        check('independent controller/source pins '+suffix,row['source_sha256']==literal(CURRENT,'CONTROLLER_SHA')and row['function_source_sha256']==literal(READER,'FUNCTION_SOURCE_SHA')and row['source_executed']is False)
    check('both runtime measurements exactly reader policy',measured==PRODUCERS)
    fn=next(n for n in ast.parse(CONTROLLER).body if isinstance(n,ast.FunctionDef)and n.name=='provider_bytes')
    check('actual parser fingerprint equals fixed reader policy',sha(ast.dump(fn,include_attributes=False).encode())==PRODUCERS[VERSION])
    check('actual function source bytes unchanged',sha(ast.get_source_segment(CONTROLLER.decode(),fn).encode())==literal(READER,'FUNCTION_SOURCE_SHA'))
    before=ast.parse(OLD);after=ast.parse(CURRENT)
    # Exact reviewed inverse: remove only new policy definitions/statements,
    # then restore the old custody expression. No original body is substituted.
    after.body=[n for n in after.body if not(isinstance(n,ast.FunctionDef)and n.name=='producer_policy')and not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='PRODUCERS'for t in n.targets))]
    cls=next(n for n in after.body if isinstance(n,ast.ClassDef)and n.name=='ProviderBinding');cls.body=[n for n in cls.body if not(isinstance(n,ast.FunctionDef)and n.name=='_admitted_policy')]
    allowed={"policy = producer_policy()","self._producer_policy = policy","policy = self._admitted_policy()",
        'require(self._function_ast_sha256 == policy[1], \'I refuse a mismatched provider Python function fingerprint.\')',
        'require(producer_policy() == policy, \'I refuse changed provider Python policy during construction.\')',
        'require(self._admitted_policy() == policy, \'I refuse changed provider Python policy during packet read.\')'}
    removed=[]
    for method in cls.body:
        retained=[]
        for n in method.body:
            if ast.unparse(n)in allowed:removed.append(ast.unparse(n))
            else:retained.append(n)
        method.body=retained
        for n in ast.walk(method):
            if isinstance(n,ast.keyword)and n.arg=='ast_fingerprint_python_version':n.value=ast.parse('sys.version.split()[0]',mode='eval').body
    check('six exact new policy statements inverse',len(removed)==6 and set(removed)==allowed)
    check('all old provider AST unchanged under inverse',ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False))
    a=ast.parse(delta['files']['observer_bootstrap.py']['before']);z=ast.parse(delta['files']['observer_bootstrap.py']['after'])
    for n in z.body:
        if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='EXEC_NODES'for t in n.targets):n.value=next(v.value for v in a.body if isinstance(v,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='EXEC_NODES'for t in v.targets))
    check('bootstrap changed only execution line table',ast.dump(a,include_attributes=False)==ast.dump(z,include_attributes=False))

def policy_models():
    for value in('', ' ',None,1,True,'3.11.9','3.12.2','3.12.4','3.14.7','3.15.1','3.15.3','3.15.2rc1','3.12.3+local','3.16.0'):
        env=Environment();env.sys.version=value
        message='I refuse invalid provider Python version text.'if type(value)is not str else'I refuse unsupported provider Python version.'
        refuse('unsupported constructor '+repr(value),env,lambda:env.cls(b'bad controller',b'bad guard'),message);check('unsupported before compile/archive '+repr(value),env.events==[])
    for version in PRODUCERS:
        for text in(version,version+' (build data)',' \t'+version+'\nmore'):
            env=Environment();env.sys.version=text;check('first-token policy '+repr(text),env.ns['producer_policy']()==(version,PRODUCERS[version]))
    old=Environment(OLD);old.sys.version='3.14.7 old source countermodel';binding=old.construct();value=old.read(binding)
    check('old unsupported constructor reaches modeled frozen execution',len([x for x in old.events if x.startswith('exec:')])==2)
    check('old unsupported read emits detached unaccepted version',value['custody']['ast_fingerprint_python_version']=='3.14.7'and 'open'in old.events)
    new=Environment();binding=new.construct();value=new.read(binding)
    old=Environment(OLD);old_value=old.read(old.construct())
    check('complete old/new admitted packet projection identical',old_value==value)
    check('reader-style admitted pair accepts output',PRODUCERS.get(value['custody']['ast_fingerprint_python_version'])==value['custody']['provider_function_ast_sha256'])
    check('reader-style swapped pair refuses',PRODUCERS[OTHER]!=value['custody']['provider_function_ast_sha256'])
    check('admitted version equals old first token',value['custody']['ast_fingerprint_python_version']==new.sys.version.split()[0])
    for label,change,message in[
        ('wrong constructor fingerprint',lambda e:setattr(e,'bad_ast',True),'I refuse a mismatched provider Python function fingerprint.'),
        ('spoofed supported version',lambda e:setattr(e.sys,'version',OTHER),'I refuse a mismatched provider Python function fingerprint.'),
        ('constructor version changes',lambda e:setattr(e,'on_exec',lambda file:setattr(e.sys,'version',OTHER)),'I refuse changed provider Python policy during construction.')]:
        env=Environment();change(env);refuse(label,env,env.construct,message)
    for label,change,message in[
        ('unsupported read version',lambda e,b:setattr(e.sys,'version','3.14.7'),'I refuse unsupported provider Python version.'),
        ('changed admitted read version',lambda e,b:setattr(e.sys,'version',OTHER),'I refuse changed admitted provider Python policy.'),
        ('wrong read fingerprint',lambda e,b:setattr(b,'_function_ast_sha256','f'*64),'I refuse changed admitted provider function fingerprint.'),
        ('missing read policy',lambda e,b:delattr(b,'_producer_policy'),'I refuse missing admitted provider Python policy.'),
        ('list read policy',lambda e,b:setattr(b,'_producer_policy',list(b._producer_policy)),'I refuse missing admitted provider Python policy.'),
        ('short read policy',lambda e,b:setattr(b,'_producer_policy',(VERSION,)),'I refuse missing admitted provider Python policy.'),
        ('wrong read policy scalar',lambda e,b:setattr(b,'_producer_policy',(VERSION,1)),'I refuse missing admitted provider Python policy.')]:
        env=Environment();binding=env.construct();env.events=[];change(env,binding)
        refuse(label,env,lambda:env.read(binding,tree=None),message);check('policy precedes invalid tree and IO '+label,env.events==[])
    for label,change,message in[
        ('read version changes',lambda e,b:setattr(e.sys,'version',OTHER),'I refuse changed admitted provider Python policy.'),
        ('read fingerprint changes',lambda e,b:setattr(b,'_function_ast_sha256','f'*64),'I refuse changed admitted provider function fingerprint.'),
        ('coherent policy switches during read',lambda e,b:(setattr(e.sys,'version',OTHER),setattr(b,'_function_ast_sha256',PRODUCERS[OTHER]),setattr(b,'_producer_policy',(OTHER,PRODUCERS[OTHER]))),'I refuse changed provider Python policy during packet read.')]:
        env=Environment();binding=env.construct();env.on_read=lambda:change(env,binding)
        refuse(label,env,lambda:env.read(binding),message);check('mid-read refusal follows only modeled archive '+label,'open'in env.events)
    env=Environment();binding=env.construct();env.events=[];refuse('valid policy bad source tree',env,lambda:env.read(binding,tree=None),'I require an independent Git source tree.');check('tree before IO preserved',env.events==[])
    debug_start=len(CHECKS);cause_start=len(CAUSES)
    active=Environment(optimization=sys.flags.optimize)
    if sys.flags.optimize:
        refuse('actual optimized constructor',active,active.construct,'I refuse optimized provider admission with disabled assertions.')
        blank=active.cls.__new__(active.cls);refuse('actual optimized read',active,lambda:active.read(blank),'I refuse optimized provider admission with disabled assertions.');check('optimized before model IO/compile',active.events==[])
    else:check('actual normal compilation admits supported source model',active.construct()._producer_policy==(VERSION,PRODUCERS[VERSION]))
    debug=dict(checks=CHECKS[debug_start:],causes=CAUSES[cause_start:],source_compilation_optimization=sys.flags.optimize)
    del CHECKS[debug_start:];del CAUSES[cause_start:]
    invariant=copy.deepcopy(value);invariant['custody'].pop('provider_function_ast_sha256');invariant['custody'].pop('ast_fingerprint_python_version')
    return invariant,debug

def fixed_flow():
    raw=(B/'observer_run.py').read_bytes();method=next(n for cls in ast.parse(raw).body if isinstance(cls,ast.ClassDef)and cls.name=='FixedRun'for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='execute')
    class StopAfterPrepare(RuntimeError):pass
    flows=[]
    for use_old,admitted in((False,False),(True,True),(False,True)):
        env=Environment(OLD if use_old else CURRENT);env.sys.version=VERSION if admitted else '3.14.7';trace=[];spies=[]
        ns=dict(require=env.ns['require'],MAX_DOCUMENT=64*1024**2,LABELS=(),Path=PurePosixPath)
        REAL_EXEC(REAL_COMPILE(ast.Module(body=[copy.deepcopy(method)],type_ignores=[]),'<fixed-execute-provider-policy-model>','exec',optimize=0),ns)
        runner=types.SimpleNamespace(_consumed=False,_guard=lambda:None,_preflight=lambda:None,_layout=lambda:None,_output=PurePosixPath('/model'),_root=PurePosixPath('/model'),_environment={})
        def prepare(**kwargs):
            trace.append('fake-SourceAdmission');trace.append('fake-Git');binding=env.construct();env.read(binding)
            return dict(source=types.SimpleNamespace(root=runner._root),toolchain=types.SimpleNamespace(environment={}),native_controls_qualified=False,product_attempted=False,native_execution_approved=False)
        runner._core=types.SimpleNamespace(prepare=prepare,RestoredFiles=lambda *a:spies.append('restore'),product=types.SimpleNamespace(capture_product=lambda **kw:spies.append('product')))
        runner._bundle=types.SimpleNamespace(load=lambda *args:types.SimpleNamespace(GitContext=lambda *args:types.SimpleNamespace(evidence=lambda:{})))
        runner._git_projection=lambda v:v;runner._prepared_check=lambda:None;runner._control=lambda *args:spies.append('control')
        def stage(name,fn):
            trace.append(name)
            if name=='prepared':raise StopAfterPrepare()
            return fn()
        runner._stage=stage
        if admitted:
            try:ns['execute'](runner,archive='model',metadata={},job={})
            except StopAfterPrepare:check('admitted flow passes prepare into stop model '+str(use_old),trace[-1]=='prepared')
            else:raise RuntimeError('I missed my old flow stop.')
        else:refuse('fixed execute refuses unsupported prepare',env,lambda:ns['execute'](runner,archive='model',metadata={},job={}),'I refuse unsupported provider Python version.')
        check('no later restore/control/product spy '+str(use_old),spies==[])
        if not admitted:check('current flow stops at provider policy',trace==['manifest','layout','git-module','git-context','git-evidence','prepare','fake-SourceAdmission','fake-Git']and env.events==[])
        flows.append(dict(old_source=use_old,admitted=admitted,trace=trace,model_spies=spies))
    check('old/new admitted fixed flow traces match',flows[1]['trace']==flows[2]['trace'])
    return flows

def static_successor():
    raw=(B/'build_observer_inventory.py').read_bytes();ns=dict(ast=ast,hashlib=hashlib,json=json,Path=Path,re=re)
    # Only literal constants and reviewed developer pure functions; no imports/main.
    body=[]
    for n in ast.parse(raw).body:
        if isinstance(n,ast.Assign):
            check('builder assignments remain literal metadata',all(isinstance(t,ast.Name)and t.id.isupper()for t in n.targets))
            body.append(n)
        elif isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name!='main':body.append(n)
    REAL_EXEC(REAL_COMPILE(ast.Module(body=body,type_ignores=[]),'<pure-successor-inventory-model>','exec',optimize=0),ns)
    prior=json.loads((B/'bundle-closure-policy.json').read_bytes());old_manifest=json.loads((B/'git-command-binding-successor-manifest.json').read_bytes())['manifest']
    check('unchanged96-file role set',set(prior['files'])==set(old_manifest['files'])and len(prior['files'])==96)
    bodies={name:(B/name).read_bytes()for name in prior['files']};policy=copy.deepcopy(prior)
    for name,body in bodies.items():policy['files'][name].update(bytes=len(body),sha256=sha(body))
    try:ns['build'](prior,bodies)
    except ns['InventoryRefusal']:check('historical policy stays refused for changed current bytes',True)
    else:raise RuntimeError('I reused a stale source policy.')
    names=sorted(name for name,row in policy['files'].items()if row['role']in('code','trusted-data'))
    classified=[row for name in names for row in ns['sites'](name,bodies[name])]
    excluded=[row for name in names for row in ns['exclusions'](name,bodies[name])]
    def identity(row):return json.dumps({k:v for k,v in row.items()if k not in('line','column','domain','note','boundary')},sort_keys=True,separators=(',',':'))
    by_identity=collections.defaultdict(collections.deque)
    for row in prior['sites']:by_identity[identity(row)].append(row)
    mapped=[]
    for row in classified:
        key=identity(row);check('every classified successor call has exact prior AST identity',bool(by_identity[key]))
        old=by_identity[key].popleft();mapped.append(dict(row,**{k:old[k]for k in('domain','note','boundary')}))
    check('no prior classified read/load site disappeared',all(not v for v in by_identity.values()))
    for name in('provider_binding.py','observer_bootstrap.py'):
        for label,old,new in(('classified',prior['sites'],classified),('excluded',prior['excluded_sites'],excluded)):
            check('same '+label+' calls after line-only movement '+name,collections.Counter(identity(r)for r in old if r['file']==name)==collections.Counter(identity(r)for r in new if r['file']==name))
    policy['sites']=mapped;policy['excluded_sites']=excluded;policy['dispatches']=ns['dispatches'](classified)
    classification=[[r['file'],r['line'],r['column'],r['domain'],r['boundary']]for r in mapped]
    pins=json.loads((B/'producer-policy-static-pins.json').read_bytes())
    check('delta binds reviewed static pin bytes',json.loads((B/'producer-policy-source-delta.json').read_bytes())['static_pins_sha256']==sha((B/'producer-policy-static-pins.json').read_bytes()))
    def calls(raw):
        return [dict(line=n.lineno,column=n.col_offset,expression=ast.unparse(n.func),ast_sha256=ns['ast_sha'](n))for n in sorted((n for n in ast.walk(ast.parse(raw))if isinstance(n,ast.Call)),key=lambda n:(n.lineno,n.col_offset))]
    census=pins['provider_calls'];order=lambda row:(row['line'],row['column'])
    check('complete old provider call census',sorted([r['before']for r in census['unchanged_or_moved']]+census['removed_or_changed'],key=order)==calls(OLD))
    check('complete new provider call census',sorted([r['after']for r in census['unchanged_or_moved']]+census['new_or_changed_pure'],key=order)==calls(CURRENT))
    check('new call syntax stays explicitly pure',all(r['expression']in {'require','producer_policy','self._admitted_policy','getattr','type','len','all','dict'}for r in census['new_or_changed_pure']))
    check('source-bound reviewed successor pins',pins['files']=={name:sha(raw)for name,raw in bodies.items()})
    check('classification pin matches pre-recorded data',sha(ns['encode'](classification))==pins['classification_sha256'])
    check('exclusion pin matches pre-recorded data',sha(ns['encode'](excluded))==pins['exclusion_sha256'])
    ns['EXCLUSION_SITES_SHA']=pins['exclusion_sha256'];ns['CLASSIFICATION_SHA']=pins['classification_sha256']
    manifest,report=ns['build'](policy,bodies)
    check('fresh exact static manifest counts',report['files']==96 and report['code_roles']==31)
    changes=[name for name,row in json.loads(manifest)['files'].items()if row!=old_manifest['files'][name]]
    check('only two runtime files change in successor',changes==['observer_bootstrap.py','provider_binding.py'])
    raw=(B/'observer_bootstrap.py').read_bytes();old_raw=(B/'producer-policy-before.observer_bootstrap.py.txt').read_bytes()
    scanner=dict(ast=ast,hashlib=hashlib,json=json,EXEC_NODES=literal(raw,'EXEC_NODES'),STDLIB_IMPORTS=frozenset(literal(raw,'STDLIB_IMPORTS')))
    selected(raw,{'BootstrapRefusal','require','sha','ast_pin','scan_python'},scanner)
    seen=[]
    for name in('native_controller.py','provider_binding.py'):seen+=scanner['scan_python'](name,bodies[name])
    check('all six exact current scanner line keys',sorted(seen)==sorted(scanner['EXEC_NODES']))
    recorded=json.loads((B/'producer-policy-source-delta.json').read_bytes())['execution_keys']
    check('delta records all six actual execution keys',len(recorded)==6 and {(r['file'],r['line'],r['method'],r['sha256'])for r in recorded}=={(*key,value)for key,value in scanner['EXEC_NODES'].items()})
    old_keys=literal(old_raw,'EXEC_NODES');check('same six original execution AST digests',sorted(old_keys.values())==sorted(scanner['EXEC_NODES'].values()))
    check('native selector execution keys unchanged',{k:v for k,v in old_keys.items()if k[0]=='native_controller.py'}=={k:v for k,v in scanner['EXEC_NODES'].items()if k[0]=='native_controller.py'})
    scanner['EXEC_NODES']=old_keys
    try:scanner['scan_python']('provider_binding.py',CURRENT)
    except scanner['BootstrapRefusal']as error:check('old scanner line keys remain refused',str(error)=='I refuse an unreviewed direct code-execution site.')
    else:raise RuntimeError('I silently reused old scanner keys.')
    return dict(manifest=json.loads(manifest),report=report,policy=policy,classification_sha256=ns['CLASSIFICATION_SHA'],exclusion_sha256=ns['EXCLUSION_SITES_SHA'],changed_files=changes,static_only=True,dynamic_read_closure=False)

def main():
    source_checks();packet,debug=policy_models();flows=fixed_flow();successor=static_successor()
    print(json.dumps(dict(kind='producer_policy_source_models_only',runtime=dict(version=VERSION,optimized=sys.flags.optimize,isolated=sys.flags.isolated),checks=CHECKS,count=len(CHECKS),causes=CAUSES,
        debug_source_compilation=debug,current_function_ast_sha256=PRODUCERS[VERSION],normalized_nominal_packet_sha256=sha(repr(packet).encode()),fixed_flow_models=flows,successor=successor,
        frozen_compilation_and_execution_seams='in-memory fake definitions only; frozen source is parsed/hashed, never executed',actual_producer_imported=False,actual_archive_or_native_executed=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))

if __name__=='__main__':main()
