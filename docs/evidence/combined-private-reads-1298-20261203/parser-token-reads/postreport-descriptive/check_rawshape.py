"""I model raw graph admission and typed context guards, never a target module."""
import ast,builtins,collections,copy,enum,hashlib,json,struct,sys,types
from pathlib import Path,PurePosixPath
B=Path(__file__).resolve().parent;CHECKS=[];CASES=[];RECURSION_OBSERVATIONS=[]
def check(value,label):
    if not value:raise AssertionError(label)
    CHECKS.append(label)
def case(label):CASES.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def select(tree,names):
    found=[copy.deepcopy(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    check({n.name for n in found}==set(names),'selected source '+','.join(sorted(names)))
    return found
CURRENT=ast.parse((B/'observer_run.py').read_bytes());BEFORE=ast.parse((B/'rawshape-before.observer_run.py.txt').read_bytes());PHASE=ast.parse((B/'phase_window.py').read_bytes())
CLAIMS=ast.literal_eval(next(n.value for n in PHASE.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FALSE_CLAIMS' for t in n.targets)))
PHASE_NS={};exec(compile(ast.Module(body=select(PHASE,{'Refusal','DuplicateKey','unique_object'}),type_ignores=[]),'<selected-json-pair-hook>','exec',dont_inherit=True,optimize=0),PHASE_NS)
class JSONSpy:
    def __init__(self):self.dumps_count=0;self.loads_count=0;self.failure=None;self.encodings=[]
    def dumps(self,*args,**kwargs):
        self.dumps_count+=1
        if self.failure is not None:raise self.failure
        result=json.dumps(*args,**kwargs);self.encodings.append(result);return result
    def loads(self,*args,**kwargs):self.loads_count+=1;return json.loads(*args,**kwargs)
class Model:
    METHODS={'_normalize','_false_claims','_control_result','_prepared_check','_preparation_inputs'}
    def __init__(self,old=False,drop=None):
        self.json=JSONSpy();self.events=[];self.published=[];tree=BEFORE if old else CURRENT
        nodes=select(tree,{'RunRefusal','require','_nonfinite','_sha'} if old else {'RunRefusal','require','_nonfinite','_sha','_raw_shape','_equivalent_json'})
        klass=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FixedRun'));klass.body=[n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name in self.METHODS];check({n.name for n in klass.body}==self.METHODS,'selected FixedRun methods')
        if drop:
            removed=[]
            class Drop(ast.NodeTransformer):
                def visit_Expr(inner,node):
                    call=node.value
                    if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='require' and len(call.args)==2 and isinstance(call.args[1],ast.Constant) and call.args[1].value==drop:
                        removed.append(node);return None
                    return inner.generic_visit(node)
            Drop().visit(klass);check(len(removed)==1,'one new guard removed '+drop)
        self.ns=dict(json=self.json,hashlib=hashlib,MAX_DOCUMENT=64*1024*1024)
        exec(compile(ast.Module(body=[*nodes,klass],type_ignores=[]),'<selected-fixed-run-model>','exec',dont_inherit=True,optimize=0),self.ns)
        self.obj=self.ns['FixedRun']();self.obj._core=types.SimpleNamespace(product=types.SimpleNamespace(phase=types.SimpleNamespace(FALSE_CLAIMS=CLAIMS,unique_object=PHASE_NS['unique_object'])))
        self.obj._publish=lambda label,value:self.published.append((label,value)) or dict(document=label)
        self.obj._layout_unchanged=lambda:self.events.append('layout')
        self.obj._observer_check=lambda value:self.events.append('observer')
        self.obj._json_mode=lambda path:self.events.append('mode:'+str(path))
    def normalize(self,value):return self.obj._normalize(value)
    def validate(self,value):return self.ns['_raw_shape'](value)
    def equivalent(self,left,right):return self.ns['_equivalent_json'](left,right)
    def product(self,packet):
        tree=BEFORE if '_raw_shape' not in self.ns else CURRENT
        fn=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='product_result'))
        ns=dict(self.ns,self=self.obj,packet=packet)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<selected-product-result-model>','exec',dont_inherit=True,optimize=0),ns)
        return ns['product_result']()
    def prepare(self,actual=None,cached=None):
        observer={'x':{'links':1}};helpers={'h':{'argv':('cc','file.c'),'nested':{'enabled':False}}}
        self.obj._context={'observer':copy.deepcopy(observer),'helpers':copy.deepcopy(helpers)};self.obj._observer_initial=copy.deepcopy(observer)
        expected={'observer':copy.deepcopy(observer),'helpers':copy.deepcopy(helpers),'source':{'adopted':False,'stamp':0.0}}
        self.obj._core.prepared_unchanged=lambda context:copy.deepcopy(expected if actual is None else actual)
        if cached is not None:self.obj._prepared=cached
        return json.loads(json.dumps(expected))
    def preparation_inputs(self,change=None):
        shared={'path':'one','modes':(0o600,)};state=dict(root='/restored',plan=(shared,shared))
        intent=dict(root=state['root'],complete=False,files={},plan=state['plan']);resource={'memory':{'pages':1}}
        payloads={'restore-intent':json.loads(json.dumps(intent)),'resource-admission.original':copy.deepcopy(resource)}
        if change:change(payloads)
        self.obj._context={'restored':types.SimpleNamespace(evidence=lambda:state),'retained':{'documents':{'resource-admission':resource}}};self.obj._output=PurePosixPath('/output')
        def snapshot(path,limit):
            self.events.append('snapshot:'+path.stem);check(limit==1024*1024,'unchanged preparation input limit')
            return json.dumps(payloads[path.stem]).encode(),{'fixture':path.stem}
        self.obj._core.files=types.SimpleNamespace(snapshot=snapshot)
        self.obj._preparation_inputs()
        return self.obj._preparation_records

def reject(model,action,label,expected=None,encoder_zero=False):
    case(label);dumps=model.json.dumps_count
    try:action()
    except BaseException as error:
        check(type(error) is (model.ns['RunRefusal'] if expected is None else expected),label+' exact refusal type')
    else:raise AssertionError(label+' unexpectedly accepted')
    if encoder_zero:check(model.json.dumps_count==dumps,label+' before encoder')

def flags():return dict(descriptive_raw_report_valid=False,**dict.fromkeys(CLAIMS,False))
def control(label,prepared):
    kinds={'live':'native_live_fixture_source_result','wrong-parent':'native_identity_fixture_source_result','nonfatal':'native_identity_fixture_source_result','alarm':'native_alarm_fixture_source_result','forced':'native_forced_fixture_source_result','held-writer':'native_held_writer_source_result'}
    value=dict(kind=kinds[label],data={'generations':(1,2),'bracket':(10,20)},prepared_context=copy.deepcopy(prepared),remaining_matrix_not_qualified=True,**flags())
    if label in ('wrong-parent','nonfatal'):value['control']=label
    if label in ('alarm','forced','held-writer'):value['contract']={'version':1}
    if label=='forced':value.update(attach_or_suspension_established=False,kill_causation_established=False)
    if label=='held-writer':value.update(kill_causation_established=False,kernel_delivery_bound_established=False)
    return value

def raw_models():
    values=[None,True,False,0,1,-1,10**100,0.0,-0.0,1.25,-2.5,5e-324,'','text','é','\ud800',[],(),{},[1,(2,{'x':3})],{'z':1,'a':2}]
    for index,value in enumerate(values):
        m=Model();actual=m.normalize(value);expected=json.loads((json.dumps(value,indent=2,allow_nan=False)+'\n').encode(),object_pairs_hook=PHASE_NS['unique_object'])
        check((m.json.encodings[0]+'\n').encode()==(json.dumps(value,indent=2,allow_nan=False)+'\n').encode(),'exact original JSON bytes '+str(index))
        check(actual==expected and type(actual) is type(expected),'accepted JSON value/type '+str(index));check(m.json.dumps_count==m.json.loads_count==1,'unchanged encode/reparse once '+str(index));case('raw accepted '+str(index))
        if type(value) is float:check(struct.pack('!d',actual)==struct.pack('!d',value),'float bits retained '+str(index))
    m=Model();shared={'items':[1,2]};value={'a':shared,'b':shared};actual=m.normalize(value)
    check(actual['a']==actual['b'] and actual['a'] is not actual['b'],'shared JSON values duplicated');case('shared JSON identity deliberately lost')
    for label,root in [('self-list',[]),('self-dict',{}),('mutual',[])]:
        if label=='self-list':root.append(root)
        elif label=='self-dict':root['self']=root
        else:other={'back':root};root.append(other)
        m=Model();reject(m,lambda:m.normalize(root),'cycle '+label,encoder_zero=True)
    class Integer(int):pass
    class Text(str):pass
    class Floating(float):pass
    class Number(enum.IntEnum):ONE=1
    bad=[('int subclass',Integer(1)),('str subclass',Text('a')),('float subclass',Floating(1.25)),('enum',Number.ONE),('bytes',b'x'),('bytearray',bytearray(b'x')),('set',{1}),('frozenset',frozenset((1,))),('mapping proxy',types.MappingProxyType({'x':1})),('object',object()),('nan',float('nan')),('positive infinity',float('inf')),('negative infinity',-float('inf'))]
    for label,value in bad:
        m=Model();reject(m,lambda:m.normalize({'nested':[value]}),'raw '+label,encoder_zero=True)
    for label,key in [('str subclass',Text('x')),('bytes',b'x'),('int',1),('tuple',(1,))]:
        m=Model();value={key:1};reject(m,lambda:m.normalize(value),'key '+label,encoder_zero=True)
    callbacks=[]
    class HostileMeta(type):
        def __eq__(self,other):callbacks.append('meta eq');raise AssertionError('foreign metaclass equality')
        def __hash__(self):callbacks.append('meta hash');raise AssertionError('foreign metaclass hash')
    class Unknown(metaclass=HostileMeta):
        def __repr__(self):callbacks.append('repr');raise AssertionError('unknown repr')
        def __str__(self):callbacks.append('str');raise AssertionError('unknown str')
        def __iter__(self):callbacks.append('iter');raise AssertionError('unknown iter')
    class ListTrap(list):
        def __iter__(self):callbacks.append('list iter');raise AssertionError('list subclass iteration')
    class DictTrap(dict):
        def items(self):callbacks.append('dict items');raise AssertionError('dict subclass items')
    class FloatTrap(float):
        def __repr__(self):callbacks.append('float repr');raise AssertionError('float subclass repr')
        def __float__(self):callbacks.append('float cast');raise AssertionError('float subclass cast')
        def __eq__(self,other):callbacks.append('float equality');raise AssertionError('float subclass equality')
    class TupleTrap(tuple):
        def __iter__(self):callbacks.append('tuple iter');raise AssertionError('tuple subclass iteration')
    for label,value in [('unknown callbacks',Unknown()),('list callbacks',ListTrap([1])),('dict callbacks',DictTrap(x=1)),('tuple callbacks',TupleTrap((1,))),('float callbacks',FloatTrap(1.5))]:
        callbacks.clear();m=Model();reject(m,lambda:m.normalize(value),label,encoder_zero=True);check(callbacks==[],label+' untouched')
    # Historical coercions use the actual old encoder; duplicate-key refusal is not called a new fix.
    for label,value,expected in [('key',{1:'one'},{'1':'one'}),('enum',Number.ONE,1),('str subclass',Text('a'),'a'),('int subclass',Integer(1),1),('float subclass',Floating(1.25),1.25)]:
        old=Model(old=True);check(old.normalize(value)==expected,'old coercion '+label);case('historical '+label)
    for label,value in [('diamond',{'a':shared,'b':shared}),('completed beneath active',{'a':shared,'b':{'c':shared}})]:
        m=Model();seen=collections.Counter();real_iter=iter
        def counting(value):
            if type(value) is list:seen[id(value)]+=1
            return real_iter(value)
        m.ns['iter']=counting;m.validate(value);check(seen[id(shared['items'])]==1,'memo once '+label);case('memo '+label)
    deep=0
    for unused in range(sys.getrecursionlimit()+32):deep=[deep]
    m=Model();m.validate(deep);check(m.json.dumps_count==0,'deep validator iterative only');case('deep validator')
    for old in (False,True):
        m=Model(old=old);label='existing JSON recursion '+str(old)
        try:normalized=m.normalize(deep)
        except RecursionError:outcome='RecursionError';valid=True
        else:
            outcome='returned';depth=0;node=normalized
            while type(node) is list and len(node)==1:depth+=1;node=node[0]
            valid=depth==sys.getrecursionlimit()+32 and type(node) is int and node==0
        check(valid,'real serializer allowed outcome '+str(old))
        RECURSION_OBSERVATIONS.append(dict(old=old,outcome=outcome,depth=sys.getrecursionlimit()+32,dumps_count=m.json.dumps_count,loads_count=m.json.loads_count))
        marker=RecursionError('I retain my injected serializer recursion error.');m.json.failure=marker
        try:m.normalize({'accepted':1})
        except BaseException as error:check(error is marker,'exact injected serializer recursion propagation '+str(old))
        else:raise AssertionError('I lost my injected serializer recursion error.')
        case(label)
        m.json.failure=None;check(m.json.failure is None,'serializer spy reset before integer limit '+str(old))
        limit=sys.get_int_max_str_digits();check(type(limit) is int and limit>0,'admitted tooling integer digit limit')
        integer=10**(limit+1);reject(m,lambda:m.normalize(integer),'existing JSON integer limit '+str(old),expected=ValueError)
    m=Model();root={'first':1};tracked={};real_iter=iter;real_next=next
    def tracking(value):
        iterator=real_iter(value)
        if type(value) is type(root.values()):tracked['iterator']=iterator;tracked['calls']=0
        return iterator
    def mutating(iterator):
        if iterator is tracked.get('iterator'):
            tracked['calls']+=1
            if tracked['calls']==2:root['second']=2
        return real_next(iterator)
    m.ns.update(iter=tracking,next=mutating);reject(m,lambda:m.normalize(root),'excluded concurrent mutation model',expected=RuntimeError,encoder_zero=True)
    class Fatal(BaseException):pass
    for error in (KeyboardInterrupt(),Fatal(),ValueError('encoder')):
        m=Model();m.json.failure=error
        try:m.normalize({'ok':1})
        except BaseException as actual:check(actual is error,'exact original encoder error '+type(error).__name__)
        else:raise AssertionError('encoder error swallowed')
        case('encoder propagation '+type(error).__name__)
    for error in (KeyboardInterrupt(),Fatal(),RuntimeError('iteration')):
        m=Model()
        def throwing_next(iterator):raise error
        m.ns['next']=throwing_next
        try:m.normalize([1])
        except BaseException as actual:check(actual is error and m.json.dumps_count==0,'exact guard error '+type(error).__name__)
        else:raise AssertionError('guard error swallowed')
        case('guard propagation '+type(error).__name__)

def equivalence_models():
    shared=[1,{'a':2}]
    positives=[(None,None),(True,True),(1,1),(1.5,1.5),(-0.0,-0.0),({'a':1,'b':[2]},{'b':(2,),'a':1}),((1,(2,)),[1,[2]]),({'a':shared,'b':shared},{'a':[1,{'a':2}],'b':(1,{'a':2})})]
    negatives=[(True,1),(False,0),(1,1.0),(0.0,-0.0),({'x':1},{'x':True}),({'x':False},{'x':0}),({'x':[1]},{'x':[1.0]}),({'a':1},{'a':1,'b':2}),([1],[1,2]),([1,2],[2,1]),('1',1),(None,False)]
    for index,(a,b) in enumerate(positives):
        m=Model();check(m.equivalent(a,b) is True,'typed positive '+str(index));case('typed positive '+str(index))
    for index,(a,b) in enumerate(negatives):
        m=Model();check(m.equivalent(a,b) is False,'typed negative '+str(index));case('typed negative '+str(index))
    for label,a,b in [('bool/int',{'x':True},{'x':1}),('int/float',{'x':1},{'x':1.0}),('signed zero',{'x':0.0},{'x':-0.0})]:
        check(a==b,'old context alias '+label);case('old context alias '+label)
    m=Model();bad=[];bad.append(bad);reject(m,lambda:m.equivalent(bad,[]),'typed cyclic operand')
    cyclic=[];cyclic.append(cyclic)
    for label,right in [('cycle',cyclic),('unknown',object()),('nan',float('nan')),('integer key',{1:0})]:
        m=Model();reject(m,lambda:m.equivalent(0.0,right),'typed right invalid '+label)
    first={'x':[1,2]};second={'x':(1,2)};a={'a':first,'b':{'c':first}};b={'a':second,'b':{'c':second}}
    m=Model();pairs=collections.Counter();real_zip=zip
    def counting_zip(left,right):pairs[(id(left),id(right))]+=1;return real_zip(left,right)
    m.ns['zip']=counting_zip;check(m.equivalent(a,b) is True and pairs[(id(first['x']),id(second['x']))]==1,'typed completed-pair memo beneath active ancestor');case('typed pair memo')

def compositions():
    labels=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
    for label in labels:
        m=Model();prepared={'observer':{'links':1},'state':False};m.obj._prepared=copy.deepcopy(prepared);packet=control(label,prepared)
        value=m.obj._control_result(label,packet);check(value['data']['generations']==[1,2],'control tuple transport '+label);case('control positive '+label)
        packet['prepared_context']['observer']['links']=True
        reject(m,lambda:m.obj._control_result(label,packet),'control typed refusal '+label)
    m=Model();m.obj._prepared={};reject(m,lambda:m.obj._control_result('live',[]),'control raw root',encoder_zero=True)
    for label,message,change in [
        ('prepared observer','different exact prepared observer/helper types',lambda value:value['observer']['x'].update(links=True)),
        ('prepared helpers','different exact prepared observer/helper types',lambda value:value['helpers']['h']['nested'].update(enabled=0)),
        ('prepared cache','changed exact prepared run types',lambda value:value['source'].update(adopted=0)),
        ('prepared signed zero','changed exact prepared run types',lambda value:value['source'].update(stamp=-0.0))]:
        m=Model();base=m.prepare();actual=copy.deepcopy(base);change(actual);m.prepare(actual,cached=copy.deepcopy(base) if label in ('prepared cache','prepared signed zero') else None)
        reject(m,m.obj._prepared_check,label)
        disabled=Model(drop=message);disabled.prepare(actual,cached=copy.deepcopy(base) if label in ('prepared cache','prepared signed zero') else None);check(type(disabled.obj._prepared_check()) is dict,'one typed guard disabled '+label);case('disabled '+label)
    m=Model();m.prepare();check(type(m.obj._prepared_check()) is dict,'prepared positive before cache');m.obj._prepared=m.obj._prepared_check();check(type(m.obj._prepared_check()) is dict,'prepared positive after cache');case('prepared positive')
    m=Model();records=m.preparation_inputs();check(set(records)=={'restore-intent','original-resources'},'tuple/shared parsed preparation intent');case('preparation tuple/shared positive')
    for label,change in [('intent bool',lambda rows:rows['restore-intent'].update(complete=0)),('resource int',lambda rows:rows['resource-admission.original']['memory'].update(pages=True))]:
        m=Model();reject(m,lambda:m.preparation_inputs(change),'preparation '+label)
        disabled=Model(drop='different exact original preparation types');check(len(disabled.preparation_inputs(change))==2,'preparation disabled '+label);case('disabled preparation '+label)
    m=Model(drop='different exact control prepared types');m.obj._prepared={'x':1};value=control('live',{'x':True});check(type(m.obj._control_result('live',value)) is dict,'disabled control context aliases');case('disabled control context')
    class Count(enum.IntEnum):ONE=1
    def product_packet():return dict(kind='single_original_product_capture_data_only',classification='product_capture_data_valid',attempt_count=1,sample_attempt_count=1,command_seconds=300,shadow_seconds=10,provider_and_same_job_native_admission_not_checked=True,**flags())
    m=Model();check(m.product(product_packet())=={'document':'product'} and len(m.published)==1,'product positive exact counts/deadlines');case('product positive')
    m=Model();reject(m,lambda:m.product([]),'product raw root',encoder_zero=True)
    for label,key,value in [('enum attempt','attempt_count',Count.ONE),('bool attempt','attempt_count',True),('wrong product bound','command_seconds',301),('wrong sample bound','shadow_seconds',11),('false claim','accepted_speedup',True)]:
        m=Model();packet=product_packet();packet[key]=value;reject(m,lambda:m.product(packet),'product '+label,encoder_zero=label=='enum attempt')
    old=Model(old=True);packet=product_packet();packet['attempt_count']=Count.ONE;check(old.product(packet)=={'document':'product'},'old product enum coerced to integer');case('historical product enum')

def static():
    pins=json.loads((B/'rawshape-static-pins.json').read_bytes());report=json.loads((B/'rawshape-successor-inventory.json').read_bytes())
    for name,digest in pins['files'].items():check(sha((B/name).read_bytes())==digest,'source role SHA '+name)
    audit=json.loads((B/'rawshape-producer-audit.json').read_bytes());check(audit['unresolved_symbol_requests']==[] and audit['literal_nonstring_keys_across_31_code_roles']==[],'producer catalog named boundaries and literal key audit')
    check(audit['candidate_executed'] is False and 'not a whole-program type proof' in audit['limits'],'producer audit finite static limits')
    check(report['manifest_sha256']==pins['manifest_sha256']==sha((B/'rawshape-successor-manifest.json').read_bytes()),'manifest byte seal')
    check(report['whole_main_approved'] is False and all(row['closed'] is False for row in report['boundaries']),'static boundaries remain open')
    census=json.loads((B/'rawshape-call-census.json').read_bytes())
    scanner_tree=ast.parse((B/'build_observer_inventory.py').read_bytes());scanner_nodes=[n for n in scanner_tree.body if isinstance(n,ast.Assign) or isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='main']
    import re
    scanner_ns=dict(ast=ast,hashlib=hashlib,json=json,Path=Path,re=re)
    exec(compile(ast.Module(body=scanner_nodes,type_ignores=[]),'<unchanged-static-scanner-model>','exec',dont_inherit=True,optimize=0),scanner_ns)
    policy=json.loads((B/'rawshape-successor-policy.json').read_bytes());previous=json.loads((B/'preimport-successor-policy.json').read_bytes())
    check(policy['primitive_exclusions']==previous['primitive_exclusions'],'no new primitive exclusions')
    for name,rows in census.items():
        actual=sorted([(n.lineno,n.col_offset,scanner_ns['ast_sha'](n)) for n in ast.walk(ast.parse((B/name).read_bytes())) if isinstance(n,ast.Call)])
        check(actual==[(r['line'],r['column'],r['ast_sha256']) for r in rows],'full call census '+name)
    scanner_ns.update(PRIMITIVE_EXCLUSIONS=policy['primitive_exclusions'],CLASSIFICATION_SHA=pins['classification_sha256'],EXCLUSION_SITES_SHA=pins['exclusion_sha256'])
    manifest,actual_report=scanner_ns['build'](policy,{name:(B/name).read_bytes() for name in policy['files']})
    check(manifest==(B/'rawshape-successor-manifest.json').read_bytes() and actual_report==report,'unchanged scanner exact reproduction')
    bootstrap=ast.parse((B/'observer_bootstrap.py').read_bytes());constants={}
    for n in bootstrap.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            if n.targets[0].id=='EXEC_NODES':constants['EXEC_NODES']=ast.literal_eval(n.value)
            if n.targets[0].id=='STDLIB_IMPORTS':constants['STDLIB_IMPORTS']=frozenset(ast.literal_eval(n.value.args[0]))
    boot_ns=dict(ast=ast,json=json,hashlib=hashlib,**constants)
    defs=select(bootstrap,{'BootstrapRefusal','require','sha','ast_pin','reader_binding','scan_python'})
    exec(compile(ast.Module(body=defs,type_ignores=[]),'<selected-bootstrap-static-scanner>','exec',dont_inherit=True,optimize=0),boot_ns)
    check(boot_ns['scan_python']('observer_run.py',(B/'observer_run.py').read_bytes())==[],'actual bootstrap static scan admits changed run source')

    return report

def main():
    report=static();sections=[]
    for name,action,expected in [('raw_graph',raw_models,66),('typed_equivalence',equivalence_models,29),('caller_composition',compositions,36)]:
        before_cases=len(CASES);before_checks=len(CHECKS);action()
        check(len(CASES)-before_cases==expected,'exact planned section case count '+name)
        sections.append(dict(name=name,cases=len(CASES)-before_cases,check_invocations=len(CHECKS)-before_checks))
    check(len(CASES)==131 and len(CASES)==len(set(CASES)),'exact unique finite case labels')
    print(json.dumps(dict(kind='fake_source_in_memory_JSON_models_only',version=sys.version,outer_optimize=sys.flags.optimize,selected_source_optimize=0,cases=len(CASES),check_invocations=len(CHECKS),case_labels=CASES,check_labels=CHECKS,sections=sections,serializer_recursion_observations=RECURSION_OBSERVATIONS,inventory=report,target_module_imported=False,native_accepted=False,child_spawned_by_checker=False),sort_keys=True))
if __name__=='__main__':main()
