"""I test lease attribution on inert state; I execute no source case or verifier."""
import ast,copy,json,types
from pathlib import Path
from unittest import mock

def need(ok,message):
    if not ok:raise AssertionError(message)
def caught(action):
    try:action()
    except BaseException as error:return error
    raise AssertionError('I require my source-lease control refusal.')
def cell(value):return (lambda: value).__closure__[0]
def run(run,owners_module,publication_module,lease_module,binding_module,control_module):
    name='check_native_identity_controls.py';domain=json.loads(run.raw('transitive-load-map.json'));raw=run.path_raw(Path(domain['files'][name]['path']));tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_case');program=compile(ast.Module(body=[node],type_ignores=[]),lease_module.VIRTUAL+'/'+name,'exec',dont_inherit=True,optimize=__import__('sys').flags.optimize);root=next(c for c in program.co_consts if type(c) is types.CodeType and c.co_name=='run_case');replacement=next(c for c in lease_module.constants(root) if c.co_name=='unchanged');plan=json.loads(run.raw('source-lease-sites.json'));row=next(r for r in plan['rows'] if r['file']==name and r['attribute']=='prepared_unchanged');records=[]
    def setup():
        module=types.ModuleType('synthetic_lease_module');module.__file__=lease_module.VIRTUAL+'/'+name;native=types.ModuleType('synthetic_lease_native');module.n=native;function=types.FunctionType(root,module.__dict__,'run_case',(None,));function.__kwdefaults__={'fault_label':None};module.run_case=function
        def prior(*a,**kw):return None
        native.prepared_unchanged=prior;prepared=[];local=dict(m=types.SimpleNamespace(pump=types.SimpleNamespace(selector=object())),failure=None,prepared=prepared);values=dict(failure=None,prepared=prepared);fn=types.FunctionType(replacement,module.__dict__,'unchanged',None,tuple(cell(values[n]) for n in replacement.co_freevars));pin=dict(function=function,code=root,globals=module.__dict__,file=name)
        owners=types.SimpleNamespace(latch=owners_module.Latch(),current=None,expectation=None,loader=types.SimpleNamespace(code_pins={id(function):pin}));case=dict(module=module,state=local['m'],route='wrong-parent',ordinal=1,spec=dict(kind='original',expected_source_lease_activations=[dict(ast_sha256=row['ast_sha256'],count=1)]));owners.current=case;pub=publication_module.Publications(owners,owners.loader,object);owners.publications=pub;pub.live[1]=dict(prepared=None,record=dict(complete=False));engine=lease_module.SourceLeases(owners,plan,binding_module);engine.register(module,name);site=(root,row['call_line'],local,module.__dict__)
        return engine,owners,case,native,fn,site,prior
    engine,owners,case,target,fn,site,prior=setup();patcher=mock.patch.object(target,'prepared_unchanged',new=fn);lease=engine.prepare(patcher,target,'prepared_unchanged',site)
    with patcher:engine.entered(lease);need(target.prepared_unchanged is fn,'I install the exact inert source replacement.')
    engine.exited(lease);engine.end_case(case);need(target.prepared_unchanged is prior and not engine.stack and owners.latch.first is None,'I restore my exact prior through actual mock and the production enforcer.');records.append(dict(name='real mock stored source lease',passed=True,source_function_body_executed=False,real_verifier_called=False))
    # I disable the exact rejecting predicate on this isolated engine only.
    # Each identical invalid attribution must then produce an unentered lease;
    # I never enter its patch, execute the source body, or call a verifier.
    guards={
        'unregistered-code':('prepare',"entry is not None and entry[0] is code",'I refuse an unregistered source patch code.'),
        'wrong-line':('prepare',"len(matches)==1",'I require one exact source AST patch site.'),
        'foreign-globals':('prepare',"case is not None and case['module'] is module and global_ is module.__dict__ and local.get('m') is case['state']",'I require my actual current source model and checker globals.'),
        'foreign-model':('prepare',"case is not None and case['module'] is module and global_ is module.__dict__ and local.get('m') is case['state']",'I require my actual current source model and checker globals.'),
        'foreign-target':('prepare',"self.resolve(row['target'],local,global_) is target",'I require the exact observed patch target.'),
        'wrong-attribute':('prepare',"len(matches)==1",'I require one exact source AST patch site.'),
        'foreign-replacement-code':('closure',"type(fn) is types.FunctionType and fn.__globals__ is context['module'].__dict__ and any(fn.__code__ is code for code in context['codes'])",'I require my original replacement code constant and globals.'),
        'foreign-replacement-globals':('closure',"type(fn) is types.FunctionType and fn.__globals__ is context['module'].__dict__ and any(fn.__code__ is code for code in context['codes'])",'I require my original replacement code constant and globals.'),
        'foreign-failure-cell':('closure',"name in local and value is local[name]",'I require each original closure cell strong identity: failure'),
        'foreign-prepared-cell':('closure',"name in local and value is local[name]",'I require each original closure cell strong identity: prepared'),
        'non-list-prepared':('observe_prepared_patch',"'prepared' in cells and type(cells['prepared'].cell_contents) is list",'I require my actual prepared callback list.'),
        'repeated-prepared':('observe_prepared_patch',"active['prepared'] is None",'I observe one actual prepared callback.')}
    faults=('unregistered-code','wrong-line','foreign-globals','foreign-model','foreign-target','wrong-attribute','foreign-replacement-code','foreign-replacement-globals','foreign-failure-cell','foreign-prepared-cell','non-list-prepared','repeated-prepared')
    for fault in faults:
        engine,owners,case,target,fn,site,prior=setup();code,line,local,globals_=site;attribute='prepared_unchanged';actual_target=target
        if fault=='unregistered-code':code=(lambda:None).__code__
        elif fault=='wrong-line':line+=1
        elif fault=='foreign-globals':globals_=dict(globals_)
        elif fault=='foreign-model':local={**local,'m':object()}
        elif fault=='foreign-target':actual_target=types.ModuleType('foreign_target');actual_target.prepared_unchanged=prior
        elif fault=='wrong-attribute':attribute='foreign'
        elif fault=='foreign-replacement-code':fn=lambda *a:None
        elif fault=='foreign-replacement-globals':fn=types.FunctionType(fn.__code__,dict(fn.__globals__),fn.__name__,None,fn.__closure__)
        elif fault in ('foreign-failure-cell','foreign-prepared-cell','non-list-prepared'):
            values=dict(zip(fn.__code__.co_freevars,(c.cell_contents for c in fn.__closure__)))
            if fault=='foreign-failure-cell':values['failure']=object()
            else:values['prepared']=() if fault=='non-list-prepared' else []
            if fault=='non-list-prepared':local={**local,'prepared':values['prepared']}
            fn=types.FunctionType(fn.__code__,fn.__globals__,fn.__name__,None,tuple(cell(values[n]) for n in fn.__code__.co_freevars))
        else:owners.publications.live[1]['prepared']=local['prepared']
        patcher=mock.patch.object(actual_target,attribute,new=fn);error=caught(lambda:engine.prepare(patcher,actual_target,attribute,(code,line,local,globals_)));expected=publication_module.ProofError if fault in ('non-list-prepared','repeated-prepared') else binding_module.BindingRefusal
        method,predicate,message=guards[fault]
        need(type(error) is expected and error.args==(message,) and owners.latch.first is not None and target.prepared_unchanged is prior and not engine.stack,'I refuse each foreign attribution at its exact guard before target mutation.')
        sensitivity=None
        if fault in ('foreign-replacement-globals','foreign-failure-cell','foreign-prepared-cell','non-list-prepared','repeated-prepared'):
            is_publication=method=='observe_prepared_patch';namespace=vars(publication_module if is_publication else lease_module);cls='Publications' if is_publication else 'SourceLeases';raw_key='publication_models.py' if is_publication else 'source_lease_models.py'
            changed,edit=control_module.method_variant(run.raw(raw_key),namespace,cls,method,predicate,'True')
            instance=owners.publications if is_publication else engine;setattr(instance,method,types.MethodType(changed,instance));owners.latch=owners_module.Latch()
            admitted=engine.prepare(patcher,actual_target,attribute,(code,line,local,globals_))
            need(admitted['installed'] is fn and not admitted['receipt']['entered'] and target.prepared_unchanged is prior and owners.latch.first is None,'I admit the identical invalid attribution only when its exact isolated predicate is disabled.')
            sensitivity=dict(guard_disabled_admits_unentered_lease=True,**edit)
        records.append(dict(name=fault,passed=True,refusal_type=type(error).__name__,refusal_message=message,before_target_mutation=True,synthetic_only=True,guard_disabled_admission_checked=sensitivity is not None,sensitivity=sensitivity))
    engine,owners,case,target,fn,site,prior=setup();patcher=mock.patch.object(target,'prepared_unchanged',new=fn);lease=engine.prepare(patcher,target,'prepared_unchanged',site)
    with patcher:engine.entered(lease)
    foreign=dict(lease);error=caught(lambda:engine.exited(foreign));need(type(error) is binding_module.BindingRefusal and engine.stack[-1] is lease,'I refuse a foreign LIFO lease without consuming the actual one.');engine.exited(lease);need(not engine.stack and target.prepared_unchanged is prior,'I finish only my inert control cleanup.');records.append(dict(name='global LIFO identity',passed=True,synthetic_only=True))
    engine,owners,case,target,fn,site,prior=setup();patcher=mock.patch.object(target,'prepared_unchanged',new=fn);lease=engine.prepare(patcher,target,'prepared_unchanged',site)
    with patcher:engine.entered(lease)
    engine.exited(lease);case['spec']['expected_source_lease_activations'][0]['count']=2;error=caught(lambda:engine.end_case(case));need(type(error) is binding_module.BindingRefusal and owners.latch.first is not None,'I refuse a missing planned source activation.');records.append(dict(name='exact per-site activation count',passed=True,synthetic_only=True))
    need(len(records)==15,'I require my lease helper control census.');return records
