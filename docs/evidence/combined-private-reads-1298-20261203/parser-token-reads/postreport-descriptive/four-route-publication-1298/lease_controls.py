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
def run(run,owners_module,publication_module,lease_module,binding_module,control_module,*,fixtures=None):
    name='check_native_identity_controls.py';domain=json.loads(run.raw('transitive-load-map.json'));raw=run.path_raw(Path(domain['files'][name]['path']));tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_case');program=compile(ast.Module(body=[node],type_ignores=[]),lease_module.VIRTUAL+'/'+name,'exec',dont_inherit=True,optimize=__import__('sys').flags.optimize);root=next(c for c in program.co_consts if type(c) is types.CodeType and c.co_name=='run_case');plan=json.loads(run.raw('source-lease-sites.json'));rows={r['attribute']:r for r in plan['rows'] if r['file']==name and r['attribute'] in ('prepared_unchanged','finish_owned')};records=[]
    def setup(attribute='prepared_unchanged'):
        row=rows[attribute];replacement=next(c for c in lease_module.constants(root) if c.co_name==row['replacement'] and c.co_firstlineno==row['replacement_line'])
        module=types.ModuleType('synthetic_lease_module');module.__file__=lease_module.VIRTUAL+'/'+name;native=types.ModuleType('synthetic_lease_native');module.n=native;function=types.FunctionType(root,module.__dict__,'run_case',(None,));function.__kwdefaults__={'fault_label':None};module.run_case=function
        def prior(*a,**kw):return None
        native.prepared_unchanged=prior;native.product=types.ModuleType('synthetic_lease_product');native.product.finish_owned=prior;target=native if attribute=='prepared_unchanged' else native.product;prepared=[];local=dict(m=types.SimpleNamespace(pump=types.SimpleNamespace(selector=object())),failure=None,prepared=prepared,parents={},helper=Path('/inert/helper'),root=Path('/inert/root'),original_finish=prior);fn=types.FunctionType(replacement,module.__dict__,row['replacement'],None,tuple(cell(local[n]) for n in replacement.co_freevars));pin=dict(function=function,code=root,globals=module.__dict__,file=name)
        owners=types.SimpleNamespace(latch=owners_module.Latch(),current=None,expectation=None,loader=types.SimpleNamespace(code_pins={id(function):pin}));case=dict(module=module,state=local['m'],route='wrong-parent',ordinal=1,spec=dict(kind='original',expected_source_lease_activations=[dict(ast_sha256=row['ast_sha256'],count=1)]));owners.current=case;pub=publication_module.Publications(owners,owners.loader,object);owners.publications=pub;pub.live[1]=dict(prepared=None,record=dict(complete=False));engine=lease_module.SourceLeases(owners,plan,binding_module);engine.register(module,name);site=(root,row['call_line'],local,module.__dict__)
        return engine,owners,case,target,fn,site,prior
    if fixtures is not None:fixtures['lease_setup']=setup
    engine,owners,case,target,fn,site,prior=setup();patcher=mock.patch.object(target,'prepared_unchanged',new=fn);lease=engine.prepare(patcher,target,'prepared_unchanged',site)
    with patcher:engine.entered(lease);need(target.prepared_unchanged is fn,'I install the exact inert source replacement.')
    engine.exited(lease);engine.end_case(case);need(target.prepared_unchanged is prior and not engine.stack and owners.latch.first is None,'I restore my exact prior through actual mock and the production enforcer.');records.append(dict(name='real mock stored source lease',passed=True,source_function_body_executed=False,real_verifier_called=False))
    # I disable the exact rejecting predicate on this isolated engine only.
    # Each identical invalid attribution must then produce an unentered lease;
    # I never enter its patch, execute the source body, or call a verifier.
    guards={
        'unregistered-code':('prepare',"entry is not None and entry[0] is code",'I refuse an unregistered source patch code.'),
        'wrong-line':('prepare',"row['call_line']==line",'I require one exact source AST patch site.'),
        'foreign-globals':('prepare',"global_ is module.__dict__",'I require my actual current source model and checker globals.'),
        'foreign-model':('prepare',"local.get('m') is case['state']",'I require my actual current source model and checker globals.'),
        'foreign-target':('prepare',"self.resolve(row['target'],local,global_) is target",'I require the exact observed patch target.'),
        'wrong-attribute':('prepare',"row['attribute']==attribute",'I require one exact source AST patch site.'),
        'foreign-replacement-code':('closure',"any(fn.__code__ is code for code in context['codes'])",'I require my original replacement code constant and globals.'),
        'foreign-lambda-code':('closure',"type(fn) is types.FunctionType and fn.__globals__ is context['module'].__dict__ and any(fn.__code__ is code for code in context['codes'])",'I require my original replacement code constant and globals.'),
        'foreign-replacement-globals':('closure',"fn.__globals__ is context['module'].__dict__",'I require my original replacement code constant and globals.'),
        'foreign-failure-cell':('closure',"name in local and value is local[name]",'I require each original closure cell strong identity: failure'),
        'foreign-prepared-cell':('closure',"name in local and value is local[name]",'I require each original closure cell strong identity: prepared'),
        'non-list-prepared':('observe_prepared_patch',"'prepared' in cells and type(cells['prepared'].cell_contents) is list",'I require my actual prepared callback list.'),
        'repeated-prepared':('observe_prepared_patch',"active['prepared'] is None",'I observe one actual prepared callback.')}
    faults=('unregistered-code','wrong-line','foreign-globals','foreign-model','foreign-target','wrong-attribute','foreign-replacement-code','foreign-lambda-code','foreign-replacement-globals','foreign-failure-cell','foreign-prepared-cell','non-list-prepared','repeated-prepared')
    for fault in faults:
        original_attribute='finish_owned' if fault=='foreign-replacement-globals' else 'prepared_unchanged';engine,owners,case,target,fn,site,prior=setup(original_attribute);code,line,local,globals_=site;attribute=original_attribute;actual_target=target
        if fault=='unregistered-code':code=(lambda:None).__code__
        elif fault=='wrong-line':line+=1
        elif fault=='foreign-globals':globals_=dict(globals_)
        elif fault=='foreign-model':local={**local,'m':object()}
        elif fault=='foreign-target':actual_target=types.ModuleType('foreign_target');actual_target.prepared_unchanged=prior
        elif fault=='wrong-attribute':attribute='foreign';target.foreign=prior;engine.rows=[rows[original_attribute]]
        elif fault=='foreign-replacement-code':fn=types.FunctionType(fn.__code__.replace(),fn.__globals__,fn.__name__,None,fn.__closure__)
        elif fault=='foreign-lambda-code':fn=lambda *a:None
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
        need(type(error) is expected and error.args==(message,) and owners.latch.first is not None and getattr(target,original_attribute) is prior and not engine.stack,'I refuse each foreign attribution at its exact guard before target mutation.')
        sensitivity=None
        if fault not in ('unregistered-code','foreign-lambda-code'):
            is_publication=method=='observe_prepared_patch';namespace=vars(publication_module if is_publication else lease_module);cls='Publications' if is_publication else 'SourceLeases';raw_key='publication_models.py' if is_publication else 'source_lease_models.py'
            changed,edit=control_module.method_variant(run.raw(raw_key),namespace,cls,method,predicate,'True')
            instance=owners.publications if is_publication else engine;setattr(instance,method,types.MethodType(changed,instance));owners.latch=owners_module.Latch()
            admitted=engine.prepare(patcher,actual_target,attribute,(code,line,local,globals_))
            need(admitted['installed'] is fn and not admitted['receipt']['entered'] and getattr(target,original_attribute) is prior and owners.latch.first is None,'I admit the identical invalid attribution only when its exact isolated predicate is disabled.')
            sensitivity=dict(guard_disabled_admits_unentered_lease=True,**edit)
        records.append(dict(name=fault,passed=True,refusal_type=type(error).__name__,refusal_message=message,before_target_mutation=True,synthetic_only=True,prepared_observer_redundancy_avoided=fault=='foreign-replacement-globals',isolated_one_site_table=fault=='wrong-attribute',guard_disabled_admission_checked=sensitivity is not None,sensitivity=sensitivity))
    engine,owners,case,target,fn,site,prior=setup();code,line,local,globals_=site;entry=engine.contexts[id(code)];engine.contexts[id(code)]=((lambda:None).__code__,entry[1]);patcher=mock.patch.object(target,'prepared_unchanged',new=fn);error=caught(lambda:engine.prepare(patcher,target,'prepared_unchanged',site));need(type(error) is binding_module.BindingRefusal and error.args==('I refuse an unregistered source patch code.',) and not engine.stack,'I refuse a foreign code object in my isolated registry entry.')
    changed,edit=control_module.method_variant(run.raw('source_lease_models.py'),vars(lease_module),'SourceLeases','prepare','entry is not None and entry[0] is code','True');owners.latch=owners_module.Latch();admitted=changed(engine,patcher,target,'prepared_unchanged',site);need(not admitted['receipt']['entered'] and target.prepared_unchanged is prior and not engine.stack and owners.latch.first is None,'I admit this identical invalid registry identity only with its own guard disabled.');records.append(dict(name='registered code-object identity',passed=True,synthetic_only=True,guard_disabled_admission_checked=True,sensitivity=dict(guard_disabled_admits_unentered_lease=True,**edit)))
    engine,owners,case,target,fn,site,prior=setup();patcher=mock.patch.object(target,'prepared_unchanged',new=fn);lease=engine.prepare(patcher,target,'prepared_unchanged',site)
    with patcher:engine.entered(lease)
    foreign=dict(lease);error=caught(lambda:engine.exited(foreign));need(type(error) is binding_module.BindingRefusal and error.args==('I require global LIFO source lease restoration.',) and engine.stack[-1] is lease,'I refuse a foreign LIFO lease without consuming the actual one.')
    changed,edit=control_module.method_variant(run.raw('source_lease_models.py'),vars(lease_module),'SourceLeases','exited','self.stack and self.stack[-1] is lease','True');changed(engine,foreign);need(not engine.stack and target.prepared_unchanged is prior,'I reproduce foreign-lease consumption only on inert already-restored state.');records.append(dict(name='global LIFO identity',passed=True,synthetic_only=True,guard_disabled_consumes_foreign_lease=True,**edit))
    engine,owners,case,target,fn,site,prior=setup();patcher=mock.patch.object(target,'prepared_unchanged',new=fn);lease=engine.prepare(patcher,target,'prepared_unchanged',site)
    with patcher:engine.entered(lease)
    engine.exited(lease);case['spec']['expected_source_lease_activations'][0]['count']=2;error=caught(lambda:engine.end_case(case));need(type(error) is binding_module.BindingRefusal and error.args==('I require exact per-site source activation counts.',) and owners.latch.first is not None,'I refuse a missing planned source activation.')
    changed,edit=control_module.method_variant(run.raw('source_lease_models.py'),vars(lease_module),'SourceLeases','end_case',"all(actual[r['ast_sha256']]==r['count'] for r in expected)",'True');changed(engine,case);need(case['source_lease_counts']==[dict(ast_sha256=rows['prepared_unchanged']['ast_sha256'],expected=2,actual=1)],'I preserve the identical bad activation count in my guard-disabled witness.');records.append(dict(name='exact per-site activation count',passed=True,synthetic_only=True,guard_disabled_admits_wrong_count=True,**edit))
    need(len(records)==17,'I require my lease helper control census.');return records
