"""I model the actual fixed-run result method; I execute no constructor or native action."""
import ast,copy,hashlib,json,os,sys,tempfile,types
from pathlib import Path
ROUTES=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
UID=1001
def need(ok,message):
    if not ok:raise AssertionError(message)
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def refusal(action,kind,args=None):
    error=None
    try:action()
    except BaseException as caught:error=caught
    need(type(error) is kind,'I require my exact fixed-run method refusal type.')
    if args is not None:need(error.args==args,'I require my exact fixed-run method refusal text.')
    return error

def edited(raw,module,before,after):
    tree=ast.parse(raw);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FixedRun');node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_control_result');text=ast.get_source_segment(raw.decode(),node)
    need(text.count(before)==1,'I require one fixed-run guard edit.');at=text.index(before);changed=text[:at]+after+text[at+len(before):];need(changed[:at]+before+changed[at+len(after):]==text,'I require my exact fixed-run guard inverse.')
    program=compile(changed,module.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize);codes=[c for c in program.co_consts if type(c) is types.CodeType and c.co_name=='_control_result'];original=module.FixedRun._control_result
    need(len(codes)==1 and codes[0].co_freevars==original.__code__.co_freevars,'I retain my actual method closure shape.');fn=types.FunctionType(codes[0],module.__dict__,original.__name__,original.__defaults__,original.__closure__);fn.__kwdefaults__=original.__kwdefaults__
    return fn,dict(before=before,after=after,original_sha256=sha(text.encode()),variant_sha256=sha(changed.encode()),inverse_checked=True,live_globals_checked=fn.__globals__ is original.__globals__ is module.__dict__)

def run(run,cases):
    source=run.module('source_model.py','fourpub1352_method_source_loader');effect_module=run.module('effects.py','fourpub1352_method_effects');helper=run.module('owner_boundary_models.py','fourpub1352_method_owners');binding=run.module('binding_models.py','fourpub1352_method_bindings');leases=run.module('source_lease_models.py','fourpub1352_method_leases');pub_module=run.module('publication_models.py','fourpub1352_method_publications')
    domain=json.loads(run.raw('transitive-load-map.json'));adoption=json.loads(run.raw('adoption.json'));raws={}
    for name,row in domain['files'].items():
        raw=run.path_raw(Path(row['path']));need(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'I require my exact method-model source domain.');raws[name]=raw
    producer={name:run.path_raw(Path.cwd()/row['path']) for name,row in adoption['producer'].items()};data=source.Data(adoption['producer'],producer);table=json.loads(run.raw('source-case-table.json'))['cases'];owners=helper.Models(table,domain['files']['controller_owner.py']['sha256']);bindings=json.loads(run.raw('runtime-effect-bindings.json'));sites=json.loads(run.raw('source-lease-sites.json'))
    private=Path(os.environ['TMPDIR'])/'api-method-private';need(private.is_absolute() and private==private.resolve(),'I require my canonical method-model private root.');private.mkdir(exist_ok=False);effects=effect_module.Effects(private,bindings['critical_model_leases'],owners,sites,binding,leases);loader=source.Loader(domain,raws,data,effects);owners.attach(loader);publications=pub_module.Publications(owners,loader,helper.QueueView);owners.publications=publications
    old_spec=__import__('importlib.util',fromlist=['util']).spec_from_file_location;old_temp=tempfile.tempdir;checks=[];sensitivities=[];positive_values=[];primary=None;tempfile.tempdir=str(private)
    try:
        with effects:
            try:
                owners.environment_baseline();__import__('importlib.util',fromlist=['util']).spec_from_file_location=loader.spec
                observer=loader.entry('observer_run.py');owners.observer_module=observer;publications.install_observer_guard(observer);live=loader.entry('check_native_live_control.py');core=live.n;actor=object.__new__(observer.FixedRun);actor._core=core;actor._prepared=copy.deepcopy(cases['live']['control']['prepared_context']);actor._source_uid=UID;method=observer.FixedRun._control_result
                need(set(vars(actor))=={'_core','_prepared','_source_uid'} and method.__globals__ is observer.__dict__,'I use only my real result method fields and actual selected core.')
                for name in ('_control_result','_normalize','_false_claims'):
                    fn=getattr(observer.FixedRun,name);pin=loader.code_pins[id(fn)];need(pin['function'] is fn and pin['code'] is fn.__code__ and pin['globals'] is observer.__dict__ and pin['file']=='observer_run.py','I retain every actual selected method code/global identity.')
                initial_census=owners.census(empty=True)
                def check(name,route,value,kind=None,args=None):
                    continued=[]
                    def action():
                        result=method(actor,route,value);continued.append(True);return result
                    if kind is None:
                        result=action();need(result==json.loads(encode(value)) and result is not value and continued==[True],'I require my actual normalization and accepted continuation.')
                        positive_values.append(dict(control=route,value=result));outcome='success'
                    else:refusal(action,kind,args);need(continued==[],'I refuse continuation after my actual result method fails.');outcome='refusal'
                    need(not publications.document_reaches,'I publish no document in my result-method model.');checks.append(dict(name=name,control=route,outcome=outcome,error_type=None if kind is None else kind.__name__,continuation=bool(continued),published=False))
                class ForeignDict(dict):pass
                for route in ROUTES:
                    original=cases[route]['control'];check('source-shaped positive',route,original)
                    check('non-dict input',route,[],observer.RunRefusal)
                    check('dict subclass input',route,ForeignDict(original),observer.RunRefusal)
                    other='alarm' if route=='live' else 'live';check('mismatched method label from '+route,other,original,observer.RunRefusal,('I refuse a different fixed control result.',))
                    changed=copy.deepcopy(original);changed['data']=None;check('non-dict data',route,changed,observer.RunRefusal,('I refuse a different fixed control result.',))
                    for key in ('kind','data','prepared_context','remaining_matrix_not_qualified'):
                        changed=copy.deepcopy(original);del changed[key];check('missing envelope '+key,route,changed,observer.RunRefusal)
                    changed=copy.deepcopy(original);changed['foreign']=None;check('extra envelope key',route,changed,observer.RunRefusal)
                    changed=copy.deepcopy(original);changed['kind']='foreign';check('wrong result kind',route,changed,observer.RunRefusal)
                    changed=copy.deepcopy(original);changed['prepared_context']['count']=True;check('prepared exact bool/int distinction',route,changed,observer.RunRefusal,('I refuse different exact control prepared types.',))
                    changed=copy.deepcopy(original);changed['prepared_context']['float']=-0.0;check('prepared signed zero',route,changed,observer.RunRefusal,('I refuse different exact control prepared types.',))
                    for key in (('attach_or_suspension_established','kill_causation_established') if route=='forced' else ('kill_causation_established','kernel_delivery_bound_established') if route=='held-writer' else ()):
                        changed=copy.deepcopy(original);changed[key]=True;check('inflated negative claim '+key,route,changed,observer.RunRefusal,('I refuse an inflated negative control claim.',))
                    for key in ('descriptive_raw_report_valid',*core.product.phase.FALSE_CLAIMS):
                        changed=copy.deepcopy(original);changed[key]=True;check('inflated claim '+key,route,changed,observer.RunRefusal,('I refuse an inflated run component claim.',))
                    changed=copy.deepcopy(original);del changed['data']['owner_manifest_readback'];check('missing retained receipt',route,changed,observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',))
                    for value in (None,False,[],{}):
                        changed=copy.deepcopy(original);changed['data']['owner_manifest_readback']=value;check('malformed receipt '+repr(value),route,changed,observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',))
                    for key in ('uid','effective_uid'):
                        changed=copy.deepcopy(original);del changed['data']['owner_manifest_readback'][key];check('missing source UID '+key,route,changed,observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',))
                        for value in (None,True,False,1001.0,'1001',1002):
                            changed=copy.deepcopy(original);changed['data']['owner_manifest_readback'][key]=value;check('wrong typed source UID '+key+' '+repr(value),route,changed,observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',))
                    if route in ('wrong-parent','nonfatal'):
                        changed=copy.deepcopy(original);changed['control']='foreign';check('wrong identity control label',route,changed,observer.RunRefusal)
                    if route in ('alarm','forced','held-writer'):
                        changed=copy.deepcopy(original);changed['contract']=None;check('non-dict contract',route,changed,observer.RunRefusal)
                check('unknown private method label','foreign',cases['live']['control'],KeyError,('foreign',))
                # I reproduce the precise old four-route bypass in a private
                # method variant, retaining actual normalization/false claims.
                variant,edit=edited(raws['observer_run.py'],observer,'if label in LABELS:',"if label in ('forced','held-writer'):")
                for route in ROUTES:
                    changed=copy.deepcopy(cases[route]['control']);changed['data']['owner_manifest_readback']['uid']=1002
                    refusal(lambda:method(actor,route,changed),observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',))
                    if route in ROUTES[:4]:need(variant(actor,route,changed)['data']['owner_manifest_readback']['uid']==1002,'I require the old ordinary-route UID bypass on identical bytes.')
                    else:refusal(lambda:variant(actor,route,changed),observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',))
                    sensitivities.append(dict(control=route,name='old two-route UID gate',invalid_fixture_only=True,original_refuses=True,variant_admits=route in ROUTES[:4],**edit))
                # Bool numerically equals one. Only each exact-int check makes
                # this invalid modeled source credential refuse.
                actor._source_uid=1
                try:
                    for field in ('uid','effective_uid'):
                        variant,edit=edited(raws['observer_run.py'],observer,"type(receipt.get('"+field+"')) is int",'True')
                        for route in ROUTES:
                            changed=copy.deepcopy(cases[route]['control']);changed['data']['owner_manifest_readback'].update(uid=1,effective_uid=1);changed['data']['owner_manifest_readback'][field]=True
                            refusal(lambda:method(actor,route,changed),observer.RunRefusal,('I refuse a control publication UID differing from its fixed run.',));need(variant(actor,route,changed)['data']['owner_manifest_readback'][field] is True,'I require my exact-type guard sensitivity.')
                            sensitivities.append(dict(control=route,name=field+' bool/int guard',invalid_fixture_only=True,modeled_uid=1,original_refuses=True,variant_admits=True,**edit))
                finally:actor._source_uid=UID
                need(len(positive_values)==6 and len(sensitivities)==18 and not owners.cases and not owners.boundaries and not publications.document_reaches and owners.census(empty=True)==initial_census,'I create no source case or owner while checking my actual method.')
            except BaseException as error:
                primary=error
                if owners.latch.first is None:owners.latch.capture(error,'api-result-method')
                owners.latch.note(error);raise
            finally:
                try:publications.close(primary)
                finally:__import__('importlib.util',fromlist=['util']).spec_from_file_location=old_spec
    finally:tempfile.tempdir=old_temp
    need(effects.phase=='closed' and not effects.secondary_errors and not effects.blocked and not loader.refusals,'I require my result-method effect fence to exit cleanly.')
    return dict(kind='fixed_run_control_result_method_models',positives=positive_values,controls=checks,sensitivities=sensitivities,source_requests=loader.requests,source_executions=loader.executed,initial_and_final_owner_census=initial_census,real_owner_verifier_calls=0,source_cases=0,document_publications=0,real_normalizer_and_false_claims=True,constructor_executed=False,whole_orchestration_executed=False,synthetic_uid=UID,native_execution=False,source_host_authenticated=False,whole_main_approved=False,release_accepted=False)
