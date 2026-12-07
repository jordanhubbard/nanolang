"""I check remaining mandatory failure boundaries on inert state, after COMPLETE."""
import ast,json,sys,types
from pathlib import Path
from unittest import mock

def need(ok,message):
 if not ok:raise AssertionError(message)
def caught(action):
 try:action()
 except BaseException as error:return error
 raise AssertionError('I require my focused control refusal.')
def cell(value):return (lambda:value).__closure__[0]
def run(run,fixtures,owner,pub,leases,binding,effects,controls):
 setup=fixtures['lease_setup'];rows=[]
 def variant(module,cls,name,before,after='True'):
  key={'SourceLeases':'source_lease_models.py','Models':'owner_boundary_models.py','Publications':'publication_models.py'}[cls];return controls.method_variant(run.raw(key),vars(module),cls,name,before,after)
 # I corrupt only modeled registration pins; I execute no run_case body.
 for fault,predicate in (('function',"pin['function'] is fn"),('code',"pin['code'] is fn.__code__"),('globals',"pin['globals'] is module.__dict__"),('file',"pin['file']==file")):
  old,owners,case,target,fn,site,prior=setup();module=case['module'];function=module.run_case;pin=owners.loader.code_pins[id(function)];pin[fault]={'function':lambda:None,'code':(lambda:None).__code__,'globals':{},'file':'foreign.py'}[fault];engine=leases.SourceLeases(owners,{'rows':old.rows},binding);error=caught(lambda:engine.register(module,'check_native_identity_controls.py'));need(type(error) is binding.BindingRefusal and error.args==('I require my captured Buffer code pin before source wrapping.',) and not engine.contexts,'I refuse the exact corrupt registration pin before registering code.');changed,edit=variant(leases,'SourceLeases','register',predicate);owners.latch=owner.Latch();changed(engine,module,'check_native_identity_controls.py');need(bool(engine.contexts) and owners.latch.first is None,'I admit the identical bad modeled pin only with its predicate disabled.');rows.append(dict(name='registration '+fault,passed=True,guard_disabled_witness=True,**edit))
 # I use actual selected tick code constants with inert classes and globals.
 domain=json.loads(run.raw('transitive-load-map.json'))
 def tick_code(file,cls):
  raw=run.path_raw(Path(domain['files'][file]['path']));node=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name==cls);program=compile(ast.Module(body=[node],type_ignores=[]),leases.VIRTUAL+'/'+file,'exec',dont_inherit=True,optimize=sys.flags.optimize);body=next(c for c in program.co_consts if type(c) is types.CodeType and c.co_name==cls);return next(c for c in body.co_consts if type(c) is types.CodeType and c.co_name=='tick')
 base_code=tick_code('process_pump.py','Pump');owned_code=tick_code('controller_owner.py','OwnedPump')
 def pins():
  engine,owners,case,target,fn,site,prior=setup();base_module=types.ModuleType('inert_capture');owner_module=types.ModuleType('inert_owner');base=type('Pump',(),{});cls=type('OwnedPump',(base,),{});base_fn=types.FunctionType(base_code,vars(base_module),'tick',None,tuple(cell(base) for n in base_code.co_freevars) or None);owned_fn=types.FunctionType(owned_code,vars(owner_module),'tick',None,tuple(cell(cls) for n in owned_code.co_freevars) or None);base.tick=base_fn;cls.tick=owned_fn;base_module.Pump=base;owner_module.io=types.SimpleNamespace(capture=base_module);case.update(owner=owner_module,**{'class':cls});owners.loader.code_pins.update({id(base_fn):dict(function=base_fn,code=base_fn.__code__,globals=vars(base_module),file='process_pump.py'),id(owned_fn):dict(function=owned_fn,code=owned_fn.__code__,globals=vars(owner_module),file='controller_owner.py')});view=types.SimpleNamespace(kind='inherited',function=owned_fn,target_type=cls);return engine,owners,case,view,base_fn,owned_fn
 engine,owners,case,view,bf,of=pins();need(engine.method_pin(view,'pump',case) is True,'I retain actual selected tick code/global pin positives without constructing a pump.');rows.append(dict(name='selected tick code pins',passed=True))
 for which,field,predicate in (('owner','code',"pin['code'] is fn.__code__"),('owner','globals',"pin['globals'] is fn.__globals__ is owner.__dict__"),('base','code',"base_pin['code'] is base_tick.__code__"),('base','globals',"base_pin['globals'] is base_tick.__globals__ is owner.io.capture.__dict__")):
  engine,owners,case,view,bf,of=pins();pin=owners.loader.code_pins[id(of if which=='owner' else bf)];pin[field]=(lambda:None).__code__ if field=='code' else {};error=caught(lambda:engine.method_pin(view,'pump',case));need(type(error) is binding.BindingRefusal and owners.latch.first is not None,'I refuse an actual selected method pin mismatch.');changed,edit=variant(leases,'SourceLeases','method_pin',predicate);owners.latch=owner.Latch();need(changed(engine,view,'pump',case) is True and owners.latch.first is None,'I isolate the identical bad modeled method pin.');rows.append(dict(name=which+' tick '+field,passed=True,guard_disabled_witness=True,**edit))
 for field,predicate in (('selector_code','fn.__code__ is self.selector_code'),('selector_globals','fn.__globals__ is self.selector_globals')):
  engine,owners,case,target,fn,site,prior=setup();view=types.SimpleNamespace(kind='inherited',target_type=engine.selector_class,walk=engine.selector_walk,function=engine.selector_function);need(engine.method_pin(view,'selector',case) is True,'I retain my actual per-interpreter selector pin.');setattr(engine,field,(lambda:None).__code__ if field=='selector_code' else {});error=caught(lambda:engine.method_pin(view,'selector',case));need(type(error) is binding.BindingRefusal,'I refuse the exact captured selector pin mismatch.');changed,edit=variant(leases,'SourceLeases','method_pin',predicate);owners.latch=owner.Latch();need(changed(engine,view,'selector',case) is True,'I isolate the selector pin without creating a selector or FD.');rows.append(dict(name=field,passed=True,guard_disabled_witness=True,**edit))
 # I exercise the real identity factory enforcer; I never call the factory.
 table=json.loads(run.raw('source-lease-sites.json'));metadata=next(r for r in table['rows'] if r['file']=='check_native_identity_controls.py' and r['attribute']=='make_queue')
 for fault,predicate in (('positive',None),('globals','source.__globals__ is module.__dict__'),('code','source.__code__ is codes[0]'),('order',"order is case['identity_queue_order']")):
  engine,owners,case,target,fn,site,prior=setup();module=case['module'];owners.require=types.MethodType(owner.Models.require,owners);case['original_case']=module.run_case;order=[];case['identity_queue_order']=order;module.n.capture=types.SimpleNamespace(notice_module=types.ModuleType('inert_notice'));code=next(c for c in module.run_case.__code__.co_consts if type(c) is types.CodeType and c.co_name=='<lambda>' and c.co_freevars==('queue_order',));factory=types.FunctionType(code,vars(module),'<lambda>',None,(cell(order),));target=module.n.capture.notice_module
  if fault=='globals':factory=types.FunctionType(code,dict(vars(module)),'<lambda>',None,factory.__closure__)
  elif fault=='code':factory=types.FunctionType(code.replace(),vars(module),'<lambda>',None,factory.__closure__)
  elif fault=='order':factory=types.FunctionType(code,vars(module),'<lambda>',None,(cell([]),))
  if predicate is None:need(owner.Models.identity_queue_factory(owners,factory,module,target,metadata)._owner1350_original is factory,'I retain the exact original queue-factory eligibility positive.');rows.append(dict(name='identity factory positive',passed=True));continue
  error=caught(lambda:owner.Models.identity_queue_factory(owners,factory,module,target,metadata));need(type(error) is owner.ModelRefusal and owners.latch.first is not None,'I refuse the original factory provenance mismatch.');changed,edit=variant(owner,'Models','identity_queue_factory',predicate);owners.latch=owner.Latch();need(changed(owners,factory,module,target,metadata)._owner1350_original is factory,'I isolate the same invalid original factory without acquiring a queue.');rows.append(dict(name='identity factory '+fault,passed=True,guard_disabled_witness=True,**edit))
 # I invoke the actual nested Effects._enter_guard patch-entry code with an inert self.
 entry_code=next(c for c in effects.Effects._enter_guard.__code__.co_consts if type(c) is types.CodeType and c.co_name=='enter');need(entry_code.co_freevars==('self',),'I require the actual one-cell patch-entry closure.')
 def partial(pushed,primary,cleanup=None,disabled=None):
  engine,owners,case,target,fn,site,prior=setup();real_enter=mock._patch.__enter__;real_exit=mock._patch.__exit__;original_entered=engine.entered
  def failed_enter(lease):
   need(target.prepared_unchanged is fn,'I inject only after actual mock installation.')
   if pushed:original_entered(lease)
   owners.latch.capture(primary,'focused-entry',1);raise primary
  engine.entered=failed_enter
  def exit_(patcher,*args):
   value=real_exit(patcher,*args)
   if cleanup is not None:raise cleanup
   return value
  inert=types.SimpleNamespace(captures=[],guards={},source_files=leases.FILES,source_leases=engine,models=owners,old_patch_enter=real_enter,old_patch_exit=exit_,source_patch_sites={},patch_sites={});entry=types.FunctionType(entry_code,vars(effects),'enter',None,(cell(inert),))
  if disabled is not None:
   raw=run.raw('effects.py').decode();root=ast.parse(raw);node=next(n for n in ast.walk(root) if isinstance(n,ast.FunctionDef) and n.name=='enter');text=ast.get_source_segment(raw,node);before,after=disabled;need(text.count(before)==1,'I require one exact partial-entry edit.');changed=text.replace(before,after);program=compile(changed,entry_code.co_filename,'exec',dont_inherit=True,optimize=sys.flags.optimize);outer=next(c for c in program.co_consts if type(c) is types.CodeType);namespace=dict(vars(effects),self=inert);entry=types.FunctionType(outer,namespace,'enter')
  patcher=mock.patch.object(target,'prepared_unchanged',new=fn);patcher._source_lease_site=site;observed=caught(lambda:entry(patcher));restored=target.prepared_unchanged is prior
  if not restored:real_exit(patcher,None,None,None)
  need(target.prepared_unchanged is prior and not inert.source_patch_sites,'I release only my inert mock and keep original source bookkeeping closed.');return observed,restored,owners.latch.first
 for label,pushed,primary,cleanup in (('before stack',False,RuntimeError('entry'),None),('after stack',True,RuntimeError('entry'),None),('interrupt entry',True,KeyboardInterrupt('entry'),None),('cleanup interrupt',True,RuntimeError('entry'),KeyboardInterrupt('cleanup')),('cleanup exception',True,KeyboardInterrupt('entry'),RuntimeError('cleanup')),('exit entry',True,SystemExit(61),RuntimeError('cleanup'))):
  observed,restored,first=partial(pushed,primary,cleanup);chosen=cleanup if cleanup is not None and not isinstance(cleanup,Exception) else primary;need(observed is chosen and restored and first['type']==type(primary).__name__,'I preserve real partial-entry restoration, chosen propagation and earliest evidence.');rows.append(dict(name='partial '+label,passed=True))
 primary=RuntimeError('entry');observed,restored,first=partial(False,primary,disabled=('self.old_patch_exit(patcher,None,None,None)','None'));need(observed is primary and not restored,'I expose the leftover shadow only with actual mock restoration disabled.');rows.append(dict(name='partial restoration witness',passed=True,guard_disabled_witness=True))
 primary=RuntimeError('entry');cleanup=KeyboardInterrupt('cleanup');observed,restored,first=partial(True,primary,cleanup,('if not isinstance(cleanup,Exception):','if False:'));need(observed is primary and restored,'I expose wrong interrupt priority only with that exact branch disabled.');rows.append(dict(name='partial priority witness',passed=True,guard_disabled_witness=True))
 # I exercise the real assignment context manager, with no producer call.
 native=json.loads(run.raw('adoption.json'))['producer']['native_controller.py'];raw=run.path_raw(Path.cwd()/native['path']);node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='live_fixture_control');program=compile(ast.Module(body=[node],type_ignores=[]),leases.VIRTUAL+'/native_controller.py','exec',dont_inherit=True,optimize=sys.flags.optimize);code=next(c for c in program.co_consts if type(c) is types.CodeType and c.co_name=='live_fixture_control')
 def assignment(primary=None,mismatch=False,cleanup=None):
  class Native(types.ModuleType):
   def __setattr__(self,key,value):
    super().__setattr__(key,value)
    if key=='live_fixture_control' and value is self.__dict__.get('_prior') and self.__dict__.get('_armed') and cleanup is not None:raise cleanup
  n=Native('inert_assignment');original=types.FunctionType(code,vars(n),'live_fixture_control');body=types.FunctionType(code.replace(),vars(n),'live_fixture_control');prior=lambda:None;n.live_fixture_control=prior;n._prior=prior;module=types.SimpleNamespace(n=n);owners=types.SimpleNamespace(latch=owner.Latch(),current=None,expectation=None,cases=[],table=[dict(route='live',kind='omitted-receipt')]);value=pub.Publications(owners,object(),object);value.contexts[id(n)]=dict(n=n,originals={'live_fixture_control':original});value.restore=[(n,'live_fixture_control',original,prior)]
  def action():
   with value.scoped_assignment(module,'live','omitted-receipt',body,body):
    n._armed=True
    if mismatch:n.live_fixture_control=lambda:None
    if primary is not None:owners.latch.capture(primary,'focused-body',1);raise primary
  observed=None
  try:action()
  except BaseException as error:observed=error
  need(n.live_fixture_control is prior and value.active_assignment is None,'I restore the actual prior assignment even after mismatch or injected setter failure.');return observed
 need(assignment() is None,'I retain the real scoped-assignment positive.');rows.append(dict(name='assignment positive',passed=True))
 need(type(assignment(mismatch=True)) is pub.ProofError,'I refuse and still restore a foreign installed assignment.');rows.append(dict(name='assignment mismatch restore',passed=True))
 primary=RuntimeError('body');need(assignment(primary,True) is primary,'I preserve an existing primary against an ordinary mismatch refusal.');rows.append(dict(name='assignment primary',passed=True))
 primary=RuntimeError('body');cleanup=KeyboardInterrupt('cleanup');need(assignment(primary,cleanup=cleanup) is cleanup,'I propagate a cleanup interrupt with the actual prior restored.');rows.append(dict(name='assignment cleanup interrupt',passed=True))
 primary=KeyboardInterrupt('body');need(assignment(primary,cleanup=RuntimeError('cleanup')) is primary,'I retain an interrupt primary against ordinary restoration failure.');rows.append(dict(name='assignment interrupt primary',passed=True))
 need(len(rows)==28,'I require my consolidated focused-control census.');return rows
